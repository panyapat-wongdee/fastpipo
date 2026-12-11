# Design: Spike day 2 — array-native merge path, SAHI adapter, three-level benchmarks

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

## Overview

Day 1 gave a correct C++ greedy NMM behind `fpp.greedy_nmm`. Day 2 adds three thin layers and a measurement harness. No C++ changes are planned.

1. `fpp.merge_tiles` (Python/NumPy over `greedy_nmm`): concatenated per-tile outputs plus tile offsets in, merged full-image arrays out.
2. `fpp.sahi.FastGreedyNMMPostprocess`: the compatibility layer that builds `ObjectPrediction` only for merged outputs.
3. `benchmarks/python/array_native_sliced.py`: the end-to-end array-native pipeline used for level 3.
4. A benchmark harness with one interleaved timing protocol for levels 1, 2, and 3, supervision, and the torchvision NMS reference.

The decision gate (requirements, Introduction) is evaluated from the results and written to `benchmarks/results/spike_day2/README.md`.

## Where the time goes (why this design)

Step 0 showed the full numba postprocess at N≈1,300 is about 29 ms: `to_numpy` 4 ms, kernel 2.6 ms, `_apply_merge` 22 ms. The adapter replaces the kernel and `_apply_merge` with one C++ call plus `ObjectPrediction` construction for merged keepers only, and keeps `to_numpy` (made cheaper by reading attributes directly). The array-native path additionally removes `convert_original_predictions`, `get_shifted_object_prediction`, and the list building, which step 0 measured as `convert` + `other` of roughly the same size as the postprocess. The expected FastPiPo cost per image is a few milliseconds, so the level 3 ratio should approach but stay below the ceilings of 2.10× and 1.61×. The gate asks for 1.3×.

## Repository layout (new and changed files)

```text
python/fastpipo/
├── __init__.py               # + merge_tiles
├── _api.py                   # option validation factored into _check_options()
├── _tiles.py                 # merge_tiles
└── sahi.py                   # + FastGreedyNMMPostprocess
benchmarks/
├── datasets/synthetic.py     # + clustered(), mixed_scale()
├── python/
│   ├── bench_common.py       # interleaved timing, env capture, JSON writer, SAHI helpers
│   ├── capture_raw.py        # run the model once per gate image, save raw per-tile arrays (outside repo)
│   ├── array_native_sliced.py# array-native sliced prediction + equivalence check
│   ├── bench_postprocess.py  # levels 1 and 2, five sets + real, torchvision NMS reference
│   ├── bench_end_to_end.py   # level 3
│   ├── bench_supervision.py  # InferenceSlicer
│   └── run_day2.sh           # reproduces everything
└── results/spike_day2/       # JSON + README.md
tests/python/
├── test_merge_tiles.py       # validation and hand-checked cases
└── golden/
    ├── test_merge_tiles_sahi.py
    ├── test_adapter_sahi.py
    └── test_new_datasets_sahi.py
requirements-bench.txt        # supervision==0.32.3, torch, torchvision, ultralytics (pins as installed)
```

## `fpp.merge_tiles` (`python/fastpipo/_tiles.py`)

### Pipeline

```text
merge_tiles(boxes, scores, class_ids, tile_counts, tile_offsets, *, full_shape, threshold, metric, class_agnostic, semantics)

1. opts = _check_options(semantics, metric, threshold)          # same errors as greedy_nmm
2. b = _prepare_boxes(boxes); n = len(b); s = _prepare_scores(...); c = _prepare_class_ids(...)
3. finite check on b and s (before clamping, so NaN is reported as NaN, not silently dropped)
4. counts = int64 (T,), must be >= 0 and sum to n; offsets = (T, 2), finite, integer-valued,
   |v| <= 2^24 for float32 boxes (<= 2^53 for float64), so each offset is exactly a value of the boxes dtype
5. if n == 0: return empty result
6. clamp, in tile coordinates, as SAHI does:
       b = maximum(b, 0)                                 # allocates the working copy once
       if full_shape: b[:, 0::2] = minimum(b[:, 0::2], width); b[:, 1::2] = minimum(b[:, 1::2], height)
   valid = (b[:, 0] < b[:, 2]) & (b[:, 1] < b[:, 3])
7. shift: off = repeat(offsets.astype(dtype), counts, axis=0); b[:, 0] += off[:, 0]; b[:, 1] += off[:, 1]; b[:, 2] += off[:, 0]; b[:, 3] += off[:, 1]
8. if valid.all(): idx = None else: idx = flatnonzero(valid); b, s, c = b[idx], s[idx], c[idx]   (debug log with the drop count)
9. r = core call on (b, s, c)          # skips re-validation; same C++ function as greedy_nmm
10. if idx is not None: keep = idx[r.keep]; groups.indices = idx[r.groups.indices]
11. return GreedyNmmResult(...)
```

Notes:

- SAHI clamps against the *full image* shape while the box is still in tile coordinates (a quirk of `_create_object_prediction_list_from_original_predictions`). `merge_tiles` reproduces it and documents it, so results match. In practice the clamp is a no-op for boxes the model keeps inside its tile.
- Rounding, phase 1: SAHI computes `float(box) + int(offset)` in float64 and `object_prediction_list_to_numpy` rounds it to float32. Both operands are float32 values (the offset is an integer with |v| ≤ 2^24), and for addition, rounding to float64 and then to float32 equals one correct float32 rounding whenever the wide format has at least 2p + 2 significand bits (53 ≥ 2 × 24 + 2). A float32 `b + offset` in NumPy is therefore bit-identical to SAHI's phase 1 input. Do not argue from "the float64 sum is exact": it is not exact for tiny coordinates, and the result does not need it to be.
- Rounding, phase 2: SAHI's `_apply_merge` keeps the unrounded float64 sums, while FastPiPo's phase 2 starts from the float32-rounded boxes. The difference is at most half a float32 ULP per coordinate (about 3e-5 px at 1,000 px). It stays inside the Requirement 1.9 tolerance and can flip a phase 2 decision only when a metric lies within about 1e-7 of the threshold, which the harness reports as ambiguous. Expected consequence: on real model outputs, merged boxes are within tolerance but usually not bit-exact. On inputs whose shifted coordinates are exact in float32 (the golden datasets, quantized to 1/64 px), results are bit-identical.
- Scores are float32-exact in SAHI's pipeline (they come from model outputs), so SAHI's float64 phase 2 score comparisons equal float32 comparisons.
- `_check_options` is factored out of `_greedy_nmm_impl` so both entry points share error behavior. The core call goes through a small private function `_run_core(b, s, c, metric_code, threshold, agnostic, pair_code)` that skips validation. Day 1 tests must pass unchanged.

## `FastGreedyNMMPostprocess` (`python/fastpipo/sahi.py`)

```python
class FastGreedyNMMPostprocess:
    def __init__(self, match_threshold=0.5, match_metric="IOU", class_agnostic=True): ...
    def __call__(self, object_predictions): ...
```

Defaults mirror `PostprocessPredictions`. SAHI passes keyword arguments, so plugging in is `sahi.predict.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = FastGreedyNMMPostprocess`.

Algorithm:

1. `n < 2` → `list(object_predictions)`.
2. If any prediction has a mask (`p.mask is not None`) → lazily import and call SAHI's `GreedyNMMPostprocess` with the same arguments.
3. Extract arrays with one pass: `rows = [(*p.bbox.box, p.score.value, p.category.id) for p in preds]` then `arr = np.array(rows, dtype=np.float32)`. `BoundingBox` is a frozen dataclass whose `box` field holds the unshifted coordinates, and `to_xyxy()` returns `[minx, miny, maxx, maxy]` read from it (verified in SAHI 0.14.1), so this equals `object_prediction_list_to_numpy`. In `get_sliced_prediction` the postprocess input is already shifted (`shift_amount` (0, 0)); the adapter does not apply `shift_amount`, matching SAHI's postprocess, which also ignores it.
4. `r = fpp.sahi.greedy_nmm(arr, threshold=..., metric=match_metric.lower(), class_agnostic=...)`.
5. Build outputs in keeper order. For keeper row `t` with input index `k`: if `merged[indptr[t]:indptr[t+1]]` has no True, append `preds[k]` itself. Otherwise append `ObjectPrediction(bbox=[...4 floats], category_id=cid, category_name=name_of[cid], score=float(score), shift_amount=list(preds[k].bbox.shift_amount), full_shape=None)`. `name_of` maps class id to the category name seen in the input, built lazily from the input list only when a merged output needs it.
6. The class never mutates its input.

`match_metric` accepts SAHI's "IOU"/"IOS" strings; `fpp` accepts them case-insensitively already.

## Datasets (`benchmarks/datasets/synthetic.py`)

Both follow `uniform`'s structure (objects with 1–3 jittered duplicates, shuffled, quantized to 1/64 px).

- `clustered`: choose 6 regions, each a 300×300 px square at random positions inside the image (total 540,000 px², 4.5% of a 4000×3000 image). 85% of objects get centers uniform inside a randomly chosen region, the rest are uniform over the image. Requirement 3.2 is checked on box centers. Box sizes use the same log-normal as `uniform` (about 45 px), so every region holds hundreds to thousands of heavily overlapping boxes at large N.
- `mixed_scale`: centers uniform; width and height drawn log-uniform from 10 px to 1,500 px (150×), independently, with aspect ratio clipped to [1/8, 8]. With a median size near 120 px the grid's cell size is about that, so boxes over about 500 px land in the overflow list.

Golden tests use the day 1 harness. For `clustered`, thresholds near 0.5 produce many ambiguous pairs, and `drop_ambiguous` may remove more boxes than before. The test asserts the dropped count stays below 5% of N, otherwise the dataset parameters are the problem and the implementer adjusts them (smaller regions' density), not the harness.

## Array-native sliced prediction (`benchmarks/python/array_native_sliced.py`)

```python
def sliced_merge(image, model, *, slice_size=512, overlap=0.2, batch_size=1,
                 threshold=0.5, metric="ios", class_agnostic=False,
                 standard_pred=True, return_raw=False) -> GreedyNmmResult | (result, raw)
```

Steps (SAHI's `get_sliced_prediction` is the template; the implementer re-reads the installed source and `UltralyticsDetectionModel.perform_batch_inference` to copy model arguments exactly):

1. `slice_image_result = slice_image(image, slice_height=slice_size, slice_width=slice_size, overlap_height_ratio=overlap, overlap_width_ratio=overlap)` with the same decoded RGB `ndarray` the SAHI variants get. Read `images`, `starting_pixels`, original height and width once (the properties rebuild lists on each access).
2. For each batch of slices: `model.perform_batch_inference([np.ascontiguousarray(img) for img in batch])`, then take `model._original_predictions`, which is a list of `(n_i, 6)` float32 tensors (`result.boxes.data`) still on the device. Keep them on the device and record `n_i`. Assert dtype float32 and 6 columns once (no half precision, no tracking column).
3. If more than one slice and `standard_pred`: do what `get_prediction` does: `arr = read_image_as_pil(original_image, return_arr=True)`, `model.perform_inference(np.ascontiguousarray(arr))`, and append its tensor with offset (0, 0).
4. `raw = torch.cat(tensors)` on the device, then one `.cpu().numpy()`, giving `(N, 6)` float32. Split columns: boxes, scores, class ids (int64 cast; the class column is integer-valued). `tile_counts` and `tile_offsets` come from the recorded counts and `starting_pixels`.
5. `fpp.merge_tiles(..., full_shape=(H, W))`.

Rules:

- Category filtering (`exclude_classes_*`) and masks are out of scope. The model's category mapping is not needed because class ids stay integers.
- SAHI may fail `assert category_mapping` for unmapped ids; the array path does not check ids, which is the correct array-native behavior and is listed as a difference in the README.
- The script reads the private attribute `_original_predictions`. That is acceptable for a benchmark script; the v0.5 adapter will need a public route.
- `return_raw=True` returns `(boxes, scores, class_ids, tile_counts, tile_offsets, full_shape)` so `capture_raw.py` can save them and tests can reconstruct the SAHI path.
- Timing breakdown for the README comes from a separate instrumented run (`--breakdown`) that wraps stages with `time.perf_counter()` and `torch.cuda.synchronize()`. Headline timings use plain wall time with no extra synchronization.

### Equivalence check

For each gate image: capture raw arrays once, then

- array side: `fpp.merge_tiles(raw...)`;
- SAHI side: `to_sahi_predictions(raw...)` builds `ObjectPrediction` the way the Ultralytics wrapper does (clamp, validity filter, `shift_amount`, `full_shape`), applies `get_shifted_object_prediction`, and runs `GreedyNMMPostprocess` (numba backend);
- compare keepers, order, members (via `batched_greedy_nmm` on the same `(N, 6)` float32 array SAHI would build), classes, scores, and boxes with the Requirement 1.9 criteria, listing ambiguous pairs and phase 2 near-threshold keepers found by the day 1 helpers.

`to_sahi_predictions`, the ambiguity helpers, and the comparison function move from `tests/python/golden/sahi_reference.py` into `benchmarks/python/bench_common.py` (the golden tests import from there), so tests and benchmarks use one implementation.

## Benchmark harness

### `bench_common.py`

- `interleaved(variants: dict[str, Callable], warmup: int, repeats: int, setup=None)`: runs variants in a rotating order each repeat (A B C D, B C D A, ...), calling `setup()` untimed before each call when given (used to copy input lists), and returns per-variant sample lists in milliseconds. Optional `sync` callable (for `torch.cuda.synchronize`) is called before and after each timed call.
- `summarize(samples)`: median, p95, mean, min, n, and a `noisy` flag when p95 > 3× median.
- `env_info()`: CPU model and count, load average, GPU name and index, library versions, git commit and dirty flag, thread settings, Python version.
- `write_json(path, payload)`: payload includes `env_info()` at start, load at end, and the full config.
- `check_equal(candidate, baseline)`: Requirement 5.6, built on the golden helpers.

### Levels 1 and 2 (`bench_postprocess.py`)

For each set and size, with config IoS, 0.5, class-aware:

- build `arr` `(N, 6)` float32 and `preds` once (not timed): synthetic sets use `to_object_predictions(arr)`; `real` sets use `to_sahi_predictions(raw...)` and `arr = object_prediction_list_to_numpy(preds)` (Requirement 6.7);
- level 1 variants: `sahi_numba_kernel` (`batched_greedy_nmm`), `sahi_numpy_kernel`, `fpp_greedy_nmm` (full result);
- level 2 variants: `sahi_numba_full` (`GreedyNMMPostprocess(...)` on `list(preds)`), `sahi_auto_full` (auto backend), `sahi_numpy_full`, `fpp_adapter` (`FastGreedyNMMPostprocess` on `list(preds)`), `fpp_array` (`fpp.sahi.greedy_nmm(arr)`);
- reference variants: `tv_nms_cpu` and `tv_nms_gpu_resident` and `tv_nms_gpu_with_transfer` using `torchvision.ops.batched_nms` (IoU 0.5) on the same boxes, each labeled "different algorithm (NMS)". The `fpp_greedy_nmm` IoU 0.5 variant is added next to it for a like-for-like metric.
- the list copy for SAHI and the adapter happens in `setup`, untimed. Both SAHI numba and FastPiPo are single-threaded (Requirement 5.10), so no thread sweep is needed. Record `torch.get_num_threads()` for the torchvision CPU reference.
- Before timing a case, `check_equal` compares `fpp_adapter` against `sahi_numba_full` and `fpp_greedy_nmm` against `batched_greedy_nmm` groups, using the golden comparison. The synthetic sets are passed through `drop_ambiguous` first (as in the golden tests); `real` arrays are used as captured, and ambiguous pairs are reported, not dropped, so that the timing reflects real data. A mismatch that is not explained by ambiguous pairs aborts.
- `real` sets come from `capture_raw.py` outputs (`.npz` in `WORK_DIR`): shifted `(N, 6)` arrays for the single images and the two mosaics, at GPU, imgsz 640, batch 8, conf 0.1.

Feasibility guard (Requirement 5.11): the first untimed warm-up call of each baseline variant is timed. If it takes more than 60 s or raises `MemoryError`, the case records `baseline_infeasible` with the duration and skips its timed runs. A signal-based timeout is not used, because Python cannot interrupt numba code.

### Level 3 (`bench_end_to_end.py`)

Per image and config, variants run interleaved on one model object:

- `sahi_numba`: `set_postprocess_backend("numba")`; `get_sliced_prediction(...)`;
- `sahi_adapter`: same, with `POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"]` swapped to `FastGreedyNMMPostprocess` for the call and restored in `finally`;
- `array_native`: `sliced_merge(...)`;
- `sahi_auto`: `set_postprocess_backend("auto")`; same call as the first.

Each variant callable sets its backend first (`set_postprocess_backend` costs microseconds and only clears SAHI's dispatch cache; numba's compiled kernels stay cached), so no extra warm-up is needed when switching. SAHI variants use `verbose=0`, as in step 0. Time per call is `perf_counter` around the whole call, with `torch.cuda.synchronize()` before and after. Inference is identical in all variants (same model, same slices, same `imgsz`, `conf`, device), so differences come from non-inference work.

The merge share is taken from SAHI's own `durations_in_seconds["postprocess"]` for the SAHI variants and from the instrumented `--breakdown` run for `array_native`.

The gate verdict for level 3 uses medians of the interleaved runs on the first config (imgsz 640, batch 8, conf 0.1, GPU0). Because GPU0 is shared and step 0 saw 10–30× inference outliers, any variant whose p95 exceeds 3× its median is flagged and the whole image/config is rerun once (Requirement 5.3), keeping both runs in the JSON. The noise band of Requirement 5.4 applies to the gate ratio.

### supervision (`bench_supervision.py`)

Verified signature in 0.32.3: `InferenceSlicer(callback, slice_wh=640, overlap_wh=100, overlap_filter=NON_MAX_SUPPRESSION, iou_threshold=0.5, overlap_metric=IOU, thread_workers=1, compact_masks=False, batch_size=1)`. `OverlapFilter` has `NONE`, `NON_MAX_SUPPRESSION`, `NON_MAX_MERGE`. With `batch_size > 1` the callback receives a list of slices and returns a list of `Detections`.

```python
yolo = detection_model.model                         # same Ultralytics object as SAHI uses
def callback(slices):                                # batch form; single form wraps one slice
    res = yolo([s for s in slices], imgsz=..., conf=..., device=..., verbose=False)
    return [sv.Detections.from_ultralytics(r) for r in res]
slicer = sv.InferenceSlicer(callback=callback, slice_wh=(512, 512), overlap_wh=(102, 102),
                            overlap_filter=..., iou_threshold=0.5, overlap_metric=..., thread_workers=1, batch_size=...)
```

The image is passed in BGR (supervision's convention for Ultralytics). Time is split by wrapping three things on the instance: the callback (with `cuda.synchronize`), `_merge_slice_detections` (concatenation), and `_apply_overlap_filter` (NMS or NMM). Slicing and the rest are total minus those. The zero-cost ceiling is total / (total − filter time). `fpp.greedy_nmm` on the boxes entering the filter is timed and labeled "different semantics (SAHI greedy NMM)".

### torchvision NMS reference

As described in the level 1 and 2 variants. GPU variants build tensors once per case, call `torch.cuda.synchronize()` around the timed call, and report with and without host/device transfer. CPU variant uses `torch.from_numpy`. Class-aware via `batched_nms` with class ids as `idxs`.

## Results and verdict

`benchmarks/results/spike_day2/` holds `level12_*.json`, `level3_*.json`, `supervision.json`, and `README.md`. The README follows `step0/README.md`: setup table, one table per level, the gate table, findings, caveats, reproduction. The gate table uses this exact structure:

| Criterion | Rule (fixed before measuring) | Measured | Verdict |
| --- | --- | --- | --- |
| Golden tests | 100% match | (pytest summary) | pass/fail |
| Level 2, real and seam, N ≥ 1,000 | adapter ≥ 2.0× vs SAHI numba | per case min | pass/fail/within noise |
| Level 2, clustered | adapter ≥ 1.0× | per case min | pass/fail/within noise |
| Level 3, densest image | array-native ≥ 1.3× vs SAHI numba | ratio | pass/fail/within noise |
| Level 3, 2×2 mosaic | same | ratio | pass/fail/within noise |

## Optimization pass (conditional, Task 9)

Triggered only when a gate row fails and the profile shows a bounded cause. Stop rule: one pass, at most two changes, each guarded by the full test suite; rerun only the failed benchmark; report before and after in the README. Candidates, in order of expected benefit:

1. Level 2 adapter: the `ObjectPrediction` construction for merged keepers or the attribute extraction dominates. Fix by reducing per-object work (for example, bypass `ObjectPrediction.__init__` validation only if the constructed objects stay equal under SAHI's own equality and behavior; otherwise leave as is and report the limit).
2. Clustered: the grid's cell size is too large for the cluster density. Fix by choosing the cell size from a lower quantile of box sizes, or by sorting cell items to let `upper_bound` skip suppressed ones. Day 1 tests and the brute-force equality test must still pass.
3. Level 3: `merge_tiles` NumPy steps appear in the profile. Fuse clamp, validity, and shift in C++ (Requirement 11.4 exception, only with profile evidence).

No other optimization is in scope. If a criterion still fails after the pass, the verdict is "fail" and the decision belongs to the developer.

## Error handling

| Condition | Behavior |
| --- | --- |
| `tile_counts` sum ≠ N, or `tile_offsets` rows ≠ T, or negative count | `ValueError` naming the arguments |
| Non-integer, non-finite, or too large offsets | `ValueError` |
| All rows dropped by the validity filter | empty result (same as N = 0), dtype preserved |
| Mask present in adapter input | delegated to SAHI's `GreedyNMMPostprocess` |
| Baseline timeout or `MemoryError` in a benchmark case | case marked `baseline_infeasible`, not counted in the gate |
| Equivalence mismatch not explained by ambiguity | benchmark run aborts with the first differing keeper |

## Alternatives considered

| Decision | Chosen | Alternative | Reason |
| --- | --- | --- | --- |
| Shift and clamp location | NumPy in `merge_tiles` | C++ fused kernel | Four vectorized passes over N×4 floats cost far less than the merge. Move to C++ only if the level 3 profile shows it (Requirement 11.4) |
| Phase 2 start values after shifting | float32-rounded boxes | Carry float64 sums to phase 2 | Needs a second box array through the core API. The difference is at most half a float32 ULP and is covered by the tolerance. Revisit if real-data comparisons show phase 2 flips |
| Adapter output for keepers without merged members | Return the original object | Build a copy | Same as SAHI (`_apply_merge` appends the original), and skips object creation |
| Level 3 variants | One process, interleaved, same model object | Separate runs per variant | Controls drift on the shared GPU and machine |
| Real raw outputs | Captured once and saved, then reused for levels 1 and 2 | Re-run the model inside every benchmark | Levels 1 and 2 must not include inference, and the same inputs make variants comparable |
| Level 3 equivalence | Same captured raw arrays through both merge paths | Compare outputs of two separate inference runs | GPU nondeterminism can change raw outputs between runs |
