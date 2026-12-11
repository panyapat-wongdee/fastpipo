# Design: v0.16 — Ultralytics-compatible tiling

> **Update, 9 Dec 2026 (decision log):** the adapter of section C2 (`fastpipo.ultralytics`) was built and then removed from the package: mosaic benchmarks on real detections showed Ultralytics' merge is 0.1 to 1.3 % of a `predict` call and swapping it gained nothing. `merge_tiles_payloads` and `register()` live on as the test shim `tests/python/golden/ultralytics_shim.py`. Everything else here was implemented as written (with the agent's rulings in the decision log).

## Intent

The roadmap (decision log, 8 Dec 2026, "Top-down pose split") gives v0.16 Ultralytics-compatible tiling, reimplemented
without AGPL code. The pre-1.0 audit (finding B1) gives the reason: Ultralytics 8.4.222 (the version pinned in
`requirements-ml.txt`) has built-in tiled prediction, `model.predict(tile=..., tile_overlap=0.2)` and `model.val(tile=...)`,
so Ultralytics users, the largest user group, get tiling without SAHI. FastPiPo reproduces neither its tile layout nor
its merge, and has no benchmark against it.

Two kinds of users:

- Users who run their own runtime (ONNX Runtime, TensorRT, a server) and want Ultralytics' tiling without depending on
  Ultralytics (AGPL-3.0). They need the array API: `fpp.tile_grid(semantics="ultralytics")`,
  `fpp.merge_tiles(semantics="ultralytics")` for boxes, oriented boxes, keypoints and masks, and `fpp.merge_tile_maps`
  for semantic and depth maps.
- Users of `model.predict(tile=True)` / `model.val(tile=True)`. They get a one-line change, `fastpipo.ultralytics.register()`,
  that makes Ultralytics call FastPiPo's merge.

Measured on this machine (8.4.222, CPU, 32 torch threads, synthetic boxes on a 3840 x 2160 image, 32 tiles of 640,
overlap 0.2): Ultralytics' `ops.merge_tiles` takes 50 ms for 1,600 boxes and 164 ms for 9,600 boxes. That is the
cost the array path and the adapter remove; the benchmark decides how the README describes the gain.

Correctness against Ultralytics is the gate, speed is measured and reported. Nothing is released: the version becomes
0.16.0 with the heading `## 0.16.0 - unreleased`. v0.15 passed CI on 9 Dec 2026; the steering update of this version
records that.

## Decisions taken in the conversation (9 Dec 2026)

- **Scope: everything Ultralytics' merge covers.** Boxes (xyxy and xywhr), keypoints, instance masks, semantic maps,
  depth maps and classification probabilities, plus an adapter for `model.predict` / `model.val` (developer's choice of
  options B and C).
- **The adapter replaces `ultralytics.utils.ops.merge_tiles` (approach 1).** `Results.merge_tiles` and the validator
  look the function up as `ops.merge_tiles` at call time, so replacing the module attribute covers predict, the `_loose`
  second pass and val. Ultralytics keeps building its own `Results`, `feats` and `_loose`.

## Approaches considered (adapter)

- **1. Replace `ops.merge_tiles`, the dict-level function (chosen).** Smallest surface: one function with the signature
  `(predictions, windows, shape, iou, agnostic, max_det) -> dict`. Results stay Ultralytics' own objects.
- **2. Replace `Results.merge_tiles`.** Rejected: FastPiPo would rebuild `Results`, `feats`, `_loose` and the box-local
  `Masks`, which ties it to more Ultralytics internals for no extra speed (the time is in the merge).
- **3. A `predict_tiled(model, image)` wrapper.** Rejected: it runs inference, which is out of scope for v1.

## Reference (pinned, run in tests only, never imported by the package)

Ultralytics 8.4.222 (AGPL-3.0): read for behavior and run in tests; FastPiPo is written from the behavior below, never
copied (`tech.md`, v0.13 precedent).

| Item | Where in 8.4.222 |
| --- | --- |
| Tile layout | `ultralytics.data.utils.tile_windows(shape, size, overlap)`; `data.loaders.tile_batches` (window order) |
| Merge | `ultralytics.utils.ops.merge_tiles(predictions, windows, shape, iou, agnostic, max_det)` |
| NMS | `ultralytics.utils.nms.nms_boxes`: `torchvision.ops.nms` when torchvision is imported, else `TorchNMS.nms` (same keep set); rotated: `TorchNMS.fast_nms` with `batch_probiou` |
| Callers | `engine.predictor` (`_batch_tiles`, `Results.merge_tiles`), `engine.results.Results.merge_tiles`, `engine.validator` |

## Behavior to reproduce (read from 8.4.222, 9 Dec 2026)

### Layout (`tile_windows`)

- `size` is an int or `(h, w)`; `tile=True` uses the predictor's `imgsz`. `overlap` default 0.2.
- Per axis: starts `range(0, max(n - t, 0), max(1, round(t * (1 - overlap))))` followed by `max(n - t, 0)` (Python
  `round`, half to even). Windows `(x, y, min(x + tw, w), min(y + th, h))`, rows (y) outer. All windows of one image
  have the same size.
- An image no larger than the tile gives one window `(0, 0, w, h)`.

### Merge of boxes (`merge_tiles` with `bboxes`)

1. **Pass-through:** one window equal to `(0, 0, W, H)` returns the first payload unchanged (no shift, no NMS, no
   `max_det`).
2. **Shift:** boxes `.float()` (float32); the window's `(x1, y1)` (float32, from `boxes.new_tensor(windows)`) is added
   to `x, y` (xywhr) or to both corners (xyxy).
3. **Extent:** xyxy boxes as they are; xywhr boxes through `xywhr2xyxyxyxy` (torch `cos`/`sin`), min and max of the
   corners.
4. **Fragment test:** a box is a candidate fragment when any side touches an interior edge of its own window:
   `x1 <= wx1 + 2`, `y1 <= wy1 + 2`, `x2 >= wx2 - 2`, `y2 >= wy2 - 2`, each counted only where that window edge is not
   the image border (`own != (0, 0, W, H)` per coordinate). A candidate is a fragment when some window (any window,
   its own included) has the extent strictly inside its interior edges: `wx1 + 2 < x1`, `wy1 + 2 < y1`,
   `wx2 - 2 > x2`, `wy2 - 2 > y2`, each side also satisfied where that window side is the image border. All in float32.
5. **First NMS:** class offset `cls * (0 if agnostic else 2 * max(H, W) + 1)` in float32, added to all four xyxy
   coordinates or to `x, y` of xywhr; NMS on the non-fragments with `conf.float()`; keep cut to `max_det`.
6. **Restore lone fragments:** if any fragment exists, a fragment comes back when no kept box covers more than half of
   its extent area: overlap `prod(clamp(min(e2, k2) - max(e1, k1), 0))` of the class-offset extents against
   `area(e) / 2`, strictly greater. Then a second NMS on kept + restored rows, cut to `max_det` again.
7. **Output:** every payload key other than `bboxes`, `masks`, `keypoints` concatenated and indexed by `keep` (this is
   how `conf`, `cls`, `feats` and any extra columns travel); boxes are the shifted float32 boxes of `keep`.
8. **Keypoints:** `keypoints[keep]` with `x, y` shifted by the row's window offset (float32), other channels unchanged.
9. **Masks:** dense `(n, h, w)` stacks or box-local `(rois, masks, shape)`. The stride `r = round(max(window side) /
   max(mask side))`, the full-image mask frame `ceil(H / r), ceil(W / r)`, each window's first sampled pixel
   `(v - r // 2 + r - 1) // r`, rois shifted by it and given a batch index, then `clip_boxes(rois[keep], frame)`. The
   mask pixels themselves are not touched; the output is box-local `(rois, masks, frame)`.
10. Output order: the order of the last NMS (score descending, torchvision's order).

### Merge of dense maps and probabilities

- `probs`: `torch.stack(probs).mean(0)`.
- Other keys (`semantic_mask`, `depth`): weight per pixel `min(y + 1, h - y, x + 1, w - x)` as float32, computed from the
  first window's map shape. `semantic_mask` (discrete): a pixel takes the tile's value where its weight is strictly
  greater than the best so far (first tile wins ties), output dtype of the maps, zeros where no tile covers. `depth`:
  the sum `output[win] += map * weight` accumulates in the **maps' own dtype** (`template.new_zeros`, no `.float()`),
  tile by tile in window order, then `output / weights` follows type promotion with the float32 weights (float16 maps
  accumulate in float16 and return float32; float64 maps return float64).

### dtypes (the reference does not convert everything to float32)

- Boxes `.float()` and scores `.float()` for NMS only; the returned `conf` and every other key keep their dtype.
- The class offset `cls[:, None] * (2 * max(H, W) + 1)` is computed in `cls`'s dtype. `Results.merge_tiles` slices
  `conf` and `cls` from the box tensor, so float16 payloads (`half=True`, FP16 engines) give a float16 offset: on a
  3840-px image `fp16(1) * 7681` is 7680 and `fp16(9) * 7681` is `inf` (builder check, 9 Dec 2026). The offset is then
  added to the float32 boxes (float32 result).
- Keypoints are shifted in place: the add keeps the keypoint dtype.

## Probed facts (9 Dec 2026, this machine: torch 2.11.0 CPU, NumPy 2.5.4)

1. Depth blend: the NumPy expression `out[win] += map * weight; wsum[win] += weight; out / wsum` (float32, window order)
   equals `ops.merge_tiles` bit for bit on a 1000 x 700 image with 12 tiles.
2. Probabilities: torch's `mean(0)` over `(T, C)` float32 equals `torch.sum(0) / T`, but torch's float32 sum over the
   outer axis does not follow a sequential or 2/4/8/16-accumulator order (98 of 117 random cases differ from every
   NumPy order tried). The native function's last bits may therefore differ from torch; see C3.
3. The merge cost above (50 ms and 164 ms).

## Goals

Section letters are used by the plan.

### A. Layout: `tile_grid(semantics="ultralytics")`

1. `fpp.tile_grid(image_shape, tile_size, *, overlap_ratio=None, order=None, semantics="ultralytics") -> Tiles`.
   `tile_size` is required (an int, or a pair with `order="hw" | "wh"` as the other layouts); `overlap_ratio` is one
   float in `[0, 1)`, default 0.2 (Ultralytics takes one fraction for both axes; a pair raises `ValueError`);
   `overlap_px` raises `ValueError` naming `overlap_ratio`. The rule is the one above, bit for bit (window lists equal).
2. `Tiles.semantics` accepts `"ultralytics"`; `_types.Semantics` gains it where the tile functions use it (the merge
   functions `fpp.nms` etc. do not accept it: it is a tiling rule).
3. `crop_tiles` works unchanged.

### B. Merge: `merge_tiles(semantics="ultralytics")`

1. `fpp.merge_tiles(boxes, scores, class_ids, *, tile_counts, tiles, method=None, semantics="ultralytics",
   threshold=None, class_agnostic=False, max_det=None, keypoints=None, masks=None) -> MergeResult`.
   - `method` becomes `None` by default and resolves from the semantics, as `metric=None` does since v0.10:
     `"greedy_nmm"` for SAHI and supervision (today's default, so no existing call changes), `"nms"` for
     `"ultralytics"`. With a `Tiles` from `tile_grid(semantics="ultralytics")` the call needs neither keyword. The
     overloads and `test_v010_api` are updated (agent's call after the builder check).
   - `method` must be `"nms"` (the only method Ultralytics has; others raise `ValueError`). `threshold=None` is 0.7
     (Ultralytics' `iou` default). `max_det` is a new keyword, positive int, `None` meaning 300 (Ultralytics'
     default), valid with this semantics only (`TypeError` otherwise, as the other method-only keywords).
   - dtypes in the array API: boxes and scores float32 for the decision (the reference's `.float()`); `class_ids`
     (int) become the float32 `cls` the reference has, so the offset is float32; the returned scores keep the
     scores' dtype; keypoints keep theirs (the float32 add of the existing path rounds to the keypoint dtype, which
     equals torch's in-place add). The float16 offset of the dtypes section is reproduced by the adapter (C2).
   - `tiles`: a `Tiles` (any layout; the rule uses its `xyxy` and `image_shape`), or a `(T, 4)` integer array of
     windows together with `image_shape=(H, W)`. A `(T, 2)` offset array raises `ValueError` (the fragment rule needs
     the window ends).
   - `boxes`: `(N, 4)` xyxy or `(N, 5)` xywhr (radians), in window coordinates, rows concatenated in window order;
     `tile_counts (T,)`. `(N, 5)` is accepted only with this semantics; `(N, 4, 2)` corners raise `ValueError` (the
     reference merges xywhr; `fpp.decode_yolo` returns xywhr for OBB models). Any dtype the native policy accepts,
     converted to float32 (the reference's `.float()`). `class_ids` optional (None is one class).
   - Steps 1 to 10 above. Pass-through (step 1) returns every row in input order.
   - NMS: xyxy through the existing torchvision kernel (`tv_nms`, v0.13) on the class-offset float32 boxes; xywhr
     through the existing probiou `_fast_nms` (v0.13). Agent's call: the fragment test and the lone-fragment coverage
     become one C++ kernel (`include/fastpipo/algorithms/tile_fragments.hpp`, `src/core/tile_fragments.cpp`, float32
     comparisons, exact), because the reference's `N x T` broadcast is where the 50 to 164 ms go; each box only needs
     the windows that contain its extent.
   - xywhr extents and probiou use NumPy `cos`/`sin`/`exp`/`log` (`docs/semantics.md` already records that probiou is
     not bit-exact with torch); a fragment decision whose margin is within 1e-4 px of a comparison is "ambiguous" in
     the goldens, and probiou pairs within 1e-5 of the threshold as in v0.13. This holds for the adapter too (agent's
     call after the builder check: moving probiou into torch inside the adapter would give a second OBB NMS to
     maintain; xyxy, the common case, is bit-exact).
2. Result: `MergeResult` with `keep` (input rows, output order), `boxes` (shifted float32, `(M, 4)` or `(M, 5)`),
   `scores`, `class_ids`, `keypoints` (if given), `masks` (if given). No groups (NMS).
3. `keypoints=`: `(N, K, D)`, `D >= 2`, shifted as step 8 (float32 add, the existing carrying path's rule gives the
   same bits for float32 keypoints), returned for the result rows. `metric="oks"` is not valid with this semantics.
4. `masks=`: a list with one entry per window, dense `(n_t, h_t, w_t)` bool or `CropMasks`, at window resolution
   (`r = 1`). The masks are carried, not used for the decision: the result's `masks` is a `CropMasks` of the result
   rows in the full image, each crop moved by its window offset and clipped to the image. The lower-resolution
   stride `r > 1` exists only in the adapter (C2), where Ultralytics' box-local triple is passed through.

### C. Dense maps and the adapter

1. `fpp.merge_tile_maps(maps, tiles, *, mode) -> np.ndarray`. `maps`: a list of `(h, w)` arrays, one per window, every
   one the window's size (`ValueError` otherwise, and when the windows differ in size, which no Ultralytics layout
   produces). `mode="blend"` is the depth rule, accumulated in the maps' dtype (float16, float32 or float64; other
   dtypes raise `TypeError`) and divided by the float32 weights with NumPy promotion, which gives the reference's
   result dtypes (float16 to float32, float64 stays float64); `mode="center"` is the semantic rule (output in the maps' dtype, zeros where no window
   covers). `tiles`: a `Tiles` or a `(T, 4)` window array with `image_shape`. Pass-through as step 1. NumPy, no C++
   (probe 1 is bit-exact and the work is memory-bound; agent's call).
2. `fastpipo.ultralytics` (lazy imports of torch and ultralytics; neither becomes a dependency):
   - `register() -> Callable` replaces `ultralytics.utils.ops.merge_tiles` with FastPiPo's `merge_tiles_payloads` and
     returns the original; calling it twice returns the same original. `unregister(original=None)` restores it.
     `register()` checks the installed version: other versions than 8.4.222 log a warning (the payload format is
     internal to Ultralytics and may change), it does not refuse.
   - `merge_tiles_payloads(predictions, windows, shape, iou, agnostic, max_det) -> dict`, the drop-in with the same
     signature and output: torch tensors in, tensors out on the device and dtype the reference would return. It moves
     boxes, scores, classes and keypoints to CPU NumPy, calls the native `merge_tiles` / `merge_tile_maps`, indexes
     every other key with `keep` in torch (so `feats` and extra columns travel unchanged), and rebuilds masks as step 9
     (index arithmetic in torch; mask pixels never copied).
   - Agent's calls: `probs` uses `torch.stack(...).mean(0)` in the adapter (exact by construction; probe 2). The
     adapter mirrors the reference's dtypes (the dtypes section): the class offset in `cls`'s dtype, including the
     float16 rounding and overflow, passed to the native entry point through a private keyword; keypoints and depth
     maps in their own dtype. Correctness before speed: float16 payloads must give the reference's result, not a
     float32 approximation of it.
3. Probabilities in the array API: no function. The docstring of `merge_tile_maps` and the README say
   `np.mean(probs, axis=0)` and that its last bits may differ from torch (probe 2) (agent's call: a public function
   for a mean adds API without a rule to reproduce).

### D. Tests and benchmarks

1. Goldens (job `golden-ml`, `importorskip("ultralytics")`, already in `FASTPIPO_REQUIRE_REFERENCES` there):
   - `tile_grid` against `tile_windows` over a grid of image sizes (smaller, equal, larger than the tile, both axes),
     int and pair sizes, overlaps 0 to 0.95 including values where `round` hits .5.
   - `merge_tiles` against `ops.merge_tiles` on synthetic payloads (no model weights): seam-crossing objects seen
     whole by a neighbor, objects larger than a tile, boxes at the image border, empty tiles, agnostic and per-class,
     `max_det` hit in the first and in the second NMS, xyxy and xywhr, with keypoints and dense and box-local masks.
     Criterion: keep set, order, boxes, scores and classes bit-exact for xyxy; xywhr as v0.13 (probiou ambiguity 1e-5)
     plus the 1e-4 px fragment ambiguity; masks: rois and frame equal.
   - `merge_tile_maps` against the reference for `semantic_mask` (int32, as the validator produces) and `depth`.
   - The adapter: `merge_tiles_payloads` against `ops.merge_tiles` on the same payloads (bit-exact for xyxy, the xywhr
     criterion above), float32 and float16 payloads (the float16 class offset, including an `inf` case), and
     `model.predict(tile=True)` and `model.val(tile=True)` (on a small dataset written to a temporary directory) end
     to end with and without `register()` on models built from the 8.4.222 YAMLs with random weights (offline;
     detect, OBB, pose, segment, semantic, depth, classify), comparing the `Results` tensors. The `_loose` second pass
     (track mode only) is tested by calling `Results.merge_tiles` on results that carry `_loose`, because
     `model.track` needs `lap`, which Ultralytics installs with pip at run time (not possible offline; plan-time
     finding, 9 Dec 2026).
2. Native tests (no reference): validation (offset array, `(N, 4, 2)`, `max_det` with other semantics, method other
   than `nms`, map size mismatch), empty tiles, pass-through, the C++ kernel against a NumPy brute force (Catch2 and
   Python), `register` / `unregister` idempotence with a stub module.
3. Benchmarks `benchmarks/python/bench_ultralytics_tiles.py`, results `benchmarks/results/v0.16/`: level 1 the fragment
   kernel; level 2 `merge_tiles` and `merge_tiles_payloads` against `ops.merge_tiles` (1k to 20k boxes, seam and
   clustered sets, CPU, thread count reported); level 3 `model.predict(tile=True)` with and without `register()` on
   VisDrone images with the VisDrone-fine-tuned model (`~/datasets/models/visdrone-yolo26n.pt`, not committed), GPU if
   available, median and p95. No speed gate.

### E. Documents and version

1. `docs/semantics.md` v0.16 section (every rule above and the probe results); `docs/architecture.md` the new kernel
   and module; README an Ultralytics section (array path and `register()`), and "The problem" names Ultralytics'
   tiling; CHANGELOG `## 0.16.0 - unreleased`.
2. Decision-log rows: scope and approach 1; `max_det` and `(N, 5)` only with `semantics="ultralytics"`;
   `merge_tiles(method=None)` resolving from the semantics; masks at `r = 1` in the array API; probabilities without a
   native function; the C++ fragment kernel; the adapter's version warning, its dtype mirroring (float16) and its OBB
   tolerance.
3. Steering (`product.md` roadmap and scope, v0.15 CI green; `structure.md` new files) and version 0.16.0 everywhere
   0.15.0 was bumped.

## Non-goals

- Running inference, a tiled predict wrapper, GPU kernels (the adapter computes on CPU and returns tensors to the
  caller's device).
- Equality on CUDA: the reference's torchvision CUDA NMS may decide pairs within float32 rounding of the threshold
  differently from its CPU kernel; the goldens run on CPU and the docs say so.
- Merging masks on pixels with the Ultralytics rule (the reference does not), mask strides `r > 1` in the array API.
- SAHI 0.14.2 and other reference updates (v0.18).

## Anti-goals

- No Ultralytics code copied; no import of ultralytics or torch in the package outside `fastpipo.ultralytics`, and there
  only lazily. Runtime dependency stays `numpy>=1.26`.
- No change to existing bits or results; new parameters are keyword-only. (`method=None` resolves to today's
  `"greedy_nmm"` for SAHI and supervision.)
- No Python or nanobind in `include/` or `src/core/`; C++17; `-ffp-contract=off` stays PUBLIC.

## Left to the builder

- Function bodies, module split (`_tiling.py` for A, `_tiles.py` plus a new `_ultra_tiles.py` for B and C1, the adapter
  in `python/fastpipo/ultralytics.py`), test file names, benchmark sizes.
- Whether the first and second NMS share one kernel call path.
