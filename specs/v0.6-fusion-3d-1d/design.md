# Design: v0.6 — 3D and 1D weighted box fusion

## Intent

The version split of 2 Dec 2026 (`docs/decisions.md`, row "v0.4 scope and version split") gives v0.6 the last two
functions of ensemble-boxes 1.0.11 that FastPiPo does not compute yet: `weighted_boxes_fusion_3d` (boxes
`x1, y1, z1, x2, y2, z2`) and `weighted_boxes_fusion_1d` (line segments `x1, x2`). `fastpipo.ensemble_boxes` forwards
both to the installed `ensemble_boxes` today. After v0.6 the drop-in module computes every function of ensemble-boxes
1.0.11 except the CuPy one.

The developer chose (4 Dec 2026):

- **A native entry point too**, not only the drop-in: `fpp.weighted_boxes_fusion` accepts 3D and 1D boxes.
- **Shapes `(N, 2, 3)` for 3D and `(N, 2)` for 1D.** 3D is a min corner and a max corner, each `x, y, z`. The
  ensemble-boxes row order `x1, y1, z1, x2, y2, z2` reshapes to `(N, 2, 3)` without a copy. `(N, 6)` was rejected: it
  is the shape of SAHI prediction arrays `[x1, y1, x2, y2, score, class]`, and a wrong input would be fused as 3D
  without an error.
- **End-to-end benchmarks with real public models**, as the three-level rule in `tech.md` asks, not synthetic data
  only.

The bar stays **bit-exact** against ensemble-boxes 1.0.11, as in v0.1–v0.5. There is no speed gate: correctness is the
gate (as in v0.4 and v0.5). Releases stay held: 0.3.0 to 0.6.0 ship together when the developer approves. Version
0.6.0, CHANGELOG entry, nothing tagged or uploaded.

## Goals

- `fastpipo.ensemble_boxes.weighted_boxes_fusion_3d` and `weighted_boxes_fusion_1d` with the reference's signatures,
  defaults, `warnings.warn` output and return values, computed by FastPiPo (`print()` messages are not reproduced,
  as in v0.4 and v0.5). The `_forwarder` helper and its
  v0.6 `ImportError` go away.
- `fpp.weighted_boxes_fusion` on `(N, 2, 3)` and `(N, 2)` with the ensemble-boxes rule of the matching function.
- Golden tests, bit-exact, against ensemble-boxes 1.0.11 on NumPy 1.26 and 2.x, x86-64 and aarch64.
- Benchmarks at three levels, the third on a public 3D detector and a public temporal action detector. Version 0.6.0.

## Non-goals

- 3D or 1D NMS, soft-NMS, NMW, greedy NMM, NMM, experimental (seed) WBF. ensemble-boxes 1.0.11 has none of them, so
  there is no reference. `fpp.nms`, `nms_result`, `greedy_nmm`, `nmm`, `soft_nms`, `non_maximum_weighted` and
  `merge_tiles` raise `NotImplementedError` on `(N, 2)` and `(N, 2, 3)`, with a message that names
  `weighted_boxes_fusion` as the only function for these shapes.
- 3D and 1D in `merge_tiles` (tiles are 2D images) and in the supervision adapter (supervision has no 3D or 1D boxes).
- The supervision WBF rule on 3D or 1D. `semantics="supervision"` with these shapes raises `ValueError`.
- Rotated 3D boxes, the CuPy module, GPU kernels, masks, keypoints.

## Anti-goals

- **Any difference from the reference on valid input beyond the v0.4 exceptions** (tie order where the reference sorts
  unstably, `exit()` replaced by `ValueError` with the same text, `print()` not reproduced, NaN/inf raising `ValueError` where the value reaches
  the algorithm). No tolerance in golden tests.
- **Changing existing behavior.** All v0.1–v0.5 golden tests stay green unchanged. The default of
  `fpp.weighted_boxes_fusion(semantics=...)` changes from `"supervision"` to `None`, which resolves to `"supervision"`
  for `(N, 4)`: same results for every existing call. The v0.4 HBB `eb_fuse` code path is not modified.
- Silent acceptance of `(N, 6)`. It keeps raising `ValueError`; the message adds a hint to reshape 3D boxes to
  `(N, 2, 3)`.
- A new runtime dependency, or any benchmark model, weight file or dataset in the repository.

## Constraints

- C++17 core without Python headers; `-ffp-contract=off` stays PUBLIC on the target.
- Both references use only `+ - * /`, `min`, `max` and comparisons (no transcendental function, no BLAS), so the whole
  clustering and fused-box arithmetic can run in C++, as for the v0.4 HBB WBF. The confidence rescale stays in
  Python/NumPy with the reference's own expressions, because its result dtype depends on the weights dtype and the
  NumPy version (the v0.4 rule).
- The 3D reference computes its IoU in numba. Its arithmetic types (below) are read from `inspect_types` and confirmed
  by step 0.

## Reference behavior

Read from the installed ensemble-boxes 1.0.11 wheel. Where this text and the installed code disagree, the installed
code wins and this document is corrected. Step 0 confirms the parts marked *probe*.

### Shared by both functions

- `weights is None` gives `np.ones(len(boxes_list))`; a wrong length prints a warning and uses ones; then
  `weights = np.array(weights)` (its dtype is kept).
- Prefilter per model `t`, box `j`: a length mismatch between boxes, scores and labels prints and calls `exit()`.
  Skip `score < thr`; `label = int(labels[t][j])`; coordinates through `float()`; swap inverted pairs with a warning;
  clamp each coordinate to [0, 1] with a warning per clamp; skip zero size with a warning. Per label (first-seen
  order), rows are sorted by `argsort()[::-1]` on the weighted score (unstable: FastPiPo's tie rule applies).
- `get_weighted_box` returns a float32 row: for each member `coords += score * coords_b` (float64 product, rounded to
  float32 by the in-place add), `conf += score` (np.float64), score `conf / n` or the max score, then `coords /= conf`
  (float32 array divided by an np.float64 scalar: the NEP 50 and NumPy 1.x value-based rules of v0.4, including the
  float32-range fix of v0.5).
- A one-member cluster keeps its float64 input row; a joined cluster holds the float32 row.
- Output: label tables concatenated in first-seen order, then `argsort()[::-1]` on the score; labels of joined
  clusters went through float32. 1D returns float64 boxes, scores and labels. **3D returns float32 when every cluster
  of every label was joined** (`np.array(weighted_boxes)` of float32 rows only is float32, and so is the
  concatenation), float64 otherwise (checked by the builder check on NumPy 2.5.4; step 0 confirms on 1.26).

### `weighted_boxes_fusion_3d` (`ensemble_boxes_wbf_3d.py`)

- Unknown `conf_type` prints a message and **falls back to `'avg'`** (no `exit()`). Only `'avg'` and `'max'` exist.
- Prefilter: swaps in the order x, y, z; clamps in the order x1, x2, y1, y2, z1, z2; skips
  `(x2 - x1) * (y2 - y1) * (z2 - z1) == 0.0` with `"Zero volume box skipped: {box_part}."` (the str of the input row).
  Row: `[label, score * weights[t], x1, y1, z1, x2, y2, z2]` (8 fields, no weight or model columns).
- Clusters are a Python list of rows: a singleton is the float64 input row, a joined cluster the float32 row of
  `get_weighted_box`.
- Matching (`find_matching_box`): loop over all clusters in index order, skip a different label, IoU from the numba
  `bb_intersection_over_union_3d(cluster_box, new_box)`, keep `iou > best_iou` with `best_iou` initialized to
  `iou_thr`. A NaN IoU never wins (unlike the HBB rule, where the first NaN wins). But a cluster with NaN
  coordinates (zero total score) is the first argument `A`, and numba's `max(0, ...)` turns its NaN intersection
  into `interVol == 0`, so the IoU is `0.0`, not NaN: with `iou_thr < 0` such a cluster wins and joins (verified on
  NumPy 2.5.4 with three zero-score boxes at `iou_thr=-0.5`). The C++ code follows numba's NaN behavior of `min`,
  `max` for each argument position (*probe*).
- numba IoU (`inspect_types`, *probe* for FMA): intersection `max(0, min(...) - max(...))` per axis and the product of
  the three in float64; `if interVol == 0: return 0.0`; **the cluster volume is computed in float32 when the cluster is
  a joined (float32) row** and in float64 for a singleton; the new box volume in float64; `iou = interVol /
  float((volA + volB) - interVol)` in float64.
- `conf_type='max'` sets the max member score but is then rescaled with the `'avg'` formula (no division by
  `weights.max()`, unlike HBB and 1D).
- Rescale for every cluster, assigned back into the cluster row (so **rounded to float32 for joined clusters**, kept
  float64 for singletons): `score * min(weights.sum(), n) / weights.sum()` (note `weights.sum()`, not `len(weights)`),
  or `score * n / weights.sum()` with `allows_overflow=True`.
- Empty result: `zeros((0, 6)), zeros(0), zeros(0)`.

### `weighted_boxes_fusion_1d` (`ensemble_boxes_wbf_1d.py`)

- Unknown `conf_type` prints a message and calls `exit()`. Four types: `'avg'`, `'max'`, `'box_and_model_avg'`,
  `'absent_model_aware_avg'`.
- Prefilter: swap `x1, x2` with a warning; clamp x1, x2; skip `(x2 - x1) == 0.0` with
  `"Zero length line segment skipped: {box_part}."`. Row: `[label, score * w, w, t, x1, x2]`.
- Clusters are a float64 table (`np.empty((0, 6))`, `np.vstack`); a joined row is the float32 `get_weighted_box` row
  written into it (`box[2] = w`, `box[3] = -1`).
- Matching (`find_matching_line_segment_quickly`, vectorized NumPy float64): `inter = max(min(b1) - max(b0), 0)`,
  `iou = inter / ((lenA + lenB) - inter)`, label mismatch set to -1, `argmax` (first maximum; a NaN wins at its first
  index), then `best_iou <= iou_thr` means no match.
- Rescale: the HBB rules of v0.4 (`_eb_rescale`), on the float64 table.
- Empty result: `zeros((0, 2)), zeros(0), zeros(0)`.

## Approaches

| Approach | Trade-off | Outcome |
| --- | --- | --- |
| Drop-in only: the two functions in `fastpipo.ensemble_boxes`, nothing in `fpp` | Smallest change, no semantics without a reference | Rejected by the developer |
| Drop-in plus native `fpp.weighted_boxes_fusion`, 3D as `(N, 6)` | Same layout as ensemble-boxes, but `(N, 6)` collides with SAHI prediction arrays and would accept them silently | Rejected by the developer |
| **Drop-in plus native, 3D as `(N, 2, 3)` and 1D as `(N, 2)`** | No shape collision; matches the corner layout of OBB `(N, 4, 2)`; native users reshape once | **Chosen by the developer (4 Dec 2026)** |

The arithmetic runs as in v0.4 (one C++ call per function, rescale in NumPy). The v0.5 approach (Python drives the
loop) is not needed: nothing in these references must stay in NumPy for exactness.

For the end-to-end benchmark, synthetic data only (levels 1 and 2, with a logged exception to the three-level rule)
was proposed and rejected by the developer in favour of real public models.

## Design

### Python API

- `fpp.weighted_boxes_fusion(boxes, scores, class_ids=None, *, iou_threshold=0.5, metric="iou", semantics=None,
  num_models=None, conf_type="avg", model_ids=None, model_weights=None, allows_overflow=False,
  clustering="sequential")`.
  - `semantics=None` resolves to `"supervision"` for `(N, 4)` and `"ensemble_boxes"` for `(N, 2)` and `(N, 2, 3)`.
    `"supervision"` with these shapes raises `ValueError`.
  - `(N, 2, 3)` runs the `weighted_boxes_fusion_3d` rule: `conf_type` in `{"avg", "max"}` only (others raise
    `ValueError`; the native API does not reproduce the reference's silent fallback). `(N, 2)` runs the `_1d` rule
    with all four `conf_type` values.
  - `metric="iou"` only; `clustering="seed"` and `num_models` raise `ValueError` (as for `ensemble_boxes` on HBB).
  - Input handling as the v0.4 native ensemble path: float64 computation, NaN/inf raise `ValueError`, **no clamp to
    [0, 1], no swap, no zero-size skip**. Those belong to the drop-in's prefilter.
  - Result: `FusionResult` with `boxes` of shape `(K, 2, 3)` or `(K, 2)` (float64), float64 scores, exact int64
    `class_ids` (no float32 round trip, as decided for v0.4), CSR groups. Output order: score descending, then the
    FastPiPo tie rule (coordinates in row order, then input index).
- `(N, 6)` keeps its `ValueError`; the message adds "reshape 3D boxes to (N, 2, 3)".
- `(N, 2)` and `(N, 2, 3)` in every other `fpp` merging function raise `NotImplementedError` (see Non-goals). Today
  they raise `ValueError`; the change is logged in `docs/decisions.md`.

### `fastpipo.ensemble_boxes`

- `weighted_boxes_fusion_3d` and `weighted_boxes_fusion_1d` replace their forwarders, keeping the v0.4 conventions:
  the reference's input checks, `exit()` replaced by `ValueError` with the same text, `print()` messages not
  reproduced (3D's unknown `conf_type` falls back to `'avg'` silently, as the reference does apart from its print),
  `warnings.warn` messages, order and count identical to the reference, weights in their own dtype, the empty return shapes, labels through float32 where the reference rounds
  them.
- The prefilter runs in Python like `_oriented_prefilter_*` (vectorized where provably identical, including the
  warning order), then calls the same core as the native API with `(N, 2, 3)` / `(N, 2)` views.

### C++ core

- New code for the two rules; the v0.4 `eb_fuse` is not modified. Shared helpers (`divide_f32`, buckets) may be moved to
  a common internal header if the v0.4 golden tests stay green.
- One C++ call per function, as v0.4: inputs are the prefiltered float64 rows, the visit order (per label, descending
  weighted score, tie rule), per-row weights (1D). Outputs: per cluster the fused row in the reference's storage dtype
  (float64 singletons, float32-rounded joined rows), the raw score before rescale, the weight sum (1D), class code,
  CSR members.
- 3D IoU with the float32 volume of joined clusters and numba's `min`/`max` NaN behavior (a NaN cluster has IoU 0). 1D IoU with the NumPy expression order, NaN
  joining at the first index.
- Candidate search: an index over the cluster boxes that returns a superset of the clusters with `inter > 0` (3D can
  project to the `x, y` envelope; 1D can use intervals). With `iou_thr < 0` a zero-overlap pair can win, so the index
  is used only for `iou_thr >= 0` and finite fused boxes, as in v0.4. Released GIL.
- Zero-total-score clusters: NaN or inf fused coordinates with the reference's `RuntimeWarning`s, same text
  (`"... in divide"` or `"... in scalar divide"`) and count (once per join and per rescale division) as the reference,
  raised by the reference's own NumPy expressions as in v0.5 (builder's call made in the design: the C++ call
  returns what Python needs to replay them, e.g. the number of zero-confidence joins per cluster, and the rescale runs
  with the reference's scalar expressions where a vectorized form would change the text or count). The v0.4 HBB
  warnings are not changed.

### Step 0 (probe, before any implementation)

Add `benchmarks/python/v0_6_step0.py`, following `v0_5_step0.py`, and add it to the CI `test` and `test-arm` jobs:

- numba types and absence of FMA in `bb_intersection_over_union_3d` for (float32, float64) and (float64, float64)
  arguments: bit-equality of a C++-equivalent Python/NumPy expression against the numba function on random and
  near-threshold pairs.
- numba's NaN behavior of `max(0, x)`, `max(a, b)` and `min(a, b)` for each argument position and dtype pair.
- The 3D output dtype rule (float32 when every cluster was joined) on NumPy 1.26 and 2.x.
- 1D vectorized IoU against the scalar expression.
- NEP 50 / 1.x behavior of the 3D rescale on float32 and float64 cluster rows with float64, float32 and integer
  weights.
- A timing prototype is not needed (no per-box Python loop); level 2 measures the result.

### Tests

- **Golden, bit-exact** against ensemble-boxes 1.0.11, both drop-ins and the native API (native inputs already in
  [0, 1], non-inverted, non-zero size). Cover: every `conf_type` (and 3D's fallback), weights (None, wrong length,
  float32, integer, zero), `skip_box_thr`, `allows_overflow`, several models and labels, labels above 2**24, clamped and
  inverted input, zero-size boxes, zero total score (NaN clusters and the warnings), negative `iou_thr`, float32 and
  float64 input, the float32 output dtype of 3D, NaN clusters joining at negative `iou_thr`, warning text and count,
  sparse and dense (≥ 1,000 boxes) sets, distinct weighted scores (ties compared as sets of rows).
- Native API: the `semantics=None` resolution, the `ValueError`/`NotImplementedError` cases above, unchanged results
  for `(N, 4)`.
- **Property tests:** clusters partition the input; index candidates are a superset of brute force; results are
  independent of input order after the tie rule.
- **C++ tests** for both rules, under ASan/UBSan in CI.
- Existing tests that assert the forwarding or the `(N, 2)` `ValueError` are updated; the commit message lists them.

### Benchmarks

Results in `benchmarks/results/v0.6/` (JSON and README), scripts `bench_v0_6.py` and `summarize_v0_6.py`, the same
three levels and reporting rules as v0.5 (median and p95, machine, library versions, thread count, results checked
against the reference before timing).

- **Level 1, kernel:** where separable, e.g. the 3D numba IoU loop of one match against the C++ match.
- **Level 2, full postprocess:** drop-in against `ensemble_boxes` on synthetic multi-model lists, 1,000 to 10,000 boxes
  (skip a reference call over 60 s, as v0.5).
- **Level 3a, 3D:** MONAI `lung_nodule_ct_detection` bundle (3D RetinaNet, Apache-2.0 per its model card) on the
  LUNA16 validation scans of fold 0 (the fold the bundle was validated on, so not its training data). Test-time
  augmentation: the original plus flips along x, y and z, boxes mapped back and normalized by the volume size, fused
  with `weighted_boxes_fusion_3d` (drop-in against ensemble-boxes) and the native path. The bundle keeps at most 300
  boxes per pass (`detections_per_img`), so expect about 1,200 boxes per scan and an inference time of seconds:
  the end-to-end gain is likely close to 1×, and the README says so.
- **Level 3b, 1D:** ActionFormer (official release, MIT license per its repository) with the published THUMOS14 I3D
  checkpoint and features, on the THUMOS14 test videos. Its post-processing keeps up to `pre_nms_topk` candidate
  segments per video and then runs soft-NMS; the benchmark replaces that step with `weighted_boxes_fusion_1d` on the
  candidates (times normalized by video duration), drop-in against ensemble-boxes, and the native path. The
  inference-only time is reported separately. Features are precomputed, so inference is milliseconds and the
  post-processing share is large.
- Models, code clones and data live outside the repository (`~/datasets/`), downloaded by documented steps in the
  results README, with dataset credits and license notes as for DOTA. LUNA16 and THUMOS14 terms and the licenses of
  the checkpoints are checked before use and stated in the README; if a term forbids this use, that benchmark stops
  and goes back to the developer.

### Docs

- `docs/semantics.md`: the 3D and 1D rules above and the native API rules.
- `docs/architecture.md`: the new core functions.
- `docs/decisions.md` rows: native 3D/1D API with the `(N, 2, 3)` / `(N, 2)` shapes and the `semantics=None`
  default; the `NotImplementedError` for other functions; the native API raising on 3D unknown `conf_type` where the
  reference falls back; the end-to-end models; any plan-B fallback a probe triggers.
- `.kiro/steering/product.md` (scope: 3D and 1D WBF), `structure.md`, `tech.md` (the shape dispatch list), README,
  CHANGELOG 0.6.0, version 0.6.0. No tag, no upload.

## Left to the builder

- C++ file layout, binding names, index type.
- Whether the drop-in prefilter is vectorized or per box (warnings must match in order and count).
- Exact TTA mapping, scan and video selection, number of repeats, and which candidate stage of ActionFormer is fused,
  within the descriptions above.
- Hypothesis bounds and test sizes, within reasonable CI time.
