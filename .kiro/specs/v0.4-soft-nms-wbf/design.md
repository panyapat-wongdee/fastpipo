# Design: v0.4 — soft-NMS, WBF and an ensemble-boxes drop-in (HBB)

## Intent

The roadmap of 2 Dec 2026 puts soft-NMS and weighted box fusion (WBF) on HBB after OBB, so that FastPiPo covers more
post-processing forms. Two libraries define these algorithms, and they disagree:

- **supervision 0.32.3** (already pinned) has Gaussian soft-NMS (`box_soft_non_max_suppression`,
  `Detections.with_soft_nms`) and WBF (`box_weighted_box_fusion`, a function only). Its soft-NMS builds a dense N×N IoU
  matrix (about 3.2 GB at 20,000 boxes in float64). Its WBF is a Python loop over boxes.
- **ensemble-boxes 1.0.11** (MIT, released 15 Nov 2026) is the WBF most people use to ensemble models or test-time
  augmentation (TTA). It takes one list per model with coordinates normalized to [0, 1], per-model weights and four
  `conf_type` rules. Its soft-NMS follows the paper (re-sort at every step, linear or Gaussian) and is O(N²) NumPy.

The developer chose to support both (2 Dec 2026). ensemble-boxes users get a drop-in module `fastpipo.ensemble_boxes`,
so the speedup needs only a one-line import change, the same principle as the SAHI drop-in. The ensemble-boxes surface is
split across versions (developer decision, 2 Dec 2026):

| Version | Scope |
| --- | --- |
| v0.4 (this spec) | HBB: `weighted_boxes_fusion`, `soft_nms`, `nms`, `nms_method`, `non_maximum_weighted`, `weighted_boxes_fusion_experimental`; supervision soft-NMS and WBF |
| v0.5 | `weighted_boxes_fusion_rotated`, `weighted_boxes_fusion_quadrangle` (on `ObbGeometry`); supervision `oriented_box_soft_non_max_suppression` |
| v0.6 | `weighted_boxes_fusion_3d`, `weighted_boxes_fusion_1d` (new geometries) |
| v0.7 / v0.8 | fused preprocessing (cuttable), upstream work |

Releases are held: 0.3.0 and later versions ship together when the developer approves (decision of 2 Dec 2026). v0.4
bumps the version to 0.4.0 and adds a CHANGELOG entry, but nothing is tagged or uploaded.

## Goals

- `fpp.soft_nms`, `fpp.weighted_boxes_fusion` and `fpp.non_maximum_weighted` on `(N, 4)` boxes, with
  `semantics="supervision"` or `semantics="ensemble_boxes"` selecting the reference rule.
- `fastpipo.ensemble_boxes`: the 10 public names of ensemble-boxes 1.0.11 with identical signatures, defaults and return
  values. The 6 HBB functions run on FastPiPo. The other 4 forward to the installed `ensemble_boxes` (see "Forwarding").
- `fastpipo.supervision`: `with_soft_nms` for `sv.Detections`, plus array drop-ins `box_soft_non_max_suppression` and
  `box_weighted_box_fusion` with supervision's signatures.
- `fpp.merge_tiles` with `method="soft_nms"` and `method="wbf"` (supervision semantics), so tiled inference can use them.
- Results equal to the reference on valid input, bit for bit, with the documented exceptions below. Golden tests
  against supervision 0.32.3 and ensemble-boxes 1.0.11 (both pinned in test requirements and CI).
- Benchmarks at three levels against both references. Version 0.4.0.

## Non-goals

- OBB, 3D and 1D variants (v0.5 and v0.6). `(N, 4, 2)` input to the new functions raises `NotImplementedError` naming
  v0.5. In the supervision adapter, OBB `Detections` delegate to supervision.
- A WBF method on `sv.Detections`. supervision 0.32.3 has none, so there is no rule for fusing `data`, `mask` or
  `tracker_id`.
- soft-NMS or WBF through the SAHI adapter. SAHI 0.14.1 has neither.
- ensemble-boxes' `print()` warnings and the optional CuPy module (`ensemble_boxes_wbf_cupy`, not exported).
- GPU kernels, masks, keypoints.

## Anti-goals

- A difference from the reference on valid input beyond the documented exceptions:
  - **Tie order on equal scores, only where the reference is unstable.** supervision soft-NMS and ensemble-boxes WBF,
    NMW, experimental WBF and NMS order ties with NumPy's unstable `argsort`. There FastPiPo keeps its deterministic tie
    rule, as in v0.1–v0.3, and golden tests use distinct scores per bucket. Where the reference is deterministic,
    FastPiPo matches its tie order exactly (plan decision after the builder check):
    - supervision WBF visits boxes in `argsort(-score, kind="stable")` order (input order on ties) and sorts its output
      stably. This includes all-zero-score clusters.
    - ensemble-boxes soft-NMS never sorts. Rows stay in concatenation order, and selection is `argmax` (first index)
      with a swap only when `tscore < maxscore`.

    The ranking step therefore takes a tie key per semantics (FastPiPo rule, or input index).
  - **`exit()` replaced by `ValueError`.** ensemble-boxes calls `exit()` on lists of unequal length and on an unknown
    `conf_type`. The drop-in raises `ValueError` with the same text instead (developer approved, 2 Dec 2026).
  - **NaN/inf raise `ValueError` where they would make the output meaningless** (developer decision, 2 Dec 2026).
    Input that the reference clamps or filters first is accepted. See "NaN and inf" under Design.
  - Anything else found while building is either fixed or recorded in `docs/semantics.md` and `docs/decisions.md`
    before it ships.
- Changing existing behavior. All v0.1–v0.3 golden tests stay green unchanged, and existing defaults stay the same.
- A new runtime dependency. ensemble-boxes, numba and pandas are test and benchmark dependencies only.

## Constraints

- C++17 core without Python headers. Geometry is separate from algorithms; the new algorithms use `HbbGeometry` so that
  v0.5 can reuse them with `ObbGeometry`.
- `-ffp-contract=off` is PUBLIC on the `fastpipo` target; the new arithmetic relies on it.
- **Transcendental functions stay in NumPy.** On this machine (AVX-512, NumPy 2.5.4), `np.exp` float64 differs from
  libm `exp` on 4.7% of 2 million inputs, float32 `np.exp` on 39%, and `np.log` on 0.1%. NumPy also picks different code
  paths by CPU. Every `exp` therefore runs in NumPy, on the same dtype and with the same preceding operations as the
  reference.
- **NumPy casting rules differ between 1.26 and 2.x** (NEP 50). ensemble-boxes accumulates fused coordinates in a
  float32 array with float64 scalars (`coords /= conf`, `box[4:] += weight * b[2:]`). The result can depend on the
  installed NumPy. The core must reproduce the rule of the installed version, and CI runs both.
- NumPy 1.26 and 2.x from one wheel; Python 3.10+; nanobind; GIL released in the core.

## Reference behavior

Read from the installed supervision 0.32.3 and from the ensemble-boxes 1.0.11 wheel
(sha256 `6cc39082…a5215765`) on 2 Dec 2026. GitHub `master` is already ahead of 1.0.11; only the wheel counts. The builder
re-reads these functions before coding and writes the rules into `docs/semantics.md`.

### supervision soft-NMS (`_box_soft_non_max_suppression_from_arrays`)

- `sigma > 0`, otherwise `ValueError`. Metric IoU or IoS (`box_iou_batch`).
- `sort_index = flip(argsort(scores))`. The IoU matrix of the sorted boxes is computed with `box_iou_batch`.
- Closed form, single pass, no re-sort: `decayed[j] = score[j] * exp(-S_j / sigma)`, where
  `S_j = sum over same-category i < j of iou[i, j]**2`. It comes from `np.where(precedes & same_category, ious**2, 0)
  .sum(axis=0)`. The builder confirms the summation order of that reduction (sequential over rows is expected) before
  the C++ sum follows it.
- Score dtype: `result_type(boxes, scores, float64)` without categories, else `result_type(boxes, scores, categories)`.
- Output: decayed scores in input order. Nothing is dropped.
- `Detections.with_soft_nms(sigma, class_agnostic, score_threshold)`: mask and OBB branches first (FastPiPo delegates
  those). With `score_threshold`, detections whose decayed score is `<= score_threshold` are dropped.

### supervision WBF (`box_weighted_box_fusion`, `_fuse_single_class_boxes`)

- Validation: threshold in [0, 1], `num_models` a positive int or None, metric valid even on empty input, `(n, 5)` or
  `(n, 6)` shape, finite non-negative confidences, finite boxes with `x1 <= x2` and `y1 <= y2`, finite class ids.
- Per class (`np.unique` order), all in float64. Boxes are visited in `argsort(-score, kind="stable")` order. Each box is
  compared with the current fused box of every cluster (`_box_overlap_float64`). It joins the argmax cluster (first on
  ties) only if that overlap is `> thr`; otherwise it starts a new cluster.
- Fused box: the cluster origin (first box) plus the weighted mean of offsets from it, with weights scaled by the power
  of two of the first score (`frexp` / `ldexp`). Plain mean when the weight sum is 0. Mean score is
  `ldexp(weight_sum / size, exponent)`, times `min(size, num_models) / num_models` when `num_models` is set.
- An exact `Fraction` path is used when `max(|coordinate|) > float64_max / (2n)` or when the smallest positive score
  is `<= 2 * float64_tiny * max(score)`. **FastPiPo implements this path itself in Python** with the standard library's
  `fractions.Fraction`, following supervision's loop (MIT notice kept if code is copied). It is selected with the same
  condition and runs in `python/fastpipo/_fusion_exact.py`. It is as slow as supervision's, but it needs no supervision
  install, so `fpp.weighted_boxes_fusion(semantics="supervision")` works on its own. Golden tests cover both trigger
  conditions (plan decision, revised 2 Dec 2026; the first draft delegated to supervision).
- Output: `(m, 5|6)`, cast to `result_type(predictions.dtype, float32)`, then sorted by stable descending score.

### ensemble-boxes input handling (shared by WBF, NMW, experimental WBF)

- `weights=None` means all ones. A weight list of the wrong length prints a warning and becomes all ones.
- `prefilter_boxes`: for each model t and box j, skip `score < skip_box_thr`. Then: swap x1/x2 and y1/y2 if inverted,
  clamp every coordinate to [0, 1], skip boxes with `(x2 - x1) * (y2 - y1) == 0`. A row is
  `[int(label), score * weights[t], weights[t], t, x1, y1, x2, y2]` in float64 (`float()` of the inputs).
- Per label, in first-seen order: rows sorted by `argsort(score)[::-1]`.
- The experimental WBF does the same checks vectorized, in a different order: concatenate, filter `>= thr`, sort
  coordinates, clamp, drop zero area. `skip_checks=True` skips the last three.

### ensemble-boxes WBF (`weighted_boxes_fusion`)

- Sequential clustering per label. Each box is matched against all current fused boxes with float64 IoU
  (`find_matching_box_fast`, numba). The best IoU wins on the first index, and the box joins only if `best > iou_thr`.
  A NaN IoU returns that index at once.
- After each join, the fused box is recomputed from every member (`get_weighted_box`). The accumulation runs in a
  **float32** 8-element array: `coords += score * b[4:]`, `conf += score`, `coords /= conf`. The score is the mean
  (`avg` family) or the max (`max`), and `w` is the sum of weights. The float32 row is stored into the float64 cluster
  table.
- Rescale per cluster (`conf_type`):
  - `box_and_model_avg`: score × size / w, then × the sum of weights of unique models / sum of weights.
  - `absent_model_aware_avg`: score × size / (w + sum of weights of absent models).
  - `max`: score / max weight.
  - `avg`: score × min(n_models, size) / sum of weights, or × size / sum of weights with `allows_overflow=True`.
- Output: all labels concatenated, sorted by `argsort(score)[::-1]`. Returns `(boxes, scores, labels)`; empty input
  gives `zeros((0, 4)), zeros(0), zeros(0)`. Return dtypes follow the reference per function (float64 here; NMW and the
  experimental WBF return float32 because their rows are float32). The builder records each in `docs/semantics.md`.

### ensemble-boxes NMW (`non_maximum_weighted`)

- Weights are divided by their max. Same prefilter.
- Clustering: each box is compared with the **first box** of every cluster (no moving fused box), with a Python IoU that
  returns 0 when the intersection is 0. It joins the best cluster if `iou > iou_thr` (first index on ties).
- Fused box per cluster, float32 accumulation: weight `b.score * iou(b, best_box)`, `box += weight * coords`,
  `box /= sum of weights`. The score is the first box's score. No rescale.

### ensemble-boxes experimental WBF (`weighted_boxes_fusion_experimental`)

- Per label, the dense IoU matrix of the sorted rows. Seed-based: the next unused row j takes every row with
  `iou[j] > iou_thr` that is not used yet, as a Python `set` difference turned into a list. **The member order follows
  set iteration order**, and the fused box uses `(score * coords).sum(axis=0)`, whose rounding depends on that order. The
  builder reproduces the order exactly (CPython iterates small-int sets in hash-slot order) or documents it as a third
  exception.
- Reference failures in 1.0.11: `conf_type="max"` indexes an empty list (`IndexError`), and a label whose boxes are
  all filtered out makes `np.stack` raise `ValueError`. The drop-in raises the same exception type in the same cases.
  It must not silently "fix" them. (`allows_overflow=True` works there.)

### ensemble-boxes soft-NMS and NMS (`nms_method`, `soft_nms`, `nms`)

- With weights, scores become `score * w[t] / sum(w)`. Empty model lists are skipped. Everything is concatenated, then
  `prepare_boxes` clamps coordinates to [0, 1], sorts each pair, and drops zero-area boxes.
- Per label in `np.unique` order:
  - `method=3` (NMS): `nms_float_fast` (numba), order `argsort()[::-1]`, suppress `ovr > iou_thr`.
  - `method=1|2` (`cpu_soft_nms_float`): for each position i, find the max of the remaining suffix (`argmax`, first
    index) and swap it into i. Compute the IoU of i against the suffix in the boxes' dtype. Multiply the suffix scores by
    the weight:
    - linear: `1 - ovr` where `ovr > Nt`, else 1.
    - Gaussian: `exp(-(ovr * ovr) / sigma)`.
  - After the loop, keep `score > thresh`, in final layout order.
- Returns boxes, scores and labels concatenated over labels.

## Approaches

| Approach | Trade-off | Outcome |
| --- | --- | --- |
| A. Split like v0.3: pair search, IoU and the sequential loops in C++; ensemble-boxes input handling and every `exp` in NumPy | Bit-exact; several operation orders to keep in step with the reference | **Chosen by the developer (2 Dec 2026)** |
| B. Everything in C++, including `exp` | Simpler and a little faster, but golden tests need tolerances, and one-bit `exp` differences change the selection order in ensemble-boxes soft-NMS | Rejected |
| C. NumPy only | WBF and NMW are sequential, so there is little gain over the references | Rejected |

## Design

### Exactness plan

- **Pair weights for soft-NMS without `exp` in C++.** IoU of a pair does not depend on the order in which boxes are
  selected, and it is bit-symmetric (max, min and add commute). A non-overlapping pair has weight exactly 1.
  - **ensemble-boxes rule:** C++ finds every overlapping pair in the bucket with the grid and computes its IoU with the
    reference's operation sequence and dtype. NumPy computes all pair weights in one vectorized call
    (`exp(-(ovr*ovr)/sigma)`, or the linear rule), on a contiguous array of the same dtype. C++ then runs the selection
    loop, multiplying by the precomputed weights. It reproduces `argmax` (first index in the swap layout) with an indexed
    heap keyed on score and current layout position. The builder check found `np.exp` bit-identical across array
    lengths 1–100 and offsets 0–63 on this machine, float32 and float64; the plan re-checks it in CI on NumPy 1.26 and
    aarch64. **Plan B** if it fails on a target (plan decision): that target uses a step-wise path, where C++ returns the
    IoUs of each selection step and NumPy computes their weights on the same slice shape as the reference. It is
    slower but still exact. A tolerance is not acceptable.
  - **supervision rule:** C++ computes `S_j` by summing `iou²` over the same-category predecessors in the reference's
    order. NumPy computes `scores * exp(-S / sigma)` once.
- **Fused-box arithmetic in C++**, following each reference's dtype sequence: float64 offsets and `frexp`/`ldexp` scaling
  for supervision; the float32 accumulation for ensemble-boxes, with the NEP 50 rule of the installed NumPy passed in as
  a flag from Python.
- **Sorting and ties.** Buckets are ordered by score with FastPiPo's tie rule. Output ordering follows each reference's
  final sort, with ties by FastPiPo's rule.
- **Candidate search.** WBF matches against fused boxes that move as members join. A fused box lies inside the envelope
  of its members (each coordinate is a weighted mean). The index must return a superset of the clusters whose fused box
  can reach `> thr`. For thresholds where a non-intersecting pair could qualify (`iou_thr < 0`, which ensemble-boxes
  allows), the core falls back to brute force. The data structure is the builder's call.

### Python API

All new functions take `(N, 4)` boxes, follow the existing dtype policy (float32/float64 zero-copy, others to float32,
NaN/inf raise, N=0 returns an empty result), and release the GIL.

- `fpp.soft_nms(boxes, scores, class_ids=None, *, sigma=0.5, method="gaussian", iou_threshold=0.5,
  score_threshold=None, metric="iou", semantics="supervision")` returns a result with `scores` (decayed, input order)
  and `keep` (indices with score above `score_threshold`, or all).
  - `semantics="supervision"` allows Gaussian only, IoU or IoS.
  - `semantics="ensemble_boxes"` allows Gaussian or linear, IoU only, and applies `score_threshold` as `> thresh`.
- `fpp.weighted_boxes_fusion(boxes, scores, class_ids=None, *, iou_threshold=0.5, metric="iou",
  semantics="supervision", conf_type="avg", model_ids=None, model_weights=None, num_models=None,
  allows_overflow=False, clustering="sequential")` returns a `FusionResult` with `boxes`, `scores`, `class_ids`, and
  `groups` (CSR, member indices into the input).
  - `model_ids`, `model_weights` and `conf_type` apply to `semantics="ensemble_boxes"`.
  - `num_models` applies to supervision.
  - `clustering="seed"` is the experimental WBF rule.
- `fpp.non_maximum_weighted(boxes, scores, class_ids=None, *, iou_threshold=0.55, model_ids=None,
  model_weights=None)`, ensemble-boxes rule only.
- These core functions **do not** clamp to [0, 1] or skip boxes. That is the job of the drop-in module, so core users
  with pixel coordinates get no surprises.
- Defaults (plan decision): `semantics="supervision"`, because supervision is pinned already and its rules apply to
  pixel coordinates.
- `fpp.merge_tiles(..., method="soft_nms" | "wbf")` with supervision semantics, shifting boxes as for the other methods.
- Names, result class layout and parameter spelling are settled in the plan. They must not assume xyxy in parameter
  names (`boxes`, not `xyxy`).

### `fastpipo.ensemble_boxes`

- The same 10 public names as `ensemble_boxes/__init__.py` 1.0.11, the same positional and keyword signatures and
  defaults, the same return types (float64 NumPy arrays) and the same input handling (prefilter, clamp, swap, zero-area
  skip).
- HBB functions convert the lists to flat arrays, then call the core with `semantics="ensemble_boxes"`.
- **Forwarding:** `weighted_boxes_fusion_rotated`, `_quadrangle`, `_3d` and `_1d` import `ensemble_boxes` lazily and
  call it. If it is not installed, `ImportError` names the package and the FastPiPo version that will implement the
  function. v0.5 and v0.6 replace the forwarders.
- **Input outside FastPiPo's dtype policy** (developer decision, 2 Dec 2026: option "NumPy fallback"). WBF, NMW and
  the experimental WBF convert every value with `float()` or into float64 rows, so the input dtype does not change their
  result. `soft_nms`, `nms` and `nms_method` compute IoU in the boxes' own dtype (`prepare_boxes` keeps it). For boxes
  that are not float32/float64 (float16, integers), these three run a **NumPy fallback path** in
  `python/fastpipo/_ensemble_fallback.py`: the reference algorithm in NumPy without numba, so the result matches
  whether or not ensemble-boxes is installed. If code is copied from ensemble-boxes, its MIT notice is kept in that
  file. Golden tests cover the fallback with float16 and int32 boxes.
- **NaN and inf:** raise only where needed (developer decision; see "NaN and inf" below).
- `print()` warnings of the reference are not reproduced (non-goal). Python `warnings.warn` calls are reproduced with
  the same category and text, because users may filter on them.

### `fastpipo.supervision`

- `with_soft_nms(detections, sigma=0.5, class_agnostic=False, score_threshold=None)`, same contract as
  `Detections.with_soft_nms`. It takes the FastPiPo path under the existing fast-path conditions and delegates mask and
  OBB detections.
- `box_soft_non_max_suppression(predictions, sigma=0.5, overlap_metric=...)` and
  `box_weighted_box_fusion(predictions, iou_threshold=0.5, overlap_metric=..., num_models=None)`: same signatures,
  validation and return arrays as supervision. The `Fraction` cases use FastPiPo's own exact path.

### NaN and inf

Developer decision, 2 Dec 2026: raise `ValueError` only where it is really needed, so that users switching to FastPiPo
do not hit errors on input the reference handles meaningfully. The rule: **a non-finite value raises when it would reach
the algorithm and make the output meaningless. Values that the reference clamps or filters out first are accepted.**
The check runs after the reference's own input handling, on the values that reach the core.

- **`fastpipo.ensemble_boxes` (the HBB functions and the NumPy fallback):**
  - Coordinates: ±inf is accepted, because the reference clamps it to [0, 1] like any out-of-range value. NaN raises,
    because clamping does not touch it and it reaches the fused box. (Measured on 1.0.11: a NaN `y1` gives a fused box
    with a NaN coordinate.)
  - Scores after the weights are applied: a value removed by `skip_box_thr` (`score < skip_box_thr`) is accepted,
    for example `-inf` with the default threshold 0. A NaN or inf score that is not removed raises. (Measured: a NaN
    score makes the whole WBF output NaN, and in `soft_nms` the box silently disappears.)
  - `weights`: NaN or inf raises, because it multiplies every score of that model.
  - Parameters `iou_thr`, `skip_box_thr`, `thresh`, `sigma`: ±inf is accepted and gives the reference result (for
    example `thresh=-inf` keeps every box, `sigma=inf` means no decay). NaN raises, because every comparison with it is
    false and the output is meaningless.
  - The four forwarders (`_rotated`, `_quadrangle`, `_3d`, `_1d`) pass input to ensemble-boxes unchanged, so their
    behavior is exactly the reference's. v0.5 and v0.6 apply this rule when they replace them.
- **`fastpipo.supervision`:**
  - `box_weighted_box_fusion` raises exactly where supervision raises (supervision already rejects NaN and inf).
  - `box_soft_non_max_suppression` and `with_soft_nms`:
    - NaN in boxes or scores raises. Measured on 0.32.3: a NaN score stays NaN, `argsort` ranks it first, so it decays
      the other boxes by an arbitrary amount.
    - ±inf in boxes or scores is accepted and **delegated to supervision**, which is installed whenever this adapter is
      used. supervision gives a defined result there (an infinite box has IoU 0 with finite boxes; an inf score ranks
      first and decays the others normally), so a switching user sees the same output. Delegating avoids inf
      coordinates in the grid.
    - NaN `sigma` raises; `sigma=inf` is accepted (no decay).
    - Mask and OBB detections delegate unchanged.
- **Core `fpp.*` functions** keep the existing policy (`tech.md`): NaN or inf in boxes or scores raises. They are
  FastPiPo's own API, so no switching user depends on other behavior. Thresholds follow the same rule as the
  parameters above.

The error names the argument, as `_check_finite` does. Each case that raises where the reference does not is a
documented difference. Golden tests cover both sides: inputs that must raise, and accepted inputs (±inf coordinates,
filtered `-inf` scores, ±inf parameters) that must equal the reference.

### C++ core

- New headers under `include/fastpipo/algorithms/`: soft-NMS (pair list, supervision sum, selection loop with
  precomputed weights) and fusion (sequential WBF for both rules, NMW, seed clustering). All are templated on geometry.
- The driver in `src/core/merge.cpp` keeps bucketing and ranking shared. Whether soft-NMS and fusion get their own
  driver file is the builder's call.
- Bindings expose the new entry points next to `run_f32` / `run_f64`.

### Tests

- Golden, against supervision 0.32.3 and ensemble-boxes 1.0.11 (added to `requirements-test.txt` and CI):
  - Every drop-in function against its reference, on random and clustered data. Cover all `conf_type` values, weights,
    `skip_box_thr`, `allows_overflow`, linear and Gaussian soft-NMS, `thresh`, multiple models and labels, and
    out-of-range and inverted coordinates. Use both float32 and float64 input, distinct scores per bucket, and bit-exact
    comparison.
  - `with_soft_nms` and the array drop-ins against supervision; `merge_tiles` against `InferenceSlicer` plus
    supervision's functions.
  - Boundary sets with exact-threshold IoUs, reported as ambiguous where the reference's own rounding decides
    (|metric − thr| < 1e-6), as for HBB.
  - Reference bugs: the drop-in raises the same exception type.
- Property tests: WBF groups partition the kept input, soft-NMS never raises a score, results do not depend on input
  order after tie-break sorting, and the grid agrees with brute force.
- C++ tests for the selection loop and the fused-box arithmetic, run under ASan/UBSan in CI.
- CI matrix: NumPy 1.26 and 2.x both run the ensemble-boxes golden tests (NEP 50).

### Benchmarks

- Three levels, as always:
  - Kernel: the core call.
  - Full postprocess: drop-in against the reference function, with numba warmed up for ensemble-boxes.
  - End to end:
    - TTA ensemble with `visdrone-yolo26n.pt` (for example original + horizontal flip + one extra scale) on dense
      VisDrone val images, fused with `fastpipo.ensemble_boxes.weighted_boxes_fusion` against ensemble-boxes.
    - `InferenceSlicer(overlap_filter=NONE)` + `with_soft_nms` / `merge_tiles(method="wbf")` against supervision.
- Report raw box counts, median and p95, machine and library versions, and torch 2.11.0 per the decision log. Results go
  in `benchmarks/results/v0.4/`. There is no speed gate: correctness is the gate.

### Docs

- `docs/semantics.md`: sections for supervision soft-NMS and WBF and for ensemble-boxes WBF, NMW, experimental WBF and
  soft-NMS, with the exceptions.
- `docs/architecture.md`: the new algorithms and where `exp` runs.
- `docs/decisions.md` rows:
  - The version split (v0.5 rotated/quadrangle, v0.6 3D/1D, v0.7 preprocessing, v0.8 upstream). This includes the scope
    extension to 3D/1D geometry.
  - `exit()` to `ValueError`.
  - The NaN/inf rule: raise only where the value reaches the algorithm.
  - The `Fraction` path of supervision WBF in FastPiPo's own Python code.
  - The NumPy fallback for non-float32/float64 boxes in `soft_nms` / `nms` / `nms_method`.
  - `exp` in NumPy.
  - Forwarding.
  - The `semantics` default.
- `.kiro/steering/product.md` (roadmap, scope, selling point) and `structure.md` (new files).
- README (drop-in example, numbers with limits), CHANGELOG 0.4.0, version 0.4.0. No tag, no upload.

## Left to the builder

- Data structure for the moving-fused-box candidate search, as long as it returns a superset.
- Whether soft-NMS and fusion share the merge driver or get their own.
- Result class names and fields beyond those listed, and binding signatures.
- The TTA recipe and image selection for the end-to-end benchmark.
- Hypothesis bounds and test sizes, within reasonable CI time.
