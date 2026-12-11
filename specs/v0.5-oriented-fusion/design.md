# Design: v0.5 — rotated and quadrangle WBF, oriented soft-NMS

## Intent

The version split of 2 Dec 2026 (`docs/decisions.md`, row "v0.4 scope and version split") gives v0.5 the oriented-box
forms left out of v0.4:

- ensemble-boxes 1.0.11 `weighted_boxes_fusion_rotated` (boxes `(cx, cy, w, h, angle_deg)`, le90) and
  `weighted_boxes_fusion_quadrangle` (8 corner coordinates). `fastpipo.ensemble_boxes` forwards both to the installed
  `ensemble_boxes` today. v0.5 runs them on FastPiPo.
- supervision 0.32.3 oriented soft-NMS: `oriented_box_soft_non_max_suppression` and the oriented branch of
  `Detections.with_soft_nms`. The adapter delegates these to supervision today.

The reason is the same as for v0.4: cover more post-processing forms, with the speedup for ensemble-boxes users needing
only a one-line import change. The developer chose **bit-exact results** against both references (2 Dec 2026), the
same bar as v0.1–v0.4.

Releases stay held: 0.3.0, 0.4.0 and 0.5.0 ship together when the developer approves. v0.5 bumps the version to 0.5.0
and adds a CHANGELOG entry. Nothing is tagged or uploaded.

## Goals

- `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` and `weighted_boxes_fusion_quadrangle` with the reference's
  signatures, defaults, warnings and return values, computed by FastPiPo. Only `weighted_boxes_fusion_3d` and `_1d`
  still forward (their `ImportError` keeps naming v0.6).
- `fpp.soft_nms` on `(N, 4, 2)` corners with `semantics="supervision"`.
- `fastpipo.supervision`: `with_soft_nms` takes the fast path for oriented `Detections`. A new array drop-in
  `oriented_box_soft_non_max_suppression` has supervision's signature.
- `fpp.merge_tiles(method="soft_nms")` on `(N, 4, 2)` corners (supervision semantics), shifted like the existing OBB
  methods.
- Golden tests, bit-exact, against ensemble-boxes 1.0.11 and supervision 0.32.3 on NumPy 1.26 and 2.x, x86-64 and
  aarch64.
- Three-level benchmarks against both references. Version 0.5.0.

## Non-goals

- 3D and 1D WBF (v0.6).
- A native `fpp` entry point for oriented WBF (plan decision, see "Python API"). `fpp.weighted_boxes_fusion` and
  `fpp.non_maximum_weighted` on `(N, 4, 2)` keep raising `NotImplementedError`, with the message no longer naming a
  version. `merge_tiles(method="wbf")` on corners does the same. Neither reference defines oriented WBF on pixel-space
  corners. ensemble-boxes needs coordinates normalized to [0, 1] and clamps them there.
- Oriented NMW, oriented experimental WBF and oriented ensemble-boxes soft-NMS. ensemble-boxes 1.0.11 has none of them.
- The CuPy module, GPU kernels, masks, keypoints.

## Anti-goals

- **Any difference from the reference on valid input beyond the v0.4 exceptions.** The v0.4 exceptions are: tie order
  where the reference sorts unstably, `exit()` replaced by `ValueError`, and NaN/inf raising `ValueError` where the
  value reaches the algorithm. No tolerance in golden tests. No margin-based "near-tie" detection (approach B, rejected
  below).
- Changing existing behavior. All v0.1–v0.4 golden tests stay green unchanged, and existing defaults stay the same.
- A new runtime dependency.

## Constraints

- C++17 core without Python headers. `-ffp-contract=off` stays PUBLIC on the target.
- **Transcendental functions and `np.dot` stay in NumPy.** This rule is inherited from v0.4, where `np.exp`/`np.log`
  differ from libm on this machine. The new references also use `np.cos`, `np.sin`, `np.radians`, `np.arctan2`,
  `np.log`, `np.hypot` and a 4×2 by 2×2 `np.dot`, which may go through BLAS with FMA.
- The OBB geometry of v0.3 (cv2/supervision clipping rule, `docs/semantics.md`) is a different arithmetic from
  ensemble-boxes' clipper. The ensemble rule needs its own geometry code. The supervision rule reuses v0.3 unchanged.

## Reference behavior

Read from the installed sources (ensemble-boxes 1.0.11 wheel, supervision 0.32.3). Where this text and the installed
code disagree, the installed code wins and this document is corrected. Step 0 confirms the parts marked *probe*.

### ensemble-boxes rotated (`ensemble_boxes_wbf_rotated.py`)

- **Prefilter, per box (Python scalars):**
  - Skip if `score < thr`.
  - Clamp `cx`, `cy` to [0, 1] and `w`, `h` to [0, `sqrt(2)`], with one `warnings.warn` per clamp.
  - Skip with a warning when `w * h == 0.0`.
  - Normalize to le90: if `w < h`, swap them and add 90 to the angle. Then `wrap_angle(a) = ((a + 90) % 180) - 90`
    (Python float `%`).
  - The row is `[label, score * weight, weight, t, cx, cy, w, h, angle]`, float64.
  - Per label, rows are sorted by `argsort()[::-1]` on the weighted score. This sort is unstable, so FastPiPo's tie rule
    applies.
- **Matching (`find_matching_box`):**
  - Circle prefilter against all clusters: `dx*dx + dy*dy < (r + r_new)**2` with `r = np.hypot(w, h) / 2.0`.
  - Then a per-candidate loop in index order, skipping a different label. IoU comes from
    `bb_intersection_over_union_rotated(cluster_box, new_box)`, and the strict `iou > best_iou` keeps the first maximum.
  - The IoU builds corners with `rotated_box_corners` (`np.radians`, `np.cos`, `np.sin`, `local.dot(rot.T) + [cx, cy]`).
    It calls `bb_intersection_over_union_rotated(cluster_box, new_box)`, so `polygon_clip(cornersA, cornersB)` clips
    the cluster box (the subject) by the new box (the clip polygon), with the determinant-based
    Sutherland–Hodgman `polygon_clip`, which returns `p` when `abs(det) < 1e-12`. The area is shoelace `abs(sum)/2`.
    Union is `w*h + w*h - inter`. It returns 0.0 if `union <= 0`.
- **Fusion (`get_weighted_box`), recomputed from all members on every join:**
  - `boxes[0]`, the first member, is the reference.
  - Each member is aligned by `align_to_reference`, which compares costs built from `np.log` and `np.radians` and wraps
    with `wrap_angle`.
  - Sums are score-weighted in member order. The result goes into a float32 `box` (rounding the fused fields). The
    cluster row in `weighted_boxes` (float64) is replaced with it.
  - A one-member cluster keeps its unrounded float64 input row.
  - The output is le90-normalized again.
- **Rescale and output:** the same four `conf_type` rules and `allows_overflow` as the HBB WBF. The output is sorted by
  `argsort()[::-1]` on the score (unstable) and returned as `(boxes[:, 4:9], scores, labels)`.

### ensemble-boxes quadrangle (`ensemble_boxes_wbf_quadrangle.py`)

- **Prefilter:**
  - Clamp each of the 8 coordinates to [0, 1], with one warning per clamp.
  - `order_quadrangle`: centroid `np.add.reduce(pts, axis=0) * 0.25`, `np.arctan2` of the offsets, `argsort` of the 4
    angles, then rotate the order so that the top-most vertex (lexsort tie-break) comes first.
  - Skip with a warning when `polygon_area == 0.0`.
- **Matching:**
  - Strict AABB-overlap prefilter (`<`, `>`), then the same per-candidate loop.
  - **`bb_intersection_over_union_quadrangle` calls `order_quadrangle` on both boxes on every call.** This includes the
    fused cluster box, whose vertices are float32-rounded weighted means. So `arctan2` runs inside the sequential
    loop, not only in the prefilter. Areas use `polygon_area` of the ordered corners.
- **Fusion:**
  - Each member is cyclically shifted to the reference (`boxes[0]`) by
    `min(range(4), key=((np.roll(pts, -k) - ref)**2).sum())` (*probe*: NumPy's sum order for 8 elements).
  - The weighted sum accumulates into a float32 `box` (`box[4:] += b[1] * aligned`, rounded to float32 on each add).
    Then `box[4:] /= conf`.

### supervision oriented soft-NMS (`oriented_box_soft_non_max_suppression`)

- `_prepare_predictions_for_nms` sorts by score. Then `oriented_box_iou_batch(sorted, sorted)` builds a full matrix.
  `_soft_nms_decay_from_iou_matrix` sums `iou²` over same-category predecessors along axis 0 and returns
  `scores * np.exp(-S / sigma)`. `oriented_box_iou_batch` returns float64, so the decayed scores are float64 whatever
  the predictions' dtype. `with_soft_nms` builds predictions with
  `_build_nms_predictions` (this fixes the dtype).
- This is the v0.4 HBB rule with the v0.3 OBB IoU. *Probe*: which operand of `oriented_box_iou_batch(a, b)[i, j]` is
  the subject, given the v0.3 rule that clipping is not bit-symmetric.

## Approaches

| Approach | Trade-off | Outcome |
| --- | --- | --- |
| A. Python drives the sequential loop, one step per box. C++ does candidate search, polygon clipping and fused-box sums; NumPy does every reference call that uses a transcendental function or `np.dot`, once per join, with the reference's call shapes | Bit-exact by construction. Per-box Python overhead limits the speedup, estimated 3–10× on dense inputs (step 0 measures it) | **Chosen by the developer (2 Dec 2026)** |
| B. Whole loop in C++ with libm `cos`/`sin`/`log`/`atan2`; detect IoU or alignment costs within a margin of a decision and rerun that label with A | Faster. Exactness depends on the margin covering libm and BLAS differences; two code paths to test | Rejected by the developer |
| C. Port NumPy's SIMD trig to C++ | Results differ by platform and build (same reason C++ `exp` was rejected in v0.4) | Rejected |

Note on quadrangle. Quadrangle looks as if it could run fully in C++, but it cannot: the
reference reorders the fused box with `arctan2` on every IoU call (see above). Under A, quadrangle uses the same
per-join NumPy step as rotated. Only the ordering of the fused box needs NumPy. Clipping, areas, alignment and sums are
plain arithmetic in C++.

## Design

### Exactness plan

- **Per-box precompute (vectorized if step 0 allows, else per box):**
  - Rotated: the input box's corners, through the reference's `rotated_box_corners`. The circle radius uses
    `np.hypot`.
  - Quadrangle: `order_quadrangle` of the input box and the zero-area test.

  Step 0 checks that the vectorized NumPy calls give the same bits as the reference's per-box calls (array length 1 or
  4, scalars) on NumPy 1.26 and 2.x, x86-64 and aarch64. If a call fails the check on any target, that call runs per box
  with the reference's shapes. This is slower but exact, the same plan B as in v0.4.
- **Per join:**
  - Rotated:
    - The new member's alignment against the cluster reference, using the reference's `align_to_reference` arithmetic
      in NumPy. It depends only on the member and the first member, so it is computed once per member.
    - The corners of the new fused box, using `rotated_box_corners` on the float32-rounded fused values the reference
      would store.
  - Quadrangle: `order_quadrangle` of the new fused box (float32-rounded values, read back as float64).

  C++ caches these per cluster, so every later IoU with that cluster uses the cached corners. This is equivalent
  because the reference's recomputation is deterministic.
- **Plain arithmetic in C++, with the reference's operation order and dtype:**
  - The ensemble clipper (determinant form, `1e-12` guard, subject = cluster box, clip = new box, as in the installed
    1.0.11 wheel).
  - The shoelace area.
  - Union and IoU.
  - The quadrangle cyclic-shift cost (NumPy's 8-element sum order, from the probe).
  - Weighted sums in member order. These are incremental accumulators, equal to the reference's recomputation because
    the summation order is the same.
  - float32 rounding of the fused box, `wrap_angle` with Python's floored `%`, and le90 renormalization.
- **Candidate search:**
  - The index returns a superset of the clusters that pass the reference prefilter (strict circle test for rotated,
    strict AABB test for quadrangle).
  - The exact reference prefilter then decides membership, with the radius from NumPy `np.hypot` as the reference
    computes it. This also covers `iou_thr < 0`: there, a pair with IoU 0 can win, but only if it passes the reference
    prefilter, which is geometric. So no brute-force branch is needed.
  - The `EnvelopeIndex` from v0.4 or a variant is the builder's call.
- **Ties:** the unstable sorts (prefilter and output) use FastPiPo's tie rule, as in v0.4. Golden tests use distinct
  scores per label or `assert_same_modulo_ties`.
- **supervision soft-NMS:** v0.4's supervision path (`sv_pairs` plus `sv_decay_sum`, not the ensemble `soft_select`
  loop) with the v0.3 OBB IoU in float64, the reference's summation dtype and the operand order from the probe. NumPy
  computes `exp` once.

### Step 0 (probe, before any implementation)

Add `benchmarks/python/v0_5_step0.py`, following `v0_4_step0.py`:

- Bit-equality of the vectorized and per-box forms of `rotated_box_corners`, `np.hypot`, `order_quadrangle` and the
  alignment costs.
- NumPy's 8-element sum order.
- The operand order of `oriented_box_iou_batch`.
- Python `%` against `np.float64 %` for `wrap_angle`.
- A timing prototype of the per-box loop on a dense synthetic case, to confirm the 3–10× estimate. It is timed per
  function (rotated, quadrangle) on the slowest exact form, with every NumPy call per box. A vectorized precompute
  that passes locally may still fail on aarch64 in CI, and the decision must not depend on it (plan decision). "Dense" means
  at least 1,000 boxes per call after `skip_box_thr`, summed over models, in one or a few labels (plan decision, matching the
  target users in `product.md`). Oriented soft-NMS has no per-box Python loop and is not part of the check.

Add the probe to the CI `test` and `test-arm` jobs. If a function's timing shows under 2× on dense data, report the
number to the developer and keep building: that function still ships, exact and faster, with its measured speedup
stated in the README and `benchmarks/results/v0.5/README.md` (developer decision, 2 Dec 2026). Only a prototype that is
not faster than the reference at all stops the work for that function and goes back to the developer.

### Python API

- `fpp.soft_nms(boxes, ...)` accepts `(N, 4, 2)` with `semantics="supervision"`. Other semantics raise `ValueError`
  (ensemble-boxes has no oriented soft-NMS). The dtype policy and validation are the same as for HBB. Corners keep the
  v0.3 rules.
- `fpp.merge_tiles(method="soft_nms")` accepts corners and shifts them like `move_oriented_boxes`.
- **No native oriented WBF** (plan decision). The only reference is ensemble-boxes, whose clamp to [0, 1] and `(cx, cy, w, h,
  angle)` layout do not fit the native `(N, 4, 2)` pixel-space API. A native entry point would need a semantics
  decision without a reference. The private core entry points are shaped so one can be added later without core
  changes.

### `fastpipo.ensemble_boxes`

- `weighted_boxes_fusion_rotated` and `weighted_boxes_fusion_quadrangle` replace their forwarders.
- They keep the v0.4 conventions:
  - the input checks of the reference;
  - `exit()` replaced by `ValueError` with the same text;
  - the `print` warning for a wrong weights length;
  - `warnings.warn` messages and counts identical to the reference;
  - weights in their own dtype;
  - the empty return shapes `(0, 5)` and `(0, 8)`.
- The NaN/inf rule follows the v0.4 row: raise only where the value reaches the algorithm after clamping.

### `fastpipo.supervision`

- `with_soft_nms`: oriented `Detections` (no mask, float corners and confidence, integer class ids unless class-agnostic)
  take the fast path. Other cases keep delegating.
- `oriented_box_soft_non_max_suppression(predictions, oriented_boxes, sigma=0.5, overlap_metric=IOU)` is an array
  drop-in. It validates like `_validate_oriented_nms_inputs`.

### C++ core

- `include/fastpipo/geometry/ensemble_polygon.hpp` (name is the builder's call): the ensemble clipper and area.
  `ObbGeometry` is not changed.
- A stepwise fusion state for the rotated and quadrangle rules. It is created per label and holds the clusters, the
  cached corners, the accumulators and the index, with `match(box)` and `join(cluster, precomputed)` steps.
  Bindings wrap it so that a step costs one call. Batching several labels per call is allowed if step 0 shows the call
  overhead dominates.
- Oriented soft-NMS reuses the v0.4 supervision soft-NMS path (`sv_pairs`, `sv_decay_sum`) with `ObbGeometry`.

### Tests

- **Golden, bit-exact:**
  - Rotated and quadrangle against ensemble-boxes 1.0.11 on random, clustered and dense synthetic oriented sets, plus
    real model output. Cover:
    - all `conf_type` values, weights, `skip_box_thr` and `allows_overflow`;
    - several models and labels;
    - clamped coordinates, `w < h` input, angles outside [-90, 90) and around ±90;
    - near-square boxes predicted 90° apart (the swap branch);
    - zero-area boxes;
    - negative `iou_thr`;
    - float32 and float64 input.
  - Warnings are compared by message and count.
  - Oriented soft-NMS against supervision, both the array drop-in and `with_soft_nms`. `merge_tiles(method="soft_nms")`
    on corners is tested against `InferenceSlicer(overlap_filter=NONE)` plus supervision.
- **Property tests:** WBF clusters partition the kept input, soft-NMS never raises a score, and the index candidates
  are a superset of brute force.
- **C++ tests** for the ensemble clipper and the fusion state, run under ASan/UBSan in CI.
- **Existing tests that assert the forwarding or the v0.5 `NotImplementedError` text** are updated. These edits are
  unavoidable, and they are listed in the commit message.

### Benchmarks

- Kernel, full postprocess (drop-in against the reference function) and end to end, results in
  `benchmarks/results/v0.5/`.
- **End to end:**
  - TTA with `yolo26n-obb` (weights not committed) on dense DOTA validation images. The detections are converted to
    the rotated and quadrangle inputs and fused with the drop-in against ensemble-boxes.
  - `InferenceSlicer(overlap_filter=NONE)` + `with_soft_nms` against supervision's oriented soft-NMS.
- Report raw box counts, median and p95, machine and library versions, and torch 2.11.0 per the decision log. There is
  no speed gate: correctness is the gate. The step 0 timing check is a go/no-go for the approach, not a release gate.

### Docs

- `docs/semantics.md`: the ensemble rotated and quadrangle rules and the oriented soft-NMS rule, with the exceptions.
- `docs/architecture.md`: the stepwise fusion state and where NumPy runs.
- `docs/decisions.md` rows: approach A for oriented fusion; the ensemble rotated/quadrangle rules get their own polygon
  geometry instead of `ObbGeometry` (amends row "v0.4 scope and version split", which said "on `ObbGeometry`": the two
  clipping rules differ in arithmetic); no native oriented WBF; quadrangle needing per-join NumPy; any plan-B fallback
  the probe triggers.
- `.kiro/steering/{product,structure,tech}.md`, README, CHANGELOG 0.5.0, version 0.5.0. No tag, no upload.

## Left to the builder

- The index for moving fused boxes, as long as it returns a superset and handles `iou_thr < 0` exactly.
- Binding shape of the stepwise state, and whether steps batch across labels.
- Result class names and fields beyond those listed.
- The TTA recipe and image selection for the end-to-end benchmark.
- Hypothesis bounds and test sizes, within reasonable CI time.
