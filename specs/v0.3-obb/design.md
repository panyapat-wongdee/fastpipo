# Design: v0.3 — oriented bounding boxes (OBB)

## Intent

FastPiPo accepts `(N, 4, 2)` oriented boxes in its API but raises `NotImplementedError` (`_api.py`). The decision log
promises a working OBB path in v0.3 (row "OBB", 30 Nov 2026), and the roadmap of 2 Dec 2026 puts OBB first among the
new post-processing forms the developer wants to cover.

Step 0 (`benchmarks/results/v0.3_step0/README.md`) shows why it is worth building. supervision 0.32.3's OBB filter
intersects polygons pair by pair in Python. On DOTA8 tiles with a DOTA-trained `yolo26n-obb`, `with_nms` took 293 ms for
295 raw boxes against 50 ms of inference, and 434 ms for 595 boxes on a 4×4 mosaic against 492 ms of inference. That is
20–90× slower than the same call on axis-aligned envelopes.

SAHI 0.14.1 has no oriented-box geometry. For Ultralytics OBB models it forces NMS, and that NMS runs on the axis-aligned
`bbox` of each `ObjectPrediction`. The SAHI drop-in classes already reproduce that today. supervision is therefore the
only reference with real OBB geometry, and v0.3 matches it exactly.

## Goals

- `fpp.nms` and `fpp.greedy_nmm` on `(N, 4, 2)` corners. Both reproduce supervision 0.32.3 `oriented_box_non_max_suppression`
  and `oriented_box_non_max_merge`, plus the OBB branch of `_merge_detection_group`, bit for bit. IoU and IoS, class-aware
  and class-agnostic.
- `fpp.merge_tiles` on `(N, 4, 2)` per-tile corners with supervision semantics. Corners are shifted as `InferenceSlicer`
  does (`move_oriented_boxes`), with a `Tiles` from v0.2 or explicit offsets.
- `fpp.supervision.with_nms` / `with_nmm` handle `Detections` that carry `data["xyxyxyxy"]` in FastPiPo instead of
  delegating, so `InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision` is fast for OBB models too.
- Golden tests against supervision 0.32.3 (pinned) and property tests. The rules go in `docs/semantics.md`.
- Benchmarks at three levels against supervision on DOTA-domain boxes. Release as 0.3.0.

## Non-goals

- SAHI semantics on OBB. `semantics="sahi"` with `(N, 4, 2)` raises `ValueError` and names the alternatives:
  `semantics="supervision"`, or pass the axis-aligned envelopes (developer decision, 2 Dec 2026). The SAHI adapter is
  unchanged.
- Transitive NMM (`fpp.nmm`) on OBB. supervision has none and SAHI has no OBB geometry. It raises the existing
  "supervision has no transitive NMM" error.
- The flat `(N, 8)` corner format that supervision also accepts. The project's dispatch rule is `(N, 4)` HBB versus
  `(N, 4, 2)` OBB, and `(N, 8)` adds a third shape for no gain (`corners.reshape(-1, 4, 2)` is free).
- Non-convex or self-intersecting quadrilaterals. supervision calls their result undefined; FastPiPo documents the same
  and does not check convexity.
- soft-NMS and weighted box fusion (v0.4), masks and keypoints (out of v1), GPU kernels.

## Anti-goals

- Any difference from supervision on valid input, beyond the two documented ones: tie order on equal scores (FastPiPo's
  deterministic rule, as for HBB) and integer corners (converted to float32 by FastPiPo's dtype policy; supervision uses
  exact object arithmetic). This covers keep masks, groups, merged corners, merged `xyxy`, scores and classes.
- Slowing down or changing the HBB path. HBB golden tests must stay green with no change.
- A new runtime dependency (no shapely, no OpenCV).

## Constraints

- C++17 core without Python headers. Geometry is separate from the algorithms (`HbbGeometry` today); OBB adds a geometry
  type and reuses the driver in `src/core/merge.cpp` and the grid.
- `-ffp-contract=off` is already set (`CMakeLists.txt`). OBB arithmetic depends on it, because aarch64 would otherwise
  fuse multiply-adds and change the bits.
- NumPy 1.26 and 2.x from one wheel; Python 3.10+; nanobind; GIL released in the core.

## Reference behavior (supervision 0.32.3, read from the installed source on 2 Dec 2026)

The builder re-reads these functions before coding and records any difference in `docs/semantics.md`.

### Overlap (`oriented_box_iou_batch`, `_oriented_box_pair_intersections`, `_intersect_convex_convex`)

- Areas: `_polygon_areas` uses the shoelace formula in float64 after translating each polygon to its own first corner:
  `0.5 * abs(sum(x * roll(y, -1) - roll(x, -1) * y))`.
- Candidate pairs: envelopes `(min x, min y, max x, max y)` of the corners. A pair is a candidate only when
  `min(x2) > max(x1)` and `min(y2) > max(y1)` (strict). Other pairs have overlap 0.
- Intersection of a candidate pair (i, j):
  - Each polygon is translated to its envelope origin and cast to float32.
  - `pair_origin = min(origin_i, origin_j)` per axis.
  - Each local polygon gets `float32(origin - pair_origin)` added in float32.
  - The two polygons are then clipped by Sutherland–Hodgman in float64, with polygon i as the subject and j as the clip:
    - The orientation sign comes from the clip polygon's signed area.
    - A point is inside when `sign * cross(edge, p - start) >= 0`.
    - On a crossing, the new point is `prev + (cross(edge, start - prev) / cross(edge, dir)) * dir`, skipped when the
      denominator is 0.
    - Consecutive duplicate points are removed, and so is a closing duplicate.
  - The area follows `cv2.contourArea` term by term: `prev.x * y - prev.y * x`, summed left to right starting from the
    last point, times 0.5, absolute value.
- **Operand order differs by caller**, and clipping is not bit-symmetric:
  - NMS (self comparison): polygons are sorted by score first. Only pairs with `row <= col` in that sorted order are
    computed, with the lower sorted position as the subject, and the result is mirrored.
  - NMM: the remaining candidates are the subject and the current keeper is the clip.
- Metric: IoU is `inter / (area_i + area_j - inter)`, IoS is `inter / min(area_i, area_j)`. The metric is 0 unless
  `inter > 0` and the denominator `> 0`. It is computed in float64, **not rounded to float32** (unlike supervision's HBB
  path), then clipped to `[0, 1]`.

### NMS (`oriented_box_non_max_suppression`)

- Threshold must be in `[0, 1]`.
- `sort_index = flip(argsort(score))`, an unstable sort. The loop runs over boxes in that order: a kept box suppresses
  every later box of the same category with `iou > thr` (strict, float64). Class-agnostic puts every box in one category
  (`_build_nms_predictions`).
- Output is a boolean mask in input order.

### Greedy NMM (`oriented_box_non_max_merge`, `_group_overlapping_oriented_boxes`, `_merge_detection_group`)

- Per category (`_non_max_merge_per_category`; one bucket when class-agnostic).
- Loop: `order = argsort(score)`. Pop the highest box as keeper. Compute the overlap of every remaining box (subject)
  against the keeper (clip). Members are boxes with `overlap >= thr` and `overlap > 0`, listed in descending score
  (`flip(order[above])`). Remove them from `order`. There is no re-check against the grown box.
- Merge of a group with more than one member:
  - Winner: the first maximum confidence (`argmax`), which is the keeper. Class, tracker id and data come from the
    winner.
  - Score: `dot(areas, confidences) / sum(areas)` in float64 cast to float32. The areas are of the **`xyxy` of each
    detection**, not of the polygons. When the total is ≤ 0, the winner's score is used.
  - Corners (`_merge_obb_corners`):
    - Translate all corners by the winner's first corner, in float64.
    - Take `angle = arctan2(e_y, e_x)` of the winner's first edge, then `cos` and `sin`.
    - Compute `local = corners @ [[cos, -sin], [sin, cos]]` and take its min/max box.
    - Rotate that box back with `@ [[cos, sin], [-sin, cos]]`, add the origin back, and cast to the input float dtype.
  - `xyxy` = min/max of the merged corners (`xyxyxyxy_to_xyxy`).
- Singleton groups are returned unchanged.

### Tiled input (`InferenceSlicer`)

- Each slice's `data["xyxyxyxy"]` is moved by the slice offset with `move_oriented_boxes` (NumPy promotion, as for
  `xyxy`). Slices are concatenated in offset order, and the overlap filter runs on the result.

## Approaches

| Approach | Trade-off | Outcome |
| --- | --- | --- |
| A. `ObbGeometry` in the C++ core, reusing the driver and grid | Port the clipping and metric arithmetic exactly; one algorithm implementation for HBB and OBB; matches the v0.1 architecture | **Chosen by the developer** |
| B. Vectorized NumPy in Python | No C++, but a second greedy NMM/NMS implementation outside the core | Rejected |
| C. shapely | New dependency; GEOS arithmetic differs, so bit-exact matching is impossible | Rejected |

## Design

### Exactness plan

- **Overlap in C++**, with the exact operation sequence above in float32 and float64, and FMA off. Two entry points or a
  flag select the operand order: sorted self comparison for NMS, candidate-versus-keeper for greedy NMM.
- **Merged corners and `xyxy` in Python with NumPy**, computed only for groups with more than one member. A step 0
  experiment on this machine (NumPy 2.5.4) found two mismatches with libm-style C++:
  - `np.arctan2` differs from libm `atan2` in the last bits.
  - A `(K, 2) @ (2, 2)` matmul differs from the explicit `a*c + b*d` by up to 2.3e-13.
  - `np.cos` and `np.sin` matched.

  Reproducing NumPy's arithmetic in C++ is therefore not reliable across NumPy builds and CPUs. The Python side must call
  the same NumPy functions on the same shapes as `_merge_obb_corners`: an `(M, 2) @ (2, 2)` per group, and scalar
  `float(np.arctan2(...))`. The builder checks that any batching over groups stays bit-identical to the per-group calls
  (vectorized `arctan2` matched scalar calls in step 0; matmul batching was not checked). If it does not, use a per-group
  loop. Its cost is small next to the overlap work, which step 0 shows is the slow part. Measure it.
- **Score in Python with NumPy too** (plan decision): the loop over multi-member groups already exists for the corners,
  so the score uses supervision's own expression (`np.dot(areas, confidences) / total` on the `xyxy` areas, cast to
  float32) in the same loop. A builder check found the C++ `supervision_phase2` accumulation equal after float32
  rounding in 12,000 random groups, but computing it in NumPy removes the question.

### Python API

- `fpp.nms(boxes, scores, class_ids, ...)` and `fpp.greedy_nmm(...)` dispatch on `(N, 4, 2)`.
  - **`semantics` default becomes `None`**: `"sahi"` for `(N, 4)` and `"supervision"` for `(N, 4, 2)`. Every existing
    HBB call is unchanged.
  - An explicit `semantics="sahi"` with OBB raises the developer-decided `ValueError`.
  - `fpp.nmm` with OBB raises.
- `greedy_nmm` on OBB takes an optional `xyxy=` `(N, 4)` to use for the score weights; the default is the corner
  envelopes. The supervision adapter passes `detections.xyxy`.
- Result: `MergeResult` gains OBB output.
  - `boxes` is `(K, 4, 2)`.
  - A new `xyxy` field `(K, 4)` holds the merged envelope. It is `None` for HBB results; whether to also fill it for HBB
    is the builder's call, with no behavior change.
  - `scores`, `class_ids`, `keep` and `groups` keep their v0.1 meaning.
  - `nms` keeps returning the indices of kept boxes (`nms_result` returns the full result).
- `merge_tiles(boxes=(N, 4, 2), ...)` uses supervision semantics only. Score weights use the corner envelopes, which equal
  what `InferenceSlicer` uses for Ultralytics OBB models (`OBB.xyxy` is the min/max of `xyxyxyxy`). `full_shape` is rejected as for HBB supervision,
  and a sahi `Tiles` with OBB boxes raises. The supervision rule for HBB offset promotion applies to the corners.
- `fpp.supervision.with_nms` / `with_nmm`:
  - `Detections` with `data["xyxyxyxy"]` take the FastPiPo path when the existing fast-path conditions hold (float
    dtypes, integer class ids, no mask).
  - Output: `xyxy` and `data["xyxyxyxy"]` of merged groups come from the merged corners; the other fields come from the
    winner, as supervision does.
  - Other cases still delegate to supervision.
- dtype policy as for HBB: float32/float64 C-contiguous corners are zero-copy, other dtypes are converted to float32,
  scores are converted to the corners' dtype, and NaN/inf raises. Corners that are not `(N, 4, 2)` raise, as before.

### C++ core

- `include/fastpipo/geometry/obb.hpp`: `ObbGeometry<T>` with `kStride = 8`. It holds the corners and precomputed
  float64 areas, and provides the envelope for the grid and the two overlap orders.
- The driver (`src/core/merge.cpp`):
  - Bucketing, ranking and output order are shared with HBB.
  - Candidate search uses the grid on envelopes, or brute force. The grid must return a superset of the
    strictly-overlapping envelope pairs.
  - The supervision NMS and greedy NMM loops run on `ObbGeometry`. For OBB, phase 2 produces the groups and
    the keeper rows only; corners, `xyxy` and scores of merged groups are computed in Python.
- Bindings: `_core.run_f32` / `run_f64` accept the OBB geometry through a flag or new entry points (builder's call).

### Tests

- Golden (`tests/python/golden/`), against supervision 0.32.3:
  - `oriented_box_iou_batch` (both operand orders) against the core metric, bit-exact.
  - `oriented_box_non_max_suppression` and `Detections.with_nms` against `fpp.nms` and `fpp.supervision.with_nms`.
  - `oriented_box_non_max_merge` plus `with_nmm` against `fpp.greedy_nmm` and `fpp.supervision.with_nmm`, comparing
    groups, corners, `xyxy`, scores and classes bit-exact.
  - A real `InferenceSlicer(overlap_filter=NONE)` + adapter against `InferenceSlicer` with its own filter on recorded
    or synthetic OBB slices.
  - Data: random rotated rectangles in clusters (both float32 and float64), duplicates, nested boxes, touching edges,
    zero-area quads, angles of 0, ±45 and 90 degrees, large origins (≥ 2^20 px), IoU and IoS, thresholds 0, 0.5 and
    1, distinct scores per bucket. Report near-threshold pairs (|metric − thr| < 1e-6) as ambiguous, as for HBB.
- Property tests: NMS output is a subset of the input, greedy NMM groups are disjoint, the grid agrees with brute force
  on OBB, and results are independent of input order after tie-break sorting.
- C++ (Catch2): clipping cases with hand-computed areas (squares, a rotated square inside another, disjoint, touching),
  run under ASan/UBSan in CI.
- Validation tests for the new errors.

### Benchmarks

- Three levels against supervision 0.32.3 on DOTA-domain boxes from `yolo26n-obb`:
  - Kernel: the core call.
  - Full postprocess: `fpp.supervision.with_nms` / `with_nmm` against `Detections.with_nms` / `with_nmm`.
  - End to end: `InferenceSlicer(overlap_filter=NONE)` + adapter against `InferenceSlicer` with its own filter.
- Data: DOTA8 and its mosaics (as step 0), plus the densest DOTA-v1.0 **validation** images (the model was trained on
  the DOTA-v1.0 train split), from Ultralytics' `DOTAv1.zip`. The number of boxes per image is reported.
- DOTA license: images and annotations are for academic use only. The developer runs FastPiPo as a non-commercial
  project and accepts this use (decision of 2 Dec 2026). Images, labels and weights are never committed; results cite
  the DOTA paper and state the license.
- Results go in `benchmarks/results/v0.3/`. There is no speed gate: correctness is the gate, and speed is measured and
  reported with the box counts.

### Docs and release

- `docs/semantics.md`: a new section "`semantics="supervision"` on OBB" with the rules above and the two documented
  differences.
- `docs/architecture.md`: the OBB geometry and where the corner merge happens.
- README: an OBB example and the step 0 / v0.3 numbers with their limits.
- CHANGELOG 0.3.0; `docs/decisions.md` rows:
  - The SAHI-OBB error.
  - The `semantics=None` default.
  - Corner merge in NumPy.
  - No `(N, 8)` format.
- `.kiro/steering/structure.md` and `product.md`.
- Version 0.3.0, with the TestPyPI rehearsal before the tag (developer).

## Left to the builder

- How `ObbGeometry` plugs into the driver (template parameter, flag, or separate instantiation), and the binding
  signatures.
- Whether the grid needs changes for envelope candidates or works as is on `(x1, y1, x2, y2)` envelopes.
- Batching strategy for the NumPy corner merge, within the bit-exact rule above.
- Hypothesis bounds and test sizes, as long as CI time stays reasonable.
