# Merge semantics

FastPiPo reproduces two reference libraries exactly: SAHI 0.14.1 (`semantics="sahi"`, default) and supervision 0.32.3 (`semantics="supervision"`). This document lists the rules, as observed in their source code and checked by the golden tests in `tests/python/golden/`.

### Definition of SAHI-style greedy NMM `[verified from sahi 0.14.1: postprocess/combine.py, _numpy_backend.py, _numba_backend.py, utils.py]`

SAHI works in two phases: the first groups boxes using the original boxes; the second merges boxes one at a time, re-checking against the grown box.

```text
input: P (N, 6) float32 = [x1, y1, x2, y2, score, class_id], metric ∈ {IOU, IOS}, thr
       (SAHI converts ObjectPrediction to float32 in object_prediction_list_to_numpy)

metric(a, b):
    inter = max(0, min(a.x2,b.x2) - max(a.x1,b.x1)) * max(0, min(a.y2,b.y2) - max(a.y1,b.y1))
    IOU: inter / (area_a + area_b - inter)     0 if denominator <= 0
    IOS: inter / min(area_a, area_b)           0 if denominator <= 0
    match when metric >= thr  (equal to threshold counts)

if class_agnostic: run once on the whole set; otherwise run per class (ordered by np.unique of class_id)

# Phase 1: grouping on original boxes (backend: numpy / numba / torchvision)
order = sort by score descending; ties broken by x1, y1, x2, y2 ascending
        (np.lexsort((y2, x2, y1, x1, -score)))
suppressed = [False] * N
for i in order:
    if suppressed[i]: continue
    members[i] = [j for j in order after i if not suppressed[j] and metric(box_i, box_j) >= thr]
                 # uses i's original box, not the merged box; members follow `order`
    suppressed[members[i]] = True
# no chained merging (an absorbed j does not go on to absorb other boxes)

# Phase 2: merging (combine._apply_merge, computed in float64 via Python objects)
for k in keepers (in dict insertion order):
    B, s, c = box_k, score_k, class_k
    for j in members[k]:
        if metric(B, box_j) >= thr:          # re-check against the grown box B
            c = c if s > score_j else class_j  # class of the higher score; on a tie, j's class
            B = union(B, box_j)                # (min x1, min y1, max x2, max y2)
            s = max(s, score_j)
        else:
            drop j                              # neither merged nor kept as a separate box
    output (B, s, c)
```

Phase 2 reads the float64 values of each `ObjectPrediction`; phase 1 reads their float32 rounding. FastPiPo reproduces both (see "Precision" below).

Observations:

- **Boxes can be lost in phase 2** `[verified with a real example]` Boxes A=[0,0,10,10] s=0.9, B=[0,0,20,10] s=0.8, C=[0,0,8,10] s=0.7, IoU thr 0.5: in phase 1, A absorbs B and C, but in phase 2, after merging B the box becomes [0,0,20,10], whose IoU with C is only 0.4, so C is dropped and one box remains. The `"sahi"` mode must reproduce this.
- Phase 2 checks in float64 while phase 1 uses float32, so pairs whose metric is very close to the threshold may be decided differently between the two phases.
- Phase 2 uses IoU/IoS formulas without a zero-denominator guard, so zero-area boxes yield NaN (NaN >= thr is false, so they are dropped).
- threshold <= 0 has a separate shortcut (every pair counts as a match); FastPiPo replicates it (see the NMM section below).
- When model confidence is below 0.1, SAHI switches to NMS/IOU on its own unless `force_postprocess_type` is set. The adapter must respect this behavior.
- SAHI forces NMS for Ultralytics OBB results (no NMM on OBB).

### Differences between SAHI and supervision `[verified from supervision 0.32.3: detection/utils/iou_and_nms.py, detection/core.py]`

| Aspect | SAHI (`semantics="sahi"`) | supervision (`semantics="supervision"`) |
| --- | --- | --- |
| Order on equal scores | x1, y1, x2, y2 ascending (deterministic) | Unstable `argsort`; result depends on NumPy's implementation |
| Match condition | `>= thr` (NMS, NMM, greedy NMM) | NMM: `>= thr` and greater than 0. NMS: strictly `> thr` |
| Metric precision | float32 (numpy backend), float64 (numba dense path) | Computed in float64, rounded to float32 (`box_iou_batch`); NMM compares in float32, NMS compares the float32 value with the float64 threshold |
| Re-check against grown box | Yes (phase 2) | No; merges the whole group from original boxes |
| Score of merged box | Maximum | Area-weighted average in float64, cast to float32; the keeper's score when the total area is ≤ 0 |
| Merged box | Union | Union (OBB uses projection along the angle of the highest-scoring box) |
| Class of merged box | That of the higher score | That of the highest score (the group's first box) |
| Threshold range | Any; ≤ 0 matches every pair | `[0, 1]`, otherwise `ValueError` |

Verified against the installed sources of SAHI 0.14.1 and supervision 0.32.3 (30 Nov – 1 Dec 2026). Read this before changing any NMS or NMM logic.

## Metrics

- `inter = max(0, min(x2) - max(x1)) * max(0, min(y2) - max(y1))`
- IoU = inter / (area_a + area_b - inter); IoS = inter / min(area_a, area_b). Return 0 when the denominator is ≤ 0.
- Match when `metric >= thr` (equality matches).
- Precision (verified on SAHI 0.14.1): the numpy backend always builds its metric matrix in float32, even for float64 input. The numba dense path casts to float64. FastPiPo computes phase 1 in the input dtype, so float32 input follows SAHI numpy and float64 input follows SAHI numba. On float32 input the two SAHI backends can disagree on a pair whose metric is within a few float32 ULPs of the threshold (seen with box areas above 2^24 px²). `tests/python/golden/test_greedy_nmm_sahi_boundary.py` pins this.

## Ordering (all modes)

Sort by score descending, then x1, y1, x2, y2 ascending, then original index ascending. Equivalent to `np.lexsort((y2, x2, y1, x1, -score))` plus index. Use this even in `"supervision"` mode so results are reproducible.

## `semantics="sahi"` (default) greedy NMM

- Class-aware runs per class in `np.unique(class_id)` order; class-agnostic runs once.
- Phase 1, on original float32 boxes: for each unsuppressed i in order, members = later unsuppressed j with metric(box_i, box_j) >= thr; suppress them. No chaining.
- Phase 2, per keeper in insertion order, starting from B = box_k: for each member j, re-check metric(B, box_j) >= thr against the grown box. If it matches, the class becomes the higher-score class (on a tie, j's class), B becomes the union, and the score becomes the max. Otherwise **drop j entirely**.
- The A/B/C case must reproduce: A=[0,0,10,10] 0.9, B=[0,0,20,10] 0.8, C=[0,0,8,10] 0.7, IoU 0.5 yields one box.
- SAHI computes phase 2 in float64 and has no zero-denominator guard (zero-area boxes give NaN and are dropped). Document any deviation.
- SAHI's phase 1 uses the float32 postprocess array; its phase 2 (re-check, union, max score, class of the strictly higher score) uses the float64 coordinates and scores of each `ObjectPrediction`. FastPiPo passes those float64 values to the core as `Phase2Input` (`merge_tiles(semantics="sahi")`: float64 clamp and shift, float32 rounding for phase 1; `Fast*Postprocess`: `bbox.to_xyxy()` and `score.value`), and returns float64 boxes and scores. Results are bit-identical; golden tests compare with `array_equal` and no near-threshold exemption for phase 2 (`tests/python/golden/test_phase2_float64.py` pins a case where float32 phase 2 would drop a member that SAHI merges).
- Threshold ≤ 0 for NMM follows SAHI's `nmm_match_all` shortcut, which differs from its general loop: only the top box of a bucket claims (all lower scores and its own exact duplicates); other boxes with the top score stay keepers without members, even when they duplicate each other. Greedy NMM and NMS give the same result either way.
- A positive threshold that rounds to 0 in float32 (below about 1.4e-45) matches every pair on float32 input, as SAHI's numpy backend does; the grid is not used then.
- threshold ≤ 0 is a SAHI special case. Either replicate it or reject it, and document the choice.

## `semantics="sahi"` NMS

- Same buckets and rank order as greedy NMM. For each unsuppressed box in rank order, keep it and suppress every later box with metric >= thr.
- Output order: `batched_nms` re-sorts all keepers by score descending with a stable sort over (class ascending, rank). Class-agnostic `nms` returns rank order.
- threshold <= 0 keeps only the first box of each bucket (SAHI's `nms_match_all`; the general loop gives the same).

## `semantics="sahi"` NMM (transitive)

- Phase 1, per bucket, boxes in rank order. A box not yet assigned becomes a keeper; an assigned box extends its keeper's group. The current box c claims every unassigned box j with metric(c, j) >= thr that c dominates: score_j < score_c, or j is an exact duplicate of c (same score and same four coordinates). With equal scores and different boxes there is no claim (SAHI's `dominates` rule).
- Members of a group are listed in claim order: for each processed box in rank order, its newly claimed boxes in ascending input index order (`np.where` order; the CSR sparse path gives the same order).
- Phase 2 is the greedy NMM phase 2 (re-check against the grown keeper box, drop on no match). In SAHI 0.14.1 this drops members that joined only through another member. Match it by default (`recheck_match=True`).
- SAHI PR #1524 (open on 30 Nov 2026; diff read on that date) changes only `_apply_merge` for NMM: `if not recheck_match or has_match(...)` with `NMMPostprocess._recheck_match = False`, so every listed member is merged with `merge_object_prediction_pair` (union, max score, class of the strictly higher score, else the member's). FastPiPo offers this as `recheck_match=False` (`fpp.nmm`, `fpp.sahi.nmm`, `merge_tiles(method="nmm")`). `FastNMMPostprocess(recheck_match=None)` reads `NMMPostprocess._recheck_match` from the installed SAHI, so a SAHI release with the PR is followed automatically. The golden reference for `False` is SAHI 0.14.1's `NMMPostprocess` with `has_match` patched to always match.
- Claim order is by input index, and phase 2 depends on it, so the final boxes of NMM depend on input order. Only the phase 1 group sets are order independent (property tests check exactly that).
- The numba NMM backend computes the metric in float64 and then rounds the matrix to float32.

## `semantics="supervision"` (verified on supervision 0.32.3)

- Metric: computed in float64 from the input values, rounded to float32. Areas are `(x2 - x1) * (y2 - y1)` without clamping; the metric is 0 where the denominator is <= 0.
- Threshold must be in `[0, 1]`, otherwise `ValueError`.
- NMS: suppress later boxes of the same class with `float64(m32) > thr` (strictly greater). Output is a boolean mask in input order.
- Greedy NMM (supervision calls it NMM): the highest-scoring remaining box takes every remaining box of its bucket with `m32 >= float32(thr)` and `m32 > 0`. No chaining and no re-check against the grown box: the whole group merges from original boxes. Group order: highest score first, members by descending score.
- Merge: box is the union (dtype `promote_types(input, float32)`); score is `dot(areas, scores) / sum(areas)` in float64 cast to float32, or the keeper's score when the total area is <= 0; class, tracker id and data come from the keeper (the first maximum score). Singleton groups are returned unchanged.
- Output order: classes in `np.unique` order (or one bucket when class-agnostic), groups in creation order.
- supervision has no transitive NMM.
- Inverted boxes: FastPiPo clamps every area at 0, in the matching metric and in the weighted score. supervision does not clamp (a doubly inverted box has a positive area there). This is the one documented difference besides tie order.
- A group whose total area is 0 cannot occur: members need a positive metric, so every member has positive area. The `total area <= 0` fallback in supervision is therefore unreachable here.
- Tiled input (`merge_tiles`, verified on `InferenceSlicer` 0.32.3): each slice's boxes are moved with `xyxy + offset` under NumPy promotion (float32 boxes with integer offsets become float64), slices are concatenated in offset order, and nothing is clamped or filtered. `merge_tiles(semantics="supervision")` does the same and rejects `full_shape`.
- supervision orders equal scores with an unstable `argsort`. FastPiPo uses the SAHI tie rule instead, so golden tests use distinct scores per bucket.

## `semantics="supervision"` on OBB (verified on supervision 0.32.3)

`(N, 4, 2)` corner arrays are supported by `nms`, `nms_result` and `greedy_nmm` with `semantics="supervision"` (the default for that shape). Corners are `(x0, y0, ..., x3, y3)` in either winding order. They must form convex quadrilaterals; supervision calls other shapes undefined, and FastPiPo does not check convexity. `semantics="sahi"` raises `ValueError` (SAHI has no oriented-box geometry: it merges the axis-aligned envelopes, which the SAHI adapter already reproduces). `nmm` raises, because supervision has no transitive NMM. The flat `(N, 8)` layout is not accepted: use `corners.reshape(-1, 4, 2)`.

### Overlap (`oriented_box_iou_batch`)

- Candidate pairs have strictly overlapping envelopes, `min(x2) > max(x1)` and `min(y2) > max(y1)`. Other pairs have overlap 0.
- Each polygon is translated to its envelope minimum (in the input dtype) and cast to float32. A pair is rebased to the smaller of the two origins: the offset is computed in the input dtype, cast to float32 and added in float32.
- The polygons are clipped by Sutherland-Hodgman in float64. The subject is clipped by the edges of the clip polygon. The orientation sign comes from the clip's signed area, a point is inside when `sign * cross >= 0`, and a crossing is `prev + (cross(edge, start - prev) / cross(edge, dir)) * dir`. Consecutive duplicate points and a closing duplicate are removed. The area follows `cv2.contourArea` term by term (`prev.x * y - prev.y * x` from the last point, summed left to right, times 0.5).
- Box areas are the shoelace formula in float64 after translating to the first corner.
- Metric: IoU `inter / (area_a + area_b - inter)`, IoS `inter / min(area_a, area_b)`. It is 0 unless `inter > 0` and the denominator is > 0. It stays in float64 (supervision's HBB path rounds to float32; the OBB path does not) and is clipped to `[0, 1]`.
- **Clipping is not bit-symmetric, so the operand order is part of the rule.** NMS: in score-sorted order the lower position is the subject and the higher position is the clip. Greedy NMM: the remaining boxes are subjects and the keeper is the clip. FastPiPo uses the same order in each case. The multiply and add of a crossing are separate operations: the build sets `-ffp-contract=off`, since fused multiply-adds would change the bits on aarch64.

### NMS and greedy NMM

- Threshold in `[0, 1]`. NMS suppresses later boxes of the same class with `overlap > thr` (strict). Greedy NMM takes every remaining box of the bucket with `overlap >= thr` and `overlap > 0`. There is no re-check against the grown box. Output order is as for HBB supervision: NMS returns the kept indices in ascending input order, greedy NMM lists groups in creation order per class in `np.unique` order.
- Merge of a group with more than one member (`_merge_detection_group`, `_merge_obb_corners`): the winner is the keeper (class comes from it). The score is `float32(dot(areas, confidences) / sum(areas))`, with float64 areas `w * h` of the weight boxes (`xyxy=`, the corner envelopes by default), or the keeper's score when the total is <= 0. The corners are the winner-angle projection: translate all corners by the winner's first corner, take `angle = arctan2(e_y, e_x)` of its first edge, rotate into that frame, take the bounding rectangle, rotate back, add the origin and cast to the input dtype. `xyxy` of the merged row is the min/max of the merged corners. A singleton group is returned unchanged (`xyxy` is its weight box).
- **The corner merge, the envelope and the score run in NumPy** (`python/fastpipo/_obb.py`), once per multi-member group, with the same calls and shapes as supervision. `np.arctan2` differs from libm `atan2`, and a small `@` matmul differs from `a*c + b*d`, in the last bits (measured on NumPy 2.5.4), so a C++ port would not be bit-exact across NumPy builds. The core returns only the groups.
- **Score dtype**: a merged group has a float32 score and a singleton keeps the input dtype, so the output is float32 when every group merged and the promotion of float32 with the input dtype otherwise (what `Detections.merge` gives). `nms` returns the input dtype. This holds for OBB `greedy_nmm` and `merge_tiles`; `merge_tiles` takes the dtype of the scores it was given, not the promoted dtype of the shifted corners.
- The weight boxes are the corner envelopes for Ultralytics OBB models, where `xyxy` is the min/max of `xyxyxyxy`.

### Differences from supervision

- **Tie order**: equal scores in one bucket are ordered by the SAHI tie rule (envelope x1, y1, x2, y2, then input index), where supervision's `argsort` is unstable. Golden tests use distinct scores per bucket.
- **Integer corners**: FastPiPo converts them to float32. supervision computes with exact object arithmetic.
- The grid index works on envelopes and returns a superset of the strictly overlapping pairs; the area-ratio filter of the HBB path is off for OBB.

## Adapter behavior to preserve

- SAHI switches to NMS/IoU when model confidence < 0.1 unless `force_postprocess_type` is set.
- SAHI forces NMS for Ultralytics OBB results.
- The SAHI adapter builds ObjectPrediction only for output boxes, never pair-by-pair like `_apply_merge`.
- SAHI PR #1524 may change NMM (not greedy NMM) semantics. Check its status before implementing NMM mode.

## How equality is tested

Compare against SAHI (both numpy and numba backends), supervision, and torchvision (for NMS), with reference versions pinned in CI.

| What is compared | Pass criterion |
| --- | --- |
| Keeper set (NMS: kept indices, NMM: keepers) | 100% match |
| Members of each group | 100% match, compared as ordered lists (the order decides phase 2 in sahi mode) |
| Output order | Must equal the reference's order (sahi mode). supervision mode: equal on inputs without equal scores in a bucket (supervision's order on ties is unstable) |
| Merged box coordinates | Bit-exact (v0.1: phase 2 uses SAHI's float64 `ObjectPrediction` values; the earlier tolerance of 1e-5 relative or 1e-3 px is no longer needed) |
| Merged score | Bit-exact in both modes |
| Merged class | 100% match |

- **Near-threshold cases:** SAHI's own numpy (float32) and numba (float64) backends can decide a pair within a few float32 units of the threshold differently. The main golden datasets drop such pairs (`benchmarks/python/bench_common.py`, `drop_ambiguous`); boundary tests keep exact ties on purpose.
- **Cover both SAHI regimes:** N < 2,000 (dense) and N ≥ 2,000 (sparse), since they use different code paths.
- Special-rule test cases: the A/B/C example above (box lost in phase 2), multiple equal scores, exact duplicate boxes, threshold = 0 and 1.

### Property tests and sanitizers

- Random boxes, extreme overlaps, zero-size boxes, empty input, NaN, inverted boxes
- Properties: NMS output is a subset of the input, greedy NMM groups do not overlap, results do not depend on input order (after sorting with the tie-breaking rule)
- Run with ASan/UBSan in CI

## Tile layout

`fpp.tile_grid` reproduces the tile rectangles (`x1, y1, x2, y2`, row-major order, rows outer) of SAHI and supervision exactly, selected by `semantics`. Image shapes and tile sizes are `(height, width)` in the FastPiPo API.

### SAHI `[verified from sahi 0.14.1: slicing.py]`

- Overlap in pixels is `int(ratio * tile_size)` per axis (height ratio with tile height, width ratio with tile width). Default ratio 0.2. SAHI rejects ratios >= 1.0.
- Loop: for each row, `y_max = y_min + slice_height`; for each column, `x_max = x_min + slice_width`. If either exceeds the image, both ends are clamped to the image and `x_min`, `y_min` become `max(0, end - size)`. The next column starts at `x_max - x_overlap`, the next row at `y_max - y_overlap`. The loops stop once `x_max` / `y_max` reach the image size. FastPiPo ports the loop literally, including the in-loop update of `y_min`.
- A tile larger than the image gives one tile `[0, 0, W, H]`. When only one axis is smaller, that axis has one clamped span.
- `tile_size=None` selects `get_auto_slice_params`: `factor` is the smallest `n` with `2**n >= H * W`, minus one. `factor <= 18` is low (one tile, overlap equal to the tile size), `18 <= factor < 21` medium (slide 1, ratio 0.8), `21 <= factor < 24` high (slide 2, ratio 0.4), otherwise ultra-high (slide 4, ratio 0.4). The first branch condition overlaps the second at 18 (low wins); 21 belongs to high. Vertical images split `(row, col) = (slide, 2 * slide)`, horizontal `(2 * slide, slide)`, square `(slide, slide)`; `slice_height = H // col`, `slice_width = W // row`. The overlap arguments are ignored in this mode.

### supervision `[verified from supervision 0.32.3: detection/tools/inference_slicer.py, utils/image.py]`

- `InferenceSlicer._generate_offset` takes `(width, height)` tuples; FastPiPo takes `(height, width)` and swaps inside `tile_grid`. Overlap is in pixels, default 100 (as `InferenceSlicer`), and must be >= 0 and smaller than the tile size on both axes.
- Per axis: if `image <= tile`, the only start is 0. If `stride == tile` (zero overlap), starts are `0, tile, 2 * tile, ...` below the image size, and edge tiles are smaller (they do not move back). Otherwise starts are `range(0, image - tile, stride)` plus `image - tile` when it is not already the last start.
- Tiles are the product of the x and y starts with rows outer, with ends clipped to the image.
- `supervision.utils.image.crop_image` rounds and clips the box, then returns `image[y1:y2, x1:x2]` for NumPy input, which is a view. For integer in-bounds tiles it equals the slice `crop_tiles` returns.

### Crops

`fpp.crop_tiles` returns views (`image[y1:y2, x1:x2]` for HWC and 2-D images, `image[..., y1:y2, x1:x2]` for `layout="chw"`) and raises `ValueError` when the image's spatial shape differs from `tiles.image_shape`. It does not convert channels the way SAHI's `read_image_as_pil` does (CHW to HWC, grayscale or 1-channel to 3 channels, RGBA to RGB); "exact" means tile positions only (developer decision). Golden tests compare crops with `slice_image` and `crop_image` on 3-channel HWC uint8 input, where SAHI converts nothing. `Tiles.with_full_image()` appends `(0, 0, W, H)` last, the order `merge_tiles` expects for SAHI's full-image pass.

### FastPiPo restrictions (inputs the references accept or mishandle)

- `image_shape` must be exactly two positive integers. NumPy integers are accepted; `bool` and floats (even integer-valued) are not. A longer tuple raises so a CHW `image.shape` cannot be misread.
- Tile sizes must be positive integers (SAHI treats 0 as "not given"). Overlap ratios must be finite and in `[0, 1)`; negative ratios raise (SAHI would produce gaps).
- Automatic tile size on a very thin image (for example 1 × 2,097,153) gives SAHI a tile side of 0 and its loop never ends; `tile_grid` raises `ValueError` and asks for an explicit `tile_size`.
- `tile_size=None` raises with `semantics="supervision"` (automatic resolution is SAHI only). `overlap_px` must be a non-negative integer.
- `overlap_px` with `semantics="sahi"` and `overlap_ratio` with `semantics="supervision"` raise `ValueError` naming the correct parameter.
