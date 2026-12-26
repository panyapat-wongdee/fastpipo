# Merge semantics

FastPiPo reproduces three reference libraries exactly: SAHI (`semantics="sahi"`, default) and supervision (`semantics="supervision"`) for merging, and for soft-NMS and weighted box fusion supervision and ensemble-boxes 1.0.11 (`semantics="ensemble_boxes"`; since v0.5 also its rotated and quadrangle fusion, since v0.6 its 3D and 1D fusion, and supervision's oriented soft-NMS). This document lists the rules, as observed in their source code and checked by the golden tests in `tests/python/golden/`. The tests run against SAHI 0.18.0 (since v0.25) and supervision 0.34.2 (since v0.24) and, in the `golden-legacy` CI job, against SAHI 0.14.1 and 0.15.0 and supervision 0.32.3; where a release changed behavior both rules are implemented (see "Reference versions" below). Sections marked `[verified from ... 0.14.1]` or `0.32.3` describe the rule of that release, and the section "Reference versions" says what changed after it.

## Overview

The short version of the rules below (moved here from the README in v0.19).

`semantics="sahi"` (default) and `semantics="supervision"` select which library's behavior is
reproduced. They differ, on purpose:

| | `"sahi"` | `"supervision"` |
| --- | --- | --- |
| Metric | in the input dtype (float32 stays float32) | in float64, rounded to float32 |
| NMS match | `metric >= threshold` | `metric > threshold` |
| Greedy NMM | every member merges; score is the maximum (`"sahi_0_15"`: a member that no longer matches the grown box is dropped) | every member merges; score is the area-weighted mean |
| Transitive NMM | `fpp.nmm` | not available |
| Threshold (drop-in classes and `fpp.sahi.*`) | any finite value | must be in [0, 1] |
| Threshold (`fpp.*`, `merge_tiles`) | in [0, 1] | in [0, 1] |

Ties between equal scores follow SAHI's rule (then x1, y1, x2, y2, input index) in both modes;
supervision itself orders them with an unstable sort, so results agree with supervision when scores
are distinct. Inverted boxes count as zero area. The full rules are in
the sections below.

**Precision.** SAHI decides which boxes match in float32 (the array its postprocess builds), then
grows merged boxes, re-checks members (until 0.15.0) and picks scores and classes from the float64 values stored in
each `ObjectPrediction`. FastPiPo does the same: its SAHI classes pass those float64 values to the
core for phase 2, and `merge_tiles(semantics="sahi")` shifts tiles in float64 as SAHI does and returns
float64 boxes and scores. The results are bit-identical to SAHI's, including the rare member whose
overlap with the grown box is within a float32 rounding of the threshold. Functions that receive only
SAHI's float32 `(N, 6)` array (`fpp.sahi.greedy_nmm/nmm/nms`) compute from those float32 values, so
their merged boxes can differ from SAHI's by float32 rounding of the coordinates (at most a few
1e-5 px on 4,000 px images); keepers, members, classes and scores are still identical. The one place where SAHI
itself is not deterministic across backends remains: on float32 input its numpy and numba backends
can disagree on a pair within a few float32 units of the threshold; FastPiPo follows the numpy
backend there ("Metrics" below).

SAHI changed its merge rule twice, so `semantics=` names three of them. NMS is the same under the three.

| | `"sahi"` (default) | `"sahi_0_15"` | `"sahi_0_14_1"` |
| --- | --- | --- | --- |
| SAHI | 0.16.0 to 0.18.0 | 0.14.2 to 0.15.0 | 0.14.1 |
| Greedy NMM: re-check of each member against the grown box | no | yes | yes |
| NMM: re-check of each member against the grown box | no | no | yes |
| NMM: boxes with equal scores | the one that sorts first claims the others | only exact duplicates are claimed | only exact duplicates are claimed |

`FastGreedyNMMPostprocess` and `FastNMMPostprocess` follow the installed SAHI (`fastpipo.sahi.installed_semantics()`);
their `semantics=` and `fastpipo.sahi.register(semantics=...)` force one rule inside `get_sliced_prediction`.

### Reference versions in short

The goldens run on SAHI 0.18.0, supervision 0.34.2, torch 2.16.0, Ultralytics 8.4.259 and transformers 5.27.1, and in a
second CI job on the previous releases (SAHI 0.14.1 and 0.15.0, supervision 0.32.3, torch 2.11.0, Ultralytics 8.4.222, transformers
5.26.0). Where a release changed behavior, the native API defaults to the newest rule and keeps the older one:

| Reference change | Newest (default) | Older |
| --- | --- | --- |
| SAHI 0.16.0: greedy NMM merges every member, NMM merges tied scores | `semantics="sahi"` | `semantics="sahi_0_15"` |
| SAHI 0.14.2: NMM merges every member | `semantics="sahi"`, `"sahi_0_15"` | `semantics="sahi_0_14_1"` |
| supervision 0.33: soft-NMS selects again after every decay | `soft_nms(semantics="supervision")` | `semantics="supervision_0_32"` |
| Ultralytics 8.4.231: `max_det` is 1000 | `decode_yolo`, `decode_end2end`, `merge_tiles(semantics="ultralytics")` | `max_det=300` |

`fastpipo.supervision` reads the installed supervision and uses its rule (with tied scores supervision's own order is unstable, so a result can differ there), and takes `overlap_on=` (and `overlap_metric=` on
`with_soft_nms`) from supervision 0.33. The mask IoU union (supervision 0.33) and the bilinear source index (torch 2.15)
have no option; "Reference versions (v0.18)" below lists the differences.

## Reference versions (v0.18)

FastPiPo supports both rules where a reference changed behavior. The native API (`fpp.*`, `merge_tiles`) takes the rule of the newest release as its default and keeps the older one behind an explicit option; it never reads the installed library. The drop-ins (`fastpipo.sahi`, `fastpipo.supervision`) follow the installed version, so their result equals what the installed library returns.

| Reference | Change | Newest rule (default) | Older rule |
| --- | --- | --- | --- |
| SAHI 0.16.0 | `GreedyNMMPostprocess` merges every listed member; NMM boxes with equal scores claim each other | `semantics="sahi"` in `fpp.greedy_nmm`, `fpp.nmm`, `merge_tiles` and `fpp.sahi.*` | `semantics="sahi_0_15"` (SAHI 0.14.2 to 0.15.0) |
| SAHI 0.14.2 (PR #1524) | `NMMPostprocess` merges every listed member | `semantics="sahi"` and `"sahi_0_15"` | `semantics="sahi_0_14_1"` (SAHI 0.14.1) |
| supervision 0.33.0 | soft-NMS selects the highest current score again after every decay | `soft_nms(semantics="supervision")`, `merge_tiles(method="soft_nms")` | `semantics="supervision_0_32"` |
| supervision 0.33.0 | mask IoU union is exact: `a + (b - inter)` | the only rule (see "Pairwise mask overlap") | 0.32.3 rounded `a + b` in float32 above `2**24` pixels; the goldens compare within `rtol=1e-6` on 0.32.3 |
| torch 2.15.0 | bilinear source index `scale * (j + 0.5) - 0.5` has two roundings | the only rule (see "The bilinear kernel") | torch 2.12 to 2.14 fused them; the goldens compare within a bound |
| Ultralytics 8.4.231 | `max_det` defaults to 1000 (`PREDICT_MAX_DET`) | `decode_yolo`, `decode_end2end`, `merge_tiles(semantics="ultralytics")` | `max_det=300` (8.4.222) |

- **Drop-in version rule.** `fastpipo.supervision` reads the installed supervision once (`importlib.metadata`, the leading integers of the version string, so `0.33.0rc1` is `0.33.0`) and uses the 0.33 rule from `0.33.0` on. `with_nms`, `with_nmm` and `with_soft_nms` take `overlap_on=` (`None`, `"box"`, `"mask"`) and `with_soft_nms` also `overlap_metric=`; on 0.32.3 passing them raises the `TypeError` of supervision, because the call is handed to supervision's own method. A given `overlap_on` is computed by FastPiPo only when it names the geometry FastPiPo decides on anyway (masks when present, else the boxes); any other value is handed to supervision. The array functions (`box_soft_non_max_suppression`, `oriented_box_soft_non_max_suppression`, `box_weighted_box_fusion`) return what the installed version's function returns and never call a function that 0.33 deprecates; where they hand a call to supervision (infinite values, unusual input) they use the private kernel of 0.33 (`overlap.nms._box_soft_non_max_suppression`, `overlap._fusion._box_weighted_box_fusion`) or the public function of 0.32.3, so no `SupervisionWarnings` comes from FastPiPo. For supervision 0.36, which is not released, see "SAHI 0.18.0, Ultralytics 8.4.259 and supervision 0.36 (v0.25)" below.
- **SAHI.** `installed_semantics()` reads the rule from SAHI's code, not its version string: `NMMPostprocess._recheck_match` exists in 0.14.2 to 0.15.0 only (`False`: `"sahi_0_15"`), and without it a `sahi.postprocess.combine` that imports `has_match` is 0.14.1 and one that does not is 0.16.0. FastPiPo 0.23.0 and older took the missing attribute for 0.14.1, so their NMM and greedy NMM drop-ins do not equal SAHI 0.16.0.
- **Ultralytics CUDA batched NMS.** 8.4.231 runs one `torchvision.ops.nms` call for a whole batch on CUDA (float64 boxes with a per-image offset). FastPiPo follows the per-image CPU loop and the goldens run on CPU only; on GPU a pair at the threshold can fall on either side.
- **Test environments.** The new pins are `requirements-test.txt` and `requirements-ml.txt`; the legacy pins are `requirements-legacy.txt`. `tests/python/golden/versions.py` tells a golden which rule the installed library has.

### SAHI 0.18.0, Ultralytics 8.4.259 and supervision 0.36 (v0.25)

v0.25 moved the main pins to SAHI 0.18.0 and Ultralytics 8.4.259 (diffs of SAHI 0.16.0 to 0.18.0 read on 26 Dec 2026). No
result changes:

- SAHI's merge rule and its NumPy and numba kernels are those of 0.16.0. The torchvision backend can follow the model's
  device.
- SAHI 0.18.0 reads `match_metric` in any case and with surrounding spaces, and raises `ValueError` for anything but IOU and IOS.
  Until then every string but `"IOU"`, `"iou"` too, meant IoS. The drop-in classes read it as 0.18.0 does, on every SAHI, and
  raise in the constructor.
- A SAHI 0.18.0 `BoundingBox` refuses inverted, NaN and infinite coordinates, so such boxes no longer reach the drop-in.

supervision 0.33 and 0.34 announce what 0.36.0 removes: the public array functions of `detection.overlap.nms` and 27 old
import paths, and a `ValueError` for NaN confidences (`fastpipo.supervision` raises it already). The array functions of
`fastpipo.supervision` stay: they belong to FastPiPo's API. `tests/python/golden/supervision_036.py` takes all of it out of the
installed supervision, and the adapter's goldens pass on the rest. If 0.36 also renames the private kernels
(`_box_soft_non_max_suppression`, ...), only the array functions are affected, with an `ImportError` that names the kernel;
the `Detections` functions do not use them.

### SAHI 0.16.0 and the newest other references (v0.24)

v0.24 moved the main pins to SAHI 0.16.0, supervision 0.34.2, torch 2.16.0, Ultralytics 8.4.254 and transformers 5.27.1
(diffs read on 23 Dec 2026). Only SAHI changes results:

- `postprocess/combine.py`: `_apply_merge` merges every listed member; the re-check (`has_match`) and the attribute
  `_recheck_match` are gone. This changes greedy NMM, which re-checked in every earlier release.
- `postprocess/_numpy_backend.py`: `dominates` compares coordinates the other way round, so among equal scores box i
  claims box j when j sorts after i. Before, the comparison was inverted, and with claims made in sorted order only exact
  duplicates were left. `nmm_match_all` (threshold <= 0) now gives every other box to the top one.
- `calculate_bbox_iou` and `calculate_bbox_ios` return 0 for a zero denominator. No merge reads them any more.
- supervision 0.34.2 adds an opt-in `float64_overlap`; Ultralytics 8.4.254 processes NMS in blocks; transformers 5.27.1
  does not touch the post-processing FastPiPo reproduces. The goldens pass on them, and on torch 2.16.0, unchanged.

### SAHI 0.15.0 and supervision 0.34.1 (v0.23)

v0.23 moved the main pins from SAHI 0.14.2 and supervision 0.33.1 to these releases. Their diffs (read on 22 Dec 2026)
change nothing FastPiPo reproduces, so no rule and no option was added:

- SAHI `postprocess/combine.py`: `_batched_apply` groups categories with a stable `argsort` (the same categories and
  members in the same order as `np.unique` and `np.where`), N = 1 returns early, and `_apply_merge` no longer writes the
  grown keeper back into the list. A keeper is never a member of another group, so the write-back was never read.
- SAHI `postprocess/backends.py`: with `auto` where torchvision is chosen, greedy NMM and IOS NMS on fewer than 1,024
  boxes run on numba. The benchmarks select numba explicitly; their "vs auto" numbers were measured on 0.14.2.
- SAHI `get_slice_bboxes` rejects a negative overlap ratio, as `tile_grid` already did.
- supervision `detection/overlap/nms.py`: box NMS and greedy NMM process rows in blocks, and mask merging gains packed
  and cropped paths; keeper choice, member order and thresholds are those of 0.33.1. The private kernels the drop-in
  hands unusual input to are unchanged.
- supervision `InferenceSlicer` runs the remaining slices one at a time once it sees oriented boxes (a
  `SupervisionWarnings`); the merged result is the same.
- supervision warns that a `Detections` mask that is not `bool` is deprecated and will raise. `fastpipo.supervision`
  hands uint8 masks to supervision, so it warns, and will raise, exactly as supervision does.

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

- **Boxes can be lost in phase 2, until SAHI 0.15.0** `[verified with a real example]` Boxes A=[0,0,10,10] s=0.9, B=[0,0,20,10] s=0.8, C=[0,0,8,10] s=0.7, IoU thr 0.5: in phase 1, A absorbs B and C, but in phase 2, after merging B the box becomes [0,0,20,10], whose IoU with C is only 0.4, so C is dropped and one box remains. `"sahi_0_15"` and `"sahi_0_14_1"` reproduce this. SAHI 0.16.0 merges C.
- (Until 0.15.0) Phase 2 checks in float64 while phase 1 uses float32, so pairs whose metric is very close to the threshold may be decided differently between the two phases.
- (Until 0.15.0) Phase 2 uses IoU/IoS formulas without a zero-denominator guard, so zero-area boxes yield NaN (NaN >= thr is false, so they are dropped).
- threshold <= 0 has a separate shortcut (every pair counts as a match); FastPiPo replicates it (see the NMM section below).
- When model confidence is below 0.1, SAHI switches to NMS/IOU on its own unless `force_postprocess_type` is set. The adapter must respect this behavior.
- SAHI forces NMS for Ultralytics OBB results (no NMM on OBB).

### Differences between SAHI and supervision `[verified from supervision 0.32.3: detection/utils/iou_and_nms.py, detection/core.py]`

| Aspect | SAHI (`semantics="sahi"`) | supervision (`semantics="supervision"`) |
| --- | --- | --- |
| Order on equal scores | x1, y1, x2, y2 ascending (deterministic) | Unstable `argsort`; result depends on NumPy's implementation |
| Match condition | `>= thr` (NMS, NMM, greedy NMM) | NMM: `>= thr` and greater than 0. NMS: strictly `> thr` |
| Metric precision | float32 (numpy backend), float64 (numba dense path) | Computed in float64, rounded to float32 (`box_iou_batch`); NMM compares in float32, NMS compares the float32 value with the float64 threshold |
| Re-check against grown box | Until 0.15.0 (phase 2); no since 0.16.0 | No; merges the whole group from original boxes |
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
- Phase 2, per keeper in insertion order, starting from B = box_k: for each member j, the class becomes the higher-score class (on a tie, j's class), B becomes the union, and the score becomes the max. `"sahi_0_15"` and `"sahi_0_14_1"` first re-check metric(B, box_j) >= thr against the grown box and **drop j entirely** when it does not match.
- The class is SAHI's whole `Category` (`get_merged_category`), so the id and the name of a merged row both come from the prediction picked by that rule, on the float64 scores. `FastGreedyNMMPostprocess` and `FastNMMPostprocess` do the same (since v0.24): an id that float32 cannot hold stays exact, and of two names for one id the picked prediction's is kept. The groups themselves are formed on the float32 class column, as in SAHI.
- The A/B/C case must reproduce: A=[0,0,10,10] 0.9, B=[0,0,20,10] 0.8, C=[0,0,8,10] 0.7, IoU 0.5 yields one box (C is merged by `"sahi"` and dropped by the older rules).
- The re-check of the older rules is in float64 and has no zero-denominator guard (zero-area boxes give NaN and are dropped).
- SAHI's phase 1 uses the float32 postprocess array; its phase 2 (the re-check of the older rules, union, max score, class of the strictly higher score) uses the float64 coordinates and scores of each `ObjectPrediction`. FastPiPo passes those float64 values to the core as `Phase2Input` (`merge_tiles(semantics="sahi")`: float64 clamp and shift, float32 rounding for phase 1; `Fast*Postprocess`: `bbox.to_xyxy()` and `score.value`), and returns float64 boxes and scores. Results are bit-identical; golden tests compare with `array_equal` and no near-threshold exemption for phase 2 (`tests/python/golden/test_phase2_float64.py` pins a case where float32 phase 2 would drop a member that SAHI merges).
- Threshold ≤ 0 for NMM follows SAHI's `nmm_match_all` shortcut: the top box of a bucket claims every other box. Under the older rules the shortcut differs from the general loop: the top box claims all lower scores and its own exact duplicates, and the other boxes with the top score stay keepers without members, even when they duplicate each other. Greedy NMM and NMS give the same result either way.
- A positive threshold that rounds to 0 in float32 (below about 1.4e-45) matches every pair on float32 input, as SAHI's numpy backend does; the grid is not used then.
- threshold ≤ 0 is a SAHI special case. Either replicate it or reject it, and document the choice.

## `semantics="sahi"` NMS

- Same buckets and rank order as greedy NMM. For each unsuppressed box in rank order, keep it and suppress every later box with metric >= thr.
- Output order: `batched_nms` re-sorts all keepers by score descending with a stable sort over (class ascending, rank). Class-agnostic `nms` returns rank order. Since v0.10 `semantics="supervision"` uses the same order (see "API conventions").
- threshold <= 0 keeps only the first box of each bucket (SAHI's `nms_match_all`; the general loop gives the same).
- torchvision `nms` / `batched_nms` give the same keep set except at the threshold: torchvision suppresses when IoU > thr, SAHI and FastPiPo when IoU >= thr. Two boxes whose IoU equals the threshold exactly (for example `[0, 0, 10, 10]` and `[0, 0, 10, 5]` at 0.5) are both kept by torchvision and one is kept here. `tests/python/golden/test_nms_torchvision.py` compares the keep sets on synthetic datasets after removing pairs within 1e-6 of the threshold, and pins the tie case.

## `semantics="sahi"` NMM (transitive)

- Phase 1, per bucket, boxes in rank order. A box not yet assigned becomes a keeper; an assigned box extends its keeper's group. The current box c claims every unassigned box j with metric(c, j) >= thr that c dominates: score_j < score_c, or an equal score and coordinates (x1, y1, x2, y2) that are not smaller, which is every j after c in rank order. Under the older rules an equal score is claimed only by an exact duplicate (same four coordinates).
- Members of a group are listed in claim order: for each processed box in rank order, its newly claimed boxes in ascending input index order (`np.where` order; the CSR sparse path gives the same order).
- Phase 2 merges every member, as greedy NMM does. Under `"sahi_0_14_1"` each member is re-checked against the grown keeper box and dropped on no match, so members that joined only through another member can be lost. SAHI PR #1524 (released in 0.14.2 on 4 Dec 2026) removed that for NMM, and 0.16.0 for greedy NMM too.
- The golden reference is the installed SAHI. The older rules run in the `golden-legacy` job: SAHI 0.14.1 as it is and with `has_match` patched to always match (the rule of PR #1524), then SAHI 0.15.0 with `_recheck_match` set to the rule under test (`references.sahi_post_rule`).
- Claim order is by input index, and phase 2 depends on it, so the final boxes of NMM depend on input order. Only the phase 1 group sets are order independent (property tests check exactly that).
- The numba NMM backend computes the metric in float64 and then rounds the matrix to float32.

## `semantics="supervision"` (verified on supervision 0.32.3)

- Metric: computed in float64 from the input values, rounded to float32. Areas are `(x2 - x1) * (y2 - y1)` without clamping; the metric is 0 where the denominator is <= 0.
- Threshold must be in `[0, 1]`, otherwise `ValueError`.
- NMS: suppress later boxes of the same class with `float64(m32) > thr` (strictly greater). supervision returns a boolean mask in input order. `fpp.nms` returns the kept rows in the `nms` order (see "API conventions"); `fastpipo.supervision.with_nms` restores input order.
- Greedy NMM (supervision calls it NMM): the highest-scoring remaining box takes every remaining box of its bucket with `m32 >= float32(thr)` and `m32 > 0`. No chaining and no re-check against the grown box: the whole group merges from original boxes. Group order: highest score first, members by descending score.
- Merge: box is the union (dtype `promote_types(input, float32)`); score is `dot(areas, scores) / sum(areas)` in float64 cast to float32, or the keeper's score when the total area is <= 0; class, tracker id and data come from the keeper (the first maximum score). Singleton groups are returned unchanged.
- Output order: classes in `np.unique` order (or one bucket when class-agnostic), groups in creation order.
- supervision has no transitive NMM.
- Native Inference oriented boxes (`data["native_obb"]`, supervision 0.33 and later): supervision keeps the highest-confidence row of such a group unchanged instead of merging it, and raises `ValueError` when a group mixes native and ordinary rows, has no `heading` column or gives one class two heading values. `fastpipo.supervision.with_nmm` hands detections with any native row to supervision (since v0.24). The native API takes arrays, has no such flag and merges the corners.
- Known differences from supervision, besides the order of tied scores:
  - Inverted boxes: FastPiPo clamps every area at 0, in the matching metric and in the weighted score. supervision does not clamp (a doubly inverted box has a positive area there).
  - Rounding of the merged score: supervision adds areas and scores with NumPy (`np.dot`, `sum`), the core adds them one by one in float64. When all boxes of a group have exactly the same area and that area is not a round number, the mean can fall on the midpoint of two float32 values, and the float32 confidence can then differ by one unit in the last place. Measured on random groups of 2 to 12 boxes: up to 3% of the groups with equal areas (most often pairs), none of 85,000 with different areas, none of 85,000 with whole-number coordinates.
  - Non-finite confidences: `with_nms` and `with_nmm` raise `ValueError` for NaN and inf. supervision 0.34 accepts both, NaN with a deprecation warning that announces a `ValueError` from 0.36.0.
- A group of `(N, 4)` boxes whose total area is 0 cannot occur (with masks or corners it can, see their sections): members need a positive metric, so every member has positive area. The `total area <= 0` fallback in supervision is therefore unreachable here.
- Tiled input (`merge_tiles`, verified on `InferenceSlicer` 0.32.3): each slice's boxes are moved with `xyxy + offset` under NumPy promotion (float32 boxes with integer offsets become float64), slices are concatenated in offset order, and nothing is clamped or filtered. `merge_tiles(semantics="supervision")` does the same and rejects `image_shape`.
- Dense masks in a `np.ma.MaskedArray`: supervision counts the hidden pixels as background. The adapter hands such detections to supervision (since v0.25).
- supervision orders equal scores with an unstable `argsort`. FastPiPo uses the SAHI tie rule instead, so golden tests use distinct scores per bucket.

## `semantics="supervision"` on OBB (verified on supervision 0.32.3)

`(N, 4, 2)` corner arrays are supported by `nms` and `greedy_nmm` with `semantics="supervision"` (the default for that shape). Corners are `(x0, y0, ..., x3, y3)` in either winding order. They must form convex quadrilaterals; supervision calls other shapes undefined, and FastPiPo does not check convexity. `semantics="sahi"` raises `ValueError` (SAHI has no oriented-box geometry: it merges the axis-aligned envelopes, which the SAHI adapter already reproduces). `nmm` raises, because supervision has no transitive NMM. The flat `(N, 8)` layout is not accepted: use `corners.reshape(-1, 4, 2)`.

### Overlap (`oriented_box_iou_batch`)

- Candidate pairs have strictly overlapping envelopes, `min(x2) > max(x1)` and `min(y2) > max(y1)`. Other pairs have overlap 0.
- Each polygon is translated to its envelope minimum (in the input dtype) and cast to float32. A pair is rebased to the smaller of the two origins: the offset is computed in the input dtype, cast to float32 and added in float32.
- The polygons are clipped by Sutherland-Hodgman in float64. The subject is clipped by the edges of the clip polygon. The orientation sign comes from the clip's signed area, a point is inside when `sign * cross >= 0`, and a crossing is `prev + (cross(edge, start - prev) / cross(edge, dir)) * dir`. Consecutive duplicate points and a closing duplicate are removed. The area follows `cv2.contourArea` term by term (`prev.x * y - prev.y * x` from the last point, summed left to right, times 0.5).
- Box areas are the shoelace formula in float64 after translating to the first corner.
- Metric: IoU `inter / (area_a + area_b - inter)`, IoS `inter / min(area_a, area_b)`. It is 0 unless `inter > 0` and the denominator is > 0. It stays in float64 (supervision's HBB path rounds to float32; the OBB path does not) and is clipped to `[0, 1]`.
- **Clipping is not bit-symmetric, so the operand order is part of the rule.** NMS: in score-sorted order the lower position is the subject and the higher position is the clip. Greedy NMM: the remaining boxes are subjects and the keeper is the clip. FastPiPo uses the same order in each case. The multiply and add of a crossing are separate operations: the build sets `-ffp-contract=off`, since fused multiply-adds would change the bits on aarch64.

### NMS and greedy NMM

- Threshold in `[0, 1]`. NMS suppresses later boxes of the same class with `overlap > thr` (strict). Greedy NMM takes every remaining box of the bucket with `overlap >= thr` and `overlap > 0`. There is no re-check against the grown box. Output order: `nms` rows follow the `nms` order of "API conventions" (supervision's mask is in input order; `with_nms` restores it), greedy NMM lists groups in creation order per class in `np.unique` order.
- Merge of a group with more than one member (`_merge_detection_group`, `_merge_obb_corners`): the winner is the keeper (class comes from it). The score is `float32(dot(areas, confidences) / sum(areas))`, with float64 areas `w * h` of the weight boxes (`weight_boxes=`, the corner envelopes by default), or the keeper's score when the total is <= 0. The corners are the winner-angle projection: translate all corners by the winner's first corner, take `angle = arctan2(e_y, e_x)` of its first edge, rotate into that frame, take the bounding rectangle, rotate back, add the origin and cast to the input dtype. `xyxy` of the merged row is the min/max of the merged corners. A singleton group is returned unchanged (`xyxy` is its weight box).
- **The corner merge, the envelope and the score run in NumPy** (`python/fastpipo/_obb.py`), with the same products and shapes per multi-member group as supervision. `np.arctan2` differs from libm `atan2`, and a small `@` matmul differs from `a*c + b*d`, in the last bits (measured on NumPy 2.5.4), so a C++ port would not be bit-exact across NumPy builds. The core returns only the groups. Since v0.24 groups of equal size are merged in one call; every row of a group starts on 16 bytes, because OpenBLAS's generic x86 kernel (CPUs it does not know) adds a dot product in another order otherwise.
- **Score dtype**: a merged group has a float32 score; a singleton, and a group whose weight boxes have a total area <= 0, keeps the keeper's score in the input dtype. The output is float32 when every group has a weighted score and the promotion of float32 with the input dtype otherwise (what `Detections.merge` gives). `nms` returns the input dtype. This holds for OBB `greedy_nmm` and `merge_tiles`; `merge_tiles` takes the dtype of the scores it was given, not the promoted dtype of the shifted corners.
- The weight boxes are the corner envelopes for Ultralytics OBB models, where `xyxy` is the min/max of `xyxyxyxy`.

### Differences from supervision

- **Tie order**: equal scores in one bucket are ordered by the SAHI tie rule (envelope x1, y1, x2, y2, then input index), where supervision's `argsort` is unstable. Golden tests use distinct scores per bucket.
- **Integer corners**: FastPiPo converts them to float32. supervision computes with exact object arithmetic.
- The grid index works on envelopes and returns a superset of the strictly overlapping pairs; the area-ratio filter of the HBB path is off for OBB.

## Adapter behavior to preserve

- SAHI switches to NMS/IoU when model confidence < 0.1 unless `force_postprocess_type` is set.
- SAHI forces NMS for Ultralytics OBB results.
- The SAHI adapter builds ObjectPrediction only for output boxes, never pair-by-pair like `_apply_merge`.
- The installed SAHI decides the merge rule (`installed_semantics()`), so the drop-in's result changes when SAHI is upgraded across 0.14.2 or 0.16.0, as SAHI's own does.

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

- **Near-threshold cases:** SAHI's own numpy (float32) and numba (float64) backends can decide a pair within a few float32 units of the threshold differently. The main golden datasets drop such pairs (`benchmarks/harness/references.py`, `drop_ambiguous`); boundary tests keep exact ties on purpose.
- **Cover both SAHI regimes:** N < 2,000 (dense) and N ≥ 2,000 (sparse), since they use different code paths.
- Special-rule test cases: the A/B/C example above (box lost in phase 2 until 0.15.0), multiple equal scores, exact duplicate boxes, threshold = 0 and 1.

### Property tests and sanitizers

- Random boxes, extreme overlaps, zero-size boxes, empty input, NaN, inverted boxes
- Properties: NMS output is a subset of the input, greedy NMM groups do not overlap, results do not depend on input order (after sorting with the tie-breaking rule)
- Run with ASan/UBSan in CI

## Input validation of the native API (v0.9)

- `fpp.*`, `merge_tiles`, `ImageMeta` / `BatchMeta`, `Normalize.per_image`, `Letterbox`, `Preprocessor` and `Tiles` apply these rules; the drop-ins in `fastpipo.sahi`, `fastpipo.supervision` and `fastpipo.ensemble_boxes` keep the reference library's handling.
- Boxes and scores are integer, unsigned or float arrays, or lists of numbers. Complex, bool, string and object arrays raise `TypeError`. Since v0.24 this also holds for the logits of `classify` and `semantic_masks`, the arrays of `masks_from_prototypes`, `paste_masks` and `resize_masks`, and `weight_boxes`; `resize_masks(masks)` and `paste_masks(masks)` also take bool, because a binary mask is a valid map.
- An array in the other byte order (big-endian files) is used in its own precision: `>f8` is float64, not a dtype to convert to float32 (since v0.24).
- An empty list or a `(0,)` array is N = 0 and gives the same result as an `(0, 4)` input.
- Boolean options (`class_agnostic`, `allows_overflow`, `clip`, `square`, `center`, `scaleup`, `gray_to_3ch`, `per_channel`, `has_full_image`) accept `bool` and `np.bool_` only; `"no"`, `1` or `None` raise `TypeError`.
- NaN or inf in boxes or scores raises `ValueError`. The C++ core repeats the checks it depends on (finite scores where it sorts, threshold ranges, permutations, indices) and throws `std::invalid_argument`.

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
- Tile sizes must be positive integers (SAHI treats 0 as "not given"). Overlap ratios must be finite and in `[0, 1)`; negative ratios raise (SAHI 0.14 produced gaps; SAHI raises too since 0.15.0).
- Automatic tile size on a very thin image (for example 1 × 2,097,153) gives SAHI a tile side of 0 and its loop never ends; `tile_grid` raises `ValueError` and asks for an explicit `tile_size`.
- `tile_size=None` raises with `semantics="supervision"` (automatic resolution is SAHI only). `overlap_px` must be a non-negative integer.
- `overlap_px` with `semantics="sahi"` and `overlap_ratio` with `semantics="supervision"` raise `ValueError` naming the correct parameter.

## v0.4 reference rules (soft-NMS and weighted box fusion)

FastPiPo v0.4 reproduces supervision 0.32.3 (`semantics="supervision"`) and ensemble-boxes 1.0.11 (`semantics="ensemble_boxes"`, the module `fastpipo.ensemble_boxes`) on HBB. The facts below come from the installed sources and from `tests/python/reference/probes_v0_4.py` (results in `4feadc5:benchmarks/results/v0.4_step0/`, every probe passes on NumPy 2.5.4 and 1.26.4). Operation sequences are listed in the reference's own order, because the rounding follows it. Implement from this section, not from a guess.

### Where NumPy stays in charge

- **`np.exp` is not libm `exp`** (differs on 4.7% of float64 and 39% of float32 inputs on AVX-512, measured). Every `exp` runs in NumPy, on an array of the reference's dtype. Probe `exp`: for float32 and float64, `np.exp` of a slice (length 1 to 4096, offsets 0 to 63, fresh copy or view) equals the same elements of one `np.exp` of the whole array. A pair weight can therefore be computed in one vectorized call instead of per selection step.
- **NEP 50 differs between NumPy 1.26 and 2.x** (probe `nep50`). `float32_array /= np.float64(c)` computes `float32(float64(a) / c)` on NumPy 2.x and `float32(a) / float32(c)` on 1.26.4; the two differ on 445,013 of 1,000,000 values. `float32_array += float64_array` computes in float64 and rounds on both. Scalar arithmetic differs too: `np.float32(x) * 3` is float32 on 2.x and float64 on 1.26. The core takes the division rule as a flag measured at import (`division_rule()`), and every score expression that mixes NumPy scalars runs in Python with the same NumPy calls as the reference.
- **Pairwise sums.** `.sum()` of a 1-D float64 array uses NumPy's pairwise scheme (fewer than 8 elements: left to right; up to 128: eight accumulators `r[0..7]`, combined as `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`, then the tail left to right; above 128: split at `n/2` rounded down to a multiple of 8). `.sum(axis=0)` of a C-contiguous `(k, 4)` array adds row by row. Both were reproduced bit for bit (probes `sum_order`, `ensemble_arithmetic`).

### supervision soft-NMS (`semantics="supervision"` from 0.33.0, `semantics="supervision_0_32"` for 0.32.3)

The rule below is supervision 0.32.3 (`semantics="supervision_0_32"`). From supervision 0.33.0 (`semantics="supervision"`, the default; `detection/overlap/nms.py` is identical in 0.33.0 and 0.33.1) `_soft_nms_decay_from_iou_matrix` selects again after every decay: starting from the rows sorted as below, repeat `rows - 1` times: take `max_idx = argmax(work_scores)` (the first maximum in sorted order), mark it selected (`work_scores[max_idx] = -inf`), and for every row not yet selected with the same category and `ious[max_idx] > 0` (and a finite score) set `decayed = decayed * exp(-(ious ** 2) / sigma)` and `work_scores = decayed`. The overlap matrix keeps its dtype (float32 for boxes, float64 for oriented boxes and masks), so `-(iou ** 2) / sigma` and `exp` run in that dtype and the product is taken in the score dtype. The score dtype is the same as in 0.32.3 (below). C++ selects with a lazy max-heap on `(current score, sorted position)` and multiplies in double rounded to the score dtype (`sv_reselect`); every `exp` is computed in NumPy on the pair values. A tie of current scores goes to the lower sorted position. Applies to boxes, oriented boxes and masks, to `merge_tiles(method="soft_nms")` and to the drop-ins.

- `sigma > 0`, else `ValueError("Value of `sigma` must be greater than 0, {sigma} given.")`.
- Order: `sort_index = flip(argsort(scores))` (unstable; FastPiPo uses its tie rule).
- IoU or IoS in float64, rounded to **float32** (`box_iou_batch`). Closed form on the sorted boxes, no re-sort: `S_j = sum over same-category i < j of iou[i, j]**2`, a float32 sum that adds the rows `i = 0, 1, ...` in order (probe `sum_order`: equal to the sequential row sum for 8 to 3,000 boxes), then `decayed = scores * exp(-S / sigma)` where `-S / sigma` stays float32 and `exp` is float32.
- Score dtype: `result_type(boxes, scores, float64)` without categories, else `result_type(boxes, scores, categories)`. The decayed scores return in input order. Nothing is dropped; `with_soft_nms(score_threshold=t)` drops scores `<= t`.

### supervision WBF (`semantics="supervision"`)

Probe `supervision_fusion`: a loop of plain float64 scalar operations reproduces `_fuse_single_class_boxes` on 4,000 random problems, including score ties and all-zero scores.

- Visit order: `argsort(-score, kind="stable")` (input order on ties, also when every score is 0).
- Overlap `_box_overlap_float64`: `inter = max(0, min(x2) - max(x1)) * max(0, min(y2) - max(y1))`, IoU `inter / (area_f + area_b - inter)` with `area = (x2 - x1) * (y2 - y1)`, 0 where the denominator is not positive. The best cluster is the first argmax; the box joins it only when `overlap > thr`.
- New cluster: fused box and origin are the box; `exponent = frexp(score)[1]` (0 for a score of 0).
- Each member (also the first): `weight = ldexp(score, -exponent)`, `weight_sum += weight`, `size += 1`, `offset = box - origin`, `weighted_offset_sum += weight * offset`, `offset_sum += offset`. From the second member on: `mean_offset = weighted_offset_sum / weight_sum` when `weight_sum > 0`, else `offset_sum / size`; `fused = origin + mean_offset`.
- Mean score `ldexp(weight_sum / size, exponent)`, times `min(size, num_models) / num_models` when set (NumPy: `minimum` then `/`, then `*`).
- **Exact path:** when `max(|coordinate|) > float64_max / (2 * n)` or `smallest positive score <= 2 * float64_tiny * max score`, every cluster accumulates `Fraction` totals (weight `Fraction(score)`, or 1 once a cluster's weight sum is 0) and divides before converting to float64. `fastpipo` implements this in Python (`_fusion_exact.py`).
- Output: classes in `np.unique` order, rows cast to `result_type(dtype, float32)` and stably sorted by descending score.

### supervision fusion (`Detections.with_fusion`, supervision 0.34, v0.25)

`fastpipo.supervision.with_fusion` returns the bits of `Detections.with_fusion`. Plain boxes follow "supervision WBF" above. The
options and the two other geometries change this:

- **Sources.** A cluster holds at most one row per source. The clusters that hold the row's source are left out before
  the best overlap is taken. `num_models` rescales the score as above.
- **`source_weights`.** `factor = weight / max(weights)` of the row's source multiplies its weight in the fused geometry
  (1 in a cluster whose scores are all 0). The fused score is `sum(score * (factor / sum(factors)))` over the members in input
  order, without the `num_models` rescale. Equal weights are no weights.
- **`box_weights="uniform"`.** Each member has the weight 1 (times its factor) in the fused geometry; the score is unchanged.
- **`can_seed`.** A row that joins nothing and may not seed is in no cluster and in no group.
- **Oriented boxes.** The overlap is `oriented_box_iou_batch(fused, box)`, the fused polygon first. A cluster has the frame of its
  first member: origin at corner 0, x axis along the edge from corner 0 to corner 1 (`arctan2`, then `cos` and `sin`). Each
  member's corners are turned into the frame; the fused box is the weighted mean of the lowest and of the highest x and y,
  turned back. The two turns are NumPy products `(4, 2) @ (2, 2)`, and the BLAS decides their last bit: with fused
  multiply-add (OpenBLAS on Haswell and later) `fma(y, m1, x * m0)`, else `x * m0 + y * m1`. FastPiPo compares both with
  NumPy once per process and uses the one that agrees; when neither does, supervision computes the call. The fused corners are
  float64; `xyxy` is their envelope, and a cluster of one keeps its own.
- **Masks.** The overlap counts pixels against the current fused mask (float64, 0 without shared pixels). A member's vote is
  its score times the unscaled weight of its source, or 1 (times the weight) with `"uniform"`, or 1 in a cluster whose first score
  is 0. A pixel is kept when its votes are at least half of the total of all members; when no pixel is, the mask is that of
  the first member. The votes are exact integers in the reference. FastPiPo writes each as an odd integer times a power of
  two and counts in 64 bits, or in 128 when the class needs more. `xyxy` is the weighted mean of the members' boxes. A
  `CompactMask` stays compact: the crop of a fused mask is the union of its members' tight rectangles.
- **`overlap_on="box"` on masks** clusters by the boxes and joins the masks of a cluster.
- **The dtype** of `xyxy` and `confidence` depends on the release (0.34 counts the class ids, 0.37 will not), so the adapter
  sends the first row through supervision's own method and takes it from there, its warning included.

Computed by supervision, with the same result but not faster: integer or float16 boxes, scores or corners, `uint64` class ids,
masks that are not `bool`, `overlap_on="box"` on a `CompactMask`, subclasses of `Detections`, votes that need more than 126 bits
(scores that differ by a factor of about 10^20 or more), and boxes or scores near the limits of float64, where the reference changes
to exact fractions (plain boxes without options are the exception, see above). Goldens: `test_adapter_supervision_fusion.py`.

### ensemble-boxes input handling (WBF, NMW, experimental WBF)

- `weights=None` is all ones. A weight list of the wrong length prints a message and is replaced by ones. `exit()` is called on lists of unequal length and on an unknown `conf_type`; FastPiPo raises `ValueError` with the same text.
- WBF and NMW (`prefilter_boxes`), per model `t` and box `j`: skip `score < thr`; `label = int(labels[t][j])` (so 1.7 and 1.2 are label 1); coordinates through `float()`; swap x1/x2 and y1/y2 when inverted (`warnings.warn`); clamp each coordinate to [0, 1], in the order x1, x2, y1, y2 (a warning per clamp); skip `(x2 - x1) * (y2 - y1) == 0.0`. Row: `[label, float(score) * weights[t], weights[t], t, x1, y1, x2, y2]` (NMW: `[label, score*w, x1, y1, x2, y2]`). Per label in first-seen order, rows are sorted by `argsort(score)[::-1]`.
- NMW divides the weights by their maximum first (`np.array(weights) / max(weights)`).
- The experimental WBF is vectorized and does it in a different order: concatenate, scale scores by weights, drop `score < thr`, then (unless `skip_checks`) sort coordinate pairs, clamp to [0, 1], drop `area <= 0`; then sort by `argsort(score)[::-1]` and split by `np.unique(labels)`, **labels kept as floats**, so non-integer labels stay apart. No warnings.

### ensemble-boxes WBF

- Cluster per label in sorted order. Each box is compared with every fused box (`find_matching_box_fast`, numba, float64): `iou = inter / union` with `inter = max(xB - xA, 0) * max(yB - yA, 0)`, `union = area_fused + new_area - inter`, and 0.0 when `inter == 0` and `union > 0`. The best IoU wins on the first index (`value > best`); a NaN IoU returns that index at once. The box joins only if `best > thr` (strictly).
- After each join the fused box is rebuilt from **all** members (`get_weighted_box`), in a float32 array: for each member `coords += score * b[4:]` (float64 product, rounded to float32 by the in-place add), `conf += score`, `w += weight`; `box[1] = conf / n` (or the maximum score for `max`), `box[2] = w`, `coords /= conf` with the NEP 50 rule above. The float32 row is stored into the float64 cluster table (probe `ensemble_arithmetic`: 10,000 clusters per `conf_type`, equal).
- A cluster with `conf == 0` (zero scores kept by `skip_box_thr=0.0`, or `weights=[0, ...]`) divides by zero and returns NaN or inf with a RuntimeWarning. The drop-in does not raise, emits the same `RuntimeWarning`, and returns the same bits when the scores are distinct. Zero scores tie; since v0.6 the HBB drop-in orders tied scores with the reference's own `argsort` calls, so the clusters and the NaN boxes match the reference (the native `fpp.weighted_boxes_fusion` uses FastPiPo's tie rule, and can differ with tied scores). The warnings of the HBB drop-in are still one `RuntimeWarning` per call, not one per join. A weight of 0 for one model makes all of its scores tie at 0. Weights in other dtypes (float32, float16, integers) are handled in their own dtype, as the reference does.
- Rescale per cluster, float64 scalar expressions in this order: `box_and_model_avg`: `score * n / w`, then `* (sum of the first weight of each unique model, models in sorted order) / weights.sum()`; `absent_model_aware_avg`: `score * n / (w + weights[absent models].sum())`; `max`: `score / weights.max()`; `avg`: `score * min(len(weights), n) / weights.sum()`, or `score * n / weights.sum()` with `allows_overflow=True`.
- Output: labels concatenated in first-seen order, then `argsort(score)[::-1]`. dtypes: float64 boxes, scores and labels. Empty input: `zeros((0, 4)), zeros(0), zeros(0)`.

### ensemble-boxes NMW

- Cluster per label: each box is compared with the **first box** of every cluster, Python-style IoU (0.0 when `inter == 0`, else `inter / float(area_a + area_b - inter)`); the best IoU (first index on ties) wins if `iou > thr`.
- Fused box (float32 row of 6): for each member `weight = score * iou(member, first)`, `box[2:] += weight * coords` (float32 accumulation, float64 product), `conf += weight`; `box[0], box[1]` are the first box's label and score; `box[2:] /= conf` (NEP 50 rule). dtype float32 for boxes, scores and labels. No rescale.
- A box without area has IoU 0 with itself, so its weight is 0 and the division is 0 / 0. The reference never fuses one (`prefilter_boxes` skips it), and neither does the drop-in. The native `fpp.non_maximum_weighted` takes its input as given and, since v0.24, returns such a box unchanged with its score (before, a NaN box).

### ensemble-boxes experimental WBF

- Per label, a dense IoU matrix of the sorted rows (`inter / (sumArea - inter)`, no zero guard). Seeds in row order: an unused row `j` takes `np.where(iou[j] > thr)[0]` as a set, and the cluster is `list(set_loc - used)`; then `used |= set_loc`. **The member order is CPython set iteration order**, and it decides the rounding of the fused box, so the order comes from the same `set` operations in Python.
- Fused box: `conf = boxes[:, 1].sum()` and `w = boxes[:, 2].sum()` (pairwise sums of strided columns), `box[4:] = (boxes[:, 1:2] * boxes[:, 4:]).sum(axis=0)` (row-by-row, rounded to float32), `box[1] = conf / n` or the maximum score, `box[4:] /= conf` (NEP 50 rule). The rescale runs on float32 table entries, so `np.float32 * int` follows the installed NumPy (float32 on 2.x, float64 on 1.26): the same expressions run in Python.
- dtype float32. A label whose boxes are all filtered raises `ValueError` from `np.stack`; `conf_type="max"` raises `IndexError` (it indexes an empty list). An `iou_thr` of 1 or more leaves a seed with no members: `IndexError` (index 0 of an empty array). The drop-in raises the same exceptions. The native `fpp.weighted_boxes_fusion(clustering="seed")` does not fail (v0.25): with `"max"` it applies the rule the reference's code has for it (highest score / highest weight), and a box that does not match itself (no area, or a threshold of 1) is a cluster of its own.

### ensemble-boxes soft-NMS and NMS (`nms_method`)

- With weights, `scores[i] = (np.array(scores[i]) * weights[i]) / weights.sum()` (float64). Empty models are skipped. Everything is concatenated (dtype promotion over models), then `prepare_boxes`: clamp to [0, 1], sort coordinate pairs, drop `area == 0` (labels and scores filtered with the boxes). Boxes keep their dtype.
- Per label in `np.unique` order. **Method 3 (NMS)**: `nms_float_fast` (numba): order `scores.argsort()[::-1]`, suppress `ovr > thr`. On float32 input the typing is: float32 coordinates and areas, float32 `xx2 - xx1`, widened to float64 by `np.maximum(0.0, ...)`, `inter = w * h` in float64, `ovr = inter / (float64(area_i + area_j in float32) - inter)` (probe `nms_typing`, 100,000 pairs per dtype, tested at `thr == ovr` and one ulp below). float64 input is float64 throughout. float16 raises `NotImplementedError` (numba).
- **Methods 1 and 2 (`cpu_soft_nms_float`)** work on `dets = concatenate((boxes, arange(N)[:, None]), axis=1)`, which is **float64 for every float dtype** (float16, float32, float64), so the IoU and the weights are float64 whatever the box dtype (probe `soft_nms_dtypes`: 300 trials for each of the 8 dtype combinations, equal). Integer boxes clamp to 0 or 1 in `prepare_boxes`, so every surviving box is `[0, 0, 1, 1]`, IoU is exactly 1, and the float64 path gives the same numbers. Scores keep their own dtype: `scores[pos:] = weight * scores[pos:]` multiplies in float64 and rounds to it. Outputs: boxes in the input dtype, scores in the score dtype, labels in the label dtype.
- Loop for `i = 0..N-1`: `pos = i + 1`; for `i != N-1`, `maxpos = argmax(scores[pos:])` (first index), `maxscore = scores[pos + maxpos]`, else `maxscore = scores[-1]`; if `scores[i] < maxscore` swap row, score and area of `i` with `pos + maxpos`. IoU of row `i` against the suffix: `ovr_y = max(0, min(y2) - max(y1))`, `ovr_x = max(0, min(x2) - max(x1))`, `ovr = ovr_y * ovr_x`, `ovr = ovr / ((area_i + area_j) - ovr)`. Weight: linear (`method == 1`) `1.0 - ovr` where `ovr > Nt`, else 1.0; Gaussian (`method == 2`) `exp(-(ovr * ovr) / sigma)` on an array; **any other value (0, 4, ...) is a hard rule inside the soft loop**: weight 0 where `ovr > Nt`, else 1. After the loop keep `score > thresh` in the final layout order. There is no sort, so the output order is the swap layout, not score order.
- Returns boxes, scores, labels concatenated over labels. Nothing kept gives empty arrays of the concatenation dtypes.

### How FastPiPo applies these rules

- `fpp.soft_nms(..., semantics="supervision" | "ensemble_boxes")`, `fpp.weighted_boxes_fusion(...)` (also `clustering="seed"` for the experimental WBF) and `fpp.non_maximum_weighted(...)` take `(N, 4)` boxes and do not clamp to [0, 1] or skip boxes. `fastpipo.ensemble_boxes` is the ensemble-boxes input handling (the per-function prefilter above) followed by those calls. `fastpipo.supervision.with_soft_nms`, `box_soft_non_max_suppression` and `box_weighted_box_fusion`, and `fpp.merge_tiles(method="soft_nms" | "wbf")`, follow supervision.
- C++ finds the overlapping pairs (the grid, and `EnvelopeIndex` for fused boxes that move) and runs the sequential loops: the soft-NMS selection (an indexed heap on score and swap-layout position, with a scan fallback when a NaN appears), the WBF and NMW clustering, and the fused-box arithmetic. NumPy runs every `exp`, the `conf_type` rescale and the experimental WBF's set operations and fused box.
- The index returns a superset of the clusters a fused box can match (`thr >= 0`); it is disabled for `thr < 0`, and for the rest of a bucket once a fused coordinate is not finite (a zero-confidence cluster).
- supervision `Fraction` path: `python/fastpipo/_fusion_exact.py`, per class, with the reference's condition.

### NaN and inf

Raise only where a non-finite value reaches the algorithm and makes the output meaningless; values the reference clamps or filters first are accepted.

| Input | `fastpipo.ensemble_boxes` | `fastpipo.supervision` | core `fpp.*` |
| --- | --- | --- | --- |
| NaN coordinate | `ValueError` (unless the reference drops the box silently: `prepare_boxes` area filter, experimental `area > 0`) | soft-NMS: `ValueError`; WBF: where supervision raises | `ValueError` |
| ±inf coordinate | accepted, clamped to [0, 1] | soft-NMS: delegated to supervision; WBF: supervision's `ValueError` | `ValueError` |
| score NaN or inf | `ValueError` unless `skip_box_thr` removes it (WBF, NMW); the experimental WBF drops NaN by its `>=` filter; `nms` and `soft_nms` raise for NaN and +inf only, `-inf` is accepted (it sorts last and falls below `thresh`, as in the reference) | soft-NMS: NaN raises, inf delegated | `ValueError` |
| weights NaN or inf | `ValueError` | n/a | `ValueError` |
| parameters (`iou_thr`, `skip_box_thr`, `thresh`, `sigma`, thresholds) | NaN raises, ±inf accepted (`thresh=-inf` keeps every box, `sigma=inf` means no decay) | NaN `sigma` raises, `sigma=inf` accepted | NaN raises, ±inf accepted |
| the four forwarders | not checked | n/a | n/a |

### Documented differences from the references

- `exit()` becomes `ValueError` with the same text; `print()` messages are not reproduced; `warnings.warn` calls are (same text and category, once per box in the reference's order).
- NaN and inf: the table above.
- Tie order where the reference uses an unstable `argsort` (supervision soft-NMS; the native `fpp.*` calls for ensemble-boxes WBF, NMW, NMS, experimental WBF): FastPiPo's tie rule (score descending, then x1, y1, x2, y2 ascending, then input index); golden tests use distinct scores or compare tied results as sets of rows. Where the reference is deterministic (supervision WBF; the ensemble-boxes soft-NMS loop, which selects with `argmax`) FastPiPo matches its tie order. The two NumPy versions order ties differently in the reference itself. Since v0.6 every sorting function of the `fastpipo.ensemble_boxes` drop-in (WBF, NMW, experimental WBF, rotated and quadrangle WBF, 1D and 3D WBF, NMS) orders equal scores with the reference's own `argsort` calls (see "Tie order" under v0.6), so it matches the reference exactly with tied scores too, on the same NumPy and numba versions and machine (NMS: with numba installed, see below).
- Gaussian soft-NMS with `sigma == 0` in the ensemble-boxes rule raises `ValueError` (the reference returns NaN scores for every box after the first).
- `fpp.soft_nms` keeps float32 or float64 scores in their own dtype (other dtypes become float64; the drop-in converts integer scores to float64, where the reference would truncate on every step); the supervision result dtype is `result_type(boxes, scores, class ids)` of the original dtypes.
- The core returns exact int64 class ids; the drop-in rounds the label of fused clusters through float32 as ensemble-boxes does.
- Inverted boxes in supervision soft-NMS: areas are clamped at 0 (the existing difference of `metric_sv`); supervision WBF rejects them, as the reference does.
- Boxes with more than 4 columns: `nms` (`method=3`) keeps the extra columns in its output, as the reference does; soft-NMS raises `ValueError` (the reference appends its index after the extra columns and then reads the wrong one, so its result is meaningless); the experimental WBF raises the `ValueError` of the reference's broadcast.
- `fastpipo.ensemble_boxes` float16 boxes or scores with `method=3` raise `NotImplementedError("float16")`, as the reference does (numba); integer and other float dtypes convert to float64 and the output keeps the input dtype.

## v0.5 reference rules (rotated and quadrangle WBF, oriented soft-NMS)

FastPiPo v0.5 reproduces ensemble-boxes 1.0.11 `weighted_boxes_fusion_rotated` and `weighted_boxes_fusion_quadrangle` (module `fastpipo.ensemble_boxes`) and supervision 0.32.3 oriented soft-NMS. The facts come from the installed sources and from `tests/python/reference/probes_v0_5.py` (results in `4feadc5:benchmarks/results/v0.5_step0/`; every probe passes on NumPy 2.5.4 and 1.26.4, x86-64). Where the design text and the installed code disagree, the installed code wins.

### ensemble-boxes polygon rule (its own geometry, not `ObbGeometry`)

- **Operand order.** `find_matching_box` calls `bb_intersection_over_union_*(cluster_box, new_box)`, so `polygon_clip(cornersA, cornersB)` clips the **cluster box (subject)** by the **new box (clip polygon)**. Both lists must be counter-clockwise.
- **`polygon_clip`** (Sutherland-Hodgman, determinant form): for each clip edge `A -> B`, a point `Q` is inside when `edge_dx * (Q.y - ay) - edge_dy * (Q.x - ax) >= 0`. A crossing of subject edge `P -> Q` with the clip line uses `a1 = edge_dy`, `b1 = ax - B.x`, `c1 = a1 * ax + b1 * ay`, `a2 = Q.y - P.y`, `b2 = P.x - Q.x`, `c2 = a2 * P.x + b2 * P.y`, `det = a1 * b2 - a2 * b1`; when `abs(det) < 1e-12` the crossing is `P`, else `x = (b2 * c1 - b1 * c2) / det`, `y = (a1 * c2 - a2 * c1) / det`. The first point of the input list is appended at the end and its inside flag is reused. An empty output returns at once. This is **not** the supervision/cv2 rule of v0.3 (no orientation sign, no duplicate removal), so the two cannot share a kernel.
- **Area** `polygon_area`: fewer than 3 points give 0.0, else `abs(sum(x1 * y2 - x2 * y1)) / 2.0` in order over the closed polygon.
- **Rotated IoU**: `union = w_a * h_a + w_b * h_b - inter`, `0.0` when `union <= 0`, else `inter / union`. The box areas are the `w * h` of the rows, not the polygon areas. **Quadrangle IoU**: both quads go through `order_quadrangle` on every call, areas are `polygon_area` of the ordered corners, and the same union rule applies.
- **Candidate prefilter** (before the loop over candidates, which visits them in cluster index order and keeps the first maximum with `iou > best_iou`): rotated, `dx * dx + dy * dy < (r + r_new) ** 2` with `r = np.hypot(w, h) / 2.0`; quadrangle, strict overlap of the axis-aligned boxes of the raw vertices (`min < max` on both axes). A pair that fails it is never compared, whatever the threshold (this includes `iou_thr < 0`).

### Where NumPy stays in charge (probes `vectorize`, `sum8`, `axis0`, `floor_mod`)

- `np.radians`, `np.cos`, `np.sin`, `np.arctan2`, `np.log` and `np.hypot` run in NumPy. Array calls give the same bits as the reference's scalar calls (probe `vectorize`: 100,000 rows).
- **`rotated_box_corners` uses `local.dot(rot.T)`, which goes through BLAS.** The explicit form `lx * cos - ly * sin` differs on 50% of the rows (fused multiply-add). A batched `np.matmul(local, rot.transpose(0, 2, 1))` equals the per-box `dot` bit for bit on x86-64 (0 of 100,000 rows differ), so it is the vectorized form of the per-input precompute. The probe runs in CI on aarch64: if the batched form differs there, the per-box call is used (plan B, same bits as the reference by construction).
- `order_quadrangle` batched over `(n, 4, 2)` (centroid `np.add.reduce(axis=1) * 0.25`, one `np.arctan2`, `argsort(axis=1)`, then the lexicographic minimum of `(y, x)` with the first index on ties) equals the per-box function on 100,000 random and degenerate quads (equal y, repeated points, collinear), and a flat length-8 list gives the same result as the `(4, 2)` array.
- `np.add.reduce(pts, axis=0)` on a `(4, 2)` array adds the rows left to right (`((p0 + p1) + p2) + p3`), and the batched `axis=1` form equals it.
- `.sum()` of 8 float64 values (the cyclic-shift cost `((np.roll(p, -k, axis=0) - r) ** 2).sum()` of the quadrangle fusion) adds them as `((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))`. A left-to-right sum differs on 46% of the rows, so C++ must use the pairwise order. The first minimum over `k = 0..3` wins (`min` with a key).
- **`wrap_angle(a) = ((a + 90) % 180) - 90` uses Python's floored `%`.** Python `float %`, `np.float64 %` and a C `fmod` with the sign fix (`m = fmod(a, b); if m != 0 and (m < 0) != (b < 0): m += b`) agree on 1,000,000 values (±0, ±90, ±180, huge and tiny). A bare C `fmod` does not: a zero remainder must return `+0.0` (the sign of the divisor), where `fmod` keeps the dividend's sign (`-0.0` for `-180`).

### supervision oriented soft-NMS

- `oriented_box_iou_batch(boxes, boxes)` with the same object computes the upper triangle (`row <= col`) and mirrors it, so the matrix is exactly symmetric. For `i < j` the value is v0.3's metric with `i` as the **subject** and `j` as the **clip** (probe `sv_operands`: 0 of 638 pairs differ; the swapped order differs on 350, so the order matters).
- In score-sorted order that is the rule v0.3 already uses for NMS, so the pair search of v0.3 gives the matrix. The IoU is float64 and is **not** rounded to float32, so `S_j = sum over same-category i < j of iou[i, j] ** 2` is summed in float64 (`ious ** 2` then `.sum(axis=0)` along the sorted rows, as in `_soft_nms_decay_from_iou_matrix`), and the decayed scores are `scores * np.exp(-S / sigma)` in float64.
- `Detections.with_soft_nms` on oriented boxes calls `oriented_box_soft_non_max_suppression` after `_build_nms_predictions`, so both entry points follow the same rule.
- From supervision 0.33.0 the decay loop is the re-selecting one of "supervision soft-NMS" above, on the same float64 matrix; `semantics="supervision_0_32"` keeps the closed form of this section.

### How FastPiPo applies the v0.5 rules

- `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` and `weighted_boxes_fusion_quadrangle` follow the reference's input handling (per-box clamp, le90 normalization, zero-area skip, canonical vertex order, `warnings.warn` text and order) in `python/fastpipo/ensemble_boxes.py`, then call `_oriented_fusion.fuse`. Per label the rows are sorted by descending weighted score and visited in that order. For each row the C++ state (`EbOrientedFusion`) applies the reference prefilter (circle for rotated, axis-aligned boxes for quadrangle), clips with the polygon rule above and returns the first cluster with the largest `iou > thr`; Python then computes, in NumPy, the member's alignment (rotated) and the corners of the fused row, and hands the geometry back. The sums of a join are incremental, which equals the reference's recomputation because both add the members in the same order; the first member is aligned to itself without a call (its alignment cost is exactly 0, and the swap cost is at least 90 degrees in radians).
- Per-input precompute (corners, radii, canonical vertex order) is batched when the batched NumPy call equals the per-box call on a fixed sample at first use; otherwise the per-box calls run (same bits by construction, slower).
- `fpp.soft_nms` on `(N, 4, 2)` uses the supervision rule only; `semantics="ensemble_boxes"` raises `ValueError`. `merge_tiles(method="soft_nms")` shifts the corners like `move_oriented_boxes` and calls it. `fpp.weighted_boxes_fusion`, `fpp.non_maximum_weighted` and `merge_tiles(method="wbf")` on corners raise `NotImplementedError`: neither reference defines WBF on pixel corners (ensemble-boxes needs normalized coordinates and clamps them to [0, 1]).
- `fastpipo.supervision.with_soft_nms` takes the fast path for oriented `Detections` with float32 or float64 corners (any xyxy dtype among those) and integer class ids below 2**53 in absolute value (supervision groups them as float64); masks, flat or integer or float16 corners, float class ids and infinite values go to supervision.

### Documented differences from the references (v0.5)

- **Tie order** where the reference uses an unstable `argsort`: the rows of a label are ordered by descending weighted score, then by the envelope of their corners (min x, min y, max x, max y; for rotated boxes the envelope of the reference's corners), then by input index. The final output is ordered by descending score, then by the first four columns of the fused row (`cx, cy, w, h` or `x1, y1, x2, y2`), then by cluster position. A NaN score (a cluster with total score 0 under `box_and_model_avg`) sorts first, as in the reference's `argsort()[::-1]`; the HBB fusion of v0.4 sorts it the same way since v0.5. A different order of tied scores can change which boxes join which cluster and the rounding of a fused box, so the golden tests of the native path use distinct weighted scores. The supervision oriented soft-NMS ties follow the same rule. The drop-in functions `weighted_boxes_fusion_rotated` and `_quadrangle` do not use this rule since v0.6: they order the rows of a label and the output with the reference's own `argsort` calls (see "Tie order" under v0.6).
- **`exit()`** (unknown `conf_type`, unequal list lengths) raises `ValueError` with the same text; `print()` messages are not reproduced; `warnings.warn` calls are (same text and order).
- **NaN and inf**: a NaN in the boxes (rotated: also an infinite angle) raises `ValueError`, because the reference would then return meaningless boxes; infinite coordinates that the reference clamps to [0, 1] are accepted. A NaN score raises. A cluster whose total score is 0 (zero scores kept by `skip_box_thr=0.0`, or a zero weight) gives NaN or inf coordinates and `RuntimeWarning`s: for rotated and quadrangle fusion the warnings are raised by the same scalar or array divisions as in the reference (same text and count, once per join), so `np.errstate` and warning filters behave alike; the HBB fusion keeps its v0.4 behavior (one warning per call).
- **Labels** are compared as the reference compares them. Rows are grouped by the exact integer label (labels above 2**53 stay apart). A fused cluster stores its label as float32, so for a label above 2**24 that float32 cannot hold, the cluster no longer equals the label of later boxes and they open new clusters, as in the reference (`box[0] != new_box[0]` in `find_matching_box`).
- **Totals beyond the float32 range on NumPy 1.x**: `float32_array /= np.float64(conf)` casts the scalar to float32 by value and divides in float32, unless its magnitude exceeds the float32 range, where NumPy divides in float64. The core follows this for the quadrangle fusion and the HBB ensemble-boxes fusion.
- Rotated boxes and quadrangles with fewer columns than needed raise `ValueError` (the reference raises `IndexError`).
- Oriented soft-NMS returns float64 scores whatever the input dtypes (supervision's matrix is float64).
- The oriented fusion holds the GIL for the whole call (the reference does too); see `docs/decisions.md`.


## v0.6 reference rules (3D and 1D weighted box fusion)

FastPiPo v0.6 reproduces ensemble-boxes 1.0.11 `weighted_boxes_fusion_3d` and `weighted_boxes_fusion_1d` (module `fastpipo.ensemble_boxes`). The facts come from the installed sources and from `tests/python/reference/probes_v0_6.py` (results in `4feadc5:benchmarks/results/v0.6_step0/`; every probe passes on NumPy 2.5.4 and 1.26.4, x86-64).

### 3D (`ensemble_boxes_wbf_3d.py`)

- **IoU is numba and its types matter.** `bb_intersection_over_union_3d(A, B)` with `A` the cluster row (float32 when the cluster was joined, float64 for a singleton) and `B` the new box (float64): `xA..zB` and `interVol` are float64; `boxAVol` has the dtype of `A` (a float32 volume for a joined cluster); `boxBVol` is float64; `iou = interVol / float(boxAVol + boxBVol - interVol)` in float64. Returns 0.0 when `interVol == 0`. Using a float64 volume for a joined cluster changes the result on about 23% of random pairs.
- **NaN rule.** numba's `max(a, b)` is `b if b > a else a` and `min(a, b)` is `b if b < a else a`; `max(0, NaN)` is 0. So a NaN or inf in the cluster row gives `interVol == 0`, hence IoU 0.0 (that cluster joins when `iou_thr < 0`); a NaN in the new box gives NaN, which never beats `best`.
- Search: clusters in order, `iou > best` with `best` starting at `iou_thr` (strict); a cluster whose stored label differs from the new box's label is skipped (a joined cluster stores its label in float32, so labels above 2**24 can mismatch).
- Fused row (`get_weighted_box`): float32 row of 8; per member `box[2:] += score * b[2:]` (float64 product, rounded to float32), `conf += score` (float64), `box[1] = conf / n` or the maximum score (`max`), `box[2:] /= conf` (the NEP 50 rule of v0.4).
- Rescale per cluster, scalar NumPy expression on the stored row score (`np.float32` for a joined row, `np.float64` for a singleton), result stored back in the row's dtype: `v * min(weights.sum(), n) / weights.sum()`, or `v * n / weights.sum()` with `allows_overflow=True`. `conf_type="max"` uses the same rescale. `float(score) * weights[t]` takes the weights' own dtype (float32 weights give float32 row scores).
- Output dtype: float32 for boxes, scores and labels only when **every** cluster of every label was joined; float64 as soon as one singleton exists anywhere (NumPy concatenation). Empty input gives `zeros((0, 6)), zeros(0), zeros(0)`.
- Input handling (`prefilter_boxes`): skip `score < thr`; `label = int(label)`; `float()` coordinates; swap x, y, z when inverted (warnings in that order), then clamp x1, x2, y1, y2, z1, z2 to [0, 1] (a warning each); skip a zero-volume box with `"Zero volume box skipped: {}."` where `{}` formats the original `box_part` (a Python list and a NumPy row print differently). An unknown `conf_type` prints a message and falls back to `'avg'`.

### 1D (`ensemble_boxes_wbf_1d.py`)

- Float64 cluster table; a joined row is the float32 `get_weighted_box` row stored into it. IoU `inter / ((la + lb) - inter)` in float64 (`bb_iou_array`); a zero sum gives NaN. A label mismatch sets the IoU to -1 (it still takes part in `argmax`). `argmax` returns the first maximum, and the first NaN wins; no match when `best_iou <= iou_thr`.
- Fused row: as 3D with two coordinates, plus the weight sum `w` (`box[2]`); rescale is the HBB rule of v0.4 (`avg`, `max`, `box_and_model_avg`, `absent_model_aware_avg`).
- Input handling: as 3D with one pair `x1, x2`; the zero skip is `"Zero length line segment skipped: {}."`. An unknown `conf_type` calls `exit()`.
- Output dtype is float64 always.

### Zero total score

A cluster with `conf == 0` makes `box[2:] /= conf` produce NaN or inf with a `RuntimeWarning` "invalid value encountered in divide" (array division, once per join); a zero `weights.sum()` makes each rescale warn "invalid value encountered in scalar divide" (once per cluster). FastPiPo replays the same operations in NumPy so text and count agree.

### How FastPiPo applies the v0.6 rules

- `fastpipo.ensemble_boxes.weighted_boxes_fusion_1d` and `weighted_boxes_fusion_3d` follow the reference's input handling (per-box swap, clamp to [0, 1], zero-size skip, `warnings.warn` text and order, weights in their own dtype) in `python/fastpipo/ensemble_boxes.py`, then call `_fusion_nd._fuse_rows`. C++ (`eb_fuse_1d`, `eb_fuse_3d`) runs the cluster search, the member sums and the float32 rounding of joined rows; Python runs the visit order, the confidence rescale with the reference's own NumPy expressions, the replay of the divide warnings, and the final sort.
- `fpp.weighted_boxes_fusion` accepts `(N, 2)` line segments (rule of `weighted_boxes_fusion_1d`) and `(N, 2, 3)` boxes, a min corner and a max corner each `x, y, z` (rule of `weighted_boxes_fusion_3d`; `boxes.reshape(-1, 2, 3)` of the reference's `x1, y1, z1, x2, y2, z2` rows). `semantics=None` (the default) resolves to `"supervision"` for `(N, 4)` and `"ensemble_boxes"` for these shapes; `"supervision"` with them raises `ValueError`. `(N, 6)` keeps raising `ValueError`, with a hint to reshape.
- The native call uses its input as given: no clamp to [0, 1], no swap, no zero-size skip (float64 computation; NaN or inf raises `ValueError`). `conf_type` is `avg` or `max` for 3D and all four types for 1D; `metric` must be `"iou"`; `num_models` and `clustering="seed"` raise `ValueError`. The result has float64 boxes `(K, 2, 3)` or `(K, 2)`, float64 scores and exact int64 class ids. Boxes are grouped by the exact integer label: the float32 label of a joined cluster, which stops labels above 2**24 from matching in the reference (and in the drop-in), is not reproduced, as in the native HBB fusion of v0.4.
- `fpp.nms`, `greedy_nmm`, `nmm`, `soft_nms`, `non_maximum_weighted` and `merge_tiles` raise `NotImplementedError` on these shapes: neither reference defines another function for them. (Before v0.6 they raised `ValueError` from the shape check.)

### Documented differences from the references (v0.6)

- **Tie order**: `weighted_boxes_fusion_1d` and `weighted_boxes_fusion_3d` of `fastpipo.ensemble_boxes` (and, since v0.6, the HBB `weighted_boxes_fusion`) reproduce the reference exactly with tied scores. The visit order of a label is `current_boxes[:, 1].argsort()[::-1]` and the final order `overall_boxes[:, 1].argsort()[::-1]`, executed by FastPiPo on arrays with the reference's own layout (same dtype, same number of columns, same strides) and the same NumPy, so equal scores come out in the order NumPy gives them. That order depends on the NumPy build and the CPU (the reference itself can differ between machines); on one machine the two agree. The native `fpp.weighted_boxes_fusion` has no reference to follow, keeps FastPiPo's tie rule on purpose (its result does not depend on the input order, NumPy build or CPU; with tied scores it can differ from the drop-in, for example in the number of clusters) and has no option to follow the reference's order. The rule is: (visit order by weighted score, then the coordinates in row order, then input index; final order by score, then the fused coordinates, then position). The same holds for the other sorting drop-ins: NMW sorts each label's float64 table of 6 columns and the output rows as float32; the experimental WBF sorts all rows once (`data[:, 1].argsort()[::-1]`, before the split by `np.unique` of the float labels) and the output as a float32 table of 8 columns; rotated and quadrangle fusion sort float64 tables of 9 and 12 columns, per label and for the output. **NMS (`method=3`)** runs `nms_float_fast` under numba, so its `scores.argsort()[::-1]` is numba's own sort: the drop-in calls an `argsort` compiled by numba, imported lazily (numba stays optional). Without numba the drop-in falls back to FastPiPo's tie rule, still returns a valid NMS result and emits a `UserWarning` when scores tie (a debug-level log also says so). numba compiles the sort on the first call per score dtype (about 1 to 2 s, as in the reference), and its tie order can change with the numba version. Soft-NMS (`method` 1, 2, other) selects with `argmax`, which FastPiPo always followed, so ties never needed a change there.
- **`print()`** messages are not reproduced; the 3D unknown `conf_type` falls back to `'avg'` silently in the drop-in (the native call raises), the 1D one raises `ValueError` with the reference's text (`exit()`).
- **Zero total score and overflow**: a join whose total score is 0, or whose float32 sums, score or weight are not finite, is replayed through the reference's own `get_weighted_box` operations, so the `RuntimeWarning`s (zero division, "overflow encountered in add", "scalar add", "invalid value") have the reference's text and count; the rescale divisions are the reference's scalar expressions. They come in the reference's order for a label (its joins, then its rescale). An overflow of `score * weights[t]` warns inside the prefilter, after the swap, clamp and zero-size warnings of the same box, as in the reference.
- **NaN and inf** in boxes or scores raise `ValueError` where they reach the algorithm (as in v0.4); infinite coordinates that the reference clamps to [0, 1] are accepted by the drop-in.
- **HBB `weighted_boxes_fusion` labels (since v0.6)**: in the drop-in a joined cluster stores its label in float32, so a label that float32 cannot hold (above 2**24) gets the IoU -1 against a new box (it still takes part in the `argmax`), as in `find_matching_box_fast`; the native call groups by the exact label.

## v0.7 preprocessing rules

`fpp.Preprocessor` (v0.7) prepares model input. It has no reference library to match bit for bit; the rules below are the
ones its golden tests check against Ultralytics `LetterBox`, torchvision `Resize` + `CenterCrop`, torchvision
`ToTensor` + `Normalize` and Detectron2's `(x - pixel_mean) / pixel_std`. Ultralytics (AGPL-3.0) is run in tests only; the
geometry below is written from its behavior, never copied.

### Normalization

- Every constant normalization is `y = (x / divisor - mean) / std`, computed in float32 in this order: the pixel is cast to
  float32, divided by `divisor`, then `mean` is subtracted and the result is divided by `std`. The result equals
  torchvision `ToTensor` + `Normalize`, Ultralytics `/ 255` and a torch reimplementation of Detectron2's formula bit for bit (golden tests, `array_equal`; Detectron2 itself is not installed).
  A multiplication by `1 / 255` would differ in the last bit and is not used.
- mmcv's `imnormalize` multiplies by `1 / std` computed in float64, so `imagenet_255` can differ from mmdet in the last bit.
  This is documented, not tested as equal.
- Presets bind `divisor`, `mean` and `std` only, stored per color (R, G, B) and arranged by `output_order`; they never bind
  the channel order, resize, pad or dtype. They are the same for every input dtype (`"unit"` divides by 255 for `uint16` and
  `float32` input too). A preset whose colors differ (`imagenet`, `imagenet_255`, `caffe`, `clip`) with `output_order="gray"`
  raises `ValueError`.
- `Normalize.per_image`: mean and population standard deviation (ddof 0) in float64 over the valid pixels (resized, cropped,
  unpadded), cast to float32, then `y = (x - mean) / max(std, eps)`.
- `Quantize(scale, zero_point)`: `q = clip(round_half_even(y / scale) + zero_point)` in float32, clipped to the output range.
- float16 output is the float32 result rounded to nearest even, equal to NumPy's `astype(np.float16)` bit for bit (overflow gives inf; a NaN becomes a quiet NaN whose payload may differ).
- The C++ kernel gives the same bits with and without its vector loops (AVX2 on x86-64): both use IEEE division and subtraction in the order above and round half to even; `-ffp-contract=off` keeps FMA out.
- `dtype="uint8"` without `quantize` returns raw pixels and needs a normalization that is the identity; the input must hold
  integers in 0..255 (`uint16` or `float32` input with other values raises `ValueError`, nothing is clipped). The resized image must satisfy the same rule: a
  `uint16` or `float32` input whose interpolation overshoots 0..255 or makes fractions raises `ValueError` after the resize.
- `out=` must not share memory with an input (`ValueError`): the kernel fills the output before it reads the source.

### Geometry

All sizes are `(h, w)`. `round` is Python's round half to even.

- `Letterbox(size, square, stride, center, scaleup)`: `r = min(H / h, W / w)` (`min(r, 1)` without `scaleup`); resized
  `(round(h * r), round(w * r))`, each at least 1 and at most the target. `square=True` pads to `size`; `square=False` pads each
  axis by `(size_axis - resized_axis) % stride` (the Ultralytics `auto` rule). With `center`, `left = dw // 2` and
  `right = dw - left` (same for top and bottom): an odd pad puts the extra pixel right or bottom. Without `center` all
  padding is right and bottom. Equal to Ultralytics `LetterBox` in every combination of `square`, `center` and `scaleup` (sizes 640, 650 and 416) on 40 shapes, uint8 bytes included.
- `ResizeShorter(short, max_size, stride)`: the Detectron2 `ResizeShortestEdge` rule in float64: `s = short / min(h, w)`;
  if `max(newh, neww) > max_size` both are multiplied by `max_size / max(newh, neww)`; then `int(v + 0.5)` per axis. mmdet's
  rule can differ by one pixel when `max_size` applies.
- `ResizeCrop(short, crop)`: shorter side to `short`, longer side `int(short * long / short_side)` (torchvision), then a
  center crop with `top = round((h - ch) / 2)`. A crop larger than the resized image raises `ValueError` (torchvision pads).
- `Resize(size)` stretches. `NoResize` keeps the size.
- A side never rounds to 0: every resized side is at least 1.
- Resizing is `cv2.resize` (default `INTER_LINEAR`) on the input in its own channel order and dtype. It is not PIL or
  torchvision antialiased resizing, so pixel values differ from those libraries; sizes and offsets match.

### Pad

- `pad_value` is in pixel units before normalization, one number or one number per output channel. A pad of 114 with
  `"unit"` becomes `114 / 255`.
- `pad_value="mean"` gives a normalized value of exactly 0 (with `per_image` as well); with `Quantize` the stored value is
  `zero_point`; with raw uint8 output it raises `ValueError`.

### Batches

- A list of images is padded right and bottom to the largest height and width, rounded up to the mode's `stride`. Modes
  with a fixed output size (`Resize`, `Letterbox(square=True)`, `ResizeCrop`) are not rounded. `meta.batch_pad` records that
  part and `meta.pad` includes it.
- All images of a call share one channel count and dtype; `ValueError` names the first index that differs.

### Metadata

- `scale = (new_w / orig_w, new_h / orig_h)` after rounding, not the nominal ratio.
- `to_original`: `x = (x_in - pad_left + crop_x) / sx`, `y = (y_in - pad_top + crop_y) / sy`, on HBB `(N, 4)` and OBB
  `(N, 4, 2)`, in the dtype of the boxes. `clip=True` clips HBB to the original image; OBB raises `NotImplementedError`.
- The output is not clamped unless `clip=True`; boxes outside the image stay outside.

## v0.8 classification and mask rules

FastPiPo v0.8 reproduces supervision 0.32.3 for NMS, greedy NMM and soft-NMS decided on masks, Ultralytics 8.4.222 (`process_mask_native`), torchvision 0.26.0 (`paste_masks_in_image`), torch 2.11 `F.interpolate` chains (SAM, mmseg style) and transformers 5.26.0 (SegFormer / Mask2Former semantic post-processing, `chain="direct"`). Ultralytics, torch, torchvision and transformers are run in tests, never imported by the package.

### Pixel criterion for decoders

A decoder result equals the reference except at pixels whose reference value lies within `1e-5` of the threshold (or whose two best classes lie within `1e-5`). Those pixels are counted and printed as "ambiguous", not failures. The reason is the bilinear kernel and the logits matmul: the kernel is bit-identical to torch on every upscale from 28 pixels, on 640×480 → 333×250 and on width-only resizing, and differs by at most 2 ulp of the input magnitude on tiny inputs (1→5, 2→3), height-only shrinks and strong shrinks (137→28), where torch uses another rounding order. `coefficients @ protos` runs in NumPy (BLAS) and torch's matmul can differ in the last bit. Measured: 0 differing pixels on five Ultralytics size pairs (up to 12.4M pixels), 0 non-ambiguous pixels on 300 torchvision pastes.

### The bilinear kernel

torch `F.interpolate(mode="bilinear", align_corners=False, antialias=False)` on float32 (CPU), for output index `j`: `s = f32(in) / f32(out)`, `src = max(f32(f32(s * (j + 0.5)) - 0.5), 0)` (two roundings, torch 2.15; torch 2.12 to 2.14 computed `fma(s, j + 0.5, -0.5)` in one, measured: the two differ in 3 of 137 source indices for 28 to 137 and in 4 to 5% of the output pixels; torch 2.15 on a CPU without AVX2 uses neither, `ATEN_CPU_CAPABILITY=default` matches neither rule), `i0 = min(floor(src), in - 1)`, `i1 = min(i0 + 1, in - 1)`, `l1 = src - i0`, `l0 = 1 - l1`; value `fma(h0, fma(w0, a, w1 * b), h1 * fma(w0, c, w1 * d))` (columns first, then rows). The fused multiply-adds of the row kernel are `std::fma`; the source index is two separate operations and the library is built with `-ffp-contract=off` (`/fp:precise` on MSVC) so no build path adds or removes a fusion. The golden tests compare with torch 2.15 bit for bit where they did before, and with torch older than 2.15 within `4 * 2**-23 * max(in_h, in_w) * max|input|` (one ulp of the source index times the value spread). float64 input is converted to float32. `tests/python/bilinear_reference.py` is a NumPy version with a correctly rounded float32 FMA (exact float64 product, TwoSum and round to odd) checked against exact `Fraction` arithmetic; CI uses it on x86 and ARM without torch.

### Mapping to the original image (`ImageMeta`)

- Valid region: `[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w]` of the model input; `pad` includes the batch padding.
- `ResizeCrop` metadata of an image the crop cut something off raises `ValueError` unless `outside=` is given (v0.12, see "`outside=` for `ResizeCrop`"): the cut-off pixels are unknown. `paste_masks` takes no meta.
- `semantic_masks(chain="two_step")` (mmseg / SAM order): upsample the logits to `output_shape` (skipped when equal), cut the valid region, resize to `orig_shape`, then argmax (first maximum on ties, int32; the working set is every class at `output_shape` in float32, nothing is stored at `orig_shape`) or, for one channel, `value > threshold` in float32. `chain="direct"` (Hugging Face order) resizes `(h, w)` straight to `orig_shape` once; transformers has no padding rule, so it raises when `pad` or `batch_pad` is non-zero. Mask2Former instance masks use `nearest` in transformers: call `resize_masks` twice (bilinear to the mask size, then `mode="nearest"`, see "Nearest resizing").
- `masks_from_prototypes`: `s = output_h / mh` must equal `output_w / mw` and be an integer. With `pad = pad_h | pad_w` (total vertical and horizontal padding) the upsample factor is `f = s / gcd(s, pad | pad // 2)`; the logits are upsampled by `f` (torch's `scale_factor` path), the valid region is cut at that resolution (the cut must be whole pixels, else `ValueError`), resized to `orig_shape`, thresholded `> 0`, and pixel `(r, c)` is kept only where `x1 <= c < x2` and `y1 <= r < y2` (boxes compared in their own dtype). It follows `process_mask_native`, not `predict()` (see `decisions.md`).
- `paste_masks`: pad the `(M, M)` map with one zero pixel per side, expand each box around its centre by `(M + 2) / M` in the box dtype in torchvision's operation order (`expand_boxes`), truncate toward zero to int64, `w = max(x2 - x1 + 1, 1)` (same for `h`), resize the padded map to `(h, w)`, paste the part inside the image, threshold `>`. A box fully outside the image gives an empty mask (torchvision raises).

### Mask NMS, greedy NMM and soft-NMS (supervision 0.32.3 and 0.33, verified)

- `masks=` is `(N, H, W)` bool or `CropMasks`; `semantics=None` means `"supervision"`. `"sahi"` and `"ensemble_boxes"` raise: SAHI merges masks as polygons (`cv2.findContours`, shapely `buffer(0)` and `union`, rasterize), which fills holes and drops 1-pixel lines (measured on SAHI 0.14.1, 40×40 image: two squares give `a | b`, a hole is filled, +25 px; a 1-pixel line is dropped, -25 px). The SAHI drop-in classes apply SAHI's own `merge_object_prediction_pair` to the groups FastPiPo finds, so their output equals SAHI's.
- Overlap per pair: pixel counts in float32 when `H * W <= 2**24` (exactly `2**24` stays float32), else float64. IoU `inter / (area_a + (area_b - inter))` (supervision 0.33; 0.32.3 computed `(area_a + area_b) - inter`, which float32 rounds when the sum is odd and above `2**24`, so a mask IoU moves by up to 1 float32 ulp on masks of about 8 million pixels, images near 4096 × 4096), IoS `inter / min(area_a, area_b)` in that dtype, zero denominator gives 0, the float32 quotient is widened to float64. Compared with the threshold as float64.
- NMS: score descending, suppress later same-class masks with overlap `> thr` (strict). `fpp.nms` lists the kept rows in the `nms` order of "API conventions"; `with_nms` returns them in ascending input order.
- Greedy NMM (`mask_non_max_merge`, transitive): per class in ascending class id (one pass when class-agnostic), the best remaining mask leads a group. In each round every remaining mask is tested against the OR of the group so far and those with `overlap >= thr` and `overlap > 0` join, best rank first; the union is updated after the round and rounds repeat until nobody joins. A mask can therefore join through the union although it does not overlap the leader. Merged row: box = envelope of the member boxes (`min x1, min y1, max x2, max y2`), score `float32(dot(box_areas, scores) / sum(box_areas))` in float64 (the winner's score when the area sum is <= 0; areas without `+1`), class and data of the winner (first maximum score), mask = OR of the members (a tight crop for `CropMasks` and `CompactMask`, as `_compact_mask_union`), a singleton unchanged. Score dtype follows `Detections.merge`, as for oriented boxes: a group whose boxes have no area counts like a singleton.
- Soft-NMS: from supervision 0.33 the re-selecting loop of "supervision soft-NMS"; with `semantics="supervision_0_32"`, `decayed_j = s_j * exp(-(sum over same-class i ranked before j of overlap_ij ** 2) / sigma)` from the original sorted scores in one pass. float64. Masks are not changed.
- Cost: each greedy-NMM round tests every remaining mask whose crop rectangle meets the group's union, so the worst case is quadratic in the number of masks; NMS and soft-NMS use candidate pairs from the crop rectangles, and NMS evaluates an overlap only when the earlier mask is still kept. Measured at 1080p: 5,000 masks spread over the image take 0.08 s (NMS) and 0.15 to 0.26 s (grouping); packed into 300×300 pixels, 0.46 s and up to 1.9 s.
- Empty masks (area 0): overlap 0 with everything, never suppressed or merged, round-trip through `to_dense`.
- Candidate pairs come from the tight rectangles of the mask crops (never from `boxes`): a pair whose rectangles do not intersect has overlap 0. `boxes` give the tie rule, the merged boxes and the score weights.
- Tie order: score descending, then the box `x1, y1, x2, y2`, then input index (supervision's `argsort` is unstable); golden tests use distinct scores.
- `merge_tiles(masks=, image_shape=)`: one entry per tile, moved by the tile offset and clipped at the image border like `move_masks` and `CompactMask.with_offset`; a crop fully outside becomes empty. Methods `nms`, `greedy_nmm`, `soft_nms`. The result masks are dense when every tile entry was dense, else `CropMasks`.

### Classification

`classify(logits, activation=, top_k=)`: `softmax` is `exp(x - max) / sum` in the input dtype, `sigmoid` `1 / (1 + exp(-x))`, `none` leaves the values. Ranking is a stable sort by descending probability (ties by ascending class index); `top_k` is clamped to K; `above(threshold)` uses `>=`. NaN or inf logits raise.

## API conventions (v0.10)

These rules apply to the native API (`fpp.*`, `merge_tiles`). The drop-ins keep the reference library's names, defaults,
row order, dtypes and errors.

### Defaults that follow the semantics

| Parameter | Value | Resolves to |
| --- | --- | --- |
| `semantics=None` | `(N, 4)` boxes | `"sahi"` for `nms`, `greedy_nmm`, `nmm`, `merge_tiles`; `"supervision"` for `soft_nms`; `"supervision"` for `(N, 4)` `weighted_boxes_fusion`, `"ensemble_boxes"` for `(N, 2)` and `(N, 2, 3)` |
| `semantics=None` | `(N, 4, 2)` boxes, `masks=` | `"supervision"` (the only rule that exists) |
| `metric=None` | `greedy_nmm`, `nmm` with `"sahi"` | `"ios"` |
| `metric=None` | `greedy_nmm` with `"supervision"`, `nms`, `soft_nms`, `weighted_boxes_fusion`, `merge_tiles` methods other than `greedy_nmm` and `nmm` | `"iou"` |
| `threshold` | `soft_nms` | used only by `semantics="ensemble_boxes"` with `decay="linear"` (its `Nt`, default 0.5); any other use raises `TypeError` |

### Result layout

- `Groups`: row `k` of `indptr` and `indices` lists the members of output row `k`; **the first member is the keeper**
  (`indices[indptr[k]] == keep[k]`) and `merged` is True for it. Other members follow in rank order (NMS, greedy NMM)
  or claim order (NMM). NMS marks the boxes it suppressed with `merged == False`.
- `class_ids` is `None` in a `MergeResult` or `FusionResult` when the call had no class ids, also for empty input
  (with class ids the empty array is int64).
- Row order of `MergeResult`: `greedy_nmm` and `nmm` list class buckets by ascending class id (one bucket when
  class-agnostic), each by score descending with ties by x1, y1, x2, y2 and input index. `nms` lists rows in the order
  of SAHI's `batched_nms` for both semantics: score descending across classes, ties by class id (class-aware only),
  x1, y1, x2, y2 (the envelope for oriented boxes) and input index. `SoftNmsResult.keep` is in ascending input order for
  both rules. `FusionResult` is sorted by score descending. `fastpipo.supervision.with_nms` and `with_nmm` return the
  detections in supervision's own order.
- Results compare by identity (`eq=False`); compare the arrays you need.

### Validation

- A wrong Python type raises `TypeError`, a right type with a wrong value, shape or option name raises `ValueError`.
  Numbers are `int`, `float` or NumPy real scalars (not `bool`); options are `str`.
- `threshold` is in `[0, 1]` in every native function. `fpp.sahi.*` and the `Fast*Postprocess` classes accept any finite
  value, as SAHI does. Decoder thresholds (`resize_masks`, `paste_masks`, `semantic_masks`) are finite real cuts, not limited
  to `[0, 1]`.
- `merge_tiles(method=...)`: `sigma` is for `"soft_nms"`, `num_models` for `"wbf"`, and
  `threshold` for every method except `"soft_nms"`; passing one to another method raises `TypeError`.
- `tile_grid(tile_size, overlap_ratio, overlap_px)`: a pair needs `order="hw"` or `order="wh"`; scalars do not.

### Dtypes

- Boxes of an integer or float16 dtype are converted to float32 first (dtype policy). The one exception to "the output
  dtype follows the reference" is supervision-semantics `weighted_boxes_fusion`, which used to return float64 for
  int32 and int64 boxes (`result_type(int, float32)`); it now returns float32. `semantics="ensemble_boxes"` and
  `non_maximum_weighted` keep the reference dtypes (float64 and float32).
- Integer coordinates above 2**24 lose precision in float32. Pass float64 boxes for pixel coordinates beyond that.

### Mask decoders

`semantic_masks`, `resize_masks`, `masks_from_prototypes` and `paste_masks` work on one image and its meta. Only
`semantic_masks` also takes a batch with a `BatchMeta`. `paste_masks(image_shape=)` takes a length-2 sequence or array of
positive integers, or an `ImageMeta`.

## Nearest resizing (v0.12)

`resize_masks` and `semantic_masks` take `mode="bilinear" | "nearest" | "nearest_cv2"` and apply it to every resize of the chain (map to model input, valid region to original image; `chain="direct"` resizes once). `"bilinear"` is the default and unchanged. The two nearest rules were probed against the installed references on 360,000 size pairs (source 1-300, target 1-1,200 px; `4feadc5:benchmarks/python/probe_nearest.py`, torch 2.11.0, OpenCV 5.1.0) and match them on every pair:

- `"nearest"` (torch `interpolate(mode="nearest")`): source index of output `j` is `min(floor(f32(j) * (f32(in) / f32(out))), in - 1)`, with float32 arithmetic. The rule also gives the identity for equal sizes, so torch's special cases need no code.
- `"nearest_cv2"` (`cv2.resize(..., INTER_NEAREST)`, also supervision's mask resizing): `min(floor(j * (1.0 / (double(out) / in))), in - 1)` in double arithmetic.
- The two rules choose a different source index somewhere in 7.26% of the size pairs in the range above (26,135 of 360,000; the probe prints this number; for example 2 -> 218 differs at output index 109: torch 0, cv2 1), so they are separate modes.
- Nearest only selects source pixels, so `value > threshold` and argmax commute with it. The goldens (`tests/python/golden/test_resize_modes_golden.py`) require exact equality with cv2 and torch, with no ambiguous pixels (bilinear keeps the 1e-5 band above).
- In the core nearest is a degenerate bilinear axis (`i1 = i0`, `l0 = 1`, `l1 = 0`), so the same kernel, windows and SIMD loops serve all three modes. Maps are finite (checked in Python), so `a * 1 + 0 * b` equals `a` in every comparison.
- `masks_from_prototypes` and `paste_masks` keep their fixed bilinear rule (Ultralytics and torchvision).

## `outside=` for `ResizeCrop` meta (v0.12)

There is no reference for decoding masks of a cropped input, so this rule is FastPiPo's own. `resize_masks`, `masks_from_prototypes` and `semantic_masks` take `outside=None`. With `None`, the meta of a crop raises `ValueError` (the message names `outside=`). A meta is a crop when `crop != (0, 0)` or when the resized image is larger than the model input: a crop that cuts off one pixel has the offset `round(0.5) = 0` (since v0.24; before, such an image raised even with `outside=`, and `chain="direct"` stretched it over the whole image). With a value, the decoder fills the part of the original image that the crop cut off with that constant; it never extrapolates from the visible part.

- **Values.** `bool` (or `np.bool_`) for `resize_masks`, `masks_from_prototypes` and single-channel `semantic_masks`. An integer label in the int32 range for multi-class `semantic_masks` (for example an ignore index 255 or -1); `bool`, `np.bool_` and floats raise `TypeError`, a label outside int32 raises `ValueError`. When nothing was cut off the value is validated and has no effect, so one call works for every preset.
- **Visible window.** `meta.pad` and `meta.output_shape` give the model-input window without padding, `[top, top + h) x [left, left + w)` (`h = output_h - pad_top - pad_bottom`, same for `w`). It must lie inside the resized image at offset `meta.crop`, else `ValueError`.
- **Visible rectangle.** The window `(left, top, left + w, top + h)` goes through `meta.to_original(clip=True)` in float64, and each edge is rounded with `np.rint` (ties to even). The rectangle `(y0, x0, rect_h, rect_w)` can be empty (the whole image is then `outside`).
- **Decoding.** The model-input window is resized to the rectangle's size with the chosen `mode` (as an image of its own) and placed at `(y0, x0)` of the original image; every other pixel is `outside`. `output="crop"` equals the crop of the dense result.
- `chain="direct"` with a crop raises (Hugging Face post-processing has no crop rule).
- **Prototypes.** Boxes stay in original-image pixels. The fill stays inside each box: a pixel inside the box and outside the rectangle is `outside`, a pixel inside both follows the `process_mask_native` rule on the visible part, a pixel outside the box is `False`.

## Crop windows for `resize_masks(output="crop")` (v0.12)

`resize_masks(output="crop")` returns the same `CropMasks` as `CropMasks.from_dense(resize_masks(...))`, field for field, but decodes only a window of each mask instead of the whole image. The first resize (map to model input) is computed exactly as in the dense path. For the last resize, the active source pixels are those with `value > threshold - margin`; the window is the output rows and columns whose source indices meet the bounding box of the active pixels, and the decoded window is tightened to its set pixels.

- `"bilinear"`: a source pixel `v` is active when `v + 2^-20 * |v| > threshold`. The kernel `fma(h0, fma(w0, a, w1 * b), h1 * fma(w0, c, w1 * d))` is monotone in its four source values (the weights are at least 0 and rounding is monotone), so an output is at most the kernel applied to four copies of the block maximum `x`. That is `x` times weights that sum to 1 within `u = 2^-24`, through four roundings, so it stays below `x + 8 u |x| = x + 2^-21 |x|`. A block (the 2 x 2 sources of one output pixel) can therefore reach `value > threshold` only when its maximum is active. The test looks at each pixel's own magnitude, so a large value elsewhere in the map (a `-1e9` sentinel) does not widen the windows. The margin is needed: the kernel can round a map of values equal to or just below the threshold up above it (found by search: threshold 0.1 or -3.3 on small maps); `tests/cpp/test_masks.cpp` (`test_window_threshold_plateau`) fails without it.
- `"nearest"` and `"nearest_cv2"`: the output copies a source value, so a pixel is active exactly when `value > threshold`.
- A mask with no active source gets the empty crop `{0, 0}` at offset `{0, 0}`, as in the dense path.
- With `outside=True` and a ResizeCrop meta, everything outside the visible rectangle is set, so the canvas is decoded in full; with `outside=False` the window stays inside the rectangle.
- `masks_from_prototypes` and `paste_masks` still decode in chunks (their crop output is unchanged).

## Pairwise overlap, `fpp.box_iou` (v0.12, verified on supervision 0.32.3)

`fpp.box_iou(a, b, *, metric="iou", out=None)` returns the full `(N, M)` matrix of IoU or IoS. It follows supervision, not torchvision (`torchvision.ops.box_iou` rounds differently and has no IoS). `(N, 4)` with `(M, 4)` is HBB xyxy, `(N, 4, 2)` with `(M, 4, 2)` is OBB corners; mixed kinds and other shapes raise `ValueError`, and a flat `(N, 8)` array raises with the hint `reshape(-1, 4, 2)`. Bool, complex, string and object arrays raise `TypeError`; NaN and inf raise `ValueError`.

- **HBB** (`box_iou_batch`, probed): float64 arithmetic from the box values, then `astype(float32)`, so the result is **float32**. The kernel is `HbbGeometry::metric_sv` (the one used by supervision-mode NMS), and a float32 input is converted to float64 exactly, so float32 boxes stay float32 in the core. Integer, float16 and mixed-dtype inputs are computed as float64. Integer coordinates beyond 2**53 raise `ValueError` when supervision has its separate exact path: for HBB when both inputs are integer arrays (with a float input supervision casts to float64, as FastPiPo does), for OBB for each integer array. Two empty lists give an empty `(0, 0)` float32 matrix. Inverted boxes keep the documented difference: areas are clamped at 0.
- **OBB** (`oriented_box_iou_batch`, probed): the result is **float64**, clipped to `[0, 1]`, computed by `ObbGeometry::metric_sv` as in the OBB section above. In `box_iou(a, b)` row `i` of `a` is the clipping subject and row `j` of `b` is the clip polygon for every pair. When `a` and `b` are the *same array object*, supervision computes the pairs with `i <= j` (subject `i`, clip `j`, the diagonal included) and mirrors them, so the matrix is exactly symmetric; `a` and `a.copy()` compute every pair and differ from the symmetric matrix in the last bits (350 of 160,000 entries on the test data). `box_iou` reproduces both cases: it checks `a is b` on the arrays the caller passes (before any conversion). A float32 pair stays float32 in the core, every other dtype combination is float64; the golden tests cover both dtypes, mixed dtypes and integer corners.
- `out=` must be a writable, C-contiguous array of shape `(N, M)` and the result dtype that shares no memory with the inputs; N = 0 or M = 0 returns an empty matrix of the result dtype. The GIL is released during the computation.

## Pairwise mask overlap, `fpp.mask_iou` (v0.12, verified on supervision 0.32.3)

Since v0.18 the union follows supervision 0.33 (`a + (b - inter)`, exact); the paragraph below describes 0.32.3, which rounded `a + b`.

`fpp.mask_iou(a, b, *, metric="iou", out=None)` returns the `(N, M)` **float64** matrix of pixel IoU or IoS of two mask sets of one image. Inputs are dense bool `(N, H, W)` arrays or `fpp.CropMasks`, in any combination; uint8 and other dtypes raise `ValueError` (decision log 6 Dec 2026), and the image shapes must be equal.

- Dense (`mask_iou_batch`, `_mask_iou_batch_split`): the intersection is a matmul of the flattened pixels, and the areas are row sums, in float32 while `H * W <= 2**24` (exact counts) and in float64 above. IoU is `inter / ((area_a + area_b) - inter)` and IoS `inter / min(area_a, area_b)` in that dtype; a zero denominator gives 0 (`where=` plus `nan_to_num`). The result is float64 with the float32 quotient widened, the same rule as `overlap_value` in the core.
- `CompactMask` (`compact_mask_iou_batch`): the same counts and the same scalar formulas, with pairs whose bounding boxes do not overlap left at 0; the result is float64 and equal to the dense one (the golden tests check both against `mask_iou_batch`).
- FastPiPo counts the intersection of every pair on the crops (`cross_overlaps`): the crop rectangles are intersected, then the overlapping rows are ANDed eight bytes at a time. Pairs with disjoint rectangles need no pixel work. Dense input is converted to crops first (`CropMasks.from_dense`).
- N = 0 or M = 0 gives an empty float64 matrix. `out=` follows the rules of `fpp.box_iou` with dtype float64.

## v0.13 decoding rules (verified on torch 2.11, torchvision 0.26.0; probes in `4feadc5:benchmarks/python/probe_decode.py`)

### Probed tie orders and comparisons

- `torchvision.ops.nms` (CPU): scores are sorted descending with a **stable** sort (equal scores keep input order, probe: 5,000 scores rounded to 1/8 give exactly the stable order). `torch.sort(descending=True)` without `stable=True` is not stable, so the kernel is not a plain `torch.sort`. FastPiPo's kernel orders by `(-score, input index)`.
- A box suppresses a later one when `double(iou) > threshold`, where `iou` is float32 for float32 boxes. IoU equal to the threshold keeps both boxes. A float32 IoU of 0.2 (`0.20000000298023224` as a double) is kept at a threshold of exactly that double and suppressed at the next double below.
- Areas are `(x2 - x1) * (y2 - y1)` without clamping; the overlap width and height are `max(0, ...)`. Inverted boxes enter the IoU with their unclamped (possibly positive) areas, so `FastPiPo` runs the kernel as written and does not clamp.
- `batched_nms`: torchvision switches on `boxes.numel() > 4000` on CPU, that is more than 1,000 boxes. Both branches return the same keep list in the same order for 999, 1,000 and 1,001 random boxes with distinct scores. The vanilla branch (per-class loop, then `sort(descending=True)` of the kept scores) orders tied scores by an unstable sort (1,001 boxes with equal scores: the first rows are `672, 657, 658, ...`), which FastPiPo does not reproduce; it orders ties by input index. The coordinate-trick branch uses `offsets = class * (boxes.max() + 1)` in the box dtype. FastPiPo follows the CPU rule; torchvision on a GPU switches branches above 25,000 boxes (`numel() > 100000`) instead, so between 1,001 and 25,000 boxes a GPU reference runs the coordinate trick where FastPiPo runs the per-class loop (the results agree unless the float32 rounding of the class offset moves an IoU across the threshold).
- `torch.max(dim)` returns the first index on ties; `torch.where(cond)` on `(n, nc)` is row-major (anchor, then class ascending).
- **`torch.topk` and `torch.argsort(descending=True)` are not stable and their order on ties is not reproducible** (probes on 200,000 values rounded to 1/16 differ from the stable order for k = 100, 1,000 and 5,000; the small case `[0.5, 0.9, 0.5, 0.9, 0.5, 0.1, 0.9]` with k = 4 returns `[3, 6, 1, 4]`). FastPiPo orders ties by ascending index. A tie at a top-k, `max_nms` or `max_det` cut is "ambiguous" in the golden tests (counted, not a failure).

### Activation tolerance

- `1 / (1 + exp(-x))` in float32 NumPy vs `torch.sigmoid`: at most 4 ulp on 2,000,000 values in [-12, 12]. `S_SIGMOID = 4`.
- Max-subtracted float32 NumPy softmax vs `torch.softmax`: at most 7 ulp over 92 classes and 6 over 81 classes. `S_SOFTMAX = 8` (rounded up to an even number).
- Both are below the cap of 16 ulp.

### Ultralytics YOLO and end-to-end decoding (`fpp.decode_yolo`, `fpp.decode_end2end`; reference `non_max_suppression` 8.4.222 to 8.4.259)

- `max_det` defaults to 1000 since v0.18 (`PREDICT_MAX_DET` since Ultralytics 8.4.231, for `predict` and `export`; 8.4.222 and `train`/`val` use 300, pass `max_det=300`). The goldens pass the installed Ultralytics' default to both sides.

- Input is `(B, 4 + nc + E, A)`, rows `cx, cy, w, h`, class scores, extra channels. `nc = C - 4` unless `num_classes` is given; the channels after `4 + nc` are `E` extra channels. float32 is the compute dtype; float16, float64 and integer input is converted to float32 first (the goldens feed the reference the same float32 values).
- Candidate rule: the best class score `> score_threshold` (float32 compare, as torch compares a float32 tensor with a Python float). Best class is the first maximal class on ties; with `multi_label=True` (and `nc > 1`) every `(anchor, class)` with score `> score_threshold`, anchor-major then class ascending.
- `xywh -> xyxy`: `xy - wh / 2` and `xy + wh / 2` in float32 (bit-exact). The `classes` filter keeps rows whose class is listed. If more than `max_nms` rows remain, the `max_nms` highest scores are kept in score-descending order (ties by ascending anchor index; torch's `argsort` order on ties is undefined, so tied rows at a cut and the NMS order of tied rows are ambiguous in the goldens).
- NMS: boxes shifted by `class * max_wh` (0 when `class_agnostic`) in float32, then torchvision's `nms` rule on the shifted boxes (stable score order, suppress when IoU `>` threshold), then the first `max_det` rows. Rows come back in that order. `index` is the anchor.
- Result rows (boxes, scores, `extra`, labels, index, order) are bit-exact with the reference, except the tied-score ambiguity above.
- End-to-end `(B, N, 6 + E)`: rows with score `> score_threshold` and a class in `classes`, the first `max_det` in model order. Boxes are the model's xyxy as given.
- Not reproduced: `max_time_img` (a machine-dependent time limit).

### YOLO-OBB (`fpp.decode_yolo(rotated=True)`; reference `non_max_suppression(rotated=True)`)

- Input `(B, 4 + nc + 1, A)`: `cx, cy, w, h`, class scores, angle (radians) last. `nc = C - 5` unless `num_classes` is given. Boxes stay xywhr (`(K, 5)`, angle last, as Ultralytics returns `x, y, w, h` and the angle channel); nothing is converted to xyxy. The angle is the **last** channel (as in Ultralytics, whose `x[:, -1:]` it is); channels between the classes and the angle, when `num_classes` is below `C - 5`, come back in `extra`, otherwise `extra` is `None`.
- The class offset `class * max_wh` is added to `x` and `y` only. Suppression is `TorchNMS.fast_nms` with `batch_probiou`: rows sorted by score descending, and a row is dropped when **any** earlier row (suppressed or not) has probiou `>` the threshold with it. This differs from greedy NMS: a suppressed box still suppresses. A row's fate depends only on the rows before it, so FastPiPo stops at the first `max_det` survivors (the rows a `max_det` cut keeps), which makes the cost milliseconds for spread-out boxes; the worst case (one dense cluster) is quadratic in the candidates.
- probiou is evaluated in float32 in Ultralytics' operation order with NumPy's `cos`, `sin`, `exp`, `log` and `sqrt`. It is not bit-exact with torch: on 400 random xywhr boxes the largest absolute difference off the diagonal is 8e-7; two identical boxes cancel inside the formula and differ by up to 7e-5 (their value is about 0.9995). A pair within 1e-5 of the threshold is "ambiguous" in the goldens.
- `meta=` maps as `ops.scale_boxes(..., xywh=True)`: `x` and `y` lose the pad and divide by the per-axis scale, `w` and `h` divide by the per-axis scale, the angle is unchanged, nothing is clipped.

### DETR decoders (`fpp.decode_detr`, `fpp.decode_detr_topk`; reference transformers 5.26.0 image processors)

- `decode_detr`: `DetrImageProcessor.post_process_object_detection`. `softmax(logits, -1)`, the last class is "no object" and is dropped, then the max and the first argmax over the remaining classes; queries with a score `> threshold` in query order. Scores come from a max-subtracted float32 NumPy softmax: within `S_SOFTMAX = 8` ulp of torch. `index` is the query.
- `decode_detr_topk`: `RTDetrImageProcessor` (`use_focal_loss=True`, `k = Q`), `DeformableDetrImageProcessor` and `ConditionalDetrImageProcessor` (`top_k = 100`, capped at `Q * C`). Sigmoid, the `k` largest of the flattened `Q * C` scores, label `flat % C`, query `flat // C`, then `score > threshold`. Because the list is sorted, thresholding before or after the cut gives the same rows. Scores are within `S_SIGMOID = 4` ulp. Ties at the cut follow ascending flat index; torch's `topk` order on ties is not defined (ambiguous in the goldens). DAB-DETR is not covered (no post-processor in transformers 5.26.0).
- Boxes: `cxcywh -> xyxy` as `(c - 0.5 * size, c + 0.5 * size)` in float32, then times `(w, h, w, h)` of `target_sizes` in float32 (`(height, width)` pairs, a list or a `(B, 2)` tensor give the same values). Bit-exact with the reference. Without `target_sizes` the boxes stay normalized and `meta=` raises `ValueError`.

### Anchors (`fpp.grid_anchors`, `fpp.ssd_default_boxes`; reference torchvision 0.26.0 `AnchorGenerator`, `DefaultBoxGenerator`)

- `grid_anchors`: the cell anchors of a level are float32 `-ws, -hs, ws, hs` over 2 rounded half to even (`h_ratio = sqrt(aspect_ratio)`, `w_ratio = 1 / h_ratio`, `ws = w_ratio * size`), ratio-major then size. Strides are `image_size // feature_size` per level with floor division on the **padded batch size**, so a feature map that is not an exact divisor (13 x 17 at 800 x 1088) gets stride 61 x 64. Rows are level-major, cell (row-major), anchor. Bit-exact with `AnchorGenerator` (goldens at 800 x 1088, 512 x 640, 800 x 1000, 333 x 517, 200 x 280).
- `ssd_default_boxes`: default boxes in `(cx, cy, w, h)` from float32 shifts `(index + 0.5) / feature_size` (or `/ (image_size / step)` with `steps`), width-height pairs computed in float64 and rounded to float32 (clamped to [0, 1] with `clip`), then `(c -+ 0.5 * size) * (W, H)` in float32. Bit-exact with `DefaultBoxGenerator` for SSD300, SSDlite and custom `scales`, `steps`, `min_ratio`, `max_ratio` and `clip`.
- Presets (`_TV_ANCHORS`, checked against the installed builders in the goldens): RetinaNet sizes `(x, int(x * 2 ** (1 / 3)), int(x * 2 ** (2 / 3)))` for 32 to 512 with ratios `(0.5, 1.0, 2.0)`; FCOS sizes 8 to 128 with ratio 1.0; SSD300 `[[2], [2, 3], [2, 3], [2, 3], [2], [2]]` with scales `[0.07, 0.15, ..., 1.05]` and steps `[8, 16, 32, 64, 100, 300]`; SSDlite `[[2, 3]] * 6` with `min_ratio=0.2`, `max_ratio=0.95`.

### torchvision decoders (`fpp.decode_faster_rcnn`, `decode_retinanet`, `decode_fcos`, `decode_ssd`; reference torchvision 0.26.0 `postprocess_detections`)

Defaults are those of the builders (`fasterrcnn_resnet50_fpn`, `retinanet_resnet50_fpn`, `fcos_resnet50_fpn`, `ssd300_vgg16`), checked against the installed models: Faster R-CNN `0.05 / 0.5 / 100`, RetinaNet `0.05 / 0.5 / 300` with `topk_candidates=1000`, FCOS `0.2 / 0.6 / 100` with `1000`, SSD `0.01 / 0.45 / 200` with `400` (SSDlite overrides `0.001 / 0.55 / 300 / 300`).

- **Box coder** (`BoxCoder.decode_single`, float32): `ctr = a1 + 0.5 * width`, `dx = rel / wx`, `dw = min(rel / ww, log(1000 / 16))`, `pred_ctr = dx * width + ctr`, `pred_w = exp(dw) * width`, corners `pred_ctr -+ 0.5 * pred_w`. Weights `(10, 10, 5, 5)` for Faster R-CNN and SSD, `(1, 1, 1, 1)` for RetinaNet. NumPy's `exp` differs from torch's by an ulp or two; the boxes of these three families are compared within 2 ulp **of the box's largest coordinate** (a coordinate such as `ctr - w / 2` that results from a cancellation is off by whole ulps of its own magnitude; the largest difference measured is 3e-5 pixels on a 640-pixel image).
- **FCOS** uses `BoxLinearCoder(normalize_by_size=True)`: `ctr = 0.5 * (x1 + x2)`, `rel * (w, h, w, h)`, `ctr -+ rel` (no `exp`): bit-exact. The score is `sqrt(sigmoid(cls) * sigmoid(ctrness))` (within 8 ulp of torch).
- **Selection**: RetinaNet and FCOS go level by level (`level_sizes`): activate, keep `> score_threshold`, take the `topk_candidates` best of the level (score descending, ties by ascending flat index), decode and clip (`clamp(0, width)`, `clamp(0, height)` of the image's own size, while anchors come from the padded batch), then one class-aware NMS over the concatenated levels and the first `max_det`. SSD softmaxes, then per class `1 .. C - 1` the same threshold and top-k, then NMS. Faster R-CNN softmaxes, decodes every class, clips, drops the background column, thresholds in proposal-major order, removes boxes with a side `< 0.01` (after clipping), then class-aware NMS and `max_det`. The NMS is the `batched_nms` rule of `fpp.nms(semantics="torchvision")` (coordinate trick up to 1,000 boxes, per-class loop above).
- `index`: the global anchor row (RetinaNet, FCOS, SSD) or the row within `proposals[i]` (Faster R-CNN). `max_time_img`-style limits do not exist here.
- **Back to the original image**: `original_sizes=` applies `resize_boxes` (`ratio = float32(original) / float32(image_size)` per axis, multiply; bit-exact with `GeneralizedRCNNTransform.postprocess`); `meta=` applies `meta.to_original(clip=True)`; both together raise `ValueError`.
- **Tied scores** (INT8 or fp16 heads): torch's `topk` and the sort inside `batched_nms` above 1,000 boxes order ties in an undefined way; FastPiPo orders them by ascending index. With logits rounded to 1/4 and 1/16 the decoders return the same number of rows and the same score sequence as torchvision, and 78% (RetinaNet, 1/4) to 100% of the rows are identical (`test_tied_scores_*` in `tests/python/golden/test_decode_torchvision_golden.py`). The `max_det` cut after NMS is affected when more than 1,000 boxes reach `batched_nms`.
- Not reproduced: the RPN stage of Faster R-CNN (pass the proposals), Mask R-CNN mask pasting, Keypoint R-CNN heatmaps.

## v0.14 keypoint rules (reference mmpose 1.3.2 `evaluation/functional/nms.py`; probes in `4feadc5:benchmarks/python/probe_keypoints.py`)

The reference file is loaded from the pinned wheel by `tests/python/golden/mmpose_reference.py` (sha256 in `requirements-mmpose.txt`); mmpose is never installed. mmpose's last release is 1.3.2 (7 Dec 2024) and stays the reference so the goldens stay stable.

### OKS NMS (`fpp.oks_nms`)

- `oks_iou`: `vars = (2 * sigmas) ** 2` in float64; per keypoint `e = (dx² + dy²) / vars / ((a_g + a_d) / 2 + np.spacing(1)) / 2`; the result is `sum(exp(-e)) / count`, stored in a float32 array. A `visibility_threshold` keeps pairs whose third values are both `>` it (a strict comparison in the keypoint dtype: `float32(0.3) > 0.3` is false for a float32 array); count 0 gives 0.
- `dx`, `dy`, their squares and their sum are computed in the keypoint dtype (float32 stays float32) and widened at the division by `vars`. The kernel is compiled with `-ffp-contract=off`, so the float32 square-and-add has no fused multiply-add.
- `oks_nms`: order `scores.argsort()[::-1]`; keep the head, keep the others with `oks <= thr` where the comparison is **float32** against `float32(thr)` (a float32 array against a Python float compares in float32 on NumPy 1.26 and 2.x). `float32(0.8) > 0.8`, so an OKS stored as `float32(0.8)` stays in the queue at `thr = 0.8`. The default `threshold=0.9` is `CocoMetric`'s `nms_thr`; `oks_nms` itself has none.
- `threshold` must lie in [0, 1] (an OKS is in that range; outside it every other instance or none would be suppressed). `soft_oks_nms` has no range for `sigma` beyond positive and finite as a float32.
- An empty list or a `(0,)` array is N = 0 and gives empty results (K is unknown then, so `sigmas` is not checked).
- `areas=None` uses `CocoMetric`'s fallback, `(max x - min x) * (max y - min y)` over the instance's keypoints, in float64.
- Scores and areas keep float32 or float64 (an exception to "scores take the boxes dtype"): the rounding of `(a_g + a_d)` for float32 areas and the dtype of the soft rescore decide bits in the reference.
- Result `boxes` are the keypoint extents; `keypoints` are the kept rows; `groups` list, per keeper, the instances it removed in processing order.

### Probed facts

- **Integer keypoints** become float32 (the dtype policy), where mmpose squares integer arrays as integers: the results differ only when a squared difference exceeds 2**24.
- **Tie order** (`probe tie_order`). `scores.argsort()[::-1]` visits tied scores in descending input index when all scores are equal and N is at most 17 (both NumPy 2.5.4 and 1.26.4). With all scores equal and N = 100 or 5,000 it is descending on NumPy 2.5.4 and not on 1.26.4; with four distinct values it equals the stable reversed order on neither (quicksort and AVX-512 argsort are unstable). FastPiPo's rule is fixed: score descending, ties by descending input index (`np.argsort(kind="stable")[::-1]`). Golden tests use distinct scores; an all-tied case is compared only where this machine's `argsort` matches the rule.
- **`exp`** (`probe exp`). libm `exp` differs from NumPy's float64 `exp` on 5 % of elements (`math.exp` against `np.exp`, 1.7 million values), but the float32-stored mean of 17 terms differed in none of 100,000 pairs (the worst float64 gap of a mean was 2.2e-16, far below the float32 spacing). The kernel uses libm `exp`; a pair whose float32 OKS lands exactly on a rounding boundary can differ, so goldens count OKS values within 1e-6 of the threshold as ambiguous.
- **Area promotion** (`probe area_promotion`). The denominator `(a_g + a_d) / 2 + np.spacing(1)` is float64 for float32 and float64 areas on NumPy 2.5.4 and 1.26.4. For float32 areas the sum `a_g + a_d` rounds to float32 first (the halving is exact), on both versions. The kernel takes this as the `area_f32` flag, set when the `areas` array is float32; the flag does not depend on the NumPy version.
- **Pairwise sum** (`probe pairwise_sum`). The sum of the float64 `exp(-e)` terms equals NumPy's `add.reduce` order (sequential below 8, eight accumulators up to 128, halves above) bit for bit for K = 7, 8, 9, 17, 133 and 200 on 20,000 random vectors each (both NumPy versions).

### Soft OKS NMS (`fpp.soft_oks_nms`)

- `soft_oks_nms`: order `scores.argsort()[::-1]`, `scores = scores[order]`; each step takes the head `i`, computes the OKS of the rest against it (float32), then `scores = scores[1:] * np.exp(-overlap ** 2 / thr)` and re-sorts the rest with `argsort()[::-1]`; it stops at `max_dets` kept (default 20). `thr` is a Python float, so the division and the `exp` run in **float32** (`float32(thr)` in the denominator); the product with the scores is float64 for float64 scores and float32 for float32 scores. FastPiPo names `thr` `sigma` (default 0.9), as `fpp.soft_nms` does.
- Every re-sort visits tied scores in descending queue position (the stable reversed order, as for the first sort). A tie at a re-sort is ambiguous against mmpose.
- The result has the layout of `soft_nms` (`SoftNmsResult`): `keep` the kept instances in input order and `scores` `(N,)` in input order and the dtype of the input scores, where a kept row holds the score it had when it was kept (mmpose returns only the indices) and a row the `max_det` cut left in the queue holds its last rescored value. `order` is `keep` in the order the instances were kept, which is mmpose's return value and what the goldens compare.
- A rescored NaN (an OKS of 0 / 0, which needs an area sum of exactly `-2 * spacing(1)`) sorts first, as NumPy's `argsort()[::-1]` puts NaN first, and ties among NaN follow the descending-position rule; the comparator stays a strict weak order.
- **`S_SOFT_OKS = 8`.** NumPy's float32 `exp` (SIMD) differs from libm `expf` by at most 2 ulp (`probe soft_exp`: 2,000,000 values in `[-1/sigma, 0]`, 40 % of them differ, on both NumPy versions). Each kept row has been rescored by every earlier kept row it overlaps, so the errors add: the worst kept score over 37 golden cases (N up to 2,000, up to 500 rescorings) differs from mmpose's by 6.25 float32 ulp (relative to the score, in units of 2^-23). The bound is that value rounded up to an even number; below the cap of 16.
- In the goldens a `keep` mismatch is ambiguous only when the two highest rescored scores of some step lie within `4 * S_SOFT_OKS` float32 ulp of each other.

### Carrying keypoints (`keypoints=`)

- `fpp.nms`, `fpp.greedy_nmm` and `fpp.soft_nms` take `keypoints=` `(N, K, D)`, one row per box, any semantics and box shape. The boxes (or masks) decide the overlap; `result.keypoints` is `keypoints[result.keep]`. A greedy NMM group keeps its **keeper's** keypoints: no reference defines a keypoint merge (invisible joints, per-joint scores), so nothing is averaged or unioned. `nms(max_det=)` cuts the keypoints with the rows.
- `merge_tiles(keypoints=)` shifts each row's keypoints by its tile offset: the add runs in float64 on x and y and the result is cast back to the keypoint dtype (no reference exists; the box shift of `semantics="supervision"` uses NumPy promotion, which for float32 boxes with integer offsets also ends in a float64 add). Columns after the second (a score, a visibility) are copied. A keypoint at `(0, 0)`, supervision's "missing" marker, is shifted like the others. `keep` refers to input rows, so with `semantics="sahi"` the rows dropped by the clamp never appear and the keypoints stay aligned. `method="wbf"` with `keypoints=` raises `ValueError`.
- Keypoints that are only carried (`keypoints=` of `nms`, `greedy_nmm`, `soft_nms`, `merge_tiles` without OKS) are not read: NaN, inf and `K = 0` are accepted (supervision marks undetected joints with zeros or NaN); `D` must be 2 or 3 and the row count must match the boxes. The OKS functions read the values and reject NaN, inf and `K = 0`.
- `merge_tiles(metric="oks")` (methods `nms`, `soft_nms`, class-agnostic) runs `oks_nms` or `soft_oks_nms` on the shifted keypoints with each row's box area `(x2 - x1) * (y2 - y1)` in float64, each side clamped at 0 (an inverted box has area 0, as everywhere in FastPiPo), as the scale, as `CocoMetric` does with a box area. Defaults 0.9 (`threshold` or `sigma`), soft-NMS keeps every row. `result.boxes` are the shifted input boxes of the result rows. No shift clamp or filter applies.
- Known limit: a person cut by a tile border has a partial skeleton; its OKS against the full one can stay under the threshold, so two instances survive.

### Mapping points (`ImageMeta.points_to_original`, `points_to_input`)

`(..., D >= 2)` arrays; the first two columns use the offsets and scales of `to_original` / `to_input` with the same float arithmetic (`(x - ox) / sx`, `x * sx + ox` in the array dtype). `clip=True` clamps x to `[0, w]` and y to `[0, h]` of `orig_shape`. `BatchMeta` takes an `image_index` with one entry per leading row.

### YOLO-pose and end-to-end pose keypoints (`keypoint_shape=`; reference Ultralytics 8.4.222 `PosePredictor.construct_result`, `ops.scale_coords`)

- `pred[:, 6:].view(n, *kpt_shape)` after NMS: with `keypoint_shape=(K, D)` the last `K * D` extra channels become `DetectionResult.keypoints` `(n, K, D)` float32; `extra` keeps the channels before them (None when none are left). `decode_yolo` with `num_classes=None` takes the classes as the channels left after the keypoints (`nc = C - 4 - K * D`); pass `num_classes` when other extra channels exist. `D` is 2 or 3; `rotated=True` raises; `K * D` above the available channels raises. The inferred class count is a function of `keypoint_shape`, so a wrong shape gives a wrong count; a count other than 1 emits a `UserWarning` (pose models have one class unless trained otherwise; pass `num_classes` to silence it).
- With `meta=`, keypoints go through `ImageMeta.points_to_original(clip=True)`: subtract the pad, divide by the scale (float32 scalars, as torch applies a Python float to a float32 tensor), clip x to `[0, w]` and y to `[0, h]`. The third column is untouched. This is bit-exact with `ops.scale_coords(img_shape, kpts, orig_shape)` for the Letterbox preset (golden: four original sizes, keypoints placed in and beyond the pad, decoded `index` equal to `return_idxs`), and for the end-to-end branch.

### Keypoint R-CNN heatmaps (`fpp.decode_keypoint_rcnn`; reference torchvision 0.26.0 `keypointrcnn_inference`, `heatmaps_to_keypoints`, `resize_keypoints`)

- Per ROI: `widths = max(x2 - x1, 1)`, `heights` likewise (float32, so a sub-pixel or inverted box gets a 1 x 1 map), rounded up with `ceil`; `width_correction = widths / ceil(widths)`; the `(nk, H, W)` maps are upsampled to `(ceil(heights), ceil(widths))` with `F.interpolate(mode="bicubic", align_corners=False)`; the keypoint is the argmax of the flattened upsampled map; `x = (x_int + 0.5) * width_correction + x1` and `y` likewise in float32; visibility 1; the score is the upsampled value at the argmax. `original_sizes` maps boxes with `resize_boxes` and keypoints with `resize_keypoints` (ratios `float32(new) / float32(orig)`).
- **`argmax` ties** (`probe argmax_ties`): torch's `argmax(dim=1)` on a flattened map returns the first maximum (0 of 85 rows differ from NumPy's first maximum on maps rounded to 1/4).
- **Bicubic kernel** (`probe bicubic`, torch 2.11.0+cpu on x86-64 with AVX-512; 1,266,440 values over 10 output sizes from 1 x 1 to 600 x 400). A plain float32 evaluation of the cubic formula differs from torch in 1,070,697 of them (about 85 %, up to tens of ulp). The sequence below, with the fused multiply-adds the compiler chose for torch's kernel, differs in none; the C++ kernel (`include/fastpipo/decode/heatmaps.hpp`) uses `std::fma` for each fused step, so the result does not depend on the compiler's contraction or on the CPU:
  - scale `float(in) / float(out)`; source index `fma(scale, float(i) + 0.5f, -0.5f)`; `idx = min(floor(src), in - 1)`, `lambda = clamp(src - idx, 0, 1)`; taps `idx - 1 .. idx + 2` clamped to the border;
  - `A = -0.75f`; `c1(x) = (fma(A + 2, x, -(A + 3)) * x) * x + 1`; `c2(x) = fma(fma(A, x, -5A), x, 8A) * x + (-4A)`; weights `c2(l + 1), c1(l), c1(1 - l), c2((1 - l) + 1)`;
  - each tap sum is `fma(t3, w3, fma(t2, w2, fma(t0, w0, t1 * w1)))`; the width pass runs first, then the height pass.
  The fusion pattern is a property of one compiled torch kernel. Other torch builds (CPU dispatch to AVX2, other compilers, aarch64) may fuse differently; `tests/python/golden/test_decode_keypoint_rcnn_golden.py::test_bicubic_kernel_is_bit_exact_here` isolates the claim, so a build that differs fails that test alone. The planned fallback for such a build is an ulp bound (cap 16).
- The score and the position are bit-exact in the golden tests (batch of 2 images, 58 boxes between 1 and 600 px with a sub-pixel, an inverted and a one-pixel box, 56 x 56 / 28 x 28 / 64 x 48 maps, 1 to 17 keypoints); no ambiguity exemption is used.
- A ROI above 2**26 upsampled cells, or one whose width pass (`H * ceil(width)` floats) is above that, raises `ValueError` before anything is allocated (torch would need the memory; no real ROI is near it). NaN or inf in the detection boxes raises `ValueError`.

### supervision adapter (`fastpipo.supervision.key_points_with_nms`, `key_points_with_oks_nms`; reference supervision 0.32.3 `KeyPoints.with_nms`)

- `key_points_with_nms` is bit-exact with `KeyPoints.with_nms` (golden: IoU and IoS, class-aware and agnostic, `visible` given or not, skeletons with zero and NaN joints and with no valid joint, float32 and float64 confidences, thresholds 0.3 to 0.8). A skeleton's box is the extent of its valid keypoints (x and y finite and not both zero, and `visible` when set), float32, the zero box when none is valid, then supervision's box NMS (`semantics="supervision"`); survivors stay in input order through `key_points.select`. A missing `detection_confidence` or `class_id`, non-float confidences or a threshold outside [0, 1] go to supervision's own method, so the error is supervision's.
- `key_points_with_oks_nms` has no supervision reference: it is `fpp.oks_nms` (or `soft_oks_nms` with `soft=True`, `threshold` as `sigma`) on `xy[..., :2]`, with `detection_confidence` as scores and the box area of each skeleton as the OKS scale. A missing joint (at `(0, 0)`, with a non-finite coordinate, or with `visible` False) is left out of the OKS as it is left out of the box: the adapter passes a validity column and `visibility_threshold=0.5` to the array function (so a NaN joint does not raise). `visibility_threshold` additionally counts only pairs whose `keypoint_confidence` is above it. Survivors stay in input order; `soft=True` replaces `detection_confidence` by the rescored value at keep time (as `Detections.with_soft_nms` replaces the confidence). `max_det` other than the default raises `TypeError` unless `soft=True`.

### Criterion of the golden tests

`keep` equal in order. A case where an instance has an OKS within 1e-6 of the threshold against another is ambiguous and counted (at most 10 % of the cases; none occurred in the 30 generated cases). Tests run on NumPy 2.5.4 and 1.26.4.

## v0.15 top-down rules (references rtmlib 0.0.16 and transformers 5.26.0; probes in `4feadc5:benchmarks/python/probe_top_down.py`)

### Crop geometry and crops (`fpp.TopDownMeta`, `fpp.top_down_crop`)

- **Same expressions, same dtypes, per box.** Both references mix NumPy scalars, arrays and Python floats, and NumPy 1.26 and 2.x promote `float32 scalar * Python float` differently (float64 and float32). `TopDownMeta.from_boxes` therefore runs each reference's own sequence of operations on one box at a time, so the bits match on both NumPy versions; goldens cover float32 arrays, float64 arrays and Python lists.
- **rtmlib rule** (`pose_estimation/pre_processings.py`): `center = (x1 + x2, y1 + y2) * 0.5`, `scale = (x2 - x1, y2 - y1) * padding`, aspect fix `w > h * ratio ? (w, w / ratio) : (h * ratio, h)` with `ratio = in_w / in_h`, then `get_warp_matrix(rot=0)`: three float32 point pairs into `cv2.getAffineTransform` (float64 matrix). Centers and scales keep the dtype of the box array (a list of floats is float64; integer boxes give float64). `model_input_size` of rtmlib is `(w, h)`; FastPiPo's `input_size` is `(h, w)`.
- **transformers rule** (`VitPoseImageProcessor`): COCO `(x, y, w, h)` boxes; `center` and `scale` float32 (`scale = (w, h) / 200 * padding` after the model's aspect fix), matrix from `get_warp_matrix(0, center * 2, (in_w, in_h) - 1, scale * 200)` stored as float32 and widened to float64 in `matrices`.
- **Degenerate boxes.** A box with zero width and height, or a negative width or height, raises `ValueError` (both references would divide by zero or build a singular or mirrored matrix). A box thin in one axis is valid: the aspect fix gives it a positive scale.
- **rtmlib crop**: `cv2.warpAffine(INTER_LINEAR)`, border 0, as rtmlib calls it. Bit-exact for the same OpenCV build (OpenCV 5.1 computes in float; 4.x uses fixed point and can differ by several levels, so goldens pin `opencv-python==5.1.0.95`). A box entirely outside the image gives an all-zero crop. OpenCV 5.1.0 itself can return other pixels when several threads call `warpAffine` at once and its own thread count is above 1 (seen in about 6% of the calls on 64 crops, up to 12 pixels each; not in 4.13.0, 4.14.0 or 5.0.0); `cv2.setNumThreads(1)` avoids it.
- **transformers crop** (probe `crop`, 1,002 random boxes inside, across and outside a 480 x 640 image, 192 x 256 crops): scipy's `mode="constant"` returns 0 for any sample outside `[0, n - 1]`, while cv2 blends the one-pixel fringe with the border value (differences up to 253 on boxes across the border). `top_down_crop` sets every pixel whose source position (inverse matrix, float64) lies outside `[0, W - 1] x [0, H - 1]` to 0. Result: at most 1 level per pixel on every box, and the fraction of values off by 1 is 5.8e-6 (inside), 3.6e-6 (across) and 0 (outside); the golden allows 1e-4. Differences come from scipy computing in float64 and cv2 in float32. uint8 images only.
- `points_to_original` inverts each row's matrix in float64 (`np.linalg.inv`); within 1e-9 of `cv2.invertAffineTransform`.
- **argmax ties** (probe `argmax`): `np.argmax` returns the first maximum on both reference paths (SimCC rows, flattened ViTPose maps).

### Model-input normalization (`Normalize(arithmetic="float64")`, `Normalize.transformers`)

- **rtmlib** normalizes the crop as `(uint8 - mean) / std` with float64 `mean` and `std` and feeds the model `float32` of that. `Normalize(1.0, mean, std, arithmetic="float64")` computes `(double(v) / divisor - mean) / std` in float64 and rounds once to float32, so the 256-entry uint8 table equals rtmlib's bits; FastPiPo's default float32 arithmetic differs in the last bit on 165, 103 and 99 of the 256 values of the three channels (rtmlib's constants). `"float64"` needs uint8 input, float32 output and no `quantize` (`ValueError` otherwise); presets and `per_image` keep float32 and take no `arithmetic` keyword. A pad value is computed with the same float64 expression. The default (`"float32"`) is absent from `to_dict`, so dicts written before v0.15 load unchanged.
- **transformers** fuses the rescale into the constants: `mean' = float32(float32(mean) * float32(1 / rescale_factor))`, `std'` likewise, then `(x - mean') / std'` in float32. `Normalize.transformers(image_mean, image_std, rescale_factor=1 / 255)` builds `Normalize(1.0, mean', std')`; golden: `pixel_values` of `VitPoseImageProcessor` equal the Preprocessor's output bit for bit on the processor's own crops.

### SimCC (`fpp.decode_simcc`; reference rtmlib 0.0.16 `get_simcc_maximum`, `RTMPose.postprocess`)

- Per row: first maximum of each axis (`np.argmax`, first index on ties; C++ `row_argmax`), `score = 0.5 * (max_x + max_y)` in the input dtype (float32 stays float32), location float32 and `-1` where `score <= 0` (also for a score of exactly 0). The location then goes through `loc / split_ratio / (in_w, in_h) * scale + center - scale / 2` as it does for every other row, so an occluded joint maps to a point near the box's top-left corner and keeps its score; callers filter on the score. Keypoints are float64 (the tuple division promotes), scores keep the input dtype.
- Since v0.20 one C++ pass per row finds the first maximum and checks for NaN and inf (`row_argmax_finite`); the score uses the element at that index. Where a row's maximum is a zero present with both signs, `np.amax` may return either zero (NumPy's choice depends on its SIMD path), so the sign of a score of exactly 0 can differ from rtmlib's; the location is `-1` either way. Validation order changed with the fused check: a non-finite value is reported after the dtype, shape and meta checks of both inputs, not before.
- The golden calls `RTMPose.postprocess` per box, as rtmlib does, on Gaussian blobs plus noise with some all-nonpositive rows: bit-exact for K = 17 and 133, float32 and float64 outputs, 256 x 192 and 384 x 288 inputs, boxes given as float32 and float64 arrays, on NumPy 2.5.4 and 1.26.4. rtmlib's `scale` and `center` are float32 or float64 as the boxes were, which the meta keeps.

### 3D SimCC (`fpp.decode_simcc_3d`, v0.25; reference rtmlib 0.0.16 `get_simcc_maximum3d`, `RTMPose3d.postprocess`)

- As the 2D decoder with three axes, except the score: `min(max_x, max_y)` instead of the mean. The z maximum does not count. A
  score `<= 0` puts all three locations at `-1`.
- `keypoints_simcc = location / split_ratio` (float32). `keypoints_3d` is a copy with `z = (z / (in_h / 2) - 1) * z_range`, float32;
  its x and y stay in pixels of the model input. `keypoints` (rtmlib's `keypoints_2d`) goes through the 2D map to the image, float64.
- `z_range` is 2.1744869 as in rtmlib, whose z axis has the length `split_ratio * in_h`.
- mmpose's RTMW3D codec computes the same without DARK (`use_dark=False`).

### Flip testing (`fpp.average_flipped_heatmaps`, `fpp.average_flipped_simcc`, v0.25; references mmpose 1.3.2 `flip_heatmaps`, `flip_vectors`, transformers `flip_back`)

- The output for the mirrored crop is mirrored back: `flipped[:, flip_indices]` reversed on the x axis (the y vectors of
  SimCC only exchange their keypoints). The result is `(a + b) * 0.5` in the dtype of the outputs, and is then decoded as usual.
- `shift=True` is mmpose's `shift_heatmap`: the mirrored-back maps move one column to the right and the first column stays.
- transformers' `flip_back` takes pairs and does the same without the shift; the caller averages.
- mmpose's modes `udp_combined` and `offset` (maps with offset channels) are not included: FastPiPo has no decoder for
  them. The head of RTMW3D in mmpose has no flip test, so there is no reference for a z axis.
- FastPiPo requires `flip_indices` to be its own inverse; mmpose checks only the length.

### ViTPose heatmaps (`fpp.decode_vitpose`; references transformers 5.26.0 `keypoints_from_heatmaps` and rtmlib 0.0.16 `ViTPose.postprocess`)

- **Two rules, from `meta.rule`.** Both take the first maximum of each flattened map (`np.argmax`, first index on ties; `-1` where the maximum is not above 0, or above `score_threshold` for rtmlib), blur the maps, clip to `[0.001, 50]`, take the log, pad by one pixel with edge values, and refine the integer location with the DARK gradient and Hessian (`inv(H + eps * I)` with the float32 `eps`). They differ in the blur and the map back:
  - `transformers`: `scipy.ndimage.gaussian_filter(sigma=0.8, radius=(kernel - 1) // 2, axes=(0, 1))`, then `transform_preds`: `coords * (scale * 200 / (size - 1)) + center - scale * 100` in float32; keypoints float32.
  - `rtmlib`: `cv2.GaussianBlur(map, (kernel, kernel), 0)` (sigma `0.3 * ((kernel - 1) / 2 - 1) + 0.8` = 2.0 for kernel 11, border reflect-101), then `coords / (size - 1) * scale + center - scale / 2` in float64; keypoints float64. rtmlib crops with the non-UDP matrix and maps back with the UDP `size - 1`; FastPiPo reproduces that.
- **Blur kernel** (probe `blur`: 10,000 random float32 maps each of 1 x 1, 2 x 3, 64 x 1, 1 x 9 and 1,000 each of 64 x 48 and 96 x 72, scipy 1.18.1 on x86-64): the C++ `gaussian_reflect` is bit-exact with scipy (0 of 17.4 million values differ). It follows scipy's `NI_Correlate1D` for a symmetric kernel: the float32 line is read as float64, the centre tap comes first, then the pairs `(in[i - j] + in[i + j]) * w[j]` from the outermost `j = radius` to `j = 1` (not nearest first), float64 accumulation, float32 storage after each axis (rows, then columns); "reflect" extends periodically for sides shorter than the radius. The weights are computed in NumPy as `_gaussian_kernel1d` does. A scipy build that fuses multiply-adds (aarch64) may differ in the last bit; no CI job runs the scipy goldens on aarch64, so this is untested, and the golden would then fail (the planned fallback is an ulp bound, cap 16).
- **Joints at -1 are decoded per box (decision of 8 Dec 2026).** A -1 location indexes the padded maps at flat positions below zero, which NumPy wraps to the end of the flattened array. Both references wrap inside the array of the call; rtmlib calls with one box, transformers with all boxes of the image. FastPiPo wraps inside each box's own maps, which equals rtmlib and transformers called with one box; transformers called with several boxes reads the previous box's maps for those joints (score <= 0). In the golden (6 boxes, K = 17), 3 of 19 wrapped joints differ between the two ways of calling transformers; every other value is equal. The refinement runs per box with the shapes of the references' own B = 1 call (`np.einsum`, `np.linalg.inv` and `np.log` may take different SIMD paths for other shapes).
- Maps need `H, W >= 2` (both references divide by `size - 1`) and `K >= 1`. The flat index in the references is float32 (`index += ...`): exact for `K * (H + 2) * (W + 2) < 2**24`, which holds for every real model (133 x 98 x 74 = 0.96 million).
- Goldens: transformers per box on 17 and 133 keypoints, 64 x 48, 96 x 72 and 5 x 7 maps, float32 and float64 boxes; rtmlib per box with `score_threshold` 0 and 0.3; dead, zero, flat, corner and edge maps in both; the rtmlib rule is bit-exact on NumPy 2.5.4 and 1.26.4; the transformers rule was run on NumPy 2.5.4 only (transformers and scipy are installed in the `golden-ml` job, which runs NumPy 2.x; the NumPy 1.26 legs and the ARM, macOS and Windows jobs skip those goldens).

### RTMO (`fpp.decode_rtmo`, `Letterbox(rounding="floor")`; reference rtmlib 0.0.16 `RTMO.preprocess`, `RTMO.postprocess`, `object_detection.post_processings.nms`)

- **Post-processing.** Boxes and keypoint coordinates are divided by `ratio`; rows with `score > score_threshold` go to rtmlib's `nms`: areas `(x2 - x1 + 1) * (y2 - y1 + 1)`, overlap extents `max(0, min(x2) - max(x1) + 1)`, `ovr = inter / (area_i + area_j - inter)`, and a later row is kept when `ovr <= threshold` (a NaN overlap suppresses it). Everything stays float32 for float32 outputs (probed on NumPy 1.26.4 and 2.5.4: `np.maximum(0.0, f32)`, the products, the division and `f32 / ratio` stay float32, and `f32 <= 0.45` compares as `float32(0.45)`), so the kernel takes `float32(threshold)`. `scores > score_threshold` compares in float32 the same way.
- **Order.** rtmlib sorts with `scores.argsort()[::-1]`, which is not stable. FastPiPo visits rows by `np.argsort(kind="stable")[::-1]` (equal scores by descending index). The golden requires distinct scores above the threshold and counts a pair whose overlap is within 1e-6 of the threshold as ambiguous (6 of the 18 bit-exact cases at N = 8,400 contain one such pair and are equal anyway); with 300 rows and many tied scores FastPiPo kept 50 rows and rtmlib 49.
- **Empty result.** When no row survives FastPiPo returns `M = 0`; rtmlib returns one all-zero keypoint row. The model outputs are never modified (rtmlib divides `det_outputs` in place). Raw outputs are converted to float32 like the other decoders.
- **Preprocessing.** rtmlib truncates the resized size with `int()` where `Letterbox` rounds half to even. `Letterbox(size, center=False, pad_value=114, rounding="floor")` with `Normalize()` (divisor 1, mean 0, std 1) and BGR to BGR gives rtmlib's input bit for bit (480 x 640, 640 x 640 (copy path), 333 x 500, 1080 x 1920, 100 x 333); the batch size is `size` square. rtmlib divides by one `ratio = min(H / h, W / w)`, while `ImageMeta.scale` is `(resized_w / w, resized_h / h)`: the truncation makes them differ by less than one image pixel, so `decode_rtmo(meta=)` and `decode_rtmo(ratio=)` agree within one pixel (the golden checks this); `ratio=` reproduces rtmlib bit for bit.

## v0.16 Ultralytics tiling rules

FastPiPo v0.16 reproduces the tiling of Ultralytics 8.4.222 (`ultralytics.data.utils.tile_windows`, `ultralytics.utils.ops.merge_tiles`), read for behavior and run in the golden tests only; the code is AGPL-3.0 and none of it is copied.

### Tile layout (`tile_grid(semantics="ultralytics")`)

- Per axis: starts `range(0, max(n - t, 0), max(1, round(t * (1 - overlap))))` followed by `max(n - t, 0)`, with Python's `round` (half to even). Windows are `(x, y, min(x + tw, w), min(y + th, h))`, rows outer. An image no larger than the tile gives one window `(0, 0, w, h)`.
- One `overlap_ratio` in `[0, 1)` (default 0.2) for both axes; a pair or `overlap_px` raises `ValueError`. `tile_size` is required; a pair needs `order` (`TypeError` without it, as the other layouts).

### Probe results (9 Dec 2026, torch 2.11.0 CPU, torchvision 0.26.0, NumPy 2.5.4; `4feadc5:benchmarks/python/probe_ultralytics_tiles.py`)

- Depth blend in NumPy (`out[win] += map * weight`, `wsum[win] += weight`, `out / wsum`, window order) equals `ops.merge_tiles` bit for bit for float16, float32 and float64 maps; the result dtype is float32 for float16 maps and the maps' dtype otherwise.
- Probabilities: NumPy's `mean(0)` differs from torch's in 113 of 117 random cases (torch's float32 sum order matches no NumPy order tried), so the array API has no function.
- float16 keypoint shift: `np.add(kp16, off32, out=kp16, casting="same_kind")` equals torch's in-place add on 100,000 values.
- float16 class offset: `fp16(c) * 7681` in NumPy equals torch for c = 0..79; it overflows to `inf` from c = 9.
- `tv_nms_f32` on class-offset float32 boxes equals `torchvision.ops.nms` on 10 random 5,000-box sets.

### Tile merge (`merge_tiles(semantics="ultralytics")`, `ultralytics.utils.ops.merge_tiles`)

Read from 8.4.222 and checked on 8.4.231, 8.4.254 and 8.4.259 (`ops.merge_tiles` takes `max_det` explicitly; `predict(tile=...)` passes `args.max_det`, which defaults to 1000 from 8.4.231, so `merge_tiles(semantics="ultralytics")` defaults to `max_det=1000`; `max_det=300` gives 8.4.222); `fpp.merge_tiles` implements steps 1 to 10 on arrays. The goldens run the same steps behind Ultralytics' payload format (`benchmarks/harness/ultralytics_shim.py`, the former adapter) through the real `predict`, `val` and `Results.merge_tiles` paths.

1. **Pass-through:** one window equal to `(0, 0, W, H)` returns the payload unchanged: no shift, no NMS, no `max_det`.
2. **Shift:** boxes are converted to float32 (`.float()`); the window's `(x1, y1)` (float32) is added to `x, y` (xywhr) or to both corners (xyxy).
3. **Extent:** xyxy as it is; xywhr through the corners of `xywhr2xyxyxyxy` (`w / 2 * cos`, `w / 2 * sin`, `-h / 2 * sin`, `h / 2 * cos`, in that operation order), the minimum and maximum of the four corners per axis.
4. **Fragments** (C++ `tile_fragments`, float32): a row is a candidate when a side touches an interior edge of its own window, `x1 <= wx1 + 2`, `y1 <= wy1 + 2`, `x2 >= wx2 - 2` or `y2 >= wy2 - 2`, each counted only where that window coordinate differs from the image border `(0, 0, W, H)`. A candidate is a fragment when some window (its own included) has the extent clear of its interior edges: `wx1 + 2 < x1` or `wx1 == 0`, `wy1 + 2 < y1` or `wy1 == 0`, `wx2 - 2 > x2` or `wx2 == W`, `wy2 - 2 > y2` or `wy2 == H`. Objects larger than a tile, touching interior edges on two opposite sides in every window, are not fragments.
5. **First NMS** on the non-fragments: class offset `cls * (0 if agnostic else 2 * max(H, W) + 1)` added to all four xyxy coordinates, or to `x, y` of xywhr; xyxy through torchvision's rule (`tv_nms`, suppress when IoU `>` threshold), xywhr through probiou (`fast_nms`: every box against every higher-scored one); scores are `conf.float()`; the keep list is cut to `max_det`.
6. **Restore lone fragments** (C++ `lone_fragments`): a fragment comes back when no kept box has an overlap with its class-offset extent greater than half its area (`prod(clamp(min(e2, k2) - max(e1, k1), 0)) > area / 2`, strictly); a kept box of another class never covers it, and an infinite offset against itself gives NaN, which never covers. Then a second NMS on kept plus restored rows, cut to `max_det` again.
7. **Output:** every payload key other than `bboxes`, `masks` and `keypoints` (`conf`, `cls`, `feats`, extra columns) concatenated and indexed by the keep list; boxes are the shifted float32 boxes.
8. **Keypoints:** `keypoints[keep]` with `x, y` shifted by the row's window offset in the keypoint dtype (float32 offset; float16 keypoints round once, as torch's in-place add does).
9. **Masks:** dense `(n, h, w)` stacks or box-local `(rois, masks, shape)`. The stride is `r = round(max(window side) / max(mask frame side))`, the full-image frame `ceil(H / r), ceil(W / r)`, each window's first sampled pixel `(v - r // 2 + r - 1) // r`, rois shifted by it with the list position added, then clipped to the frame. Mask pixels are never merged or copied. The array API takes masks at `r = 1` and returns a `CropMasks` of the result rows moved by the window origin and clipped to the image.
10. **Order:** the order of the last NMS, score descending with torchvision's tie order (FastPiPo's stable order differs only for equal scores, which the goldens treat as ambiguous).

### Dense maps and probabilities

- `semantic_mask` (`mode="center"`): per pixel weight `min(y + 1, h - y, x + 1, w - x)` (float32, from the window size); a pixel takes the tile's value where its weight is strictly greater than the best so far, so the first window wins ties; zeros where no window covers; output dtype of the maps.
- `depth` (`mode="blend"`): `output[win] += map * weight` and `weights[win] += weight` in window order, then `output / weights`. The output accumulates in the maps' own dtype (float16 maps accumulate in float16 and return float32 after the division by float32 weights; float64 stays float64).
- `probs`: `torch.stack(probs).mean(0)`. Torch's float32 sum matches no NumPy order (113 of 117 random cases differ), so there is no array function; `np.mean(probs, axis=0)` agrees up to the last bits.

### dtypes

- Boxes and scores enter the decision as float32 (`.float()`); the returned `conf`, `cls` and other keys keep their dtype.
- The class offset is `cls[:, None] * (2 * max(H, W) + 1)` in `cls`'s dtype. `Results.merge_tiles` slices `cls` from the box tensor, so float16 payloads (half-precision predict) give a float16 offset: on a 3840-px image `fp16(1) * 7681` is 7680 and `fp16(9) * 7681` is `inf`, so every class from 9 up is separated from the others by an infinite offset. The test shim reproduces this (the array API uses a float32 offset: it takes integer class ids, not tensors).
- `merge_tiles(method=None)` resolves to `"greedy_nmm"` for SAHI and supervision (today's default) and to `"nms"` for `semantics="ultralytics"`; `max_det` (default 1000 since v0.18, 300 for Ultralytics 8.4.222) and `(N, 5)` xywhr boxes exist only with this semantics; `(N, 4, 2)` corners and `(T, 2)` offsets raise `ValueError`.

### Documented limits

- **xyxy** results are bit-exact (rows, order, boxes, scores, classes, keypoints, mask rois) with Ultralytics on CPU. **xywhr** uses NumPy's `cos`, `sin`, `exp` and `log` where torch's differ in the last bits (v0.13 documents the same for probiou): a probiou pair within 1e-5 of the threshold or a fragment decision within 1e-4 px can differ. The goldens count such rows as ambiguous (at most 10 %), as they do tied scores (torch's `argsort` is unstable, FastPiPo's stable).
- **CUDA:** torchvision's CUDA NMS decides some pairs within float32 rounding of the threshold differently from its CPU kernel (measured: 165 of 6,000 constructed pairs with IoU within 4 ulps of 0.7; 0 of 72 random scenes with 16,019 rows). `fpp.merge_tiles` follows the CPU kernel; the test shim calls torchvision's kernel on the payload's device and matches Ultralytics on CUDA tensors (a golden that needs a GPU, skipped elsewhere). xywhr NMS runs in NumPy on every device.
- `ultralytics.utils.ops.merge_tiles` is internal to Ultralytics and may change in other versions than 8.4.222. The `_loose` second pass of `model.track` calls the same function through `Results.merge_tiles`; it is tested by calling `Results.merge_tiles` on results that carry `_loose` (`model.track` needs the `lap` package, which Ultralytics installs at run time).
