# Fusion, soft-NMS and test-time augmentation

Several passes over one image (test-time augmentation) or several models (an ensemble) give overlapping detections of
the same objects. Weighted box fusion averages each cluster into one box, soft-NMS lowers the scores of overlapping
boxes instead of removing them, and non-maximum weighted (NMW) keeps the best box's score with coordinates averaged
over the cluster, weighted by score and overlap with the best box. FastPiPo has a drop-in for ensemble-boxes, native
functions on arrays with the supervision or ensemble-boxes rule, and the same on 1D segments and 3D boxes. Speed is
not gated here: the gain is large at the post-processing level and small end to end unless boxes are many ([benchmark
page](../benchmarks.md), `fusion.*`).

## ensemble-boxes drop-in

```python
from fastpipo import ensemble_boxes   # instead of: import ensemble_boxes

boxes, scores, labels = ensemble_boxes.weighted_boxes_fusion(
    boxes_list, scores_list, labels_list, weights=[2, 1], iou_thr=0.55, skip_box_thr=0.0,
    conf_type="box_and_model_avg",
)
```

`weighted_boxes_fusion`, `non_maximum_weighted`, `weighted_boxes_fusion_experimental`, `soft_nms`,
`nms`, `nms_method` and, since 0.5, `weighted_boxes_fusion_rotated` (boxes `cx, cy, w, h, angle` in
degrees, normalized by one scale) and `weighted_boxes_fusion_quadrangle` (8 coordinates) and, since 0.6,
`weighted_boxes_fusion_3d` (`x1, y1, z1, x2, y2, z2`) and `weighted_boxes_fusion_1d` (`x1, x2`) take the same arguments as ensemble-boxes 1.0.11 and return the same arrays
bit for bit (same dtypes, the same prefilter, swap, clamp and zero-area skip, the same warnings).
Differences, all listed in [semantics](../semantics.md#documented-differences-from-the-references): `exit()` calls raise `ValueError`, `print()` messages
are not reproduced, NaN and inf raise only where they would make the result meaningless, equal
scores are ordered like ensemble-boxes does: the drop-in calls the reference's own `argsort` (NumPy's on the
reference's array layout, numba's for `nms`), so it matches exactly with tied scores on the same NumPy and numba versions and machine
(`nms` needs numba installed for this; without it equal scores follow FastPiPo's rule and a `UserWarning` says so), and integer or bool scores
in `soft_nms` and `nms` are converted to float64 (the reference would truncate them at every step).
`ensemble-boxes` is not a dependency of FastPiPo. For the rotated, quadrangle, NMW, experimental WBF, NMS and
soft-NMS functions "bit for bit" holds whenever the weighted scores are distinct: equal scores (common with float16
or quantized scores) are ordered by FastPiPo's rule, which can change which boxes join a cluster.

## Native functions

For one array of boxes in your own coordinates use `fpp.soft_nms`, `fpp.weighted_boxes_fusion` and
`fpp.non_maximum_weighted`. `semantics=` picks the rule (`"supervision"` or `"ensemble_boxes"`; soft-NMS defaults to
supervision 0.33, `"supervision_0_32"` gives 0.32.3), `model_ids=` says which pass or model each row came from, and
nothing is clamped to [0, 1] or filtered by score:

```python
import fastpipo as fpp

s = fpp.soft_nms(boxes, scores, class_ids, sigma=0.5)                       # s.scores in input order, s.keep
f = fpp.weighted_boxes_fusion(boxes, scores, class_ids, threshold=0.55, semantics="ensemble_boxes",
                              model_ids=model_ids, model_weights=[2, 1, 1])
f.boxes, f.scores, f.class_ids, f.groups                                    # fused rows, sorted by score
w = fpp.non_maximum_weighted(boxes, scores, class_ids, threshold=0.55, model_ids=model_ids)
```

`fastpipo.supervision.with_soft_nms` and the array functions `box_soft_non_max_suppression` and
`box_weighted_box_fusion` cover supervision's own API (see [tiled detection](tiling.md#supervision)), and
`fpp.merge_tiles(..., method="soft_nms")` or `method="wbf"` runs the same on per-tile arrays.

## 3D and 1D fusion (native)

`fpp.weighted_boxes_fusion` also takes `(N, 2, 3)` boxes (a min corner and a max corner, each `x, y, z`; the
ensemble-boxes rows `x1, y1, z1, x2, y2, z2` become `rows.reshape(-1, 2, 3)`) and `(N, 2)` line segments. They use the
ensemble-boxes rule of `weighted_boxes_fusion_3d` and `_1d` (`semantics=None` resolves to it) and the input as given,
without clamping to [0, 1]:

```python
result = fpp.weighted_boxes_fusion(
    boxes,                       # (N, 2, 3) float, or (N, 2) for line segments
    scores, class_ids, threshold=0.3, model_ids=model_ids, model_weights=[1.0, 1.0, 1.0],
)
result.boxes, result.scores, result.class_ids   # (K, 2, 3), (K,), (K,) int64; result.groups lists the members
```

Equal scores: the native call orders them with FastPiPo's tie rule, so its result does not depend on the input order
(`fastpipo.ensemble_boxes` follows ensemble-boxes' own NumPy `argsort` instead). With tied scores the two can fuse in
a different order and give a different number of clusters; both are valid. Use the drop-in when you need
ensemble-boxes' exact result.

`(N, 6)` arrays are rejected, because they are the shape of SAHI predictions. The other functions (`nms`, `greedy_nmm`,
`soft_nms`, ...) raise `NotImplementedError` on these shapes: no reference defines them there. 3D `conf_type` is `avg` or
`max`; 1D has all four of ensemble-boxes.

## Notebook

[fusion-and-tta](../examples/fusion-and-tta.ipynb): three test-time augmentation passes of yolo26n fused with WBF and soft-NMS, plus 1D and 3D fusion, checked against ensemble-boxes.

## API reference

- [Merging, suppression and fusion](../api/merge.md)
- [ensemble-boxes drop-in](../api/ensemble_boxes.md)
- [supervision adapter](../api/supervision.md)
