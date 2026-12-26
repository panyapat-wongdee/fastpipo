# Fusion, soft-NMS and test-time augmentation

Several passes over one image (test-time augmentation) or several models (an ensemble) find the same objects more
than once. Weighted box fusion (WBF) averages each cluster into one box, soft-NMS lowers the scores of overlapping
boxes instead of removing them, and non-maximum weighted (NMW) keeps the best box's score with coordinates averaged
over its cluster.

FastPiPo has a drop-in for ensemble-boxes and native functions on arrays. The gain is large at the post-processing
level and small end to end unless boxes are many ([benchmark page](../benchmarks.md), `fusion.*`).

## ensemble-boxes drop-in

```python
from fastpipo import ensemble_boxes   # instead of: import ensemble_boxes

boxes, scores, labels = ensemble_boxes.weighted_boxes_fusion(
    boxes_list, scores_list, labels_list, weights=[2, 1], iou_thr=0.55, skip_box_thr=0.0,
    conf_type="box_and_model_avg",
)
```

Every function of ensemble-boxes 1.0.11 takes the same arguments and returns the same arrays, dtypes and warnings:
`weighted_boxes_fusion`, `non_maximum_weighted`, `weighted_boxes_fusion_experimental`, `soft_nms`, `nms`,
`nms_method`, `weighted_boxes_fusion_rotated` (`cx, cy, w, h, angle`), `weighted_boxes_fusion_quadrangle`
(8 coordinates), `weighted_boxes_fusion_3d` and `weighted_boxes_fusion_1d`. ensemble-boxes itself is not needed.

Where it differs (details in [semantics](../semantics.md#documented-differences-from-the-references)):

- `exit()` calls raise `ValueError`, and `print()` messages are not reproduced.
- NaN and inf raise only where they would make the result meaningless.
- Integer or bool scores in `soft_nms` and `nms` become float64 (the reference truncates them at every step).
- Tied scores follow the reference's own `argsort`, so they match on the same NumPy version and machine. `nms` needs
  numba for this; without it ties follow FastPiPo's rule and a `UserWarning` says so.

## Native functions

`fpp.soft_nms`, `fpp.weighted_boxes_fusion` and `fpp.non_maximum_weighted` take one array of boxes in your own
coordinates; nothing is clamped to [0, 1] or filtered by score:

```python
import fastpipo as fpp

s = fpp.soft_nms(boxes, scores, class_ids, sigma=0.5)                       # s.scores in input order, s.keep
f = fpp.weighted_boxes_fusion(boxes, scores, class_ids, threshold=0.55, semantics="ensemble_boxes",
                              model_ids=model_ids, model_weights=[2, 1, 1])
f.boxes, f.scores, f.class_ids, f.groups                                    # fused rows, sorted by score
w = fpp.non_maximum_weighted(boxes, scores, class_ids, threshold=0.55, model_ids=model_ids)
```

- `semantics=` picks the rule: `"supervision"` or `"ensemble_boxes"`. Soft-NMS defaults to supervision 0.33;
  `"supervision_0_32"` gives 0.32.3.
- `model_ids=` says which pass or model each row came from.
- Tied scores follow FastPiPo's rule, so the result does not depend on the input order but can differ from
  ensemble-boxes' (even in the number of clusters). Use the drop-in when you need its exact result.
- supervision's own API (`with_soft_nms`, `with_fusion`, `box_weighted_box_fusion`) is in `fastpipo.supervision`
  ([tiled detection](tiling.md#supervision)); `merge_tiles(method="soft_nms")` and `method="wbf"` work on tiles.

## `sv.Detections`

`fastpipo.supervision.with_fusion` is `Detections.with_fusion` (supervision 0.34 and later) on boxes, oriented boxes and masks:

```python
import fastpipo.supervision as fsv

merged = sv.Detections.merge([first, second])                               # two models, or two passes
sources = [0] * len(first) + [1] * len(second)
fused, groups = fsv.with_fusion(merged, threshold=0.55, num_models=2, sources=sources, source_weights=[2, 1],
                                return_groups=True)
```

With `sources`, two rows of one model never fuse. The result is the one of supervision, bit for bit; what is passed to
supervision instead of FastPiPo is in [semantics](../semantics.md#supervision-fusion-detectionswith_fusion-supervision-034-v025).

## 3D boxes and 1D segments

`fpp.weighted_boxes_fusion` also takes `(N, 2, 3)` boxes (min and max corner, each `x, y, z`) and `(N, 2)` segments,
with the rule of ensemble-boxes' `weighted_boxes_fusion_3d` and `_1d`:

```python
result = fpp.weighted_boxes_fusion(
    rows.reshape(-1, 2, 3),        # ensemble-boxes rows x1, y1, z1, x2, y2, z2; or (N, 2) segments
    scores, class_ids, threshold=0.3, model_ids=model_ids, model_weights=[1.0, 1.0, 1.0],
)
result.boxes, result.scores, result.class_ids   # (K, 2, 3), (K,), (K,) int64
```

- 3D `conf_type` is `avg` or `max`; 1D has all four of ensemble-boxes.
- `(N, 6)` arrays are rejected (that is the shape of SAHI predictions). The other functions raise
  `NotImplementedError` on 3D and 1D input: no reference defines them.

## See also

- Notebook: [fusion-and-tta](../examples/fusion-and-tta.ipynb), three TTA passes of yolo26n fused with WBF and
  soft-NMS, plus 1D and 3D fusion, checked against ensemble-boxes.
- API: [merging and fusion](../api/merge.md), [ensemble-boxes drop-in](../api/ensemble_boxes.md),
  [supervision adapter](../api/supervision.md).
