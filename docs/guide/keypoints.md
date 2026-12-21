# Keypoints and pose

OKS NMS and soft OKS NMS equal to mmpose 1.3.2, keypoints carried through the merge functions, and the decoders of
pose models. The gate is equality with the reference; speed is a by-product and not benchmarked.

## OKS NMS

```python
import fastpipo as fpp

# keypoints (N, K, 2 or 3), scores (N,); areas default to CocoMetric's extent area
r = fpp.oks_nms(keypoints, scores, threshold=0.9, areas=box_areas, visibility_threshold=0.3)   # mmpose oks_nms
r.keep, r.keypoints, r.groups                                  # kept rows, their keypoints, who each one removed
s = fpp.soft_oks_nms(keypoints, scores, sigma=0.9, max_det=20)   # mmpose soft_oks_nms; s.order is its result
```

- The OKS is mmpose's, not COCOeval's. Keypoints, scores and areas keep their float32 or float64 dtype, and tied scores
  are processed in descending index order.
- OKS is class-agnostic and a metric for NMS and soft-NMS only: `metric="oks"` with NMM, greedy NMM or WBF raises,
  because no reference defines it.

## Keypoints in the merge functions

```python
r = fpp.nms(boxes, scores, class_ids, keypoints=kpts)    # the boxes decide; also greedy_nmm and soft_nms
r = fpp.merge_tiles(boxes, scores, tile_counts=counts, tiles=tiles, method="nms", metric="oks", keypoints=kpts)
```

- Keypoints are carried, never merged: a greedy NMM group keeps its keeper's, and `merge_tiles(method="wbf",
  keypoints=)` raises.
- `merge_tiles` shifts keypoints by the tile offset; `metric="oks"` uses each row's box area as the scale.
- A person cut by a tile border has a partial skeleton whose OKS against the full one can stay under the threshold,
  so both survive (`keypoints.seam.synthetic` on the [benchmark page](../benchmarks.md) counts how often).

## Pose decoders

```python
# YOLO-pose and end-to-end pose models: the last K * D channels become result.keypoints, mapped with meta
dets = fpp.decode_yolo(pred, keypoint_shape=(17, 3), meta=metas)          # = PosePredictor + ops.scale_coords
dets = fpp.decode_end2end(pred, keypoint_shape=(17, 3), meta=metas)
pts = metas[0].points_to_original(points, clip=True)                      # any (..., D >= 2) points

# Keypoint R-CNN: the box stage first, then the heatmaps
boxes = fpp.decode_faster_rcnn(class_logits, box_regression, proposals, image_sizes)
dets = fpp.decode_keypoint_rcnn(keypoint_logits, boxes, image_sizes, original_sizes=original_sizes)

# supervision
import fastpipo.supervision as fsv
kp = fsv.key_points_with_nms(key_points, threshold=0.5)                   # = KeyPoints.with_nms
kp = fsv.key_points_with_oks_nms(key_points, threshold=0.9, soft=False)
```

Top-down models (RTMPose, ViTPose, RTMO) are in [top-down pose](top-down-pose.md).

## Equality

- OKS NMS `keep` equals mmpose's (no pair within 1e-6 of the threshold occurred in the goldens).
- Soft OKS NMS scores agree within 8 float32 ulp (NumPy's float32 `exp` differs from libm).
- YOLO-pose keypoints equal `ops.scale_coords` bit for bit.
- Keypoint R-CNN keypoints and scores equal torchvision bit for bit on the x86-64 torch build of the goldens; another
  torch build may round differently ([semantics](../semantics.md)).

## See also

- Notebook: [keypoints-and-pose](../examples/keypoints-and-pose.ipynb), YOLO-pose keypoints, OKS NMS and RTMPose-s,
  checked against Ultralytics and supervision.
- API: [keypoints](../api/keypoints.md), [supervision adapter](../api/supervision.md).
