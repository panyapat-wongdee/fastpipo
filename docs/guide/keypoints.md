# Keypoints and pose

OKS NMS and soft OKS NMS equal to mmpose 1.3.2 (`oks_nms`, `soft_oks_nms`), keypoints carried through the merge functions, and
the decoders of pose models. Speed is a by-product ([`benchmarks/results/v0.14/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.14/README.md)); the gate is equality with the reference.

```python
import fastpipo as fpp

# OKS NMS of one image: keypoints (N, K, 2 or 3), scores (N,); areas default to CocoMetric's extent area
r = fpp.oks_nms(keypoints, scores, threshold=0.9, areas=box_areas, visibility_threshold=0.3)   # mmpose oks_nms
r.keep, r.keypoints, r.groups                                  # kept rows, their keypoints, who each one removed
s = fpp.soft_oks_nms(keypoints, scores, sigma=0.9, max_det=20)   # mmpose soft_oks_nms; s.order is its return value

# tiled pose inference: shift the keypoints with the tile offsets and merge by OKS instead of box overlap
r = fpp.merge_tiles(boxes, scores, tile_counts=counts, tiles=tiles, method="nms", metric="oks", keypoints=kpts)

# keypoints next to the box functions: the boxes decide, the result carries the kept rows' keypoints
r = fpp.nms(boxes, scores, class_ids, keypoints=kpts)           # also greedy_nmm (the keeper's keypoints) and soft_nms

# YOLO-pose and end-to-end pose models: the last K * D extra channels become result.keypoints, mapped with meta
dets = fpp.decode_yolo(pred, keypoint_shape=(17, 3), meta=metas)          # = PosePredictor + ops.scale_coords
dets = fpp.decode_end2end(pred, keypoint_shape=(17, 3), meta=metas)
pts = metas[0].points_to_original(points, clip=True)                      # any (..., D >= 2) points, public

# Keypoint R-CNN: the box stage first, then the heatmaps (bicubic upsampling fused with the argmax, bit-exact with torch)
boxes = fpp.decode_faster_rcnn(class_logits, box_regression, proposals, image_sizes)
dets = fpp.decode_keypoint_rcnn(keypoint_logits, boxes, image_sizes, original_sizes=original_sizes)

# supervision
import fastpipo.supervision as fsv
kp = fsv.key_points_with_nms(key_points, threshold=0.5)                   # bit-exact with KeyPoints.with_nms
kp = fsv.key_points_with_oks_nms(key_points, threshold=0.9, soft=False)
```

- OKS is a metric for NMS and soft-NMS only, and class-agnostic: no reference defines OKS merging, so `metric="oks"` with NMM,
  greedy NMM or WBF raises. Keypoints are carried, never merged (a greedy NMM group keeps its keeper's), and `merge_tiles(method="wbf",
  keypoints=)` raises. `merge_tiles` shifts keypoints by the tile offset (float64 add, cast back); `metric="oks"` uses each row's box
  area as the OKS scale.
- The OKS is mmpose's, not COCOeval's. Keypoints, scores and areas keep float32 or float64 as given (their promotion decides bits of
  the reference), the threshold compares as float32, and tied scores are processed in descending index order (mmpose's own order with
  ties depends on the NumPy build).
- A person cut by a tile border has a partial skeleton whose OKS against the full one can stay under the threshold, so both
  survive; the seam measurement in [`benchmarks/results/v0.14/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.14/README.md) counts how often on synthetic skeletons.
- Equality: OKS NMS `keep` equals mmpose's (cases with an OKS within 1e-6 of the threshold are counted as ambiguous; none occurred
  in the goldens); soft OKS kept scores agreed within 6.25 float32 ulp in the goldens (bound 8; NumPy's float32 `exp` is SIMD and differs from libm by up to 2 ulp per rescore); YOLO-pose keypoints equal
  `ops.scale_coords` bit for bit; Keypoint R-CNN keypoints and scores equal torchvision bit for bit on the x86-64 torch build the
  goldens ran on (the kernel reproduces its fused multiply-adds; another torch build may round differently, see
  `docs/semantics.md`).

## Notebook

[keypoints-and-pose](../examples/keypoints-and-pose.ipynb): YOLO-pose keypoints, OKS NMS and RTMPose-s top-down pose with onnxruntime, checked against Ultralytics and supervision.

## API reference

- [Keypoints](../api/keypoints.md)
- [supervision adapter](../api/supervision.md)
