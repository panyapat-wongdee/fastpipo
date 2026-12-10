# Decoding raw detector outputs

A deployed detector (ONNX Runtime, TensorRT, OpenVINO, a torch model exported without its post-processing) returns raw head
tensors. These functions turn them into detections with the result of the training library's own post-processing, from NumPy
arrays and without importing it. Every decoder takes batched arrays (one image is `x[None]`) and returns one
`fpp.DetectionResult` per image: `boxes`, `scores`, `class_ids`, `index` (the source row: anchor, query or proposal) and
`extra` (the extra channels of a YOLO row, such as mask coefficients or pose values). Speed is a by-product
([`benchmarks/results/v0.13/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.13/README.md)); the gate is equality with the reference.

```python
import fastpipo as fpp

# Ultralytics YOLO (v8, 11, -seg, -pose): (B, 4 + nc + E, A) as the exported model emits it
dets = fpp.decode_yolo(pred, score_threshold=0.25, iou_threshold=0.5, num_classes=80, meta=metas)   # = non_max_suppression
obb = fpp.decode_yolo(pred, rotated=True)               # YOLO-OBB: boxes (K, 5) xywhr, probiou NMS
e2e = fpp.decode_end2end(pred)                          # YOLO26, YOLOv10: (B, N, 6), no NMS needed

# transformers: DETR (softmax) and the sigmoid top-k models (RT-DETR, D-FINE, Deformable and Conditional DETR)
dets = fpp.decode_detr(logits, boxes, target_sizes=[(480, 640)])
dets = fpp.decode_detr_topk(logits, boxes, top_k=None, target_sizes=[(480, 640)])   # top_k=100 for Deformable DETR

# torchvision heads; anchors come from fpp.grid_anchors / fpp.ssd_default_boxes when the export has none
anchors = fpp.grid_anchors((800, 1088), feature_sizes, sizes, aspect_ratios)         # bit-exact AnchorGenerator
dets = fpp.decode_retinanet(cls_logits, bbox_regression, anchors, level_sizes, image_sizes)
dets = fpp.decode_fcos(cls_logits, bbox_regression, bbox_ctrness, anchors, level_sizes, image_sizes)
dets = fpp.decode_ssd(cls_logits, bbox_regression, default_boxes, image_sizes)
dets = fpp.decode_faster_rcnn(class_logits, box_regression, proposals, image_sizes)  # the RPN stage is not reproduced

# hand over to supervision, or to merge_tiles / masks_from_prototypes
import supervision as sv
d = dets[0]
detections = sv.Detections(xyxy=d.boxes, confidence=d.scores, class_id=d.class_ids)
masks = fpp.masks_from_prototypes(protos, d.extra, d.boxes, meta)    # YOLO-seg: extra holds the 32 coefficients

# NMS with torchvision's rule (exact with distinct scores; see Equality below for ties), and a cap on the rows
keep = fpp.nms(boxes, scores, class_ids, semantics="torchvision", threshold=0.5, max_det=300).keep
```

- Parameter names follow the native API, not the reference: `conf_thres -> score_threshold`, `iou_thres -> iou_threshold`,
  `agnostic -> class_agnostic`, `nc -> num_classes`, `score_thresh -> score_threshold`, `nms_thresh -> iou_threshold`,
  `detections_per_img -> max_det`, `threshold -> score_threshold` (DETR). Defaults are the references' defaults (the
  builders' for torchvision; `ssdlite320_mobilenet_v3_large` overrides the SSD ones, see the docstring of `decode_ssd`).
- `meta=` (`ImageMeta` / `BatchMeta` from `fpp.Preprocessor`) maps boxes to the original image; the torchvision decoders also take
  `original_sizes=` (`resize_boxes`, bit for bit). `extra` is not mapped; YOLO-pose keypoints are decoded and mapped with
  `keypoint_shape=` (see [Keypoints and pose](keypoints.md)).
- Equality: selection-only results (YOLO, end-to-end, anchors, DETR and FCOS boxes) are bit-exact. Scores that pass through
  an activation agree with torch within a measured bound (sigmoid 4 ulp, softmax 8 ulp): torch's vectorized `exp` depends on the
  CPU, so the last bits cannot be copied. Where scores tie (INT8 or fp16 heads) torch's `topk`, `argsort` and the unstable sort
  of `batched_nms` above 1,000 boxes have no defined order: FastPiPo orders ties by ascending index, returns the same number of rows
  and the same score sequence, but can pick other tied rows at a top-k, `max_nms` or `max_det` cut (78% to 100% of the rows
  identical in the goldens with logits rounded to 1/4 and 1/16). `docs/semantics.md` lists every rule.
- Not reproduced: Ultralytics' `max_time_img` limit, the Faster R-CNN RPN, mask pasting.

## Notebook

[decoding](../examples/decoding.ipynb): raw outputs of yolo26n, DETR and Faster R-CNN decoded and checked against Ultralytics, transformers and torchvision.

## API reference

- [Decoding raw detector outputs](../api/decode.md)
