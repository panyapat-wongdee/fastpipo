# Decoding raw detector outputs

A deployed detector (ONNX Runtime, TensorRT, OpenVINO, a torch model exported without its post-processing) returns
raw head tensors. These functions turn them into the detections the training library's own post-processing would
give, from NumPy arrays and without importing that library. The gate is equality with the reference; speed is a
by-product and not benchmarked.

Every decoder takes a batch (one image is `x[None]`) and returns one `fpp.DetectionResult` per image: `boxes`,
`scores`, `class_ids`, `index` (the source anchor, query or proposal) and `extra` (the extra channels of a YOLO row,
such as mask coefficients).

```python
import fastpipo as fpp

# Ultralytics YOLO (v8, 11, -seg, -pose): (B, 4 + nc + E, A) as the exported model emits it
dets = fpp.decode_yolo(pred, score_threshold=0.25, iou_threshold=0.5, num_classes=80, meta=metas)
obb = fpp.decode_yolo(pred, rotated=True)               # YOLO-OBB: boxes (K, 5) xywhr, probiou NMS
e2e = fpp.decode_end2end(pred)                          # YOLO26, YOLOv10: (B, N, 6), no NMS needed

# transformers: DETR (softmax) and the sigmoid top-k models (RT-DETR, D-FINE, Deformable and Conditional DETR)
dets = fpp.decode_detr(logits, boxes, target_sizes=[(480, 640)])
dets = fpp.decode_detr_topk(logits, boxes, top_k=None, target_sizes=[(480, 640)])   # top_k=100 for Deformable DETR

# torchvision heads; anchors from fpp.grid_anchors / fpp.ssd_default_boxes when the export has none
anchors = fpp.grid_anchors((800, 1088), feature_sizes, sizes, aspect_ratios)         # bit-exact AnchorGenerator
dets = fpp.decode_retinanet(cls_logits, bbox_regression, anchors, level_sizes, image_sizes)
dets = fpp.decode_fcos(cls_logits, bbox_regression, bbox_ctrness, anchors, level_sizes, image_sizes)
dets = fpp.decode_ssd(cls_logits, bbox_regression, default_boxes, image_sizes)
dets = fpp.decode_faster_rcnn(class_logits, box_regression, proposals, image_sizes)  # the RPN is not reproduced

# NMS with torchvision's rule and a cap on the rows
keep = fpp.nms(boxes, scores, class_ids, semantics="torchvision", threshold=0.5, max_det=300).keep
```

## Arguments

- Names follow the native API, not the reference: `conf_thres`, `score_thresh` and DETR's `threshold` are
  `score_threshold`; `iou_thres` and `nms_thresh` are `iou_threshold`; `agnostic` is `class_agnostic`; `nc` is
  `num_classes`; `detections_per_img` is `max_det`.
- Defaults are the references' defaults (for torchvision, the model builders'; see `decode_ssd` for SSDlite).
- `meta=` (from `fpp.Preprocessor`) maps boxes to the original image; the torchvision decoders also take
  `original_sizes=`. `extra` is not mapped; YOLO-pose keypoints are, with `keypoint_shape=`
  ([keypoints](keypoints.md)).
- A result goes straight to supervision (`sv.Detections(xyxy=d.boxes, confidence=d.scores, class_id=d.class_ids)`),
  to `merge_tiles`, or to `masks_from_prototypes` for YOLO-seg (`extra` holds the 32 coefficients).

## Equality

- Selection-only results (YOLO, end-to-end, anchors, DETR and FCOS boxes) are bit-exact.
- Scores that pass through an activation agree with torch within 4 ulp (sigmoid) or 8 ulp (softmax): torch's
  vectorized `exp` depends on the CPU.
- Tied scores (INT8 or fp16 heads) have no defined order in torch. FastPiPo orders them by index and returns the same
  number of rows and score sequence, but can pick other tied rows at a top-k or `max_det` cut.
- Not reproduced: Ultralytics' `max_time_img` limit, the Faster R-CNN RPN, mask pasting.

Every rule is in [semantics](../semantics.md).

## See also

- Notebook: [decoding](../examples/decoding.ipynb), raw outputs of yolo26n, DETR and Faster R-CNN decoded and checked
  against Ultralytics, transformers and torchvision.
- API: [decoding](../api/decode.md).
