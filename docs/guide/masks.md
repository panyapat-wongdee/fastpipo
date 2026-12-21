# Classification and masks

Classifier output, segmentation maps and instance masks, back in the original image. Everything takes NumPy arrays and the
`meta` that `fpp.Preprocessor` returned. There are no defaults for what depends on the model: the activation of a classifier
and the threshold of a mask have to be given.

```python
import fastpipo as fpp

# classifier: logits (B, K) -> probabilities and top-k; multi-label with a threshold
r = fpp.classify(logits, activation="softmax", top_k=5)       # r.probs, r.indices, r.scores
labels = r.above(0.3)                                          # CSR: labels.indptr, .indices, .scores

# semantic segmentation: logits (C, h, w) -> int32 class map (H, W) in the original image
labels = fpp.semantic_masks(logits, meta)                      # one channel: threshold=0.0 gives a bool mask

# instance masks
masks = fpp.masks_from_prototypes(protos, coefficients, boxes, meta)   # YOLO-seg
masks = fpp.paste_masks(mask_probs, boxes, (H, W), threshold=0.5)      # Mask R-CNN
masks = fpp.resize_masks(mask_logits, meta, threshold=0.0)             # SAM, Mask2Former, DETR style (N, h, w)

# resize rule of every resize in the chain: "bilinear" (default, torch), "nearest" (torch) or "nearest_cv2" (cv2.INTER_NEAREST)
m384 = fpp.resize_masks(mask_logits, meta384, threshold=0.0, chain="direct")                          # Mask2Former instances: bilinear to 384,
masks = fpp.resize_masks(m384.astype("float32"), meta, threshold=0.5, chain="direct", mode="nearest")  # then nearest to the image size

# a ResizeCrop meta needs outside=: the value of the part of the image the crop cut off
masks = fpp.resize_masks(mask_logits, crop_meta, threshold=0.0, outside=False)
labels = fpp.semantic_masks(logits, crop_meta, outside=255)    # a class label for C >= 2

# the same functions with output="crop" return fpp.CropMasks (one crop per mask) instead of (N, H, W) bool;
# resize_masks decodes only a window around each mask for it (32-49x faster than the dense decode on small masks)

# pairwise IoU / IoS as the full (N, M) matrix, bit for bit with supervision (0.33; the mask union differs from 0.32.3 by up to 1 float32 ulp on huge masks)
iou = fpp.box_iou(boxes_a, boxes_b)                  # (N, 4) HBB -> float32, (N, 4, 2) OBB corners -> float64
iou = fpp.mask_iou(masks_a, masks_b, metric="ios")   # dense bool (N, H, W) or fpp.CropMasks -> float64

# NMS, merging and soft-NMS decided on the masks (supervision 0.33 semantics, bit for bit with distinct scores)
r = fpp.nms(boxes, scores, class_ids, masks=masks, threshold=0.5)   # r.keep, r.masks
r = fpp.greedy_nmm(boxes, scores, class_ids, masks=masks, threshold=0.5, metric="ios")   # r.masks: merged masks
r = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles, masks=tile_masks, method="greedy_nmm")
# tiles is an fpp.Tiles (its image_shape is used); with an array of offsets pass image_shape=(H, W) instead
```

`masks=` takes `(N, H, W)` bool or `fpp.CropMasks` and the result has the same form (for `merge_tiles`, a list with one entry per tile: the result is dense only when every entry was dense, else `CropMasks`). `fpp.supervision.with_nms`,
`with_nmm` and `with_soft_nms` handle masked `sv.Detections` (dense bool or `CompactMask`; `fpp.supervision.from_compact_mask`
and `to_compact_mask` convert), and `fpp.sahi.Fast*Postprocess` accept predictions with masks: FastPiPo finds the groups and
SAHI's own `merge_object_prediction_pair` merges them, because SAHI merges masks as polygons (measured on SAHI 0.14.1:
it fills holes and drops 1-pixel lines; SAHI #1526 in 0.14.2 changed the polygon conversion), which a pixel rule
cannot reproduce.

Known differences from the references:

- `masks_from_prototypes` follows Ultralytics' `process_mask_native`. `model.predict()` switches to `process_mask_local` when
  `N * H * W` is large, and that path differs by a few pixels.
- `paste_masks` returns an empty mask for a box fully outside the image (torchvision raises).
- The bilinear kernel equals torch bit for bit on upscales from 28 pixels and on common letterbox shrinks; tiny inputs,
  height-only and strong shrinks can differ by 2 ulp, so a pixel whose value is within about 1e-7 of the threshold may flip.
- Metadata from `fpp.ResizeCrop` raises in the mask decoders unless `outside=` is given (the cut-off pixels are unknown; the fill is FastPiPo's own rule, there is no reference, see [semantics](../semantics.md#outside-for-resizecrop-meta-v012)).
- `fpp.box_iou` and `fpp.mask_iou` follow supervision, not torchvision (`torchvision.ops.box_iou` rounds differently); `box_iou` on `(N, 8)` raises (use `reshape(-1, 4, 2)`), and inverted HBB boxes count as zero area.
- `semantics="sahi"` with `masks=` raises; use the SAHI drop-in classes.
- Greedy NMM on masks tests every remaining mask against the group's union in each round, so its worst case grows with the square of the number of masks: 5,000 masks spread over a 1080p image took 0.15 to 0.26 s, 5,000 packed into 300×300 pixels up to 1.9 s (measured on 6 Dec 2026 for v0.8, not part of the current suite: `git show 4feadc5:benchmarks/results/v0.8/README.md`).
- `semantic_masks` keeps every class at the model-input size in float32 (150 classes at 1280×1280 is about 1 GB); nothing is stored at the original size.

Rules: [semantics](../semantics.md#v08-classification-and-mask-rules), [decision log](../decisions.md). Measured numbers, including where FastPiPo is
not faster (the SAHI drop-in with masks is 1.03× to 1.04×, because SAHI's polygon merge dominates; with `compact_masks=True` the
slicer end to end is 0.98× to 1.0×, without it 1.19×, where `with_nmm` alone is 9.6× faster than supervision's): the
[benchmark page](../benchmarks.md), `masks.*`.

## Notebook

[classification-and-masks](../examples/classification-and-masks.ipynb): a classifier, a segmenter and YOLO-seg prototypes decoded, and mask NMS, checked against torch, Ultralytics and supervision.

## API reference

- [Classification and masks](../api/masks.md)
- [Merging, suppression and fusion](../api/merge.md)
