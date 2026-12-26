# Classification and masks

Classifier output, segmentation maps and instance masks, back in the original image. Everything takes NumPy arrays and
the `meta` that `fpp.Preprocessor` returned. What depends on the model has no default: the activation of a classifier
and the threshold of a mask must be given.

## Classification

```python
import fastpipo as fpp

r = fpp.classify(logits, activation="softmax", top_k=5)       # logits (B, K); r.probs, r.indices, r.scores
labels = r.above(0.3)                                          # multi-label, CSR: labels.indptr, .indices, .scores
```

## Segmentation and instance masks

```python
labels = fpp.semantic_masks(logits, meta)                              # (C, h, w) -> int32 class map (H, W)
masks = fpp.masks_from_prototypes(protos, coefficients, boxes, meta)   # YOLO-seg
masks = fpp.paste_masks(mask_probs, boxes, (H, W), threshold=0.5)      # Mask R-CNN
masks = fpp.resize_masks(mask_logits, meta, threshold=0.0)             # SAM, Mask2Former, DETR style (N, h, w)
```

- One-channel logits with `threshold=0.0` give a bool mask instead of a class map.
- By default the logits are resized to the model input, the padding is cut, and the rest is resized to the image;
  `chain="direct"` resizes once, as Hugging Face post-processing does. `mode=` sets the rule of every resize:
  `"bilinear"` (default, torch), `"nearest"` (torch) or `"nearest_cv2"`.
- `output="crop"` returns `fpp.CropMasks`, one crop per mask, instead of `(N, H, W)` bool; `resize_masks` then decodes
  only a window around each mask (5.7× to 21× faster on small masks).
- A `ResizeCrop` meta that cut something off needs `outside=`, the value for the part the crop cut off (`False` for masks, a class label for
  maps): those pixels are unknown, so the fill is FastPiPo's own rule
  ([semantics](../semantics.md#outside-for-resizecrop-meta-v012)).

## Overlap, NMS and merging on masks

```python
iou = fpp.box_iou(boxes_a, boxes_b)                  # (N, M); HBB -> float32, OBB corners -> float64
iou = fpp.mask_iou(masks_a, masks_b, metric="ios")   # dense bool or fpp.CropMasks -> float64

r = fpp.nms(boxes, scores, class_ids, masks=masks, threshold=0.5)                        # r.keep, r.masks
r = fpp.greedy_nmm(boxes, scores, class_ids, masks=masks, threshold=0.5, metric="ios")   # r.masks: merged masks
r = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles, masks=tile_masks,
                    method="greedy_nmm")         # tile_masks: one entry per tile
```

- These follow supervision 0.33 bit for bit (with distinct scores for NMS and merging). `masks=` takes `(N, H, W)`
  bool or `fpp.CropMasks`, and the result has the same form.
- `fastpipo.supervision.with_nms`, `with_nmm`, `with_soft_nms` and `with_fusion` handle masked `sv.Detections` (dense or
  `CompactMask`).
- The SAHI drop-in classes accept predictions with masks: FastPiPo finds the groups and SAHI merges the masks itself,
  as polygons, which a pixel rule cannot reproduce. `semantics="sahi"` with `masks=` raises.

## Differences from the references

- `masks_from_prototypes` follows Ultralytics' `process_mask_native`; `model.predict()` switches to
  `process_mask_local` for large `N * H * W`, which differs by a few pixels.
- `paste_masks` returns an empty mask for a box fully outside the image (torchvision raises).
- The bilinear kernel can differ from torch by 2 ulp on tiny inputs and strong shrinks, so a pixel within about 1e-7
  of the threshold may flip.
- `box_iou` and `mask_iou` follow supervision, not `torchvision.ops.box_iou`; inverted boxes count as zero area.
- Greedy NMM on masks grows with the square of the mask count: 5,000 masks took 0.15 to 0.26 s spread over a 1080p
  image and up to 1.9 s packed into 300 × 300 pixels.
- `semantic_masks` is fast on maps with clear regions, where most of the image is decided on the logits themselves.
  Noisy maps, and images less than 8 times larger than the maps, are resized class by class, 2 to 4 times slower.

The rules are in [semantics](../semantics.md#v08-classification-and-mask-rules). Where FastPiPo is not faster: the
SAHI drop-in with masks is 0.98× to 1.05× (SAHI's polygon merge dominates), and supervision's slicer end to end 1.03× to
1.09×. Alone, `with_nmm` is faster than supervision 0.34's: 2.5× on dense masks and 1.8× to 2.0× on compact ones. So is
`with_fusion`: 1.9× to 4.2× and 6.4× to 19× ([benchmark page](../benchmarks.md), `masks.*` and `fusion.with_fusion.*`).

## See also

- Notebook: [classification-and-masks](../examples/classification-and-masks.ipynb), a classifier, a segmenter and
  YOLO-seg masks, and mask NMS, checked against torch, Ultralytics and supervision.
- API: [classification and masks](../api/masks.md), [merging](../api/merge.md).
