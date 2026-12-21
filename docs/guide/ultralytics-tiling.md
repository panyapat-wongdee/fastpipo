# Ultralytics tiling

Ultralytics tiles on its own (`model.predict(tile=640)`, `model.val(tile=640)`). FastPiPo reproduces its layout and
its tile merge as arrays (written from the behavior, no Ultralytics code; Ultralytics is AGPL-3.0), for people who run
their own runtime (ONNX Runtime, TensorRT, a server) and want Ultralytics' tiling without depending on Ultralytics. The
golden tests run on Ultralytics 8.4.231 and 8.4.222; the only difference between them is the row cap, `max_det=1000`
by default (8.4.231) and `max_det=300` for 8.4.222.

```python
import fastpipo as fpp

tiles = fpp.tile_grid(image.shape[:2], 640, semantics="ultralytics")        # equals ultralytics.data.utils.tile_windows
crops = fpp.crop_tiles(image, tiles)
# ... run the model on every crop, decode (fpp.decode_yolo), concatenate the boxes in tile order ...
result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles, threshold=0.7)  # max_det=1000
# xyxy (N, 4) or xywhr (N, 5) boxes, keypoints=, masks=; result.keep, .boxes, .scores, .class_ids, .keypoints, .masks
depth = fpp.merge_tile_maps(depth_tiles, tiles, mode="blend")               # semantic maps: mode="center"
```

- The merge equals Ultralytics' for xyxy boxes bit for bit (rows, order, boxes, scores, classes, keypoints, mask
  rois) on the CPU, for detection, pose, segmentation, semantic maps and depth. Oriented boxes (xywhr) use NumPy's
  `cos`, `sin` and `exp`, so a pair within 1e-5 of the threshold can differ. torchvision's CUDA NMS decides some pairs
  within float32 rounding of the threshold differently from its CPU kernel (165 of 6,000 constructed near-threshold
  pairs, none in 72 random scenes); `fpp.merge_tiles` follows the CPU kernel.
- **There is no `model.predict` adapter, on purpose.** FastPiPo had one during development (it replaced
  `ultralytics.utils.ops.merge_tiles` and returned identical results) and it was removed before release: on VisDrone
  mosaics of 3840 × 2160 and 5760 × 3240 with real detections (1,258 and 2,788 raw rows), Ultralytics 8.4.231's own
  merge takes 2 to 3 ms of a 0.35 to 0.84 s `predict` on the GPU, and swapping it gave 0.98× to 0.99× end to end
  ([benchmark page](../benchmarks.md), `ultralytics.e2e.mosaic`). The test suite keeps the adapter as a shim to prove
  equality through the real `predict`, `val` and tracking paths.
- On arrays the merge is 2.4× to 3.9× faster than `ultralytics.utils.ops.merge_tiles` on synthetic scenes of 1,600 to
  36,000 rows (1.8 ms against 4.9 ms at 1,625 rows; `ultralytics.postprocess.synthetic`), which matters only if you
  merge many rows yourself.
- `probs` (classification) has no array function: `np.mean(probs, axis=0)` agrees with torch's mean up to the last bits.

## Notebook

[ultralytics-tiling](../examples/ultralytics-tiling.ipynb): Ultralytics' layout and merge on per-tile detections, checked against `ultralytics.utils.ops.merge_tiles`.

## API reference

- [Tiling](../api/tiling.md)
