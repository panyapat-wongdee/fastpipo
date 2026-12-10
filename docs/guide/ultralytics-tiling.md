# Ultralytics tiling

Ultralytics 8.4.222 tiles on its own (`model.predict(tile=640)`, `model.val(tile=640)`). FastPiPo reproduces its layout and its tile merge as arrays (written from the
behavior, no Ultralytics code; Ultralytics is AGPL-3.0), for people who run their own runtime (ONNX Runtime, TensorRT, a server) and want Ultralytics' tiling without depending on Ultralytics.

```python
tiles = fpp.tile_grid(image.shape[:2], 640, semantics="ultralytics")        # equals ultralytics.data.utils.tile_windows
crops = fpp.crop_tiles(image, tiles)
# ... run the model on every crop, decode (fpp.decode_yolo), concatenate the boxes in tile order ...
result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles, threshold=0.7, max_det=300)
# xyxy (N, 4) or xywhr (N, 5) boxes, keypoints=, masks=; result.keep, .boxes, .scores, .class_ids, .keypoints, .masks
depth = fpp.merge_tile_maps(depth_tiles, tiles, mode="blend")               # semantic maps: mode="center"
```

- The merge equals Ultralytics' for xyxy boxes bit for bit (rows, order, boxes, scores, classes, keypoints, mask rois) on the CPU, for detection, pose, segmentation, semantic maps and depth. Oriented boxes (xywhr) use NumPy's
  `cos`, `sin` and `exp`, so a pair within 1e-5 of the threshold can differ. torchvision's CUDA NMS decides some pairs within float32 rounding of the threshold differently from its CPU kernel (165 of 6,000
  constructed near-threshold pairs, none in 72 random scenes); `fpp.merge_tiles` follows the CPU kernel.
- **There is no `model.predict` adapter, on purpose.** FastPiPo had one during development (it replaced `ultralytics.utils.ops.merge_tiles` and returned identical results) and it was removed before release: on
  VisDrone mosaics of 3840 x 2160 and 5760 x 3240 with real detections, Ultralytics' own merge takes 2 to 40 ms of a 0.36 to 3.5 s `predict`, and swapping it gave 0.97x to 1.02x end to end
  ([`benchmarks/results/v0.16/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.16/README.md)). The test suite keeps the adapter as a shim to prove equality through the real `predict`, `val` and tracking paths.
- The merge is much cheaper in FastPiPo (30 to 65 times on synthetic scenes where 12 to 14 % of the boxes are cut by a window edge: 1.6 ms against 94 ms at 1,600 rows), but that only matters if you merge many such rows yourself.
- `probs` (classification) has no array function: `np.mean(probs, axis=0)` agrees with torch's mean up to the last bits.

## Notebook

[ultralytics-tiling](../examples/ultralytics-tiling.ipynb): Ultralytics' layout and merge on per-tile detections, checked against `ultralytics.utils.ops.merge_tiles`.

## API reference

- [Tiling](../api/tiling.md)
