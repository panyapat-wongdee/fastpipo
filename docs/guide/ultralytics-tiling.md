# Ultralytics tiling

Ultralytics tiles on its own (`model.predict(tile=640)`, `model.val(tile=640)`). FastPiPo reproduces that tile
layout and merge as arrays, for people who run their own runtime (ONNX Runtime, TensorRT, a server) and want
Ultralytics' tiling without depending on Ultralytics. It is written from the behavior: no Ultralytics code is used
(Ultralytics is AGPL-3.0).

```python
import fastpipo as fpp

tiles = fpp.tile_grid(image.shape[:2], 640, semantics="ultralytics")        # = ultralytics.data.utils.tile_windows
crops = fpp.crop_tiles(image, tiles)
# ... run the model on every crop, decode (fpp.decode_yolo), concatenate the boxes in tile order ...
result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles, threshold=0.7)
# boxes xyxy (N, 4) or xywhr (N, 5); also keypoints= and masks=
depth = fpp.merge_tile_maps(depth_tiles, tiles, mode="blend")               # class maps: mode="center"
```

## Equality

- Bit for bit with Ultralytics 8.4.254 on xyxy boxes (rows, order, boxes, scores, classes, keypoints, mask rois) on
  the CPU, for detection, pose, segmentation, semantic maps and depth. `max_det=1000` is the default since 8.4.231;
  `max_det=300` gives 8.4.222.
- Oriented boxes (xywhr) use NumPy's `cos`, `sin` and `exp`, so a pair within 1e-5 of the threshold can differ.
- torchvision's CUDA NMS decides a few pairs at the threshold differently from its CPU kernel; FastPiPo follows the
  CPU kernel.
- Classification `probs` have no array function: `np.mean(probs, axis=0)` agrees with torch's mean to the last bits.

## Why there is no `model.predict` adapter

Swapping this merge into `model.predict(tile=...)` gains nothing: Ultralytics' own merge takes 2 to 3 ms of a 0.35 to
0.84 s call on a GPU, and the swap measured 0.98× to 0.99× end to end ([benchmark page](../benchmarks.md),
`ultralytics.e2e.mosaic`). On arrays the merge is 2.4× to 3.9× faster than `ops.merge_tiles`, which matters only if
you merge many rows yourself. The test suite keeps an adapter as a shim to check equality through the real
`predict`, `val` and tracking paths.

## See also

- Notebook: [ultralytics-tiling](../examples/ultralytics-tiling.ipynb), Ultralytics' layout and merge on per-tile
  detections, checked against `ultralytics.utils.ops.merge_tiles`.
- [Tiled detection](tiling.md) for SAHI's and supervision's layouts.
- API: [tiling](../api/tiling.md).
