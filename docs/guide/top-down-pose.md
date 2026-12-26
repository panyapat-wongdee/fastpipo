# Top-down pose and RTMO

Crops per person box, the inverse maps, and the decoders of RTMPose / RTMW / DWPose / RTMW3D (SimCC), ViTPose and RTMO, each
equal to its reference (rtmlib 0.0.16; transformers 5.27.1, and 5.26.0 in the legacy job). The crop pixels come from
`cv2.warpAffine`, so install `opencv-python` or `opencv-python-headless`.

Note the order of sizes: rtmlib's `model_input_size` is `(w, h)`, FastPiPo's `input_size` is `(h, w)`.

```python
import fastpipo as fpp

# rtmlib: crop per box, float64 normalization, model, SimCC decode
crops, meta = fpp.top_down_crop(image_bgr, boxes_xyxy, input_size=(256, 192), rule="rtmlib")
normalize = fpp.Normalize(1.0, (123.675, 116.28, 103.53), (58.395, 57.12, 57.375), arithmetic="float64")
pre = fpp.Preprocessor(resize=None, normalize=normalize, input_order="bgr", output_order="bgr")
batch, _ = pre(list(crops))                              # (N, 3, 256, 192) float32, the bits rtmlib feeds the model
pose = fpp.decode_simcc(simcc_x, simcc_y, meta)           # pose.keypoints (N, K, 2), pose.scores (N, K)

# transformers ViTPose: COCO xywh boxes, RGB image
crops, meta = fpp.top_down_crop(image_rgb, boxes_xywh, input_size=(256, 192), rule="transformers", box_format="xywh")
pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize.transformers(proc.image_mean, proc.image_std),
                       input_order="rgb", output_order="rgb")
pose = fpp.decode_vitpose(heatmaps, meta)                 # the rule follows meta.rule ("rtmlib" blurs with cv2)

# RTMO: rtmlib's letterbox (floor rounding); ratio= or meta= undoes it
pre = fpp.Preprocessor(resize=fpp.Letterbox(640, center=False, pad_value=114, rounding="floor"),
                       normalize=fpp.Normalize(), input_order="bgr", output_order="bgr")
dets = fpp.decode_rtmo(det_outputs, pose_outputs, ratio=ratio)   # boxes, keypoints, keypoint_scores per image
```

## Flip testing

Run the model on the crops and on their mirror images, average the raw outputs, then decode as before:

```python
flip_indices = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]           # COCO: left and right exchanged
mirrored = batch[:, :, :, ::-1]                                                     # (N, 3, H, W)

x, y = fpp.average_flipped_simcc(simcc_x, simcc_y, flipped_x, flipped_y, flip_indices)
pose = fpp.decode_simcc(x, y, meta)

maps = fpp.average_flipped_heatmaps(heatmaps, flipped_heatmaps, flip_indices)       # shift=True for models without UDP
pose = fpp.decode_vitpose(maps, meta)
```

## 3D keypoints (RTMW3D)

```python
pose = fpp.decode_simcc_3d(simcc_x, simcc_y, simcc_z, meta)
pose.keypoints          # (N, K, 2) in the image
pose.keypoints_3d       # (N, K, 3): x and y in pixels of the model input, z as rtmlib scales it
```

Flip testing for these models has no function for the z axis, because neither mmpose nor rtmlib has a flip test to compare
with. A mirror image does not change depth, so z only exchanges its keypoints:

```python
x, y = fpp.average_flipped_simcc(simcc_x, simcc_y, flipped_x, flipped_y, flip_indices)
z = (simcc_z + flipped_z[:, flip_indices]) * 0.5        # not reversed
pose = fpp.decode_simcc_3d(x, y, z, meta)
```

This follows from the geometry. It matches no reference, and its effect on accuracy has not been measured. `flip_indices` must be
that of the model's own keypoints (133 for RTMW3D, `flip_indices` in the metadata of mmpose's COCO-WholeBody dataset), not the
17 of COCO above.

## Notes

- `pose.keypoints_with_scores()` gives the `(N, K, 3)` layout that `fpp.oks_nms(visibility_threshold=)` takes.
- Joints with no positive score are decoded inside their own box, so a result never depends on the other boxes of the
  call; transformers called with several boxes differs for those joints only ([semantics](../semantics.md)).
- OpenCV 5.1.0 only: `cv2.warpAffine` can return a few wrong pixels when several Python threads call it at once, and
  `top_down_crop` uses it. If you crop from several threads, call `cv2.setNumThreads(1)` once or use another OpenCV
  release (4.13.0, 4.14.0 and 5.0.0 did not show it). Calls from one thread are not affected, nor is `Preprocessor`.
- `decode_rtmo` returns no rows where rtmlib returns one zero row.
- Flip testing covers plain heatmaps and SimCC, not maps with offset channels. For the z axis of a 3D model see
  [3D keypoints](#3d-keypoints-rtmw3d).
- Speed is a by-product: from 8 boxes, SimCC and ViTPose decoding are 2.0× to 2.9× faster than rtmlib's and
  ViTPose decoding 14× to 22× faster than transformers'; RTMO is 5.4× to 8.2× and the crop and normalization 1.8× to
  4.7× faster than rtmlib's ([benchmark page](../benchmarks.md), `top_down.*`).

## See also

- Notebook: [keypoints-and-pose](../examples/keypoints-and-pose.ipynb), crops per person, RTMPose-s with onnxruntime
  and SimCC decoding.
- API: [top-down pose](../api/top_down.md), [keypoints](../api/keypoints.md).
