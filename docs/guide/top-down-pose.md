# Top-down pose and RTMO

Crops per person box, the inverse maps, and the decoders of RTMPose / RTMW / DWPose (SimCC), ViTPose and RTMO, each
equal to its reference (rtmlib 0.0.16; transformers 5.27.0, and 5.26.0 in the legacy job). Speed is a by-product
([benchmark page](../benchmarks.md)); the gate is equality. The crop pixels come from `cv2.warpAffine`: install
`opencv-python` or `opencv-python-headless` (FastPiPo does not depend on it). rtmlib's `model_input_size` is `(w, h)`;
FastPiPo's `input_size` is `(h, w)`.

```python
import fastpipo as fpp

# rtmlib-style: crop per box, float64 normalization, model, SimCC decode
crops, meta = fpp.top_down_crop(image_bgr, boxes_xyxy, input_size=(256, 192), rule="rtmlib")
normalize = fpp.Normalize(1.0, (123.675, 116.28, 103.53), (58.395, 57.12, 57.375), arithmetic="float64")
pre = fpp.Preprocessor(resize=None, normalize=normalize, input_order="bgr", output_order="bgr")
batch, _ = pre(list(crops))                              # (N, 3, 256, 192) float32, the bits rtmlib feeds the model
pose = fpp.decode_simcc(simcc_x, simcc_y, meta)           # pose.keypoints (N, K, 2), pose.scores (N, K)

# transformers ViTPose: COCO xywh boxes, RGB image, fused normalization constants
crops, meta = fpp.top_down_crop(image_rgb, boxes_xywh, input_size=(256, 192), rule="transformers", box_format="xywh")
pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize.transformers(proc.image_mean, proc.image_std),
                       input_order="rgb", output_order="rgb")
pose = fpp.decode_vitpose(heatmaps, meta)                 # the rule follows meta.rule ("rtmlib" blurs with cv2)

# RTMO: Letterbox(floor) is rtmlib's preprocessing; ratio= or meta= undoes it
pre = fpp.Preprocessor(resize=fpp.Letterbox(640, center=False, pad_value=114, rounding="floor"), normalize=fpp.Normalize(),
                       input_order="bgr", output_order="bgr")
dets = fpp.decode_rtmo(det_outputs, pose_outputs, ratio=ratio)   # boxes, keypoints, keypoint_scores per image
```

- `pose.keypoints_with_scores()` gives the `(N, K, 3)` layout of `fpp.oks_nms(visibility_threshold=)`.
- Joints at location -1 (score <= 0) are decoded inside each box, so a result never depends on the other boxes of the call; transformers
  called with several boxes differs for those joints only ([semantics](../semantics.md)). `decode_rtmo` returns no rows where rtmlib returns one zero row.
- Not included: flip test-time augmentation, 3D SimCC (RTMPose3d / RTMW3D). `decode_simcc` is 2.0× to 2.6× faster than
  rtmlib's loop from 8 boxes (1.07× for one box), `decode_vitpose` with rtmlib's rule 2.1× to 2.3× (1.2× for one box: OpenCV's
  blur, which rtmlib calls too, is most of the time), the transformers ViTPose rule 2.5× to 4.4×, the input path (crop and
  normalize) 1.8× to 2.9× faster than rtmlib's and 7.0× to 11× than transformers' processor, and RTMO 5.1× to 9.9×
  ([benchmark page](../benchmarks.md), `top_down.*`, run v0.20; level 3 not measured).

## Notebook

[keypoints-and-pose](../examples/keypoints-and-pose.ipynb): the top-down part: crops per person, RTMPose-s with onnxruntime and SimCC decoding.

## API reference

- [Top-down pose](../api/top_down.md)
- [Keypoints](../api/keypoints.md)
