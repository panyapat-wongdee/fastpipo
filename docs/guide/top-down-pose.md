# Top-down pose and RTMO

Crops per person box, the inverse maps, and the decoders of RTMPose / RTMW / DWPose (SimCC), ViTPose and RTMO, each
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

## Notes

- `pose.keypoints_with_scores()` gives the `(N, K, 3)` layout that `fpp.oks_nms(visibility_threshold=)` takes.
- Joints with no positive score are decoded inside their own box, so a result never depends on the other boxes of the
  call; transformers called with several boxes differs for those joints only ([semantics](../semantics.md)).
- OpenCV 5.1.0 only: `cv2.warpAffine` can return a few wrong pixels when several Python threads call it at once, and
  `top_down_crop` uses it. If you crop from several threads, call `cv2.setNumThreads(1)` once or use another OpenCV
  release (4.13.0, 4.14.0 and 5.0.0 did not show it). Calls from one thread are not affected, nor is `Preprocessor`.
- `decode_rtmo` returns no rows where rtmlib returns one zero row.
- Not included: flip test-time augmentation, 3D SimCC (RTMPose3d, RTMW3D).
- Speed is a by-product: from 8 boxes, SimCC and ViTPose decoding are 2.0× to 2.9× faster than rtmlib's and
  ViTPose decoding 14× to 22× faster than transformers'; RTMO is 5.4× to 8.2× and the crop and normalization 1.8× to
  4.7× faster than rtmlib's ([benchmark page](../benchmarks.md), `top_down.*`).

## See also

- Notebook: [keypoints-and-pose](../examples/keypoints-and-pose.ipynb), crops per person, RTMPose-s with onnxruntime
  and SimCC decoding.
- API: [top-down pose](../api/top_down.md), [keypoints](../api/keypoints.md).
