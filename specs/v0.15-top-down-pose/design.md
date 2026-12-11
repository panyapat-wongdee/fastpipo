# Design: v0.15 — top-down pose and RTMO

## Intent

The roadmap (decision log, 8 Dec 2026, "Top-down pose split") gives v0.15 the pieces that top-down pose models need
around inference: an affine crop per person box and the inverse keypoint map, SimCC decoding for RTMPose / RTMW /
DWPose with rtmlib 0.0.16 as the reference, and ViTPose heatmap decoding with transformers 5.26
`VitPoseImageProcessor` as the reference. The conversation added RTMO, the one-stage pose model of rtmlib 0.0.16
(section E). Deployed mmpose-family models run through rtmlib (ONNX) or transformers
today; mmpose itself has not been released since 1.3.2 (7 Dec 2024).

What users have today: rtmlib crops, normalizes, runs the model and decodes one box at a time in Python
(`RTMPose.__call__` loops over boxes). transformers crops with `scipy.ndimage.affine_transform` one channel at a time
and decodes ViTPose with one `scipy.ndimage.gaussian_filter` call per heatmap. FastPiPo gives array-in, array-out
versions for N boxes per call that equal these references, so a batch of crops can go through the model at once and
the results feed `fpp.oks_nms` directly.

As in v0.13 and v0.14, speed is a by-product. Correctness against the reference is the gate. Nothing is released: the
version becomes 0.15.0 with the heading `## 0.15.0 - unreleased`.

## Decisions taken in the conversation (8 Dec 2026)

- **Crop pixels come from cv2, called lazily (approach 1).** FastPiPo computes the per-box centers, scales and affine
  matrices, runs `cv2.warpAffine` per box, batches the crops and maps keypoints back. cv2 stays an optional, lazy,
  Python-only dependency, as for `Resize` (decision log, 5 Dec 2026). Rejected: an own C++ affine kernel reproducing
  cv2 5.1's float formula and scipy's (more work, tied to the cv2 version, against "do not claim to beat OpenCV").
- **cv2 does not become a runtime dependency.** `opencv-python`, `opencv-python-headless` and `opencv-contrib-python`
  all install the same `cv2` module, so a hard pin breaks headless installs; rtmlib users have cv2 already (rtmlib
  requires `opencv-python` and `opencv-contrib-python`); nothing else in FastPiPo uses cv2. Runtime dependency stays
  `numpy>=1.26`. Without cv2, the crop and the rtmlib ViTPose decode raise `ImportError` naming `opencv-python` and
  `opencv-python-headless`, as `Resize` does.
- **ViTPose has two rules, `rule="transformers" | "rtmlib"`.** rtmlib 0.0.16 ships its own ViTPose decoder that
  differs from transformers in the DARK blur only: `cv2.GaussianBlur(heatmap, (k, k), 0)` (sigma 2.0 for k = 11)
  against `gaussian_filter(sigma=0.8, radius=(k - 1) // 2)`. Both rules are offered, each equal to its reference.
- **The ViTPose `-1` wrap is per row** (D4), so a result never depends on the other boxes of the call.
- **RTMO is part of v0.15** (section E): its post-processing is a divide by the letterbox ratio and rtmlib's NumPy NMS
  with keypoints carried, and it uses the same rtmlib wheel and CI steps as the rest of v0.15.
- **Left out of v0.15, recorded in the decision log:** flip test-time augmentation and 3D SimCC (RTMPose3d / RTMW3D)
  wait for a user request (neither rtmlib nor transformers flips; rtmlib's own comment says the 3D score rule,
  `min` against `mean`, is unsettled). Rotation, transformers' `target_sizes` and a supervision adapter for
  top-down results are not planned (both references call the warp with angle 0; `target_sizes` is one
  multiplication; `sv.KeyPoints(xy=..., confidence=...)` builds from `PoseResult` directly, and supervision already
  has `KeyPoints.from_transformers`).

## Approaches considered

- **1. Matrices, batching and maps in FastPiPo; crop pixels via lazy cv2 (chosen).** Equal to rtmlib's crop by
  construction (the same call on the same matrix). The decoders are new code: SimCC argmax in C++, the transformers
  Gaussian blur in C++, the DARK step and the coordinate maps in NumPy with the references' own expressions.
- **2. Own C++ affine kernel** fused with normalize and layout. Rejected (above).
- **3. Decoders only, no crop.** Rejected: the decoders need the crop's centers and scales, and the crop geometry (the
  aspect fix, the `/ 200` scale and UDP sizes of transformers) is where users get the inverse map wrong.

## Probed facts (8 Dec 2026, this machine: cv2 5.1.0, scipy 1.18.1, transformers 5.26.0, NumPy 2.5.4)

1. cv2 5.1 `warpAffine(INTER_LINEAR)` on uint8 computes in float: against a float64 bilinear model it differs by one
   level on 0.001% to 0.07% of pixels (a fixed-point model differs by up to 6; cv2 4.10 and earlier use fixed point).
   The crop is therefore bit-exact with rtmlib only for the same cv2 build; tests pin `opencv-python==5.1.0.95`.
2. transformers' crop (`scipy_warp_affine`, `order=1`, uint8 in and out) against `cv2.warpAffine` with the same matrix:
   on 33 boxes whose sampled area stays inside the image, 19 pixels differ, each by 1. On boxes that cross the image
   border most differences are large (up to 253): scipy's `mode="constant"` returns `cval` for any sample outside
   `[0, n - 1]`, while cv2 blends the one-pixel fringe with the border value.
3. rtmlib normalizes as `float32((uint8 - mean) / std)` with float64 `mean` and `std`. FastPiPo's `Normalize` computes
   `(x / divisor - mean) / std` in float32; the two differ in the last bit on 165, 103 and 99 of the 256 uint8 values of
   the three channels.
4. transformers normalizes with `tvF.normalize` after fusing the rescale: `mean' = float32(float32(mean) *
   float32(1 / rescale_factor))`, likewise `std'`, then `(x - mean') / std'` in float32. `fpp.Normalize(divisor=1,
   mean=mean', std=std')` gives the same bits (checked on one crop).

## References (pinned, run in tests only, never imported by the package)

| Item | Reference |
| --- | --- |
| rtmlib crop | rtmlib 0.0.16 `pose_estimation/pre_processings.py`: `bbox_xyxy2cs(padding=1.25)`, `top_down_affine` (aspect fix, `get_warp_matrix(rot=0)`, `cv2.getAffineTransform`, `cv2.warpAffine(INTER_LINEAR)`), `RTMPose.preprocess` normalization |
| SimCC | rtmlib 0.0.16 `post_processings.get_simcc_maximum` and `RTMPose.postprocess(simcc_split_ratio=2.0)` |
| rtmlib ViTPose | rtmlib 0.0.16 `ViTPose.postprocess(score_threshold=0.0, dark_kernel=11)` and `post_dark_udp` |
| transformers crop | transformers 5.26.0 `VitPoseImageProcessor`: `box_to_center_and_scale`, `get_warp_matrix`, `scipy_warp_affine`, `affine_transform`, fused rescale and normalize |
| RTMO | rtmlib 0.0.16 `RTMO.preprocess` (top-left letterbox, pad 114, `int()` sizes, `cv2.resize(INTER_LINEAR)`, no normalization by default) and `RTMO.postprocess` with `object_detection/post_processings.multiclass_nms` and `nms` (`nms_thr=0.45`, `score_thr=0.7`) |
| transformers ViTPose | transformers 5.26.0 `VitPoseImageProcessor.keypoints_from_heatmaps` (`get_keypoint_predictions`, `post_dark_unbiased_data_processing`, `transform_preds`) and `post_process_pose_estimation` |

rtmlib is Apache-2.0; read and run in tests, not copied. Tests do not install rtmlib (it pulls in onnxruntime and
`opencv-contrib-python`, which conflicts with the pinned `opencv-python`): a test helper loads the needed modules from
the pinned wheel (`requirements-rtmlib.txt`, `rtmlib==0.0.16 --hash=sha256:ba932b25f7d264d7ec4837545c5e7c392001f48b53e22e514cb1497882389eaa`,
`FASTPIPO_RTMLIB_WHEEL`), with stubs for whatever `base.py` imports beyond cv2 and NumPy, as the mmpose helper does.
CI downloads the wheel before each Python-test step and adds `rtmlib` to `FASTPIPO_REQUIRE_REFERENCES`. transformers is
already in `requirements-ml.txt` (job `golden-ml`); its ViTPose crop needs scipy, so `scipy==1.18.1` is pinned there.

## Goals

Section letters are used by the plan.

### A. Crop geometry: `fpp.TopDownMeta`

1. `fpp.TopDownMeta.from_boxes(boxes, *, input_size, rule, padding=1.25, box_format="xyxy") -> TopDownMeta`, for
   users who crop elsewhere (on GPU, in their own pipeline) and only need the decoders and maps.
   - `input_size`: an int or `(h, w)` pair, as `fpp.Resize(size=)`. rtmlib's `model_input_size` is `(w, h)`; the
     docstring says so.
   - `rule="rtmlib"`: per box `center = (x1 + x2) / 2`, `scale = (w, h) * padding` (`bbox_xyxy2cs`), then the aspect
     fix of `top_down_affine` (`w > h * ratio ? (w, w / ratio) : (h * ratio, h)` with `ratio = in_w / in_h`), computed
     in the box array's dtype as NumPy does in rtmlib (agent's call after the builder check): rtmlib's own detectors
     (YOLOX, RTMDet) hand float32 rows to `RTMPose.__call__`, so float32 boxes keep float32 centers and scales, and
     a Python list (`np.array(bbox)`) gives float64. The matrix is `cv2.getAffineTransform` on the float32 point
     triples of `get_warp_matrix` (float64 result). The same dtype rule holds for the transformers rule below, and
     the goldens cover float32 arrays, float64 arrays and lists for both.
   - `rule="transformers"`: boxes are COCO `(x, y, w, h)` in transformers; `box_format="xywh"` takes them as given, so
     no bits change in a conversion; `"xyxy"` converts first (the docstring says it may differ in the last bit from a
     caller's own xywh). `center` and `scale` follow `box_to_center_and_scale` with the model's aspect ratio,
     `normalize_factor = 200`, `padding_factor = padding`, float32 results computed in the box array's dtype as NumPy
     does (a float32 box array and a Python list give different bits; tests cover both). The matrix is `get_warp_matrix(0,
     center * 2, (in_w, in_h) - 1, scale * 200)` as `affine_transform` builds it.
   - Boxes: `(N, 4)` arrays or lists, the native validation rules (NaN/inf `ValueError`, `N = 0` empty). A box with zero
     width and height raises `ValueError` (both references divide by it or produce a singular matrix; agent's call).
2. Fields: `centers (N, 2)`, `scales (N, 2)` (the rule's own units: pixels for rtmlib, `/ 200` for transformers, as
   the decoders need them), `matrices (N, 2, 3)` float64 (input image to crop), `input_size (h, w)`, `rule`.
   `eq=False` dataclass like the other results.
3. `TopDownMeta.points_to_original(points)` maps crop-pixel points `(N, K, D >= 2)` back with the inverse of each
   row's matrix (the first two columns, the rest carried), for top-down models FastPiPo has no decoder for. The two
   decoders below do not use it: each reproduces its reference's own map.
4. `to_dict` / `from_dict`, as `ImageMeta`.

### B. Crop pixels: `fpp.top_down_crop`

1. `fpp.top_down_crop(image, boxes, *, input_size, rule, padding=1.25, box_format="xyxy", out=None)
   -> tuple[np.ndarray, TopDownMeta]`, one image per call (a batch of images is a loop; agent's call: both references
   take one image per crop call).
   - `image`: `(H, W, C)` or `(H, W)`, as given (no channel swap; rtmlib passes BGR from `cv2.imread`, transformers
     RGB). `rule="rtmlib"` takes uint8 or float32 (the same cv2 call either way); `rule="transformers"` takes uint8
     only and raises `ValueError` for other dtypes (agent's call after the builder check: the crop criterion is
     measured in levels on uint8, which is what the processor sees from decoded images). Output `(N, in_h, in_w[, C])` in the image dtype; `out=` a preallocated array of
     that shape and dtype (memory shared with `image` raises `ValueError`, as `Preprocessor`).
   - `rule="rtmlib"`: `cv2.warpAffine(image, M, (in_w, in_h), flags=cv2.INTER_LINEAR)`, border constant 0. Bit-exact
     with rtmlib for the same cv2 build.
   - `rule="transformers"`: `cv2.warpAffine` with the transformers matrix, then every output pixel whose source
     position lies outside `[0, W - 1] x [0, H - 1]` is set to 0, which reproduces scipy's `mode="constant"`. The
     criterion is a measured bound, not bit equality (probe 2): at most 1 level per pixel, on a fraction the golden
     measures and `docs/semantics.md` records. If the masked fringe still differs by more than 1 level, the plan
     stops and reports before choosing another rule.
2. Model input: `fpp.Preprocessor(resize=None, ...)` on the crops (an `(N, h, w, C)` array or a list).
   - transformers: `fpp.Normalize(divisor=1, mean=mean', std=std')` with the fused constants of probe 4; a classmethod
     `Normalize.transformers(image_mean, image_std, rescale_factor=1/255)` builds them (agent's call: the fused rounding
     is easy to get wrong).
   - rtmlib: a new keyword `Normalize(..., arithmetic="float32" | "float64")`, default `"float32"` (today's bits).
     `"float64"` computes `(x / divisor - mean) / std` in float64 and rounds once to the output dtype, which equals
     rtmlib (probe 3). The pack kernel's uint8 lookup table is built in float64 for it; other input dtypes with
     `"float64"` raise `ValueError` (agent's call: the crops of both references are uint8, and a float64 per-value
     path in the AVX2 loops is not worth it). Presets keep `"float32"`. A decision-log row records it.

### C. SimCC: `fpp.decode_simcc`

1. `fpp.decode_simcc(simcc_x, simcc_y, meta, *, split_ratio=2.0) -> PoseResult`. `simcc_x` `(N, K, Wx)`, `simcc_y`
   `(N, K, Wy)`, float32 or float64, rows aligned with `meta`; `meta.rule` must be `"rtmlib"` (rtmlib is the only
   reference; `"transformers"` raises `ValueError`).
   - As `get_simcc_maximum`: first argmax per axis, `vals = 0.5 * (max_x + max_y)` in the input dtype, `locs` float32
     and `-1` where `vals <= 0`; then `RTMPose.postprocess`: `locs / split_ratio / (in_w, in_h) * scale + center -
     scale / 2` with NumPy's promotions (the result is float64 because the tuple divides as int64).
   - C++: `simcc_argmax<T>` scans both axes per row in one pass and returns the indices and maxima (exact: comparisons
     only). The rest is NumPy on `(N, K)` arrays.
2. `fpp.PoseResult(keypoints, scores)`: `keypoints (N, K, 2)` in the reference's dtype, `scores (N, K)`; `eq=False`.
   A `keypoints_with_scores()` helper returns `(N, K, 3)` for `fpp.oks_nms(..., visibility_threshold=)` (agent's call).
3. RTMW and DWPose use the same `RTMPose` class in rtmlib (K = 133); 3D SimCC (`RTMPose3d`, `"min"` score) is a
   non-goal.

### D. ViTPose: `fpp.decode_vitpose`

1. `fpp.decode_vitpose(heatmaps, meta, *, kernel=11, score_threshold=0.0) -> PoseResult`, `heatmaps (N, K, H, W)`
   float32, rows aligned with `meta`; the rule comes from `meta.rule`. The input array is never modified (rtmlib blurs,
   clips and logs it in place; FastPiPo works on a copy).
2. `rule="transformers"`: `get_keypoint_predictions` (argmax, `-1` where the max is `<= 0`), the blur
   `gaussian_filter(sigma=0.8, radius=((kernel - 1) // 2,) * 2, axes=(0, 1))`, clip to `[0.001, 50]`, log, edge pad,
   the DARK gradient and Hessian, `np.linalg.inv`, `einsum`, then `transform_preds` (`scale * 200 / (size - 1)`).
   `score_threshold` does not apply (transformers' `threshold=` filters keypoints into ragged lists; the caller masks
   `scores > t` instead; the docstring says so). Keypoints and scores float32.
3. `rule="rtmlib"`: `ViTPose.postprocess`: the same argmax, `-1` where the score is `<= score_threshold`,
   `cv2.GaussianBlur(heatmap, (kernel, kernel), 0)` per map (lazy cv2), the same DARK step, then `keypoints / (W - 1,
   H - 1) * scale + center - scale / 2` (float64). Note: rtmlib crops with the non-UDP matrix and maps back with the
   UDP `W - 1`; FastPiPo reproduces that, the docstring says so.
4. The DARK step, `np.log`, `np.linalg.inv` and the index arithmetic stay in NumPy, with the references'
   expressions, for exactness (the v0.5 lesson). C++: the heatmap argmax and the transformers blur.
   - Keypoints at `-1` (maximum `<= 0`, or `<= score_threshold` for rtmlib) give negative flat indices that NumPy
     wraps into other heatmaps of the array. FastPiPo runs this step **per row** for both rules (developer's choice,
     8 Dec 2026): each box's indices wrap within that box's own heatmaps, so a result never depends on the other
     boxes in the call. This equals rtmlib (which calls `postprocess` with one box) and transformers called with one
     box. transformers called with several boxes wraps into the previous box's maps; those `-1` keypoints (score `<=
     0`) are reported separately by the golden, like ambiguous rows, and a decision-log row records the difference.
     The per-row step may be vectorized, as long as the wrap stays within the row.
5. The blur kernel `gaussian_filter_scipy<T>` in `include/fastpipo/decode/gaussian.hpp` / `src/core/gaussian.cpp`:
   scipy's `correlate1d` with `mode="reflect"`, weights computed in NumPy as `_gaussian_kernel1d` does and passed in,
   float64 accumulation in scipy's order (the centre tap, then symmetric pairs `(in[i - j] + in[i + j]) * w[j]`),
   float32 storage after each axis, axis 0 then axis 1. Whether this is bit-exact with scipy 1.18.1 is probed first;
   if not, the criterion is a measured float32 ulp bound on the blurred map (cap 16, as v0.13), and keypoints within
   the bound the DARK step propagates, recorded in `docs/semantics.md`. The probe is not a gate.

### E. RTMO: `fpp.decode_rtmo`

1. `fpp.decode_rtmo(det_outputs, pose_outputs, *, threshold=0.45, score_threshold=0.7, ratio=None, meta=None)
   -> list[DetectionResult]`. `det_outputs` `(B, N, 5)` (x1, y1, x2, y2, score), `pose_outputs` `(B, N, K, 3)` (x, y,
   keypoint score), one result per batch row (rtmlib reads row 0; the batch axis follows `decode_yolo`). Names follow
   the v0.10 rule (`threshold` for the overlap threshold).
2. As `RTMO.postprocess`: boxes and keypoints divided by `ratio` (a float, or one per batch row; `None` means 1), rows
   with `score > score_threshold`, then rtmlib's `nms`: `areas = (x2 - x1 + 1) * (y2 - y1 + 1)`, `w = max(0, xx2 - xx1
   + 1)` and likewise `h`, `ovr = inter / (area_i + area_j - inter)`, keep the rows with `ovr <= threshold`, all in the
   output dtype (float32 for ONNX outputs: probed on NumPy 1.26.4 and 2.5.4, `np.maximum(0.0, f32)`, the products,
   the division and `f32 / ratio` stay float32, and `f32 <= 0.1` compares in float32, so the threshold compares as
   `float32(threshold)`, as v0.14's OKS does).
3. Order: rtmlib sorts with `scores.argsort()[::-1]`, which is not stable. FastPiPo uses `np.argsort(kind="stable")
   [::-1]` (ties by descending index), the v0.14 rule; the golden counts tied scores as ambiguous.
4. Result: `DetectionResult` with `boxes (M, 4)` float32, `scores (M,)`, `class_ids` zeros (int64), `index` the source
   rows in rtmlib's `keep` order, `keypoints (M, K, 2)` and `keypoint_scores (M, K)`. The model output arrays are not
   modified (rtmlib divides `det_outputs` in place). When nothing survives FastPiPo returns `M = 0`; rtmlib returns one
   all-zero keypoint row instead. The docstring says so (agent's call: a fake row is not a detection).
5. `meta=` maps boxes with `to_original(clip=True)` and keypoints with `points_to_original(clip=True)`, as
   `decode_yolo(meta=)`, for users who preprocess with `fpp.Preprocessor`; `ratio=` reproduces rtmlib bit for bit;
   both together raise `TypeError`.
6. Preprocessing: rtmlib truncates the resized size with `int()` where `fpp.Letterbox` rounds. A new keyword
   `Letterbox(..., rounding="round" | "floor")`, default `"round"` (today's bits), makes `Letterbox(size,
   center=False, pad_value=114, rounding="floor")` equal to `RTMO.preprocess` (and to rtmlib's YOLOX / RTMDet
   preprocessing, which uses the same code). When the image already has the model size rtmlib copies it unchanged,
   which `Letterbox` does too. A decision-log row records the keyword.
7. C++: the NMS loop above as a small kernel next to `tv_nms` (float and double, `-O3` file as v0.13), GIL released.

### F. Tests and benchmarks

1. Goldens against the references on synthetic model outputs (Gaussian blobs plus noise, so argmax ties and
   near-zero maxima occur), N up to 500, K = 17 and 133, float32 and float64 SimCC, boxes inside, across and outside
   the image, float32 and float64 box arrays and Python lists. No model weights in CI.
   - rtmlib: crop bit-exact; normalized input bit-exact with `arithmetic="float64"`; `decode_simcc` and
     `decode_vitpose(rule="rtmlib")` bit-exact.
   - transformers: matrices, centers and scales bit-exact; crop within the B1 bound; normalized input bit-exact
     (`Normalize.transformers`) on the same crop; `decode_vitpose(rule="transformers")` bit-exact against
     `keypoints_from_heatmaps` (or within D5's bound), called with several boxes so the D4 cross-box wrap is
     exercised and its `-1` rows are counted separately; one-box calls must match on every row.
2. Native tests (no reference): validation, empty inputs, `out=`, the input heatmaps unchanged after decoding,
   `points_to_original` against an explicit inverse, `to_dict` round trip, the `ImportError` without cv2,
   `arithmetic="float64"` on all 256 uint8 values against the NumPy expression, `decode_rtmo` validation and the
   `M = 0` result, `Letterbox(rounding="floor")` sizes.
4. RTMO goldens: `decode_rtmo` against `RTMO.postprocess` loaded from the wheel (synthetic outputs with clustered
   boxes, so IoU spreads around the threshold, N up to 8,400, K = 17), bit-exact except ambiguous rows (tied scores,
   IoU within 1e-6 of the threshold); `Preprocessor(resize=Letterbox(..., rounding="floor"), ...)` against
   `RTMO.preprocess` on images of several sizes, bit-exact.
3. Benchmarks `benchmarks/python/bench_top_down.py`, results `benchmarks/results/v0.15/`: level 1 the SimCC scan and the
   blur kernel and the RTMO NMS; level 2 `decode_rtmo` against `RTMO.postprocess`, FastPiPo's crop + normalize and decoders on N boxes against rtmlib's per-box `preprocess` /
   `postprocess` loop and transformers' processor; level 3 RTMO or RTMPose (ONNX, onnxruntime) or ViTPose (transformers)
   end to end only if weights are on the machine, otherwise the README says so. No speed gate.

### G. Documents and version

1. `docs/semantics.md` v0.15 section (every rule above, probe results, bounds); `docs/architecture.md` the new kernels;
   README a top-down section; CHANGELOG `## 0.15.0 - unreleased`.
2. Decision-log rows: approach 1 and cv2 not a runtime dependency; two ViTPose rules; the per-row `-1` wrap (D4);
   RTMO in v0.15 and the items left out (Decisions above); `Letterbox(rounding=)`; `Normalize(arithmetic=)`; the transformers crop criterion; the blur criterion (after the probe); the rtmlib wheel
   loading in tests.
3. Steering (`product.md` roadmap and scope, `structure.md` new files) and version 0.15.0 in every place 0.14.0 was
   bumped.

## Non-goals

- Bottom-up pose other than RTMO, 3D SimCC (RTMPose3d / RTMW3D), rtmlib's `convert_coco_to_openpose`.
- Rotation and the `shift` of `get_warp_matrix` (both references call it with 0), flip test-time augmentation.
- transformers' `target_sizes` box rescaling and ragged `threshold` lists, the PIL backend of the processor.
- Running inference, a GPU crop, an own affine kernel, speed claims about the crop.
- A supervision adapter for top-down results (users build `sv.KeyPoints` from `PoseResult`).

## Anti-goals

- No rtmlib, transformers, scipy, torch or onnxruntime import in the package; cv2 only lazily; runtime dependency stays
  `numpy>=1.26`.
- No change to existing goldens or bits; every new parameter is keyword-only and defaults to today's behavior.
- No Python or nanobind in `include/` or `src/core/`; C++17; `-ffp-contract=off` / `/fp:precise` stay PUBLIC.

## Left to the builder

- Function bodies, module split (`_top_down.py` for A to D, `decode_rtmo` next to `decode_yolo` are the expected
  homes), test file names, benchmark sizes.
- The probed facts: scipy blur exactness, the transformers crop fraction, argmax tie order of both references.
