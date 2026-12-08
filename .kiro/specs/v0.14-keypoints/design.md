# Design: v0.14 — keypoints and pose post-processing

## Intent

The roadmap (decision log, 7 Dec 2026, "Keypoints split from v0.13") gives v0.14 keypoints/pose with OKS NMS and
soft OKS NMS, with mmpose 1.3.2 `oks_nms` / `soft_oks_nms` as the reference. v0.13 deferred two keypoint items here:
mapping YOLO-pose keypoints with `meta=` (README, CHANGELOG and `DetectionResult` docstring promise it) and Keypoint
R-CNN heatmap decoding (v0.13 non-goals).

Pose users today run OKS NMS through mmpose's evaluation code (a Python loop over instances, one `oks_iou` call per
kept instance), or `sv.KeyPoints.with_nms` (box NMS on boxes built from the keypoints, in Python), or nothing at all
for tiled pose inference, because no library merges keypoints across tiles. FastPiPo gives array-in, array-out
versions that equal the references, and makes keypoints travel through the tools that already exist (`nms`,
`greedy_nmm`, `merge_tiles`, the decoders, `meta`).

As in v0.13, speed is a by-product. Correctness against the reference is the gate. Nothing is released: the version
becomes 0.14.0 with the heading `## 0.14.0 - unreleased`.

## Decisions taken in the conversation (8 Dec 2026)

- **Scope C** (the largest of three offered): OKS NMS and soft OKS NMS, YOLO-pose keypoint mapping, `keypoints=` on
  `nms` / `greedy_nmm` / `merge_tiles`, a `sv.KeyPoints` adapter, and Keypoint R-CNN heatmap decoding.
- **Top-down pose moves to its own version.** mmpose's last release is 1.3.2 (7 Dec 2024); deployed mmpose models
  run through rtmlib (Apache-2.0) or transformers instead. Their missing pieces (affine crop per box and the inverse
  keypoint map, SimCC decoding for RTMPose / RTMW / DWPose with rtmlib 0.0.16 as the reference, ViTPose heatmap
  decoding with transformers 5.26 `VitPoseImageProcessor` as the reference) become v0.15. The rest of the roadmap
  moves by one: Ultralytics-compatible tiling v0.16, documentation v0.17, newer reference versions v0.18 (the last
  before 1.0); the release of 0.3.0 and later moves to after v0.18. mmpose stays the v0.14 reference: a frozen
  reference keeps the goldens stable.
- **Approach 1** (below): a separate C++ OKS kernel; keypoints carried by the existing functions at the Python layer.
- **OKS is a metric for NMS and soft-NMS only.** `merge_tiles(method="nms" | "soft_nms", metric="oks")` uses it;
  `metric="oks"` with NMM, greedy NMM or WBF raises. Reason: no reference library defines OKS merging, and no
  accepted rule exists for merging keypoints (invisible joints, per-joint confidence). Revisit if a reference appears.

## Approaches considered

- **1. Separate OKS kernel in C++, keypoints carried in Python (chosen).** `include/fastpipo/algorithms/oks_nms.hpp`
  and `src/core/oks_nms.cpp` run mmpose's O(N²) loop in mmpose's order: OKS per pair, cast to float32, keep `<=
  thr`; soft: Gaussian rescore and re-sort at every step. `keypoints=` on the box functions selects rows of the
  keypoint array by the box result, as `masks=` does, and `merge_tiles` shifts them by the tile offset. One place
  holds the mmpose rules; the existing merge driver and its goldens are not touched.
- **2. Keypoints as a geometry in the merge driver.** Rejected: the driver is built around boxes, the grid, and the
  SAHI/supervision ordering rules. mmpose differs in each (`<=`, a float32 cast of a float64 value, re-sorting in soft
  NMS), and the special cases would put existing goldens at risk.
- **3. NumPy only.** Rejected: against the project rule that the core is C++, and per-ROI bicubic upsampling in NumPy
  is slow.

## References (pinned, run in tests only, never imported by the package)

| Item | Reference |
| --- | --- |
| OKS NMS, soft OKS NMS | mmpose 1.3.2 `mmpose/evaluation/functional/nms.py`: `oks_iou`, `oks_nms`, `soft_oks_nms`, `_rescore` (Gaussian) |
| YOLO-pose keypoints | Ultralytics 8.4.222 `PosePredictor.construct_result` (`pred[:, 6:].view(n, *kpt_shape)`) and `ops.scale_coords` (subtract pad, divide by per-axis gain, `clip_coords`) |
| Keypoint R-CNN | torchvision 0.26.0 `roi_heads.keypointrcnn_inference` / `heatmaps_to_keypoints` and `transform.resize_keypoints` |
| supervision keypoints | supervision 0.32.3 `sv.KeyPoints.with_nms` |

mmpose code is Apache-2.0 (the NMS file is adapted from MIT code); read and run in tests, not copied. Tests do not
install mmpose (its runtime pulls mmcv/mmengine): a test helper loads `nms.py` from the pinned wheel
(`pip download mmpose==1.3.2 --no-deps`) with a stub for `mmpose.structures.bbox`; `torch` is imported by the file
only for `nms_torch`, so the helper stubs it when torch is absent. CI downloads the wheel and adds `mmpose` to
`FASTPIPO_REQUIRE_REFERENCES` so a missing wheel fails instead of skipping. Ultralytics is AGPL-3.0: behavior only,
never copied.

## Goals

Section letters are used by the plan.

### A. Keypoint arrays and common rules

1. A keypoint array is `(N, K, D)` with `D = 2` (x, y) or `D = 3` (x, y, and a third value the reference defines:
   mmpose's per-joint score, Ultralytics' confidence, torchvision's visibility `1`). Only the first two columns are
   ever moved or mapped; the third is carried unchanged.
2. dtype: float32 and float64 are kept; other dtypes convert to float32 with a debug-level log, as boxes do. NaN or inf
   raises `ValueError`. `N = 0` returns empty results. `K = 0` raises `ValueError`.
3. `ImageMeta.points_to_original(points, *, clip=False)` and `points_to_input(points)` (and the `BatchMeta` versions
   with `image_index=`) map the first two columns of any `(..., D >= 2)` array with the same offsets and scales as
   `to_original` / `to_input`; `clip=True` clamps x to `[0, w]` and y to `[0, h]` of the original image, as
   `clip_coords` does. Public, because users of other pose models need it (agent's call). Bit-exact with
   Ultralytics `scale_coords` under the Letterbox preset is a golden.

### B. OKS NMS and soft OKS NMS

1. `fpp.oks_nms(keypoints, scores, *, threshold=0.9, areas=None, sigmas=None, visibility_threshold=None)
   -> MergeResult`. No class ids: mmpose works per image on one class (agent's call; see C3 for tiles).
   - Reproduces `oks_nms(kpts_db, thr, sigmas, vis_thr)`: order by score descending, keep the top instance, compute
     OKS against the remaining ones, keep those with OKS `<= threshold` in the queue.
   - OKS as `oks_iou`: `vars = (sigmas * 2) ** 2`, `e = (dx² + dy²) / vars / ((a_g + a_d) / 2 + eps) / 2` with
     `eps = np.spacing(1)`, `exp(-e)` summed in NumPy's pairwise order and divided by the count, the per-instance
     result stored as float32 (as `ious = np.zeros(..., float32)` does), 0 when no keypoint pair is counted.
     `visibility_threshold` keeps pairs whose third columns are both `>` it (needs `D = 3`). dx, dy are computed in
     the keypoint dtype and promoted to float64 at the division by `vars`, as NumPy does.
   - `sigmas=None` uses the 17 COCO sigmas and raises `ValueError` unless `K = 17`; otherwise `(K,)` positive finite.
   - `threshold=0.9` is `CocoMetric`'s `nms_thr` default (`oks_nms` itself has none).
   - `areas` `(N,)`; `None` computes `CocoMetric`'s fallback, `(max x - min x) * (max y - min y)` over all keypoints
     of the instance. Callers with boxes pass the box area, as `CocoMetric` does when `areas` is in the prediction.
   - dtypes: keypoints, `scores` and `areas` each keep float32 or float64 as given (other dtypes become float64),
     because mmpose's promotion of exactly these dtypes decides the bits of the soft rescore and its re-sort. This is
     an exception to the "scores take the boxes dtype" rule and gets a decision-log row (agent's call).
   - mmpose's OKS is reproduced as it is (the `(a_g + a_d) / 2` scale, `>` on both visibilities), not COCOeval's
     OKS. A COCOeval mode is a non-goal.
   - Result: `MergeResult` with `keep` in mmpose's order and `groups` holding, per kept instance, the instances it
     suppressed. `boxes` holds the `(K, 4)` keypoint extent box of each kept row (x/y min and max over the first two
     columns), so code that reads `boxes` keeps working; a new optional field `MergeResult.keypoints` (`None`
     elsewhere) holds `keypoints[keep]`.
2. `fpp.soft_oks_nms(keypoints, scores, *, sigma=0.9, max_det=20, areas=None, sigmas=None,
   visibility_threshold=None) -> SoftNmsResult`. `sigma` is mmpose's `thr`: it sits in the Gaussian's denominator, the
   role `sigma` has in `fpp.soft_nms` (agent's call on the name). `max_det=None` keeps every row.
   - Reproduces `soft_oks_nms`: at each step keep the top instance, rescore the rest with
     `scores * exp(-oks ** 2 / sigma)` (OKS float32, the product's dtype as NumPy's promotion gives it), re-sort
     descending, stop at `max_det` kept rows (`soft_oks_nms`' default `max_dets=20`; `sigma` default 0.9 as B1's threshold).
   - Result: `SoftNmsResult` with `keep` in mmpose's order, `scores` the rescored values at the time each row was
     kept, and the new `keypoints` field as in B1. mmpose returns only indices; the scores are an addition.
3. C++: `oks_nms<T>` and `soft_oks_nms<T>` in `namespace fastpipo`, flat arrays in, `keep` (and groups or rescored
   scores) out, explicitly instantiated for float and double in `src/core/oks_nms.cpp` (the v0.13 `-Os` lesson). The
   pairwise sum reproduces NumPy's `pairwise_sum` for float64 (sequential below 8 elements, eight accumulators up to
   128, recursive halves above). C++ tests for the `<=` rule, the float32 cast, the eps term, zero counted pairs and
   the pairwise order at K = 7, 8, 17 and 133 (COCO-WholeBody).
4. Bindings release the GIL. Python wrappers in a new `python/fastpipo/_keypoints.py`.

### C. `keypoints=` on the existing functions

1. `fpp.nms(..., keypoints=None)` and `fpp.greedy_nmm(..., keypoints=None)`: overlap is still decided by the boxes (or
   masks); `result.keypoints` holds the keypoints of the result rows (`greedy_nmm`: the keeper's keypoints, never
   merged; agent's call, consistent with the "no merge rule" decision). Any semantics; `(N, 4, 2)` boxes too.
   `fpp.soft_nms(..., keypoints=None)` the same.
2. `fpp.nms(..., metric="oks")` is not added; OKS lives in `oks_nms` (B1). Reason: `nms` takes boxes as its first
   argument and its semantics values are box libraries.
3. `merge_tiles(..., keypoints=None, sigmas=None, visibility_threshold=None)`, `keypoints` `(N, K, D)` row-aligned with
   the flat `boxes`:
   - Every method shifts keypoints by the tile offset of their row (x + ox, y + oy computed in float64, cast back to
     the keypoint dtype; agent's call: no reference exists) and returns them in `result.keypoints`.
   - `metric="oks"` with `method="nms"` or `"soft_nms"` shifts, then calls B1 / B2 on the full-image keypoints with
     `areas` = the area of each row's box (`(x2 - x1) * (y2 - y1)` in float64, as COCO's bbox area). `nms` takes the
     OKS threshold in `threshold`, `soft_nms` in `sigma`; both default to 0.9 under `metric="oks"`. soft-NMS keeps
     every row (no `max_det` cut), as `merge_tiles(method="soft_nms")` does today. Class ids must be absent or
     `class_agnostic=True`, else `ValueError` (OKS has no class rule). `result.boxes` holds the shifted boxes of the
     result rows, not the keypoint extent. `metric="oks"` with any other method, without `keypoints=`, or with `masks=` raises
     `ValueError`.
   - Keypoints at `(0, 0)` (supervision's "missing" marker) are shifted like the others; the docstring says so.
   - Known limit, documented and measured, not fixed: a person cut by a tile border has a partial skeleton whose OKS
     against the full one can stay under the threshold, so both survive. The benchmark reports how often this
     happens on the seam dataset.

### D. Decoders

1. YOLO-pose: `fpp.decode_yolo(..., keypoint_shape=None)`. With `keypoint_shape=(K, D)` the last `K * D` extra
   channels are reshaped to `DetectionResult.keypoints` `(n, K, D)` float32 (a new optional field), and `extra` keeps
   the channels before them (`None` when none are left). `meta=` maps keypoints with `points_to_original(clip=True)`,
   matching `scale_coords`. `fpp.decode_end2end(..., keypoint_shape=None)` gets the same option for end-to-end pose
   models (YOLO26-pose, `(B, 300, 6 + K * D)`), with its own golden. `keypoint_shape` must satisfy `K * D <= E` and
   `D in (2, 3)`, else `ValueError`. Without it, behavior is unchanged (values stay in `extra`, unmapped).
2. Keypoint R-CNN: `fpp.decode_keypoint_rcnn(keypoint_logits, detections, image_sizes, *, original_sizes=None,
   meta=None) -> list[DetectionResult]`.
   - `keypoint_logits` `(sum K_i, nk, H, W)` (the `KeypointRCNNPredictor` output, already upsampled to 56×56 by the
     model); `detections` the `decode_faster_rcnn` results in the model-input frame (called without `original_sizes`
     and `meta`); rows are split per image by their lengths, as `keypointrcnn_inference` does. No plain box-list input:
     a split model runs the box stage first, so its boxes come from `decode_faster_rcnn` anyway (agent's call).
   - Per ROI as `heatmaps_to_keypoints`: width/height clamped to at least 1, `ceil`, bicubic upsampling with
     `align_corners=False` (A = -0.75, border clamping), argmax per keypoint over the flattened map (first maximum on
     ties, to be probed against torch), `x = (x_int + 0.5) * width_correction + x1`, the same for y, visibility 1,
     the score the upsampled value at the argmax.
   - Returns copies of `detections` with `keypoints` `(K_i, nk, 3)` float32 and `keypoint_scores` `(K_i, nk)` float32
     (a second new optional field). `original_sizes=` maps boxes with `resize_boxes` and keypoints with
     `resize_keypoints` bit for bit; `meta=` maps both; both together raise.
   - C++ kernel `include/fastpipo/decode/heatmaps.hpp`, `src/core/heatmaps.cpp`: bicubic upsample fused with the
     argmax, one ROI at a time, no full upsampled map kept. Whether it can be bit-exact with torch's CPU
     `upsample_bicubic2d` (operation order, float accumulation) is probed first. If it cannot, the criterion is: the
     argmax position exact except ambiguous keypoints (top two upsampled values within the measured ulp bound),
     scores within that bound (capped at 16 ulp, as v0.13). The probe is not a gate: D2 ships with either criterion.

### E. supervision adapter

1. `fastpipo.supervision.key_points_with_nms(key_points, threshold=0.5, class_agnostic=False, overlap_metric="IOU")
   -> sv.KeyPoints`: bit-exact with `sv.KeyPoints.with_nms` (the box from valid keypoints: not all-zero, finite, and
   `visible` when present; float32; zero box for no valid keypoint; supervision NMS), the same `ValueError`s.
2. `fastpipo.supervision.key_points_with_oks_nms(key_points, threshold=0.9, *, sigmas=None, visibility_threshold=None,
   soft=False, max_det=20) -> sv.KeyPoints` (class-agnostic, as B; with `soft=True`, `threshold` is B2's `sigma`): B1 or B2 on `xy` with `keypoint_confidence` as
   the third column when `visibility_threshold` is given, scores from `detection_confidence`, areas from the
   valid-keypoint box of E1. No supervision reference exists; tests compare with B1/B2 on the same arrays.
3. Lazy import of supervision, as the existing adapter does.

### F. Tests and benchmarks

1. Goldens: B against mmpose's file on random poses (clusters of jittered skeletons, so OKS spreads around the
   threshold), N up to 2,000, K = 17 and 133, with and without `visibility_threshold`, float32 and float64 inputs,
   float and float32 areas. Criterion: `keep` exact except ambiguous (an OKS within 1e-6 of the threshold, or tied
   scores, since `argsort()[::-1]` is not stable and NumPy's AVX-512 sort makes the tie order machine-dependent);
   soft scores within the measured ulp bound (NumPy's float32 `exp` is SIMD and machine-dependent). D1 against
   `PosePredictor` post-processing on raw tensors (bit-exact keypoints); D2 against `keypointrcnn_inference` +
   `resize_keypoints`; E1 bit-exact against `sv.KeyPoints.with_nms`; A3 against `scale_coords`.
2. Native tests (no reference): validation, empty inputs, `merge_tiles` keypoint shifting for every method, the
   `metric="oks"` raises, `keypoints=` row alignment for `nms` / `greedy_nmm` / `soft_nms`.
3. Benchmarks `benchmarks/python/bench_keypoints.py`, results `benchmarks/results/v0.14/`: level 1 the OKS kernel and
   the heatmap kernel; level 2 `oks_nms` / `soft_oks_nms` vs mmpose's functions on the same arrays (the dict list
   built outside the timing), `decode_keypoint_rcnn` vs `keypointrcnn_inference`, `key_points_with_nms` vs
   `sv.KeyPoints.with_nms`; level 3 a real pose model only if weights are available on the machine (otherwise the
   README says so, as v0.13). The seam measurement of C3. No speed gate.

### G. Documents and version

1. `docs/semantics.md` v0.14 section (every rule above, the probed tie orders and bounds); `docs/architecture.md` the
   new kernels; README a keypoints section; CHANGELOG `## 0.14.0 - unreleased`; the `DetectionResult` docstring and
   README line about keypoints staying in the model frame updated.
2. Decision-log rows (8 Dec 2026): the top-down pose split and the renumbered roadmap (supersedes the version numbers
   of the 7 Dec 2026 row "Keypoints split from v0.13"); scope C and approach 1; OKS for NMS and soft-NMS only; the keeper's keypoints in
   `greedy_nmm`; the tile shift rule; the mmpose wheel loading in tests; the heatmap criterion (after the probe).
3. Steering and README: `product.md` roadmap and scope lines and the README roadmap paragraph (v0.15 top-down pose,
   the renumbered versions, release after v0.18), `structure.md` new files. Version 0.14.0 in every place 0.13.0 was bumped.

## Non-goals

- Top-down pose (affine crop, SimCC, ViTPose heatmaps): v0.15.
- OKS with NMM, greedy NMM, WBF, or any keypoint merging rule.
- mmpose's box `nms` (the `+ 1` area rule) and `nearby_joints_nms`; mmpose model heads (SimCC, RTMPose, heatmap
  codecs of top-down models), `score_mode` combinations of `CocoMetric` (the caller computes the score).
- A COCOeval-style OKS mode; class-aware OKS.
- `score_per_joint=True`: the caller passes `scores.mean(axis=1)`; the docstring shows it.
- OKS evaluation (COCO keypoint AP), skeleton drawing, tracking.
- Ultralytics `max_time_img`, GPU kernels, running inference, speed claims.

## Anti-goals

- No mmpose, torch, torchvision, transformers or Ultralytics import in the package; runtime dependency stays
  `numpy>=1.26`.
- No change to existing goldens or bit-exact results; every new parameter is keyword-only and defaults to today's
  behavior.
- No Python or nanobind in `include/` or `src/core/`; C++17; `-ffp-contract=off` / `/fp:precise` stay PUBLIC.
- No copied Ultralytics code.

## Left to the builder

- Function bodies, module split inside `_keypoints.py`, test file names, benchmark sizes beyond F3.
- The probed facts: torch `argmax` tie order, bicubic exactness, NumPy float64 `exp` vs `std::exp` effect on the
  float32 OKS, the measured ulp bounds.
