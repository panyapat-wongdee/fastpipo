# Design: v0.13 — decoding raw detector outputs

## Intent

The roadmap to 1.0 (decision log, 6 Dec 2026) gives v0.13 "raw detector output decoding" and two items earlier
specs deferred to it: `max_det` (v0.10 non-goals) and an exact torchvision NMS mode (v0.9 design, item 3).

A deployed detector (ONNX Runtime, TensorRT, OpenVINO, a torch model exported without its post-processing) returns
raw head tensors. To get boxes, users today either import the training library (Ultralytics, transformers,
torchvision) only for its post-processing function, or copy that function into their code. FastPiPo gives them the
same result from NumPy arrays, with no torch dependency, and hands it straight to the rest of the package
(`masks_from_prototypes`, `merge_tiles`, `meta.to_original`; supervision users build `sv.Detections` from the
arrays, no converter is added).

Speed is a by-product, not the pitch (as for preprocessing and masks). Correctness against the reference is the gate.

Nothing is released in v0.13. The version becomes 0.13.0 with the heading `## 0.13.0 - unreleased`.

## Decisions taken in the conversation (7 Dec 2026)

- **Keypoints move to their own version.** v0.13 is decoding only. v0.14 is keypoints/pose with OKS (mmpose 1.3.2
  `oks_nms` / `soft_oks_nms` as the reference). The rest of the roadmap moves by one: Ultralytics-compatible tiling
  v0.15, documentation v0.16, newer reference versions v0.17 (the last before 1.0); the release of 0.3.0 and later
  moves to after v0.17. This needs a decision-log row and a steering update (see Goals, F).
- **torchvision means the full post-processing**, not only the NMS rule: `postprocess_detections` of Faster R-CNN
  (RoI heads), RetinaNet, FCOS and SSD, their box coders, their anchors, and the `GeneralizedRCNNTransform` box
  resize. The RPN stage of Faster R-CNN is not reproduced: the caller passes proposals.
- **Approach 3 (mixed)**, below.

## Approaches considered

- **1. NumPy only, the C++ core only for NMS.** Least code. Rejected: the large cases (YOLO `(84, 8400)`, RetinaNet
  and FCOS with about 100k anchors × 91 classes) need transposes, full-size activation arrays and full sorts.
- **2. Everything in C++, one call per image.** Rejected: every rule of seven families (three box coders, anchors,
  per-level top-k, DETR) lands in C++ with its tests, while the small parts (DETR's 100–300 queries, a few thousand
  candidates after filtering) gain nothing.
- **3. Mixed (chosen).** C++ does the work that scales with the raw tensor: scanning scores in their native layout
  (activation, max or every class above the threshold, threshold, per-level top-k), NMS (the existing core plus the
  torchvision rule) and the `max_det` cut. NumPy does what runs on the filtered rows: box coders, anchors, clipping,
  `remove_small_boxes`, all of DETR, and coordinate mapping. The NumPy parts use float32 `+ - * /` and `sqrt` in the
  reference's operation order, so they can be bit-exact.

## References (pinned, run in tests only, never imported by the package, never copied)

| Family | Reference |
| --- | --- |
| YOLO (v8/11 layout, also `-seg` and `-pose` rows with extra columns) | Ultralytics 8.4.222 `ultralytics.utils.nms.non_max_suppression` |
| YOLO-OBB | same function, `rotated=True` (`batch_probiou` + `TorchNMS.fast_nms`) |
| End-to-end (YOLO26, YOLOv10, `(B, 300, 6)`) | same function, `end2end` branch |
| DETR (softmax, last class is no-object) | transformers 5.26.0 `DetrImageProcessor.post_process_object_detection` |
| Sigmoid top-k DETRs (RT-DETR, RT-DETRv2, D-FINE, Deformable DETR, Conditional DETR) | transformers 5.26.0 `RTDetrImageProcessor` (`use_focal_loss=True`), `DeformableDetrImageProcessor` and `ConditionalDetrImageProcessor` (`top_k=100`) |
| Faster R-CNN / Mask R-CNN box stage | torchvision 0.26.0 `RoIHeads.postprocess_detections`, `BoxCoder(weights=(10, 10, 5, 5))` |
| RetinaNet | `RetinaNet.postprocess_detections`, `BoxCoder((1, 1, 1, 1))`, `AnchorGenerator` |
| FCOS | `FCOS.postprocess_detections`, `BoxLinearCoder(normalize_by_size=True)`, `AnchorGenerator` |
| SSD / SSDlite | `SSD.postprocess_detections`, `BoxCoder((10, 10, 5, 5))`, `DefaultBoxGenerator` |
| Box resize back to the input image | `torchvision.models.detection.transform.resize_boxes` |
| NMS rule | torchvision `ops.nms` and `ops.batched_nms` (both branches: coordinate trick at ≤ 4,000 elements on CPU, per class above) |

Ultralytics is AGPL-3.0: read for behavior and run in tests; reimplement from the behavior, never copy.

## Goals

Section letters are used by the plan.

### A. Common result and input rules

1. Every decoder takes batched raw arrays (leading batch dimension `B`, as models emit them; one image is `x[None]`)
   and returns `list[DetectionResult]`, one per image. `DetectionResult` is a new frozen dataclass (`eq=False`, like the
   other results) in `_result.py`, exported as `fpp.DetectionResult` (not `Detections`, which would clash with
   `sv.Detections` in user code; agent's call):
   - `boxes` `(K, 4)` float32 xyxy (YOLO-OBB: `(K, 5)` xywhr, as Ultralytics returns; see C4),
   - `scores` `(K,)` float32,
   - `class_ids` `(K,)` int64,
   - `index` `(K,)` int64: the source row within its image (anchor, query, or the row of `proposals[i]` for Faster
     R-CNN) each detection came from, so callers can gather anything else they exported per row,
   - `extra` `(K, E)` float32 or `None`: the extra columns of the YOLO layout (32 mask coefficients for `-seg`,
     `nk * 3` keypoint values for `-pose`), row-aligned. `meta=` never touches `extra`: pose keypoints stay in the
     model-input frame until v0.14 adds keypoint mapping (documented; agent's call).
   Rows are in the reference's output order.
2. Inputs: NumPy arrays or anything `np.asarray` accepts (CPU torch tensors included; torch is never imported).
   float32 is zero-copy; float16 and float64 are converted to float32 with a debug-level log (the references compute
   in float32 on these models). NaN or inf in scores or boxes raises `ValueError`, as elsewhere in the package.
3. Parameter names follow the native API (`score_threshold`, `iou_threshold`, `class_agnostic`, `max_det`), not the
   reference names; each docstring lists the mapping (`conf_thres` → `score_threshold`, ...). Defaults equal the
   reference defaults (for example Ultralytics `conf_thres=0.25`, `iou_thres=0.5` (`PREDICT_IOU` in 8.4.222),
   `max_det=300`; torchvision builder defaults per model). Every new parameter is keyword-only after the arrays.
4. Coordinates: decoders return boxes in the coordinate frame of the reference function's output. An optional
   `meta=` (`ImageMeta` or `BatchMeta` from `fpp.Preprocessor`) maps boxes to the original image with
   `meta.to_original(clip=True)` after decoding. YOLO-OBB maps as Ultralytics' OBB predictor does
   (`scale_boxes(..., xywh=True)` on `x, y, w, h`: subtract the pad, divide by the per-axis gain, angle unchanged, no
   clip), through a private helper; `ImageMeta` gains no public xywhr method. The torchvision decoders also take `original_sizes=` that reproduces
   `resize_boxes` bit for bit (ratio `float32(new) / float32(orig)`, multiply); `meta=` and `original_sizes=` together
   raise `ValueError`. DETR decoders take `target_sizes=` as transformers does (boxes stay normalized without it).

### B. NMS rule `semantics="torchvision"` and `max_det`

1. `fpp.nms(..., semantics="torchvision")` reproduces `torchvision.ops.batched_nms` (class-aware) and `ops.nms`
   (`class_agnostic=True` or no class ids): IoU as torchvision's CPU kernel computes it (unclamped areas, `inter /
   (area_i + area_j - inter)` in the box dtype), suppress when IoU `>` threshold, order by score descending with
   torchvision's tie order (to be probed: the CPU kernel's sort stability). The class-aware path follows both
   branches of `batched_nms` exactly, including the coordinate-trick offset bits below the 4,000-element switch.
   Result rows are in torchvision's output order; `groups` as in the other semantics. HBB only; OBB raises
   `ValueError`. `masks=` with this semantics raises `ValueError`.
2. `fpp.nms(..., max_det=None)`: keep at most `max_det` rows after ordering (`None`, the default, keeps all; a
   positive int otherwise, `ValueError` for 0 or negative). Groups of cut rows are dropped with them.
3. The core gets a third `Semantics::Torchvision` value (or a separate entry point if that is simpler; builder's call),
   with C++ tests for the `>` rule and the tie order.

### C. Ultralytics decoders

1. `fpp.decode_yolo(prediction, *, score_threshold=0.25, iou_threshold=0.5, classes=None, class_agnostic=False,
   multi_label=False, max_det=300, num_classes=None, max_nms=30000, max_wh=7680, meta=None) -> list[DetectionResult]`.
   `prediction` is `(B, 4 + nc + E, A)`; `num_classes=None` means `nc = C - 4` (no extra columns), as Ultralytics'
   `nc=0`. Steps as the reference: candidate filter on the max class score `> score_threshold`, `xywh → xyxy`, best
   class or every class above the threshold (`multi_label`, only when `nc > 1`), `classes` filter, `max_nms` cut by
   score, the `class * max_wh` offset (0 when `class_agnostic`) applied to the boxes before NMS in float32, so the
   IoU bits match `torchvision.ops.nms` on the offset boxes, then the torchvision rule (B1) and `max_det`. Ultralytics'
   `max_time_img` time limit is not reproduced (results would depend on machine speed); the docstring says so.
2. `fpp.decode_end2end(prediction, *, score_threshold=0.25, classes=None, max_det=300, meta=None)` for `(B, N, 6 +
   E)`: rows with score `> score_threshold`, `classes` filter, first `max_det` in model order.
3. Hot path in C++: one scan over the channel-major `(C, A)` block per image that computes the per-anchor max and
   argmax (first maximal class on ties, to be probed against `torch.max`) or every class above the threshold, without
   transposing the tensor.
4. `fpp.decode_yolo(..., rotated=True)` for YOLO-OBB `(B, 4 + nc + 1, A)` (last channel the angle): boxes stay xywhr,
   the offset goes on `xy` only, and suppression is Ultralytics' `fast_nms` with `batch_probiou` (a box is dropped if
   any higher-scored box, suppressed or not, has probiou `>` threshold). probiou is new: implemented in NumPy in the
   reference's operation order, with no claim of bit-exactness for its `exp`/`sqrt`/`log` chain beyond the shared
   ambiguity rule (E2). `DetectionResult.boxes` is `(K, 5)`.

### D. transformers and torchvision decoders

1. `fpp.decode_detr(logits, boxes, *, score_threshold=0.5, target_sizes=None, meta=None)`: softmax over the last axis,
   drop the last (no-object) class, max and argmax, `cxcywh → xyxy`, scale by `target_sizes`, keep `score >
   threshold`.
2. `fpp.decode_detr_topk(logits, boxes, *, score_threshold=0.5, top_k=None, target_sizes=None, meta=None)`: sigmoid,
   top-k over the flattened `queries × classes` (`top_k=None` means the number of queries, RT-DETR's rule; Deformable
   DETR passes 100), label `index % C`, query `index // C`, gather, scale, keep `score > threshold`. torch's `topk`
   order on ties is probed and reproduced.
3. torchvision, all taking the head outputs of one batch and returning boxes in the model-input frame unless
   `original_sizes=` or `meta=` is given (A4):
   - `fpp.decode_faster_rcnn(class_logits, box_regression, proposals, image_sizes, *, score_threshold=0.05,
     iou_threshold=0.5, max_det=100, original_sizes=None, meta=None)`; `proposals` is a list of `(R_i, 4)` arrays,
     `class_logits` `(sum R_i, C)`, `box_regression` `(sum R_i, 4C)`.
   - `fpp.decode_retinanet(cls_logits, bbox_regression, anchors, level_sizes, image_sizes, *, score_threshold=0.05,
     iou_threshold=0.5, max_det=300, topk_candidates=1000, ...)`; `cls_logits` `(B, sum HWA, C)` and
     `bbox_regression` `(B, sum HWA, 4)` as the head emits them before the per-level split; `level_sizes` the number
     of anchors per level.
   - `fpp.decode_fcos(cls_logits, bbox_regression, bbox_ctrness, anchors, level_sizes, image_sizes, *,
     score_threshold=0.2, iou_threshold=0.6, max_det=100, topk_candidates=1000, ...)`; score `sqrt(sigmoid(cls) *
     sigmoid(ctr))`.
   - `fpp.decode_ssd(cls_logits, bbox_regression, default_boxes, image_sizes, *, score_threshold=0.01,
     iou_threshold=0.45, max_det=200, topk_candidates=400, ...)`. The defaults are the `SSD` class defaults used by
     `ssd300_vgg16`; `ssdlite320_mobilenet_v3_large` overrides them (`score_threshold=0.001`, `iou_threshold=0.55`,
     `max_det=300`, `topk_candidates=300`) and the docstring says so. No preset switch (agent's call).
   The defaults above are the torchvision 0.26.0 builder defaults; the builder checks each against the installed
   builders (`retinanet_resnet50_fpn`, `fcos_resnet50_fpn`, `ssd300_vgg16`, `ssdlite320_mobilenet_v3_large`,
   `fasterrcnn_resnet50_fpn`) and corrects the doc if one differs.
4. Anchors: `fpp.grid_anchors(image_size, feature_sizes, sizes, aspect_ratios) -> np.ndarray` equal to
   `AnchorGenerator` (cell anchors rounded, `stride = image_size // feature_size` on the padded batch size) and
   `fpp.ssd_default_boxes(image_size, feature_sizes, aspect_ratios, *, min_ratio, max_ratio, scales=None, steps=None,
   clip=True) -> np.ndarray` equal to `DefaultBoxGenerator`, both bit for bit. ONNX exports of the heads usually do
   not emit anchors, so users need these.
5. Hot path in C++ for RetinaNet and FCOS: per level, activation, threshold and top-k over `anchors × classes` in one
   scan without building the full activation array; the selected `(anchor, class)` pairs go back to NumPy for the box
   coder.

### E. Tests and benchmarks

1. Goldens run the references on raw tensors built in the test (random logits around the thresholds, box regressions
   that create overlapping clusters, real torchvision anchors), not on downloaded weights, so they run offline in the
   `golden-ml` CI job. Each family is covered at small and large sizes (YOLO `A = 8400` and `33600`, RetinaNet at
   800×1088, batch > 1 with differing image sizes for torchvision), every option of each decoder, and the empty cases
   (no candidate passes the threshold, zero proposals, an image with no anchors above the threshold in some levels).
2. Equality criterion, written into `docs/semantics.md`. Activations are not bit-exact and are not made so: torch
   2.11 CPU uses a vectorized `exp` and lane-wise sums whose bits depend on the instruction set (AVX2, AVX-512,
   NEON), and a probe measured up to 4 ulp for `sigmoid` and 9 ulp for a 92-class `softmax` against plain NumPy
   formulas. Copying torch's approximation is rejected (platform-specific, and still not equal across torch's own
   builds). The criterion:
   - Scores within `S` ulp of the reference after an activation, where `S` is the bound the builder measures on the
     golden inputs, rounded up, recorded in `semantics.md` and capped at 16 (if a family needs more, stop and report).
     Scores that are a pure selection (YOLO, end-to-end) are bit-exact.
   - Boxes bit-exact where the computation is `+ - * /` and `sqrt` (anchors, `xywh → xyxy`, DETR, the linear coder,
     resize); within 2 ulp where it goes through `exp` (the `BoxCoder` `dw`/`dh`, probiou).
   - `class_ids`, `index` and row order exact, except "ambiguous" detections: a reference score within 1e-6 of a
     threshold, a pairwise IoU within 1e-6 of the NMS threshold, or two candidates whose reference scores differ by
     less than `S` ulp where their order decides a top-k, `max_nms` or `max_det` cut or an NMS suppression. Ambiguous
     cases are counted and printed, not failures (tech rules); a golden whose inputs are mostly ambiguous fails, so
     the generators keep scores spread out.
3. `fpp.nms(semantics="torchvision")` gets its golden in `tests/python/golden/test_nms_torchvision.py` (extend the
   existing file; the tie case `[0, 0, 10, 10]` / `[0, 0, 10, 5]` at 0.5 must now keep both).
4. Benchmarks (`benchmarks/python/bench_decode.py`, results `benchmarks/results/v0.13/`): level 1 kernel, level 2 the
   decoder call vs the reference function on the same raw arrays (CPU torch), level 3 a real model per family where
   weights are available (Ultralytics VisDrone model from the spike, torchvision COCO weights, a transformers RT-DETR
   checkpoint on COCO val images), reported as speed by-product, no gate. GPU-resident reference numbers are labeled
   separately, with the device-to-host copy counted for FastPiPo.

### F. Documents and version

1. `docs/semantics.md`: a v0.13 section with every rule above and the probed tie orders; `docs/architecture.md`: the
   new C++ kernels; README: a decoding section with one example per family; CHANGELOG `## 0.13.0 - unreleased`.
2. Decision log rows (7 Dec 2026): v0.13/v0.14 split and the renumbered roadmap (release after v0.17); torchvision
   post-processing in scope; approach 3; the `DetectionResult` result and the batch rule; the activation criterion (E2); `semantics="torchvision"`;
   no `max_time_img`; YOLO-OBB through probiou.
3. Steering: `product.md` roadmap and scope lines, `structure.md` for new files. Version 0.13.0 in every place 0.12.0
   was bumped (CMakeLists, pyproject, `__init__`, module.cpp, `test_greedy_nmm_validation`, `tests/cmake/consumer`,
   `structure.md`).

## Non-goals

- Keypoint handling beyond carrying YOLO-pose values in `extra` (v0.14), Keypoint R-CNN heatmaps (v0.14).
- The RPN stage of Faster R-CNN, Mask R-CNN's mask head output (use `paste_masks`), YOLO-seg mask assembly (use
  `masks_from_prototypes` with `DetectionResult.extra`).
- Other model zoos (mmdetection, Detectron2, PaddleDetection, YOLOX/YOLOv5 layouts with an objectness column),
  OWL-ViT / Grounding DINO text-conditioned outputs, GPU kernels, running inference.
- Ultralytics' `max_time_img`, GPU-specific behavior of the references (XPU path, half-precision NMS).
- Speed claims or a speed gate.

## Anti-goals

- No torch, torchvision, transformers or Ultralytics import in the package; runtime dependency stays `numpy>=1.26`.
- No change to existing goldens or bit-exact results; `semantics=None` keeps today's resolution.
- No Python or nanobind in `include/` or `src/core/`; C++17; `-ffp-contract=off` / `/fp:precise` stay PUBLIC.
- No copied Ultralytics code.

## Left to the builder

- Module layout (suggested: `python/fastpipo/_decode_detect.py` for Ultralytics and DETR, `_decode_torchvision.py`,
  `_anchors.py`; C++ `include/fastpipo/decode/scores.hpp` and `src/core/scores.cpp`), function bodies, and how the
  C++ scan is split between kernels.
- The exact tie orders (torch `max`, `topk`, `sort`, torchvision NMS), found by probes and pinned by tests.
- Test file names and the benchmark sizes beyond E1 and E4.
