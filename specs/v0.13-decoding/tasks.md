# v0.13 Raw Detector Output Decoding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decoders that turn raw outputs of Ultralytics YOLO (HBB, OBB, end-to-end), transformers DETR-family and torchvision Faster R-CNN / RetinaNet / FCOS / SSD heads into `list[fpp.DetectionResult]` equal to the reference post-processing, plus `fpp.nms(semantics="torchvision", max_det=)`, as version 0.13.0 (unreleased).

**Architecture:** Approach 3 (mixed). C++ does the work that scales with the raw tensor: a channel-major score scan (YOLO), a per-level activation + threshold + top-k scan (RetinaNet, FCOS, sigmoid DETRs) and torchvision's greedy NMS kernel. NumPy does everything on filtered rows (box coders, anchors, clipping, DETR softmax, coordinate mapping) in the reference's float32 operation order. Python drives the per-image and per-level loops, as the references do.

**Tech Stack:** C++17, nanobind 3.1, NumPy ≥ 1.26, pytest, Catch2 v3; references Ultralytics 8.4.222, transformers 5.26.0, torchvision 0.26.0, torch 2.11 (all in `requirements-ml.txt`, golden-ml CI job and `/tmp/mlvenv`).

**Spec:** `.kiro/specs/v0.13-decoding/design.md` (section letters A–F refer to it).

## Global Constraints

- No golden or bit-exact value changes; `semantics=None` and `max_det=None` keep today's `fpp.nms` results. New parameters are keyword-only. If an existing value changes, stop and report.
- Runtime dependency stays `numpy>=1.26`. torch, torchvision, transformers and Ultralytics are test references only, never imported by the package; Ultralytics (AGPL-3.0) is never copied. No Python or nanobind headers in `include/` or `src/core/`. C++17 only. `-ffp-contract=off` and `/fp:precise` stay PUBLIC; no fast-math, no `/arch:AVX2`.
- Score tolerance `S` (design E2) is measured in Task 1, recorded in `docs/semantics.md` and capped at 16 ulp; a family that needs more: stop and report.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only. No `secret/`, weights, datasets, home paths or `semantic-review/` in commits. Goldens never download anything (`HF_HUB_OFFLINE=1`, `YOLO_OFFLINE=1` in CI): build references with `weights=None, weights_backbone=None` or call the post-processing functions directly.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests` (123 cases today); ASan `build/asan`; reference goldens in `/tmp/mlvenv` after `/tmp/ml_install.sh` (non-editable fastpipo). Full suite: `nohup python -m pytest -q -p no:cacheprovider tests/python > /tmp/full.log 2>&1 &` (about 18 min, 5809 passed / 10 skipped today). Write scripts to `/tmp/*.py` instead of heredocs with pipes.
- Lint before each commit that touches C++: `clang-format --dry-run --Werror` on changed files, `clang-tidy -p /tmp/b-tidy --quiet` on changed `src/` files; `python -m mypy` on every commit.
- Golden files use `pytest.importorskip` for torch / torchvision / transformers / ultralytics, as `test_decode_maps_golden.py` does.

## Review Focus

- Heavy score ties: INT8-quantized or saturated logits (many equal sigmoid values, e.g. 1.0) at a top-k, `max_nms` or `max_det` cut, where the result depends on torch's tie order (Tasks 1, 2, 6: `quantized` cases in each golden).
- A batch whose images differ: one image with zero candidates next to one with thousands, and torchvision images of different sizes where anchors come from the padded batch size but clipping uses each image's own size (Tasks 2, 6: `test_*_mixed_batch`).
- Boxes inverted by the regression (x2 < x1 after decoding): torchvision's NMS uses unclamped areas, so negative areas enter its IoU (Task 1: `test_tv_nms_inverted_boxes`).
- float16 or non-contiguous raw arrays (TensorRT half outputs, a transposed ONNX view): converted once with a debug log, same result as float32 contiguous (Tasks 2, 4: `test_*_input_policy`).
- `max_det=1`, `topk_candidates` larger than the candidate count, and `top_k` larger than `queries × classes` (Tasks 2, 4, 6: `test_*_limits`).

---

### Task 1: Probes, torchvision NMS rule and `max_det` (B)

**Files:**
- Create: `benchmarks/python/probe_decode.py`, `include/fastpipo/algorithms/tv_nms.hpp`, `tests/cpp/test_tv_nms.cpp`
- Modify: `src/core/merge.cpp` (or a new `src/core/tv_nms.cpp`, listed in CMake), `src/bindings/module.cpp`, `python/fastpipo/_api.py`, `python/fastpipo/_types.py`, `tests/cpp/CMakeLists.txt`, `tests/python/golden/test_nms_torchvision.py`, `tests/python/test_nms_cases.py` (or the existing NMS validation file), `docs/semantics.md`

**Interfaces:**
- Produces (C++): `template <typename T> std::vector<std::int64_t> tv_nms(const T* boxes, const T* scores, std::size_t n, double threshold);` in `namespace fastpipo`: torchvision's CPU kernel (stable descending sort as probed, areas `(x2 - x1) * (y2 - y1)` unclamped, `w = max(0, xx2 - xx1)`, IoU `inter / (area_i + area_j - inter)` in `T`, suppress when `double(iou) > threshold`), returns kept input indices in kernel order. Also returns, through an overload or out-parameter, the keeper that suppressed each row (for `groups`).
- Produces (bindings): `_core.tv_nms_f32(boxes, scores, threshold) -> (keep, suppressed_by)` and `_f64`, both int64 arrays (`suppressed_by[i] = -1` for keepers).
- Produces (Python): `_types.Semantics = Literal["sahi", "supervision", "torchvision"]`; `fpp.nms(..., semantics="torchvision", max_det: int | None = None)`; private `_api.tv_batched_nms(boxes, scores, class_ids, threshold) -> np.ndarray` (int64 keep in `batched_nms` order, both branches: coordinate trick with `offsets = class * (boxes.max() + 1)` in the box dtype when `boxes.size <= 4000`, per-class loop then `scores[keep].sort(descending=True)` order above) used by every decoder.
- Produces (tests): `S_SIGMOID`, `S_SOFTMAX` constants recorded in `docs/semantics.md` (measured here).

- [ ] **Step 1: Probes** in `probe_decode.py` (runs in `/tmp/mlvenv`), each printing a one-line verdict:
  - torchvision `ops.nms` CPU: tie order of equal scores (stable by input index or not), threshold compare `>` against a double threshold, inverted boxes.
  - `batched_nms`: the 4,000-element switch and the final `sort(descending=True)` tie order in the vanilla branch.
  - `torch.max(dim)` argmax on ties (first index?), `torch.topk` order on ties (by index?), `torch.argsort(descending=True)` (Ultralytics `max_nms` cut) stability, `torch.where` / `nonzero` order.
  - ulp distance of `1 / (1 + exp(-x))` (float32 NumPy and C++ `std::exp`) vs `torch.sigmoid`, and of a max-subtracted NumPy softmax vs `torch.softmax` over 92 and 81 classes, on 2M values in `[-12, 12]`. Set `S_SIGMOID` / `S_SOFTMAX` to the max rounded up to the next even number (cap 16).
  Record every verdict in `docs/semantics.md` (new section "v0.13 decoding rules").
- [ ] **Step 2: C++ tests** `test_tv_nms.cpp`: IoU exactly 0.5 keeps both (`[0,0,10,10]`, `[0,0,10,5]`), IoU above suppresses, equal scores follow the probed order, inverted boxes give the probed result, `suppressed_by` names the first keeper that suppressed the row, n = 0 and n = 1.
- [ ] **Step 3:** Run them: FAIL (no `tv_nms`).
- [ ] **Step 4: Implement** `tv_nms` and the bindings (GIL released).
- [ ] **Step 5:** C++ tests pass (also ASan).
- [ ] **Step 6: Python tests.** Extend `golden/test_nms_torchvision.py`: `fpp.nms(..., semantics="torchvision")` keep equals `ops.nms` / `batched_nms` exactly **in order** with no ambiguity removal, on the existing datasets and sizes plus 1,000 boxes (both `batched_nms` branches), plus `test_tv_nms_inverted_boxes`, plus the tie case now keeping `[0, 1]`; the existing SAHI-semantics assertions stay. Native tests: `semantics="torchvision"` with OBB or `masks=` raises `ValueError`; `metric="ios"` with it raises `ValueError` (torchvision has IoU only); `max_det` validation (`0`, `-1`, `True`, `1.5` raise; `None` keeps all); `max_det=k` equals the first `k` rows of the uncapped result in all three semantics, and `groups` drop the cut keepers.
- [ ] **Step 7:** Implement the Python side (`_SEMANTICS`, resolution, `groups` from `suppressed_by` with keepers first, `max_det` cut applied after the row order of each semantics), rebuild, tests pass, lint, mypy.
- [ ] **Step 8:** Commit `feat: torchvision NMS semantics and max_det for fpp.nms`.

### Task 2: `DetectionResult`, YOLO and end-to-end decoders (A, C1–C3)

**Files:**
- Create: `include/fastpipo/decode/scores.hpp`, `src/core/scores.cpp`, `python/fastpipo/_decode_detect.py`, `tests/cpp/test_scores.cpp`, `tests/python/test_decode_yolo.py`, `tests/python/golden/decode_compare.py`, `tests/python/golden/test_decode_yolo_golden.py`
- Modify: `CMakeLists.txt` (source list), `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp`, `python/fastpipo/_result.py`, `python/fastpipo/__init__.py` (`__all__`), `docs/semantics.md`

**Interfaces:**
- Consumes: `_core.tv_nms_f32` on the class-offset boxes (Ultralytics calls plain `ops.nms`, not `batched_nms`) and the probed tie orders, including `argsort(descending=True)` for the `max_nms` cut (Task 1).
- Produces (C++): in `scores.hpp`, `struct Candidates { std::vector<std::int64_t> anchor, cls; std::vector<float> score; };` and `Candidates scan_channel_major(const float* block, std::int64_t num_classes, std::int64_t num_anchors, float threshold, bool multi_label);` where `block` points at row 4 of a `(4 + nc + E, A)` image (row stride `A`). Best class: per anchor the probed argmax tie rule, kept when `score > threshold`, anchors ascending. Multi-label: every `(anchor, class)` with `score > threshold`, anchor-major then class ascending (`torch.where` order on `(n, nc)`).
- Produces (bindings): `_core.scan_channel_major(pred, threshold, num_classes, multi_label) -> (anchor, cls, score)` on one image's `(C, A)` float32 C-contiguous array.
- Produces (Python): in `_result.py`
  `@dataclass(frozen=True, eq=False) class DetectionResult: boxes: np.ndarray; scores: np.ndarray; class_ids: np.ndarray; index: np.ndarray; extra: np.ndarray | None = None`, exported as `fpp.DetectionResult`; in `_decode_detect.py` `decode_yolo(prediction, *, score_threshold=0.25, iou_threshold=0.5, classes=None, class_agnostic=False, multi_label=False, max_det=300, num_classes=None, max_nms=30000, max_wh=7680, rotated=False, meta=None) -> list[DetectionResult]` and `decode_end2end(prediction, *, score_threshold=0.25, classes=None, max_det=300, meta=None) -> list[DetectionResult]`, both exported from `fpp`; private `_prepare_raw(arr, name, ndim) -> np.ndarray` (float32 C-contiguous, debug log on copy, finite check) and `_map_boxes(results, meta) -> list[DetectionResult]` reused by later tasks. `rotated=True` raises `NotImplementedError("... Task 3")` until Task 3.
- Produces (tests): `decode_compare.compare(ours: DetectionResult, ref_boxes, ref_scores, ref_labels, ref_index, *, score_ulp: int, box_ulp: int, near: Callable[[int], bool]) -> int` returning the ambiguous count. Rule: rows are matched in order; a mismatch at position `p` is allowed only if `near(index)` is true for every row involved (the caller supplies `near`: the reference score within 1e-6 of a threshold, an IoU within 1e-6 of the NMS threshold with a keeper, or a score within `score_ulp` ulp of another candidate at a cut); the comparison then resynchronizes on the next row present on both sides. Fails if more than half of the rows are ambiguous.

- [ ] **Step 1: C++ tests** `test_scores.cpp`: best class with ties at the probed rule, threshold strictly greater, multi-label order, `E > 0` extra rows ignored, `A = 0`.
- [ ] **Step 2:** FAIL. **Step 3:** implement the scan (no transpose; one pass per class row keeping a running max per anchor is fine). **Step 4:** pass, ASan.
- [ ] **Step 5: Native tests** `test_decode_yolo.py`: shape validation (`(B, C, A)` with `C < 5` or `num_classes > C - 4` raise `ValueError`; 2-D input raises with a message pointing to `x[None]`); `test_yolo_input_policy` (float16 and a transposed-then-transposed-back non-contiguous view equal float32); NaN raises; empty image in a batch gives empty arrays with the right shapes and dtypes; `extra` carries the `E` columns row-aligned and is `None` when `E = 0`; `classes` filter; `test_yolo_limits` (`max_det=1`, `max_nms` smaller than the candidate count); `meta=` equals `meta.to_original(clip=True)` applied to the unmapped result; `decode_end2end` on `(B, N, 6)` and `(B, N, 6 + E)`.
- [ ] **Step 6: Goldens** `test_decode_yolo_golden.py` against `ultralytics.utils.nms.non_max_suppression(..., return_idxs=True)` with torchvision imported (the reference then uses `torchvision.ops.nms`): generated predictions with clustered boxes, `A` 8400 and 33600, `nc` 1 and 80, `E` 0 / 32 / 51, every option (`multi_label`, `agnostic`, `classes`, `max_det`, `max_nms`), a quantized case (logits rounded to 1/16) and `test_yolo_mixed_batch`; boxes, scores and `extra` bit-exact (pure selection and `xywh2xyxy`), labels and `index` exact via `decode_compare`. End-to-end against the `end2end=True` branch.
- [ ] **Step 7:** Implement, rebuild, tests pass in both environments, lint, mypy.
- [ ] **Step 8:** Commit `feat: DetectionResult and Ultralytics YOLO and end-to-end decoders`.

### Task 3: YOLO-OBB (C4)

**Files:**
- Modify: `python/fastpipo/_decode_detect.py`, `tests/python/test_decode_yolo.py`, `tests/python/golden/test_decode_yolo_golden.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `scan_channel_major`, `DetectionResult`, `_map_boxes` (Task 2).
- Produces: `decode_yolo(..., rotated=True)` for `(B, 4 + nc + 1, A)`; private `_probiou(a, b) -> np.ndarray` (float32, Ultralytics `batch_probiou` formula in its operation order, `eps=1e-7`) and `_fast_nms(boxes, scores, threshold) -> np.ndarray` (stable-as-probed descending order, upper triangle, a row is kept when no earlier row has probiou `> threshold`). `boxes` `(K, 5)` xywhr; `meta=` maps `x, y, w, h` as `scale_boxes(xywh=True)` (pad subtracted from x, y; divide by per-axis gain; no clip).

- [ ] **Step 1: Tests:** native (`rotated=True` with `meta`, angle untouched; `class_agnostic`; offset on `xy` only) and golden against `non_max_suppression(..., rotated=True)` and, for `meta`, Ultralytics `ops.scale_boxes(..., xywh=True)`; boxes bit-exact, kept set and order exact except ambiguous (probiou within 1e-6 of the threshold).
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** pass, mypy.
- [ ] **Step 5:** Commit `feat: YOLO-OBB decoding with probiou`.

### Task 4: DETR decoders (D1, D2)

**Files:**
- Create: `tests/python/test_decode_detr.py`, `tests/python/golden/test_decode_detr_golden.py`
- Modify: `include/fastpipo/decode/scores.hpp`, `src/core/scores.cpp`, `src/bindings/module.cpp`, `tests/cpp/test_scores.cpp`, `python/fastpipo/_decode_detect.py`, `python/fastpipo/__init__.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `_prepare_raw`, `_map_boxes`, `DetectionResult` (Task 2).
- Produces (C++): `enum class Activation : std::int32_t { Identity = 0, Sigmoid = 1, SqrtSigmoidProduct = 2 };` and `struct TopK { std::vector<std::int64_t> flat; std::vector<float> score; };` with `TopK scan_topk(const float* logits, const float* aux, std::int64_t rows, std::int64_t cols, Activation act, bool has_threshold, float threshold, std::int64_t k);` in `scores.hpp`: activation per element (`1.0f / (1.0f + std::exp(-x))`; `SqrtSigmoidProduct` uses `aux[row]`, the centerness logit), optional `score > threshold` filter, then the `k` largest in torch `topk` order as probed; `flat = row * cols + col`.
- Produces (bindings): `_core.scan_topk(logits, aux_or_none, activation, threshold_or_none, k) -> (flat, score)`.
- Produces (Python): `decode_detr(logits, boxes, *, score_threshold=0.5, target_sizes=None, meta=None)` and `decode_detr_topk(logits, boxes, *, score_threshold=0.5, top_k=None, target_sizes=None, meta=None)`, both `-> list[DetectionResult]`, exported. `target_sizes` is a `(B, 2)` array-like of `(h, w)`; `scale = [w, h, w, h]` in float32 multiplied after `cxcywh → xyxy` (`cx - 0.5 * w`, ...). `index` is the query. `meta=` requires `target_sizes` (normalized boxes cannot be mapped) or raises `ValueError`.

- [ ] **Step 1: C++ tests** for `scan_topk`: each activation, ties in probed order, `k` larger than the filtered count, no threshold.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** pass, ASan.
- [ ] **Step 5: Tests:** native (shapes `(B, Q, C)` / `(B, Q, 4)` mismatch raises, `test_detr_limits` with `top_k > Q * C`, `test_detr_input_policy`, empty result, `meta` without `target_sizes` raises) and goldens against `DetrImageProcessor`, `RTDetrImageProcessor` (`use_focal_loss=True`), `DeformableDetrImageProcessor` (`top_k=100`) and `ConditionalDetrImageProcessor` `post_process_object_detection` with `SimpleNamespace(logits=..., pred_boxes=...)`, with and without `target_sizes` (list and tensor forms), Q 100 / 300, C 92 / 80, a quantized case; boxes bit-exact, scores within `S_SOFTMAX` / `S_SIGMOID`, order and labels via `decode_compare`.
- [ ] **Step 6:** Implement (softmax in NumPy max-subtracted float32; sigmoid top-k through `scan_topk`), tests pass, lint, mypy.
- [ ] **Step 7:** Commit `feat: DETR and sigmoid top-k DETR decoders`.

### Task 5: Anchors (D4)

**Files:**
- Create: `python/fastpipo/_anchors.py`, `tests/python/test_anchors.py`, `tests/python/golden/test_anchors_golden.py`
- Modify: `python/fastpipo/__init__.py`, `docs/semantics.md`

**Interfaces:**
- Produces: `grid_anchors(image_size, feature_sizes, sizes, aspect_ratios) -> np.ndarray` (float32 `(sum H*W*A, 4)`, level-major then cell then anchor, as `AnchorGenerator` concatenates) and `ssd_default_boxes(image_size, feature_sizes, aspect_ratios, *, min_ratio=0.15, max_ratio=0.9, scales=None, steps=None, clip=True) -> np.ndarray` (float32 xyxy in pixels, as `DefaultBoxGenerator` returns per image), both exported. `image_size` is the padded batch `(h, w)`; `sizes` / `aspect_ratios` are per-level tuples as torchvision takes them. Private presets `_TV_ANCHORS = {"retinanet_resnet50_fpn": ..., "fcos_resnet50_fpn": ..., "ssd300_vgg16": ..., "ssdlite320_mobilenet_v3_large": ...}` copied from the installed builders' arguments, used by tests and the README.

- [ ] **Step 1: Tests:** goldens bit-exact (`np.array_equal`) against `AnchorGenerator(...)(ImageList, feature_maps)` and `DefaultBoxGenerator` for each preset at 800×1088, 512×640, 300×300, 320×320 and a non-divisible size (stride by floor division); native validation (length mismatch between `sizes` and `feature_sizes` raises).
- [ ] **Step 2:** FAIL. **Step 3:** implement in NumPy with torch's operation order (`sqrt`, `1 / h_ratios`, `/ 2`, `round` half to even). **Step 4:** pass, mypy.
- [ ] **Step 5:** Commit `feat: torchvision-compatible anchor and default box generators`.

### Task 6: torchvision decoders (D3, D5)

**Files:**
- Create: `python/fastpipo/_decode_torchvision.py`, `tests/python/test_decode_torchvision.py`, `tests/python/golden/test_decode_torchvision_golden.py`
- Modify: `python/fastpipo/__init__.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `tv_batched_nms` (Task 1), `scan_topk` (Task 4), `grid_anchors` / `ssd_default_boxes` (Task 5), `_prepare_raw`, `_map_boxes`, `DetectionResult` (Task 2).
- Produces: `decode_faster_rcnn`, `decode_retinanet`, `decode_fcos`, `decode_ssd` with the signatures and defaults of design D3 (`...` there means `original_sizes=None, meta=None`), all `-> list[DetectionResult]`, exported. `image_sizes` is a length-B sequence of `(h, w)` after the model's resize (torchvision `image_sizes`); `original_sizes` the same for the originals, applying `resize_boxes`. Private `_box_decode(rel, anchors, weights, clip=math.log(1000.0 / 16))` (`BoxCoder.decode_single` order), `_linear_decode(rel, anchors)` (`BoxLinearCoder`, `normalize_by_size=True`), `_clip(boxes, size)`, `_remove_small(boxes, 1e-2)`. `index`: anchor row within the image for RetinaNet / FCOS / SSD, the row of `proposals[i]` for Faster R-CNN. `anchors`: one `(sum HWA, 4)` array shared by the batch or a length-B list.

- [ ] **Step 1: Tests:** goldens against `postprocess_detections` of models built with `weights=None, weights_backbone=None` (no download), fed generated head outputs and the reference's own anchors, then `GeneralizedRCNNTransform.postprocess` for `original_sizes`: each family at its default sizes, every threshold option, a quantized case, `test_tv_mixed_batch` (two image sizes in one padded batch, one image with no candidates), Faster R-CNN with 0 and 1,000 proposals. Criterion: `decode_compare` with box ulp 2 (`exp` in `BoxCoder`) and 0 for FCOS's linear coder, scores within `S_SIGMOID` (RetinaNet, FCOS: the `sqrt` adds at most 1 ulp, measured and recorded) or `S_SOFTMAX` (Faster R-CNN, SSD). Native: shape validation per family, `test_tv_limits` (`topk_candidates` above the candidate count, `max_det=1`), `meta` and `original_sizes` together raise.
- [ ] **Step 2:** FAIL. **Step 3:** implement: per image and per level as the reference loops; RetinaNet and FCOS call `scan_topk` per level (threshold, then `min(topk_candidates, count)`); SSD softmax in NumPy then per class threshold and top-k through `scan_topk(Activation::Identity)`; Faster R-CNN softmax in NumPy, background column dropped, threshold, `_remove_small`, `tv_batched_nms`, `max_det`. **Step 4:** pass in `/tmp/mlvenv`, mypy.
- [ ] **Step 5:** Commit `feat: torchvision Faster R-CNN, RetinaNet, FCOS and SSD decoders`.

### Task 7: Benchmarks, documents and version (E4, F)

**Files:**
- Create: `benchmarks/python/bench_decode.py`, `benchmarks/python/summarize_v0_13.py`, `benchmarks/results/v0.13/` (JSON + README.md)
- Modify: `README.md`, `CHANGELOG.md`, `docs/semantics.md`, `docs/architecture.md`, `docs/decisions.md` (only new rows, for anything decided during the build), `.kiro/steering/product.md`, `.kiro/steering/structure.md`, version files (`CMakeLists.txt`, `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`, `tests/python/test_greedy_nmm_validation.py`, `tests/cmake/consumer`)

- [ ] **Step 1: Benchmarks** in `/tmp/mlvenv`: level 1 the C++ scans, level 2 each decoder vs its reference function on the same captured raw arrays (CPU torch, threads stated), level 3 one real model per family where weights are present locally (the spike's VisDrone YOLO on VisDrone images; torchvision COCO weights and a transformers RT-DETR checkpoint on COCO val images, downloaded outside the repo); median and p95, machine specs, versions. GPU-resident reference numbers labeled separately, FastPiPo including the device-to-host copy. No gate; the README says speed is a by-product.
- [ ] **Step 2: Documents:** `semantics.md` v0.13 section complete (probed orders, `S` values, every reference step), `architecture.md` (the new kernels and where each rule lives), README decoding section (one example per family, the parameter-name mapping, the `extra` / keypoints note, supervision hand-off with `sv.Detections(xyxy=..., confidence=..., class_id=...)`), CHANGELOG `## 0.13.0 - unreleased`, steering (product v0.13 status, structure new files), version 0.13.0 everywhere listed above.
- [ ] **Step 3:** Full suite in both environments, C++ suite and ASan, `-Werror` build, lint, mypy: all green.
- [ ] **Step 4:** Commit `docs: v0.13 documents, benchmarks and version 0.13.0`.

### Task 8: CI round (developer push)

- [ ] **Step 1:** After the final review, the developer pushes and sends the CI logs (zips in `secret/CI/`, extracted to `/tmp`). Fix one commit per cause until every job is green; never push.
