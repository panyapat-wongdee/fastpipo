# v0.14 Keypoints and Pose Post-processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** OKS NMS and soft OKS NMS equal to mmpose 1.3.2, keypoints carried through `nms` / `greedy_nmm` / `soft_nms` / `merge_tiles` (with `metric="oks"` for NMS and soft-NMS), YOLO-pose and end-to-end pose keypoint decoding with `meta=` mapping, Keypoint R-CNN heatmap decoding, and a `sv.KeyPoints` adapter, as version 0.14.0 (unreleased).

**Architecture:** Approach 1 of the design. A separate C++ kernel (`oks_nms.hpp/.cpp`) runs mmpose's O(N²) loops in mmpose's order; a second kernel (`heatmaps.hpp/.cpp`) fuses torchvision's bicubic upsampling with the argmax per ROI. Everything else (row selection of keypoints, tile shifting, decoder reshapes, coordinate mapping, adapters) is NumPy in `python/fastpipo/_keypoints.py` and the existing modules. The existing merge driver is not touched.

**Tech Stack:** C++17, nanobind 3.1, NumPy ≥ 1.26, pytest, Catch2 v3; references mmpose 1.3.2 `nms.py` (loaded from the pinned wheel), Ultralytics 8.4.222, torchvision 0.26.0 / torch 2.11, supervision 0.32.3.

**Spec:** `.kiro/specs/v0.14-keypoints/design.md` (section letters A–G refer to it).

## Global Constraints

- No golden or bit-exact value changes. Every new parameter is keyword-only and its default keeps today's behavior. If an existing value changes, stop and report.
- Runtime dependency stays `numpy>=1.26`. mmpose, torch, torchvision, transformers, Ultralytics are test references only, never imported by the package; Ultralytics (AGPL-3.0) is never copied; mmpose (Apache-2.0) is read and run, not copied.
- No Python or nanobind headers in `include/` or `src/core/`. C++17 only. `-ffp-contract=off` and `/fp:precise` stay PUBLIC. New kernels are explicitly instantiated in their own `src/core/*.cpp` (nanobind builds `module.cpp` with `-Os`).
- Ulp bounds (soft OKS scores, heatmap scores if not bit-exact) are measured by probes, recorded in `docs/semantics.md`, capped at 16; a case that needs more: stop and report.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only. No `secret/`, weights, datasets, home paths or `semantic-review/` in commits. Goldens never download anything.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests` (142 cases today); ASan `build/asan`; torch goldens in `/tmp/mlvenv` after `bash /tmp/ml_install.sh`; mmpose wheel at `/tmp/mmpose_dl/mmpose-1.3.2-py2.py3-none-any.whl` (sha256 `70a77b4e5fc96a9295012ab0505b975f192b22372b2f59e3110200c1462576b6`), passed to tests with `FASTPIPO_MMPOSE_WHEEL`. Full suite `/tmp/run_full.sh` (both environments, about 36 min; 6135 passed in each today). Write scripts to `/tmp/*.py` instead of heredocs with pipes.
- Lint before each commit that touches C++: `clang-format --dry-run --Werror` on changed files, `clang-tidy -p /tmp/b-tidy --quiet` on changed `src/` files; `python -m mypy` and `tests/python/test_typing.py` on every commit (every public function annotated).

## Review Focus

- mmpose's usual input mix: float32 keypoints with float64 scores and areas (Python floats from `CocoMetric`), and float32 areas, whose promotion differs between NumPy 1.26 and 2.x (`np.spacing(1)` is a strong float64 scalar under NEP 50 only). Expected: equal to mmpose under the running NumPy (Task 1: `test_oks_dtype_mix` golden, run in the spike env and `/tmp/v126`).
- Degenerate instances: every keypoint at one point (fallback area 0, the `eps` term alone), identical instances (OKS 1), and `visibility_threshold` that leaves no counted pair (OKS 0, both kept). Expected: mmpose's values, no division warning (Task 1: `test_oks_degenerate`).
- `merge_tiles` with SAHI semantics drops rows (clamp and `x1 < x2` filter): keypoints must stay aligned with the surviving rows (Task 3: `test_merge_tiles_keypoints_sahi_drop`).
- Tiny or inverted Keypoint R-CNN boxes (width below 1, x2 < x1 from a bad regression): torchvision clamps width and height to at least 1 before `ceil` (Task 5: `test_heatmaps_tiny_roi`).
- Keypoints outside the image after `meta=` mapping (a YOLO-pose joint predicted in the letterbox pad): clipped as `clip_coords` does, confidence untouched (Task 4: `test_pose_meta_clip`).

---

### Task 1: Probes, OKS kernel and `fpp.oks_nms` (B1, B3, B4, F1)

**Files:**
- Create: `benchmarks/python/probe_keypoints.py`, `include/fastpipo/algorithms/oks_nms.hpp`, `src/core/oks_nms.cpp`, `tests/cpp/test_oks_nms.cpp`, `python/fastpipo/_keypoints.py`, `tests/python/test_oks_nms.py`, `tests/python/golden/mmpose_reference.py`, `tests/python/golden/test_oks_nms_golden.py`, `requirements-mmpose.txt`
- Modify: `CMakeLists.txt` (sources), `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp`, `python/fastpipo/_result.py`, `python/fastpipo/__init__.py`, `.github/workflows/ci.yml`, `docs/semantics.md`

**Interfaces:**
- Produces (C++), `namespace fastpipo`:
  `struct OksParams { const double* vars; std::size_t k; std::size_t d; bool use_visibility; double visibility_threshold; bool area_f32; };`
  `template <typename T> double oks(const T* g, const T* x, double area_g, double area_x, const OksParams& p);` (the float32-stored value returned widened);
  `template <typename T> std::vector<std::int64_t> oks_nms(const T* kpts, const std::int64_t* order, const double* areas, std::size_t n, double threshold, const OksParams& p, std::vector<std::int64_t>* suppressed_by);`
  `order` is the processing order computed in Python (Task 1 probe pins the tie rule); `area_f32` makes the area sum and halving round to float as NumPy does on float32 areas. Explicit instantiations for `float` and `double`.
- Produces (bindings): `_core.oks_nms_f32/f64(kpts, order, areas, vars, threshold, visibility_threshold_or_none, area_f32) -> (keep, suppressed_by)`, GIL released.
- Produces (Python): `_result.MergeResult.keypoints: np.ndarray | None = None` (new last field; `_reordered` carries it); in `_keypoints.py` `_COCO_SIGMAS` (float64 `(17,)`), `_prepare_keypoints(arr, name) -> np.ndarray` (A1/A2 policy), `_extent_boxes(kpts) -> np.ndarray`, `_fallback_areas(kpts) -> np.ndarray` (float64 `(max x - min x) * (max y - min y)`), and
  `oks_nms(keypoints, scores, *, threshold=0.9, areas=None, sigmas=None, visibility_threshold=None) -> MergeResult`, exported as `fpp.oks_nms`. `groups` from `suppressed_by`, keepers first, as `fpp.nms` builds them; `scores` / `areas` keep float32 or float64 (others become float64); `result.scores` in the scores dtype, `result.class_ids` None.
- Produces (tests): `mmpose_reference.load() -> types.ModuleType` (reads `nms.py` from the wheel at `FASTPIPO_MMPOSE_WHEEL`, injects stub modules `mmpose.structures.bbox` with a dummy `bbox_overlaps` and, when torch is absent, a stub `torch` with `Tensor`; on a missing wheel `pytest.skip("could not import 'mmpose': set FASTPIPO_MMPOSE_WHEEL to the mmpose 1.3.2 wheel")`, so the conftest's required-reference rule applies); `to_kpts_db(kpts, scores, areas) -> list[dict]`.

- [ ] **Step 1: Probes** in `probe_keypoints.py`, each a one-line verdict, recorded in `docs/semantics.md` (new section "v0.14 keypoint rules"):
  - mmpose `oks_nms` tie order on equal scores at N = 10, 16, 17, 100, 5,000 on this machine (`argsort()[::-1]`: descending index while NumPy's sort is stable, unspecified otherwise). Pin: ties processed in descending input index; larger tied sets are ambiguous in goldens.
  - Whether `std::exp` in double vs NumPy's float64 `exp` ever changes the float32-stored OKS on 10M random pairs (count and worst case near a threshold).
  - The float32-areas promotion under NumPy 2.x and 1.26 (`/tmp/v126`): which dtype the denominator has. Pin `area_f32` per running NumPy (`np.lib.NumpyVersion(np.__version__) >= "2.0.0"` decides).
  - NumPy `pairwise_sum` order for float64 at K = 7, 8, 9, 17, 133, 200 (compare a C++ reimplementation bit for bit).
- [ ] **Step 2: C++ tests** `test_oks_nms.cpp`: `oks` equals hand values for K = 1 and 17 with COCO sigmas; float32 storage (a value that rounds differently in float32 and double compares with `<=` on the float32 value); `eps` term with zero areas; visibility filter (both third columns `>` threshold, count 0 gives 0); pairwise sum at K = 7, 8, 17, 133 equals the probe's reference sums; `oks_nms` keeps `<=` threshold rows in the queue, `suppressed_by` names the keeper; n = 0 and 1.
- [ ] **Step 3:** Run: FAIL (no header). **Step 4:** implement header, `src/core/oks_nms.cpp`, bindings. **Step 5:** pass, also ASan.
- [ ] **Step 6: Python tests.** Native `test_oks_nms.py`: validation (`keypoints` not 3-D, `K = 0`, `D` not 2 or 3, NaN, `scores` / `areas` length mismatch, `sigmas=None` with `K != 17`, non-positive sigmas, `visibility_threshold` with `D = 2`, bool `threshold` → `TypeError`), N = 0 gives empty arrays with right dtypes, `areas=None` equals passing `_fallback_areas`, `result.keypoints` is `keypoints[keep]`, `result.boxes` the extent boxes, `test_oks_degenerate`. Golden `test_oks_nms_golden.py`: jittered skeleton clusters (OKS spread around 0.5, 0.7, 0.9), N 50 / 500 / 2,000, K 17 and 133 (sigmas random positive for 133), with and without `visibility_threshold`, `test_oks_dtype_mix` (float32 / float64 keypoints × scores × areas); `keep` equal in order except ambiguous instances (an OKS with any queue member within 1e-6 of the threshold, or a score tie), counted and printed, at most 10 % ambiguous.
- [ ] **Step 7:** Implement `_keypoints.py`, export, `requirements-mmpose.txt` (`mmpose==1.3.2 --hash=sha256:70a77b4e5fc96a9295012ab0505b975f192b22372b2f59e3110200c1462576b6`), and in `ci.yml` every job that runs `tests/python`: `python -m pip download --no-deps --require-hashes -r requirements-mmpose.txt -d "$RUNNER_TEMP/mmpose"`, `FASTPIPO_MMPOSE_WHEEL` set to the file, `mmpose` added to the top-level `FASTPIPO_REQUIRE_REFERENCES`. Rebuild, tests pass in the spike env and `/tmp/v126`, lint, mypy.
- [ ] **Step 8:** Commit `feat: OKS NMS equal to mmpose 1.3.2`.

### Task 2: `fpp.soft_oks_nms` (B2)

**Files:**
- Modify: `include/fastpipo/algorithms/oks_nms.hpp`, `src/core/oks_nms.cpp`, `tests/cpp/test_oks_nms.cpp`, `src/bindings/module.cpp`, `python/fastpipo/_keypoints.py`, `python/fastpipo/_result.py`, `python/fastpipo/__init__.py`, `tests/python/test_oks_nms.py`, `tests/python/golden/test_oks_nms_golden.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `OksParams`, `oks<T>` (Task 1).
- Produces (C++): `template <typename T> std::vector<std::int64_t> soft_oks_nms(const T* kpts, const double* scores, bool score_f32, const double* areas, std::size_t n, double sigma, std::int64_t max_det, const OksParams& p, std::vector<double>* kept_scores);` mmpose's loop: take the head of the current order, compute OKS against the rest (float32-stored), rescore `score * exp(-oks² / sigma)` with the `exp` taken in float32 (`std::exp(float)`) and the product rounded to float when `score_f32`, re-sort descending with the Task 1 tie rule over the current positions, stop at `max_det` (`-1` = all). The initial order is passed sorted by Python, as in Task 1.
- Produces (bindings): `_core.soft_oks_nms_f32/f64(kpts, order, scores, score_f32, areas, vars, sigma, max_det, visibility_threshold_or_none, area_f32) -> (keep, kept_scores)`.
- Produces (Python): `_result.SoftNmsResult.keypoints: np.ndarray | None = None` (new last field); `soft_oks_nms(keypoints, scores, *, sigma=0.9, max_det=20, areas=None, sigmas=None, visibility_threshold=None) -> SoftNmsResult`, exported. `result.scores` are the rescored values at keep time in the scores dtype; `max_det=None` keeps all; `max_det` 0, negative, bool or non-integer raise.

- [ ] **Step 1: Probe** (append to `probe_keypoints.py`): ulp distance between NumPy's float32 `exp` and `std::exp(float)` on 10M values in `[-1/sigma, 0]`; record the bound `S_SOFT_OKS` in `semantics.md` (rounded up to even, cap 16).
- [ ] **Step 2: C++ tests:** one step's rescore against a hand value; re-sort after rescoring moves a lower-ranked instance up; `max_det` stops the loop; `score_f32` rounding; n = 0.
- [ ] **Step 3:** FAIL. **Step 4:** implement. **Step 5:** pass, ASan.
- [ ] **Step 6: Python tests.** Native: validation as Task 1 plus `max_det` / `sigma` rules, `result.keypoints` rows, `max_det=None`. Golden against `soft_oks_nms` on Task 1's generators and `test_oks_dtype_mix`, `max_dets` 20 and the instance count: `keep` equal in order except ambiguous (Task 1 rule, plus two rescored scores within `S_SOFT_OKS` ulp at a re-sort); kept scores within `S_SOFT_OKS` ulp of mmpose's rescored values (taken by instrumenting the loaded module's `_rescore` in the test).
- [ ] **Step 7:** Implement, rebuild, tests pass (spike env and `/tmp/v126`), lint, mypy.
- [ ] **Step 8:** Commit `feat: soft OKS NMS equal to mmpose 1.3.2`.

### Task 3: Keypoints on `nms` / `greedy_nmm` / `soft_nms` / `merge_tiles`, and point mapping (A3, C)

**Files:**
- Create: `tests/python/test_keypoints_carry.py`, `tests/python/test_merge_tiles_keypoints.py`
- Modify: `python/fastpipo/_api.py`, `python/fastpipo/_soft_nms.py`, `python/fastpipo/_tiles.py`, `python/fastpipo/_meta.py`, `python/fastpipo/_keypoints.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `_prepare_keypoints`, `oks_nms`, `soft_oks_nms`, `MergeResult.keypoints`, `SoftNmsResult.keypoints` (Tasks 1–2).
- Produces: `keypoints: npt.ArrayLike | None = None` (keyword-only, last) on `fpp.nms`, `fpp.greedy_nmm`, `fpp.soft_nms`; the result's `keypoints` is `keypoints[result.keep]` (greedy NMM: the keeper's row). Length mismatch with boxes raises `ValueError`. Any semantics and box shape.
- Produces: `merge_tiles(..., keypoints=None, sigmas=None, visibility_threshold=None)` (keyword-only, appended after `masks`; all overloads and the docstring updated). `keypoints` `(N, K, D)` row-aligned with `boxes`, shifted by the row's tile offset (float64 add, cast back to the keypoint dtype) for methods `nms`, `greedy_nmm`, `nmm`, `soft_nms`; `method="wbf"` with `keypoints=` raises `ValueError` (a fused box has no single source row; builder's narrowing of design C3, logged in Task 7). `metric="oks"` (methods `nms` and `soft_nms` only) calls `oks_nms(threshold=threshold or 0.9)` or `soft_oks_nms(sigma=sigma or 0.9, max_det=None)` with `areas` from the tile-frame boxes in float64, returns `MergeResult` / `SoftNmsResult` with `boxes` the shifted boxes of the result rows and `class_ids` the input's (or None). Raises `ValueError` for `metric="oks"` with another method, without `keypoints`, with `masks=`, with oriented boxes, with class ids and `class_agnostic=False`, or with an explicit `semantics`. `sigmas` / `visibility_threshold` without `metric="oks"` raise `TypeError` (the existing "parameter the method does not use" rule).
- Produces: `ImageMeta.points_to_original(points, *, clip=False) -> np.ndarray`, `ImageMeta.points_to_input(points) -> np.ndarray`, and `BatchMeta.points_to_original(points, *, image_index=None, clip=False)` / `points_to_input(points, *, image_index=None)` with the batch's existing `image_index` rule; `(..., D >= 2)` arrays, only the first two columns mapped (same offsets and float arithmetic as `to_original`), the rest copied; `clip` clamps x to `[0, w]`, y to `[0, h]` of `orig_shape`.

- [ ] **Step 1: Tests** `test_keypoints_carry.py`: for `nms` (all three semantics), `greedy_nmm` (sahi, supervision), `soft_nms`, OBB `nms`: `result.keypoints` equals `keypoints[result.keep]` and the box results equal the call without `keypoints=`; mismatch raises; `points_to_original` / `points_to_input` round trip and equal `to_original` on the four corners of boxes built from the points, `clip=True`, `D = 2` and `3`, the batch form. `test_merge_tiles_keypoints.py`: shift per method (including `nmm`), `wbf` raises, `test_merge_tiles_keypoints_sahi_drop`, `metric="oks"` equals `oks_nms` / `soft_oks_nms` on manually shifted keypoints with box areas, every raise listed above, a `Tiles` input.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** pass; full `tests/python/golden/test_merge_tiles_*.py` and `test_nms_*.py` unchanged; mypy, `test_typing`.
- [ ] **Step 5:** Commit `feat: carry keypoints through nms, greedy_nmm, soft_nms and merge_tiles; OKS in merge_tiles`.

### Task 4: YOLO-pose and end-to-end pose keypoints (D1)

**Files:**
- Modify: `python/fastpipo/_decode_detect.py`, `python/fastpipo/_result.py`, `tests/python/test_decode_yolo.py`, `tests/python/golden/test_decode_yolo_golden.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `points_to_original` (Task 3), `_map_boxes`, `DetectionResult` (v0.13).
- Produces: `DetectionResult.keypoints: np.ndarray | None = None` and `DetectionResult.keypoint_scores: np.ndarray | None = None` (new last fields; docstring updated, the "keypoints stay in the model frame" sentence replaced). `decode_yolo(..., keypoint_shape: tuple[int, int] | None = None)` and `decode_end2end(..., keypoint_shape=None)`: the last `K * D` extra columns become `keypoints` `(n, K, D)` float32, `extra` keeps the columns before them or `None`; with `meta=`, keypoints go through `points_to_original(clip=True)` (BatchMeta per image). Rejected with `rotated=True` (`ValueError`), `K * D > E`, `D not in (2, 3)`, non-positive `K`.

- [ ] **Step 1: Tests.** Native: reshape and split for `E = 51` (pose only) and `E = 32 + 51`, `keypoint_shape=None` unchanged, every raise, `test_pose_meta_clip`, batch meta. Golden (`/tmp/mlvenv`): raw pose predictions through `non_max_suppression` then `pred[:, 6:].view(n, K, D)` and `ops.scale_coords(img_shape, kpts, orig_shape, ratio_pad=...)` with the ratio and pad of a `Letterbox` preset `ImageMeta`; keypoints bit-exact (selection + the same float32 subtraction and division; if a bit differs, find the operation order before loosening). End-to-end: the `end2end=True` branch on `(B, 300, 6 + 51)`.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** pass in both environments, mypy, `test_typing`.
- [ ] **Step 5:** Commit `feat: YOLO-pose and end-to-end pose keypoints with meta mapping`.

### Task 5: Keypoint R-CNN heatmaps (D2)

**Files:**
- Create: `include/fastpipo/decode/heatmaps.hpp`, `src/core/heatmaps.cpp`, `tests/cpp/test_heatmaps.cpp`, `tests/python/test_decode_keypoint_rcnn.py`, `tests/python/golden/test_decode_keypoint_rcnn_golden.py`
- Modify: `CMakeLists.txt`, `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp`, `python/fastpipo/_decode_torchvision.py`, `python/fastpipo/__init__.py`, `benchmarks/python/probe_keypoints.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `decode_faster_rcnn` results, its `_resize_boxes` helper and `meta` mapping (v0.13), `points_to_original` (Task 3), `DetectionResult.keypoints` / `keypoint_scores` (Task 4).
- Produces (C++): `void heatmap_argmax(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w, std::int64_t out_h, std::int64_t out_w, std::int64_t* pos, float* value);` per ROI: bicubic upsample `(nk, h, w) → (nk, out_h, out_w)` as torch's CPU `upsample_bicubic2d` with `align_corners=False` (source `scale = in / out` in the probed precision, A = -0.75, indices clamped to the border), argmax over each flattened map (probed tie rule), writes the flat position and the upsampled value; no full map kept beyond one row buffer.
- Produces (bindings): `_core.heatmap_argmax(maps_roi, out_h, out_w) -> (pos, value)`, GIL released.
- Produces (Python): `decode_keypoint_rcnn(keypoint_logits, detections, image_sizes, *, original_sizes=None, meta=None) -> list[DetectionResult]`, exported. Per ROI as `heatmaps_to_keypoints` (float32: `widths = max(x2 - x1, 1)`, `ceil`, `width_correction = widths / ceil`, `x = (x_int + 0.5) * width_correction + x1`), `keypoints` `(K_i, nk, 3)` float32 with third column 1, `keypoint_scores` `(K_i, nk)`; `original_sizes` maps boxes with `_resize_boxes` and keypoints as `resize_keypoints` (x times `float32(new_w) / float32(orig_w)`, y likewise); `meta` maps boxes and keypoints; both raise. `sum(len(d.boxes)) != len(keypoint_logits)`, a `detections` entry with OBB boxes, or `len(image_sizes) != len(detections)` raise `ValueError`.

- [ ] **Step 1: Probes** (append to `probe_keypoints.py`, `/tmp/mlvenv`): torch `argmax` tie rule on a flattened float map (first index?); torch CPU bicubic: the source-index precision (float vs double `scale`), the coefficient formula and the order of the 4×4 accumulation, by comparing candidate NumPy formulas bit for bit on random 56×56 maps to sizes 1…400. Verdict: bit-exact formula found, or the measured ulp bound `S_BICUBIC` (cap 16). Record either in `semantics.md`.
- [ ] **Step 2: C++ tests** `test_heatmaps.cpp`: an upsample to the same size returns the input values; a constant map gives the constant; a single peak maps to the expected position for scale 2 and 3.5; `out_h = out_w = 1`; ties follow the probed rule.
- [ ] **Step 3:** FAIL. **Step 4:** implement the probed formula. **Step 5:** pass, ASan.
- [ ] **Step 6: Python tests.** Native: validation raises, an image with zero detections, `test_heatmaps_tiny_roi`, `meta` and `original_sizes` together raise. Golden (`/tmp/mlvenv`): random logits `(K, 17, 56, 56)` with a few peaks per map and real-looking boxes (sizes 1 to 600 px, one under 1 px, one inverted), batch of 2 with differing sizes, against `roi_heads.keypointrcnn_inference` then `transform.resize_keypoints`; positions and keypoints exact (or exact except ambiguous keypoints whose top two upsampled values are within `S_BICUBIC` ulp), scores bit-exact or within `S_BICUBIC`.
- [ ] **Step 7:** Implement the Python side, rebuild, pass in both environments, lint, mypy.
- [ ] **Step 8:** Commit `feat: Keypoint R-CNN heatmap decoding`.

### Task 6: supervision adapter (E)

**Files:**
- Create: `tests/python/golden/test_adapter_supervision_keypoints.py`
- Modify: `python/fastpipo/supervision.py`, `docs/semantics.md`

**Interfaces:**
- Consumes: `fpp.nms` (supervision semantics), `oks_nms`, `soft_oks_nms` (Tasks 1–2).
- Produces: `key_points_with_nms(key_points: sv.KeyPoints, threshold: float = 0.5, class_agnostic: bool = False, overlap_metric: str | sv.OverlapMetric = "IOU") -> sv.KeyPoints` (supervision 0.32.3 `KeyPoints.with_nms` rule: valid = not all-zero, finite, and `visible` when present; float32 box; zero box when no valid keypoint; same `ValueError` messages; empty input returned as is; result through `key_points.select(keep)`) and `key_points_with_oks_nms(key_points, threshold: float = 0.9, *, sigmas=None, visibility_threshold=None, soft: bool = False, max_det: int | None = 20) -> sv.KeyPoints` (scores `detection_confidence`, required; areas from the E1 box in float64; third column `keypoint_confidence` when `visibility_threshold` is given, required then; `soft=True` passes `threshold` as `sigma`; `max_det` only with `soft=True`, else `TypeError`).

- [ ] **Step 1: Tests:** `key_points_with_nms` equal to `KeyPoints.with_nms` (`xy`, confidences, `class_id`, `data` row for row) on generated skeletons with zero and NaN joints, `visible` given and not, class-aware and agnostic, IOU and IOS; the same errors. `key_points_with_oks_nms` equal to `oks_nms` / `soft_oks_nms` on the same arrays; missing `detection_confidence` raises.
- [ ] **Step 2:** FAIL. **Step 3:** implement (lazy supervision import, as the module does). **Step 4:** pass, mypy, `test_typing`.
- [ ] **Step 5:** Commit `feat: supervision KeyPoints NMS and OKS NMS adapter`.

### Task 7: Benchmarks, documents, version (F3, G)

**Files:**
- Create: `benchmarks/python/bench_keypoints.py`, `benchmarks/python/summarize_v0_14.py`, `benchmarks/results/v0.14/keypoints.json`, `benchmarks/results/v0.14/README.md`
- Modify: `docs/semantics.md`, `docs/architecture.md`, `docs/decisions.md`, `README.md`, `CHANGELOG.md`, `.kiro/steering/product.md`, `.kiro/steering/structure.md`, and the version files: `CMakeLists.txt`, `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`, `tests/python/test_greedy_nmm_validation.py`, `tests/cmake/consumer/CMakeLists.txt`

- [ ] **Step 1: Benchmarks** (single machine, labeled; median and p95, machine, versions, threads): level 1 `_core.oks_nms_f32` and `_core.heatmap_argmax`; level 2 `oks_nms` / `soft_oks_nms` vs mmpose's functions at N 100 / 1,000 / 5,000 (dict list built outside timing), `decode_keypoint_rcnn` vs `keypointrcnn_inference` + `resize_keypoints` at K 10 / 100 (torch 1 thread), `key_points_with_nms` vs `KeyPoints.with_nms`; the C3 seam measurement: synthetic skeletons on a 2×2 tile grid with 20 % overlap, count of people kept twice under `metric="oks"` vs box `nms`; level 3 only if a pose model is on the machine, else the README says so. Run on a clean tree, regenerate JSON, write the README from `summarize_v0_14.py`.
- [ ] **Step 2: Documents:** `semantics.md` v0.14 section complete (every probe verdict and bound, the dtype rule, the tie rule, the tile shift rule); `architecture.md` the two kernels; README keypoints section (OKS NMS, tiled pose with `merge_tiles(metric="oks")`, YOLO-pose with `keypoint_shape`, Keypoint R-CNN, supervision) and the roadmap paragraph (v0.15 top-down pose, v0.16 tiling, v0.17 docs, v0.18 reference versions, release after v0.18); CHANGELOG `## 0.14.0 - unreleased`.
- [ ] **Step 3: Decision-log rows** dated the day of the commit: the top-down pose split and renumbered roadmap (supersedes the version numbers of the 7 Dec 2026 row "Keypoints split from v0.13"); scope C and approach 1; OKS for NMS and soft-NMS only, class-agnostic; keeper keypoints in `greedy_nmm` and `wbf` rejecting `keypoints=`; the tile shift rule; scores/areas dtype exception; mmpose loaded from the pinned wheel; the probed tie rules and bounds (soft OKS, heatmaps).
- [ ] **Step 4: Steering and version:** `product.md` roadmap and scope lines (v0.14 implemented as 0.14.0, unreleased; the renumbering), `structure.md` new files; version 0.14.0 in every listed file.
- [ ] **Step 5:** Full suite (`/tmp/run_full.sh`), `/tmp/v126` rebuild and keypoint tests, C++ normal and ASan, `-Werror` build, clang-format, clang-tidy, mypy: all green.
- [ ] **Step 6:** Commit `docs: v0.14 benchmarks, documents and version 0.14.0` (split into a code-free docs commit and a benchmark commit if the JSON is large).

### Task 8: CI round (developer)

- [ ] The developer pushes and sends the CI logs (zips in `secret/CI/`, extract to `/tmp`). Fix one commit per cause; never push.
