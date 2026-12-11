# v0.15 Top-down Pose and RTMO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Affine crops per person box with their inverse maps (`fpp.TopDownMeta`, `fpp.top_down_crop`), model-input normalization equal to rtmlib and transformers, SimCC decoding equal to rtmlib 0.0.16, ViTPose decoding equal to transformers 5.26 and to rtmlib, and RTMO decoding equal to rtmlib, as version 0.15.0 (unreleased).

**Architecture:** Approach 1 of the design. Geometry, batching and coordinate maps are NumPy in a new `python/fastpipo/_top_down.py` with the references' own expressions and dtypes; crop pixels and the rtmlib blur come from cv2, imported lazily. C++ holds three exact kernels: a row argmax (SimCC axes and flattened heatmaps), scipy's reflect-mode Gaussian blur, and rtmlib's `+ 1` NMS loop. `Normalize` and `Letterbox` get one keyword each, defaulting to today's bits.

**Tech Stack:** C++17, nanobind 3.1, NumPy ≥ 1.26, pytest, Catch2 v3; references rtmlib 0.0.16 (loaded from the pinned wheel), transformers 5.26.0 with scipy 1.18.1, opencv-python 5.1.0.95.

**Spec:** `.kiro/specs/v0.15-top-down-pose/design.md` (section letters A–G and probe numbers 1–4 refer to it).

## Global Constraints

- No golden or bit-exact value changes. Every new parameter is keyword-only and its default keeps today's behavior. If an existing value changes, stop and report.
- Runtime dependency stays `numpy>=1.26`. cv2 is imported lazily inside the functions that need it; the `ImportError` names `opencv-python` and `opencv-python-headless` (reuse the text of `_resize.py`). rtmlib, transformers, scipy, torch and onnxruntime are never imported by the package. rtmlib (Apache-2.0) is read and run in tests, not copied.
- No Python or nanobind headers in `include/` or `src/core/`. C++17 only. `-ffp-contract=off` and `/fp:precise` stay PUBLIC. New kernels are explicitly instantiated in their own `src/core/*.cpp` (nanobind builds `module.cpp` with `-Os`), bindings release the GIL.
- Measured bounds (transformers crop levels, the blur if not bit-exact) are probed, recorded in `docs/semantics.md`; float bounds are capped at 16 ulp and the crop at 1 level per pixel. A case that needs more: stop and report.
- Native validation rules of `tech.md` apply (NaN/inf `ValueError`, N = 0 empty, `TypeError` vs `ValueError` through `_checks.py`); the input arrays of every function are never modified.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only. No `secret/`, weights, datasets, home paths or `semantic-review/` in commits. Goldens never download anything.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests` (171 cases today); ASan `build/asan`; transformers goldens in `/tmp/mlvenv` through `/tmp/ml_tests.sh <pytest args>`; NumPy 1.26 in `/tmp/v126`; rtmlib wheel at `/tmp/rtmlib_dl/rtmlib-0.0.16-py3-none-any.whl` (sha256 `ba932b25f7d264d7ec4837545c5e7c392001f48b53e22e514cb1497882389eaa`), passed with `FASTPIPO_RTMLIB_WHEEL`. Full suite `/tmp/run_full.sh` (about 50 min, background; never run another `pip install .` meanwhile). Write scripts to `/tmp/*.py` instead of heredocs with pipes.
- Lint before each commit that touches C++: `clang-format --dry-run --Werror` on changed files, `clang-tidy -p /tmp/b-tidy --quiet` on changed `src/` files; `python -m mypy` and `tests/python/test_typing.py` on every commit (every public function annotated, `__all__` updated).

## Review Focus

- Boxes partly or fully outside the image, and boxes thinner than one pixel: rtmlib crops are cv2's border-constant 0, transformers crops get the scipy mask, a zero-size box raises (Task 1: `test_crop_box_outside_image`, `test_crop_degenerate_box`).
- Gray `(H, W)`, `(H, W, 1)` and 4-channel images: cv2 drops a trailing axis of size 1; the output keeps the input's rank and channels (Task 1: `test_crop_channel_shapes`).
- SimCC rows whose maxima are all `<= 0` (occluded joints, float64 outputs): `-1` locations mapped through the rtmlib expression, score unchanged (Task 3: `test_simcc_nonpositive_rows` golden).
- ViTPose maps that are flat (singular Hessian, only the `eps * eye` term keeps `inv` finite) or peak on the border (edge padding): equal to the reference, no warning leaks (Task 4: `test_vitpose_flat_and_border` golden, both rules).
- RTMO outputs where every score is `<= score_threshold`, or many identical boxes with tied scores: `M = 0` with right dtypes, ties counted as ambiguous (Task 5: `test_rtmo_empty_and_ties`).

---

### Task 1: rtmlib reference, `TopDownMeta` and `top_down_crop` (A, B1, F1 crop parts, probes 1–2)

**Files:**
- Create: `requirements-rtmlib.txt`, `tests/python/golden/rtmlib_reference.py`, `tests/python/golden/test_rtmlib_reference.py`, `python/fastpipo/_top_down.py`, `tests/python/test_top_down_crop.py`, `tests/python/golden/test_top_down_crop_golden.py`, `benchmarks/python/probe_top_down.py`
- Modify: `python/fastpipo/__init__.py`, `requirements-ml.txt` (`scipy==1.18.1`), `.github/workflows/{ci.yml,release.yml,upstream.yml}`, `tests/python/test_workflows.py`, `docs/semantics.md`

**Interfaces:**
- Produces (tests): `rtmlib_reference.load() -> types.SimpleNamespace` with `pre_processings`, `post_processings`, `rtmpose`, `vitpose`, `rtmo`, `od_post_processings` modules imported from the wheel at `FASTPIPO_RTMLIB_WHEEL` (stub modules for imports beyond cv2 and NumPy, such as `onnxruntime` and `rtmlib.tools.file`; no `rtmlib/__init__.py` side effects); a missing wheel gives `pytest.skip("could not import 'rtmlib': set FASTPIPO_RTMLIB_WHEEL to the rtmlib 0.0.16 wheel")` so the required-reference rule applies. `rtmlib_reference.tool(cls, model_input_size, mean=None, std=None)` returns an instance built with `object.__new__` and the attributes `postprocess` / `preprocess` read.
- Produces (Python), `python/fastpipo/_top_down.py`, exported:
  `@dataclass(eq=False) class TopDownMeta: centers: np.ndarray; scales: np.ndarray; matrices: np.ndarray; input_size: tuple[int, int]; rule: Literal["rtmlib", "transformers"]`
  `TopDownMeta.from_boxes(boxes, *, input_size, rule, padding=1.25, box_format="xyxy") -> TopDownMeta`, `points_to_original(points) -> np.ndarray`, `to_dict() -> dict`, `from_dict(d) -> TopDownMeta`, `__len__`.
  `top_down_crop(image, boxes, *, input_size, rule, padding=1.25, box_format="xyxy", out=None) -> tuple[np.ndarray, TopDownMeta]`.
  `_types.py` gets `TopDownRule = Literal["rtmlib", "transformers"]` and `BoxFormat = Literal["xyxy", "xywh"]`.

- [ ] **Step 1: Probes** in `probe_top_down.py` (one-line verdicts, recorded in a new `docs/semantics.md` section "v0.15 top-down rules"): probe 1 and 2 of the design rerun with the masked transformers crop (fraction of pixels off by 1, max difference, on 1,000 random boxes inside, across and outside a 480×640 image); the argmax tie order of `np.argmax` (first maximum) on both references' paths. If the masked fringe differs by more than 1 level, stop and report.
- [ ] **Step 2: Reference helper.** `requirements-rtmlib.txt` (`rtmlib==0.0.16 --hash=sha256:ba932b25f7d264d7ec4837545c5e7c392001f48b53e22e514cb1497882389eaa`, header comment as `requirements-mmpose.txt`); `rtmlib_reference.py`; `test_rtmlib_reference.py` checks that the loaded `get_simcc_maximum` and `bbox_xyxy2cs` run on a small array. CI: next to every mmpose download step in the three workflows, `python -m pip download --no-deps --require-hashes -r requirements-rtmlib.txt -d "$RUNNER_TEMP/rtmlib"`, `FASTPIPO_RTMLIB_WHEEL` set to the file, `rtmlib` added to every `FASTPIPO_REQUIRE_REFERENCES` list that has `mmpose`; extend `test_workflows.py` to assert both. `scipy==1.18.1` in `requirements-ml.txt`.
- [ ] **Step 3: Write failing native tests** `test_top_down_crop.py`: `test_from_boxes_validation` (boxes not `(N, 4)`, NaN, `input_size` not positive, `rule` / `box_format` unknown → `ValueError`, bool `padding` → `TypeError`, zero-width-and-height box → `ValueError`); `test_from_boxes_empty` (N = 0: `(0, 2)`, `(0, 2)`, `(0, 2, 3)`); `test_points_to_original_inverts_matrix` (crop-frame points mapped back equal `cv2.invertAffineTransform(M) @ [x, y, 1]` within 1e-9, third column carried); `test_to_dict_round_trip`; `test_crop_channel_shapes` (`(H, W)`, `(H, W, 1)`, `(H, W, 3)`, `(H, W, 4)` keep rank and channels); `test_crop_out` (`out=` filled and returned; wrong shape or dtype or memory shared with `image` → `ValueError`); `test_crop_transformers_rejects_float` (float32 image, `rule="transformers"` → `ValueError`); `test_crop_without_cv2` (`sys.modules["cv2"] = None` → `ImportError` naming both packages); `test_crop_degenerate_box`; `test_crop_input_unchanged`.
- [ ] **Step 4: Write failing goldens** `test_top_down_crop_golden.py` (needs rtmlib and, for transformers, `/tmp/mlvenv`): `test_rtmlib_geometry` (centers, scales and matrices bit-exact with `bbox_xyxy2cs(padding=1.25)` + `top_down_affine`'s aspect fix + `get_warp_matrix` for float32 arrays, float64 arrays and Python lists; input sizes (192, 256), (288, 384) as rtmlib `(w, h)`); `test_rtmlib_crop_bit_exact` (uint8 and float32 images, boxes inside, across and outside); `test_transformers_geometry` (`box_to_center_and_scale` and `get_warp_matrix` bits, `box_format="xywh"` with float32 arrays, float64 arrays and lists); `test_transformers_crop_bound` (against `scipy_warp_affine` of the processor: every pixel within 1 level, the fraction off by 1 printed and at most the probe's value rounded up); `test_crop_box_outside_image`.
- [ ] **Step 5:** Run both files: FAIL (`fpp.TopDownMeta` missing).
- [ ] **Step 6: Implement** `_top_down.py` A1–A4 and B1 as the design states: rtmlib geometry in the box array's dtype through the same NumPy calls as `bbox_xyxy2cs` / `top_down_affine` / `get_warp_matrix` (float32 point triples into `cv2.getAffineTransform`, which is needed for the matrix, so `from_boxes(rule="rtmlib")` also imports cv2 lazily); transformers geometry through the expressions of `box_to_center_and_scale` and `get_warp_matrix` (`math.cos`/`math.sin` of 0, float32 matrix widened to float64 in `matrices`); crops with `cv2.warpAffine(..., flags=cv2.INTER_LINEAR)` per box into the output array, and for transformers the mask of output pixels whose source position (inverse matrix, float64) is outside `[0, W - 1] x [0, H - 1]`.
- [ ] **Step 7:** Tests pass (spike env, `/tmp/v126` native tests, transformers goldens via `/tmp/ml_tests.sh`), mypy, typing test.
- [ ] **Step 8:** Commit `feat: top-down crop geometry and crops equal to rtmlib and transformers`.

### Task 2: `Normalize(arithmetic=)` and `Normalize.transformers` (B2)

**Files:**
- Modify: `include/fastpipo/preprocess/pack.hpp`, `src/core/pack.cpp` (if the instantiations need it), `src/bindings/module.cpp`, `tests/cpp/test_pack.cpp`, `python/fastpipo/_normalize.py`, `python/fastpipo/_preprocess.py`, `tests/python/test_normalize_cases.py`, `tests/python/golden/test_top_down_crop_golden.py`
- Create: `tests/python/golden/test_top_down_input_golden.py`

**Interfaces:**
- Produces (C++): `PackParams` gains `bool f64_arith = false; double divisor64[4]; double mean64[4]; double stdv64[4];` (defaults 1, 0, 1). With `f64_arith` the uint8 table is `convert<Out>((double(v) / d64 - m64) / s64)` rounded once to float32 (`static_cast<float>` of the double). `f64_arith` supports float32 output only: `dtype="float16"`, integer outputs or `quantize=` with `"float64"` raise `ValueError` in Python (agent's call: rtmlib feeds float32, and a second rounding would make "equal to rtmlib" meaningless). Non-uint8 input with `f64_arith` is rejected in Python before the call.
- Produces (Python): `Normalize(divisor=1.0, mean=0.0, std=1.0, *, arithmetic="float32")`; `arithmetic` in `to_dict` / `from_dict` (absent key means `"float32"`, so old dicts load); presets and `Normalize.per_image` keep `"float32"` (passing `"float64"` there raises `ValueError`); `Normalize.transformers(image_mean, image_std, rescale_factor=1 / 255) -> Normalize` building `float32(float32(m) * float32(1 / rescale_factor))` per channel. `Preprocessor` with a `"float64"` normalize on non-uint8 input raises `ValueError` naming the input dtype.

- [ ] **Step 1: Failing tests.** C++ `test_pack.cpp`: `f64_arith` table equals the double expression for all 256 values with rtmlib's constants and differs from the float32 table on at least one value. Python `test_normalize_cases.py`: `test_arithmetic_float64_all_uint8` (all 256 values × 3 channels equal `((x - mean) / std).astype(np.float32)` with float64 constants), `test_arithmetic_default_unchanged`, `test_arithmetic_validation` (unknown value `ValueError`, non-str `TypeError`, uint16 / float32 input `ValueError`, preset with `"float64"` `ValueError`), `test_arithmetic_dict_round_trip` and an old dict without the key; `test_transformers_constants` (equal to `torch.tensor(mean) * (1.0 / rf)` bits, computed with NumPy float32 in the test). Golden `test_top_down_input_golden.py`: rtmlib `RTMPose.preprocess` output cast to float32 and transposed equals `Preprocessor(resize=None, normalize=Normalize(mean=..., std=..., arithmetic="float64"), input_order="bgr", output_order="bgr")` on the crops of Task 1; transformers `pixel_values` equal `Preprocessor(..., normalize=Normalize.transformers(p.image_mean, p.image_std), input_order="rgb", output_order="rgb")` on the processor's own crop (spy on `scipy_warp_affine`, as the design's probe 4 did).
- [ ] **Step 2:** Run: FAIL. **Step 3:** Implement. **Step 4:** Pass in the spike env, `/tmp/v126`, ML venv; C++ and ASan pass; every existing pack and preprocess test unchanged.
- [ ] **Step 5:** Commit `feat: float64 normalization for rtmlib and transformers constants`.

### Task 3: Row argmax kernel, `fpp.decode_simcc` and `fpp.PoseResult` (C)

**Files:**
- Create: `include/fastpipo/decode/pose.hpp`, `src/core/pose.cpp`, `tests/cpp/test_pose.cpp`, `tests/python/test_decode_simcc.py`, `tests/python/golden/test_decode_simcc_golden.py`
- Modify: `CMakeLists.txt`, `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp`, `python/fastpipo/_top_down.py`, `python/fastpipo/_result.py`, `python/fastpipo/__init__.py`

**Interfaces:**
- Produces (C++), `namespace fastpipo::decode`: `template <typename T> void row_argmax(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index, T* value);` first maximum per row (`cols >= 1`), instantiated for `float` and `double` in `src/core/pose.cpp` (`-O3`).
- Produces (bindings): `_core.row_argmax_f32/f64(a: (rows, cols)) -> (index int64 (rows,), value (rows,))`.
- Produces (Python): `_result.PoseResult(keypoints, scores)` (`eq=False`) with `keypoints_with_scores() -> np.ndarray` `(N, K, 3)` in the keypoints dtype; `decode_simcc(simcc_x, simcc_y, meta, *, split_ratio=2.0) -> PoseResult` in `_top_down.py`, exported. Inputs float32 or float64 kept (other dtypes become float32 with a debug log), both with the same dtype or `ValueError`; `(N, K, W)` with N equal to `len(meta)`; `meta.rule != "rtmlib"` → `ValueError`; `split_ratio` positive finite.

- [ ] **Step 1: Failing tests.** C++ `test_pose.cpp`: first maximum on ties, single column, negative values, float and double. Native `test_decode_simcc.py`: validation (shapes, N mismatch, mixed dtypes, NaN, transformers meta, `split_ratio` 0 / bool), N = 0, inputs unchanged, `keypoints_with_scores` layout. Golden `test_decode_simcc_golden.py`: `RTMPose.postprocess` per box (rtmlib calls it with one box: loop, compare each row) bit-exact on synthetic SimCC (Gaussian blobs plus noise on `Wx = 2 * in_w`, `Wy = 2 * in_h`), K = 17 and 133, float32 and float64, input sizes (192, 256) and (288, 384), with `test_simcc_nonpositive_rows`.
- [ ] **Step 2:** Run: FAIL. **Step 3:** Implement kernel, binding, `PoseResult`, `decode_simcc` (C++ for the indices and maxima of both axes; `vals = 0.5 * (max_x + max_y)` in NumPy; `locs` float32, `-1` where `vals <= 0`; the map with rtmlib's expression and the meta's `centers` / `scales` per row). **Step 4:** Pass, ASan, lint.
- [ ] **Step 5:** Commit `feat: SimCC decoding equal to rtmlib 0.0.16`.

### Task 4: Gaussian kernel and `fpp.decode_vitpose` (D)

**Files:**
- Modify: `include/fastpipo/decode/pose.hpp`, `src/core/pose.cpp`, `tests/cpp/test_pose.cpp`, `src/bindings/module.cpp`, `python/fastpipo/_top_down.py`, `python/fastpipo/__init__.py`, `benchmarks/python/probe_top_down.py`, `docs/semantics.md`
- Create: `tests/python/test_decode_vitpose.py`, `tests/python/golden/test_decode_vitpose_golden.py`

**Interfaces:**
- Consumes: `row_argmax` (Task 3), `TopDownMeta` (Task 1), `PoseResult` (Task 3).
- Produces (C++): `template <typename T> void gaussian_reflect(const T* in, T* out, std::size_t maps, std::size_t h, std::size_t w, const double* weights, std::size_t radius);` scipy `correlate1d` per axis with `mode="reflect"` (scipy's half-sample symmetric reflection, `d c b a | a b c d | d c b a`), double accumulation: centre tap `in[i] * w[0]` first, then for `j = 1..radius` add `(in[i - j] + in[i + j]) * w[j]`, each axis stored to `T` before the next, axis 0 (rows) then axis 1. Only `float` is instantiated if the reference sees float32 only.
- Produces (bindings): `_core.gaussian_reflect_f32(maps: (M, H, W), weights: (radius + 1,) float64) -> (M, H, W)`.
- Produces (Python): `decode_vitpose(heatmaps, meta, *, kernel=11, score_threshold=0.0) -> PoseResult`, exported. `kernel` an odd positive int (`ValueError` otherwise); `score_threshold` used by the rtmlib rule only (non-default with `"transformers"` → `ValueError`); heatmaps `(N, K, H, W)` float32 (other dtypes become float32 with a debug log), `H, W >= 1`.

- [ ] **Step 1: Probe** (in `probe_top_down.py`): the C++-equivalent NumPy loop of the kernel against `scipy.ndimage.gaussian_filter(sigma=0.8, radius=(5, 5), axes=(0, 1))` on 10,000 random float32 maps of 64×48, 1×1, 2×3 and 64×1 (count differing values, worst ulp); confirm scipy's centre-first symmetric order by reading `ni_filters.c` in the scipy sources if the probe differs. Weights as `_gaussian_kernel1d(0.8, 0, 5)` computed in NumPy (`exp(-0.5 / sigma**2 * x**2)`, divided by its sum). Record the verdict: bit-exact, or the ulp bound (cap 16) and the keypoint bound it implies.
- [ ] **Step 2: Failing tests.** C++: `gaussian_reflect` on a 1×1 map (all reflections hit the single value), a 3×4 map against hand values, radius larger than the side. Native `test_decode_vitpose.py`: validation, N = 0, `kernel` even / 0 / bool, the input heatmaps unchanged for both rules (rtmlib's in-place blur, clip and log must not leak), `ImportError` without cv2 for the rtmlib rule only. Goldens `test_decode_vitpose_golden.py`:
  - `test_transformers_vitpose`: `VitPoseImageProcessor().keypoints_from_heatmaps(heatmaps[i:i+1], centers[i:i+1], scales[i:i+1], kernel=11)` per box equals `decode_vitpose` on all N rows at once (bit-exact, or within the probe's bound), K = 17 and 133, 64×48 and 96×72 maps; a second check calls transformers with several boxes and counts the `-1` keypoints that differ (reported, not failures; every other value equal).
  - `test_rtmlib_vitpose`: `ViTPose.postprocess` per box bit-exact.
  - `test_vitpose_flat_and_border` for both rules, with `warnings.simplefilter("error")`.
- [ ] **Step 3:** Run: FAIL. **Step 4:** Implement: argmax through `row_argmax` on the flattened maps; `-1` coordinates as each reference sets them; the blur (C++ for transformers, `cv2.GaussianBlur(map, (k, k), 0)` per map on a copy for rtmlib); clip, log, edge pad, gradient, Hessian, `np.linalg.inv(h + np.finfo(np.float32).eps * np.eye(2))`, `einsum` with the references' expressions, run **per row** (D4: each row's flat indices computed with that row alone, vectorized over rows as long as the wrap stays inside the row); the final maps of D2 / D3. **Step 5:** Pass in the ML venv and the spike env, ASan, lint.
- [ ] **Step 6:** Commit `feat: ViTPose decoding equal to transformers 5.26 and rtmlib 0.0.16`.

### Task 5: `Letterbox(rounding=)`, rtmlib NMS kernel and `fpp.decode_rtmo` (E)

**Files:**
- Create: `include/fastpipo/algorithms/rtmlib_nms.hpp`, `src/core/rtmlib_nms.cpp`, `tests/cpp/test_rtmlib_nms.cpp`, `tests/python/test_decode_rtmo.py`, `tests/python/golden/test_decode_rtmo_golden.py`
- Modify: `CMakeLists.txt`, `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp`, `python/fastpipo/_resize.py`, `python/fastpipo/_decode_detect.py`, `python/fastpipo/__init__.py`, `tests/python/test_resize_geometry.py`

**Interfaces:**
- Produces (C++), `namespace fastpipo`: `template <typename T> std::vector<std::int64_t> rtmlib_nms(const T* boxes, const std::int64_t* order, std::size_t n, T threshold);` rtmlib's loop on the rows in `order`, all arithmetic in `T` (areas `(x2 - x1 + 1) * (y2 - y1 + 1)`, `max(0, xx2 - xx1 + 1)`, `inter / (a_i + a_j - inter)`, keep `ovr <= threshold`), returns positions into `boxes` in keep order. `float` and `double` in `src/core/rtmlib_nms.cpp`.
- Produces (bindings): `_core.rtmlib_nms_f32/f64(boxes (n, 4), order int64 (n,), threshold) -> keep int64`.
- Produces (Python): `Letterbox(..., rounding="round")` with `"floor"` giving `int(h * r)`, `int(w * r)` (clamped to at least 1 and at most the target, as today); `rounding` in `_params` / `to_dict` (absent key means `"round"`). `decode_rtmo(det_outputs, pose_outputs, *, threshold=0.45, score_threshold=0.7, ratio=None, meta=None) -> list[DetectionResult]` in `_decode_detect.py`, exported. `ratio` a positive finite float or a sequence of B of them; `meta` an `ImageMeta` (B = 1) or `BatchMeta`; both → `TypeError`. Processing order `np.argsort(scores, kind="stable")[::-1]` over the rows above `score_threshold`; `index` the source rows; `keypoints` float32 `(M, K, 2)`, `keypoint_scores` `(M, K)`.

- [ ] **Step 1: Failing tests.** C++ `test_rtmlib_nms.cpp`: the `+ 1` areas (two 1×1-pixel boxes with equal corners have IoU 1), `<=` keeps a pair exactly at the threshold, float32 rounding of `ovr`, n = 0 and 1. Native: `test_resize_geometry.py` `test_letterbox_floor` (sizes for 480×640 → 640, 333×500 → 640, 1×4000 → 640; `"round"` unchanged; unknown value `ValueError`); `test_decode_rtmo.py`: validation (shapes, B / K mismatch, NaN, `ratio` 0 / negative / wrong length, `ratio` and `meta` both), `test_rtmo_empty_and_ties`, inputs unchanged, `meta=` mapping equals `to_original(clip=True)` / `points_to_original(clip=True)` on the same rows. Golden `test_decode_rtmo_golden.py`: `RTMO.postprocess` (on copies, since it divides in place) bit-exact on synthetic outputs (clustered boxes so IoU spreads around 0.45, N = 100, 2,000, 8,400, K = 17, ratios 1.0, 0.5, 0.37), ambiguous rows (tied scores, an IoU within 1e-6 of the threshold) counted and printed, at most 10 %; `RTMO.preprocess` equals `Preprocessor(resize=Letterbox(640, center=False, pad_value=114, rounding="floor"), normalize=Normalize(), input_order="bgr", output_order="bgr", layout="nhwc")` on images of 480×640, 640×640 (copy path), 333×500 and 1080×1920, bit-exact, and its `ratio` equals what `decode_rtmo(meta=)` implies.
- [ ] **Step 2:** Run: FAIL. **Step 3:** Implement. **Step 4:** Pass in the spike env and `/tmp/v126`, ASan, lint; every existing Letterbox golden unchanged.
- [ ] **Step 5:** Commit `feat: RTMO decoding equal to rtmlib 0.0.16`.

### Task 6: Benchmarks, documents, decision log and version (F3, G)

**Files:**
- Create: `benchmarks/python/bench_top_down.py`, `benchmarks/python/summarize_v0_15.py`, `benchmarks/results/v0.15/{top_down.json,README.md}`
- Modify: `docs/{semantics.md,architecture.md,decisions.md}`, `README.md`, `CHANGELOG.md`, `.kiro/steering/{product.md,structure.md}`, version files (`CMakeLists.txt`, `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`, `tests/python/test_greedy_nmm_validation.py`, `tests/cmake/consumer/CMakeLists.txt`)

- [ ] **Step 1: Benchmarks** on a clean tree, three levels reported separately, median and p95, machine and library versions, thread count: level 1 `row_argmax`, `gaussian_reflect`, `rtmlib_nms`; level 2 `top_down_crop` + `Preprocessor` and `decode_simcc` / `decode_vitpose` on N = 1, 8, 32, 128 boxes against rtmlib's per-box `preprocess` / `postprocess` loop and transformers' processor, `decode_rtmo` against `RTMO.postprocess` at N = 2,000 and 8,400; level 3 only if RTMO / RTMPose ONNX or ViTPose weights are on the machine, else the README says so. `summarize_v0_15.py` writes the README tables. No speed gate; the README says speed is a by-product.
- [ ] **Step 2: Documents.** `docs/semantics.md` v0.15 section complete (every rule, probe results, bounds, the per-row wrap, the RTMO empty result); `docs/architecture.md` the three kernels; README a top-down and RTMO section (with the cv2 note); CHANGELOG `## 0.15.0 - unreleased`; decision-log rows dated 8 Dec 2026 (or the day of the commit) for every item of design G2, each row new, none edited; `product.md` scope and roadmap lines (v0.15 implemented, unreleased; flip TTA and 3D SimCC on request), `structure.md` new files.
- [ ] **Step 3: Version** 0.15.0 in every place 0.14.0 was bumped; `check_dist.py` passes on a built wheel and sdist.
- [ ] **Step 4: Full verification.** `/tmp/run_full.sh` (spike env and ML venv), `/tmp/v126` native suite, C++ normal, ASan, `-Werror` build, clang-format, clang-tidy, mypy. All green; counts recorded for the report.
- [ ] **Step 5:** Commit `bench: v0.15 top-down results` and `docs: v0.15 documents and version 0.15.0`.

### Task 7: Developer CI round

- [ ] The developer pushes and sends the CI logs (zips in `secret/CI/`, extracted to `/tmp`). Fix one commit per cause, never push. Likely risks: cv2 builds on macOS / Windows whose `warpAffine` rounds differently (the rtmlib crop golden would then fail: record the platform bound in `docs/semantics.md` instead of loosening Linux), the rtmlib download step on Windows paths, scipy on the `golden-ml` runner.
