# v0.12 Masks and Pairwise IoU Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `mode="nearest" | "nearest_cv2"` for `resize_masks` and `semantic_masks`, `outside=` for `ResizeCrop` meta, a `resize_masks(output="crop")` that computes one window per mask, and public `fpp.box_iou` / `fpp.mask_iou` bit-exact with supervision 0.32.3, as version 0.12.0 (unreleased).

**Architecture:** Every new computation is C++ (approach A). Nearest reuses the bilinear row kernel with a degenerate `Axis` (`i1 = i0`, `l0 = 1`, `l1 = 0`), so the existing windows, SIMD loops and argmax/threshold paths serve all three modes. `DecodeGeometry` gains a mode and a placement inside a larger canvas with a fill value (for `outside=`). The crop path gets a C++ entry that finds a conservative window per map and writes tight crops straight into CSR. Pairwise overlap reuses `HbbGeometry::metric_sv`, `ObbGeometry::metric_sv` and the mask count rule of `overlap.hpp` with cross-set loops.

**Tech Stack:** C++17, nanobind 3.1, NumPy ≥ 1.26, pytest / hypothesis, Catch2 v3; references supervision 0.32.3, opencv-python 5.1.0.95, torch and transformers (golden-ml only).

**Spec:** `.kiro/specs/v0.12-masks-iou/design.md` (section letters A–E refer to it).

## Global Constraints

- No golden or bit-exact value changes; `mode="bilinear"`, `outside=None` and `output="dense"` keep today's results. New parameters are keyword-only. If an existing value changes, stop and report.
- Runtime dependency stays `numpy>=1.26`; cv2, torch, transformers and supervision are test references only. No Python or nanobind headers in `include/` or `src/core/`. C++17 only. `-ffp-contract=off` and `/fp:precise` stay PUBLIC; no fast-math, no `/arch:AVX2`.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only. No `secret/`, weights, datasets, home paths or `semantic-review/` in commits.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests` (114 cases today); ASan `build/asan`; torch / transformers goldens in `/tmp/mlvenv`. Full suite: `nohup python -m pytest -q -p no:cacheprovider tests/python > /tmp/full.log 2>&1 &` (about 17 min). Shell heredocs with pipes are rejected: write scripts to `/tmp/*.py`.
- Lint before each commit that touches C++: `clang-format --dry-run --Werror` on the changed files, `clang-tidy -p /tmp/b-tidy --quiet` on changed `src/` files, `python -m mypy`.
- Golden tests use `pytest.importorskip` for torch / transformers (as `test_decode_maps_golden.py` does); cv2 and supervision goldens run in CI.

## Review Focus

- Map values exactly equal to the threshold, or one ulp below it, over large regions: the bilinear output can round above the threshold, so a window that only looks at `value > threshold` drops pixels (Task 3: `test_window_threshold_plateau`).
- Nearest at equal sizes, exact 2× and integer upscales, downscales (out < in) and size 1: torch has special cases there and cv2 computes `1 / (out / in)` (Task 1 sweep covers out < in and the 2 → 218 case).
- `outside=` where the visible rectangle rounds to zero width or touches the image border, and `ResizeCrop` whose crop leaves the whole width visible (Task 2: `test_outside_degenerate_rect`).
- `box_iou(a, a)` vs `box_iou(a, a.copy())` on OBB: supervision mirrors the upper triangle only for the same object, so the two may differ and both must match supervision (Task 4).
- Zero-area masks and empty crops in `mask_iou` (0 / 0 gives 0), dense against `CropMasks` with a different `image_shape` (Task 5).

---

### Task 1: Nearest modes (A)

**Files:**
- Modify: `include/fastpipo/masks/bilinear.hpp`, `include/fastpipo/masks/decode.hpp`, `src/core/masks.cpp`, `src/bindings/module.cpp`, `python/fastpipo/_decode.py`, `python/fastpipo/_types.py`, `docs/semantics.md`
- Create: `benchmarks/python/probe_nearest.py`, `tests/python/test_resize_modes.py`, `tests/python/golden/test_resize_modes_golden.py`
- Test: `tests/cpp/test_masks.cpp`

**Interfaces:**
- Produces (C++): `enum class Interp : std::int32_t { Bilinear = 0, Nearest = 1, NearestCv2 = 2 };` in `decode.hpp`; `Axis nearest_axis(std::int32_t in, std::int32_t out, Interp rule, std::int32_t j0, std::int32_t j1);` and the full-range overload in `bilinear.hpp` (entries `i1 = i0`, `l0 = 1.0f`, `l1 = 0.0f`); `DecodeGeometry` gains `Interp mode = Interp::Bilinear;` (last member, default keeps existing initializers valid). Every resize inside `decode_argmax` / `decode_threshold` builds its axes with `mode`.
- Produces (bindings): `decode_argmax` and `decode_threshold` gain a trailing `mode: int = 0`.
- Produces (Python): `_types.ResizeMode = Literal["bilinear", "nearest", "nearest_cv2"]`; `resize_masks(..., mode: ResizeMode = "bilinear")`, `semantic_masks(..., mode: ResizeMode = "bilinear")`; `_MODES = {"bilinear": 0, "nearest": 1, "nearest_cv2": 2}` in `_decode.py`.

- [ ] **Step 1: Probe the index rules.** `probe_nearest.py` (runs in `/tmp/mlvenv`): for source 1–300 and target 1–1,200, compare torch `F.interpolate(mode="nearest")` and cv2 `INTER_NEAREST` index ramps (as supervision's `_nearest_source_indices` does) against candidate formulas in NumPy: torch `min(floor(f32(j) * f32(f32(in) / f32(out))), in - 1)` with any special cases it finds; cv2 `min(floor(j * (1.0 / (out / in))), in - 1)` in double. Print the formula that matches 100% for each. Record both in `semantics.md` ("Nearest resizing").
- [ ] **Step 2: Write the C++ tests** in `test_masks.cpp`: `nearest_axis` for the probed cases (2 → 218 torch and cv2 differ at the index the probe prints; equal sizes give identity; `in = 1` gives all 0; `j0 > 0` window equals the slice of the full axis); `decode_threshold` with `mode = Nearest` on a ramp equals the gathered ramp, SIMD on and off.
- [ ] **Step 3:** Run them: FAIL (no `nearest_axis`).
- [ ] **Step 4: Implement** `nearest_axis` with the probed formulas, the `mode` member, and the axis choice in `masks.cpp`. Nearest reuses `bilinear()`: with `l0 = 1`, `l1 = 0` and finite maps (`_float_maps` rejects NaN/inf) the value is `a + (±0)`, which equals `a` for every comparison and argmax.
- [ ] **Step 5:** C++ tests pass (also `build/asan`).
- [ ] **Step 6: Python tests** `test_resize_modes.py`: `mode` validation (`ValueError` naming the choices), `mode="bilinear"` equals the call without `mode`, nearest results equal a NumPy gather of the probed indices for `resize_masks` and `semantic_masks` (C ≥ 2 and C = 1) in both chains, letterbox and padded metas, `output="dense"` and `"crop"`. `golden/test_resize_modes_golden.py`: exact equality (no ambiguous pixels) against `cv2.resize(INTER_NEAREST)` and against torch `F.interpolate(mode="nearest")` (importorskip) over a size sweep including 2 → 218, both chains.
- [ ] **Step 7:** Implement the Python side (`check_option`, pass `_MODES[mode]`), rebuild, tests pass, lint.
- [ ] **Step 8:** Commit `feat: nearest and nearest_cv2 modes for resize_masks and semantic_masks`.

### Task 2: `outside=` for `ResizeCrop` meta (C)

**Files:**
- Modify: `include/fastpipo/masks/decode.hpp`, `src/core/masks.cpp`, `src/bindings/module.cpp`, `python/fastpipo/_decode.py`, `python/fastpipo/_checks.py` (if a new check helper is needed), `docs/semantics.md`
- Create: `tests/python/test_decode_outside.py`
- Test: `tests/cpp/test_masks.cpp`

**Interfaces:**
- Consumes: `Interp`, `DecodeGeometry::mode` (Task 1).
- Produces (C++): `DecodeGeometry` gains `std::int32_t place_top = 0, place_left = 0, canvas_h = -1, canvas_w = -1;` (`-1` means the canvas is `(out_h, out_w)`). The decoded `(out_h, out_w)` result is placed at `(place_top, place_left)` inside a `(canvas_h, canvas_w)` output; `decode_threshold(..., std::uint8_t fill = 0)` and `decode_argmax(..., std::int32_t fill = 0)` write `fill` elsewhere. `bounds` are canvas coordinates; pixels outside `bounds` stay 0 (so the prototype fill stays inside each box).
- Produces (Python): `resize_masks(..., outside: bool | None = None)`, `masks_from_prototypes(..., outside: bool | None = None)`, `semantic_masks(..., outside: bool | int | None = None)`; private `_visible_rect(meta) -> tuple[int, int, int, int]` returning `(y0, x0, h, w)` in original pixels.

- [ ] **Step 1: C++ tests:** placement with fill 0 and 1 (threshold) and fill 7 (argmax) on a 3×3 result inside 5×6; `bounds` plus fill 1 leaves pixels outside bounds 0.
- [ ] **Step 2:** FAIL, then implement the placement in `masks.cpp`; pass (also ASan).
- [ ] **Step 3: Python tests** `test_decode_outside.py`: `outside=None` with a crop raises `ValueError` whose message names `outside=`; hand-computed `ResizeCrop` cases for `resize_masks` (True and False), single-channel and multi-class `semantic_masks` (labels 255 and -1), `masks_from_prototypes` (fill only inside boxes, `False` outside boxes); crop `(0, 0)` with `outside=` equals the call without it; `chain="direct"` with a crop raises; type errors (`outside=1` for the bool form, `True` / `2.0` for the label form → `TypeError`; label `2**31` → `ValueError`); `test_outside_degenerate_rect` (a rect that rounds to zero width gives an all-fill result; a crop touching the border); `output="crop"` equals `CropMasks.from_dense` of the dense result.
- [ ] **Step 4:** Implement `_visible_rect` (the model-input window covered by the resized image after the crop, mapped with `meta.to_original(..., clip=True)`, edges rounded with `np.rint`), the decode window for that rect, and the checks. In `_image_meta`, the crop error is raised only when `outside is None`. If `masks_from_prototypes` cannot express the visible window in whole prototype pixels (`_proto_plan`), stop and report; do not relax the check.
- [ ] **Step 5:** Tests pass; existing decoder tests and goldens unchanged; lint. Document the rule in `semantics.md`.
- [ ] **Step 6:** Commit `feat: outside= fill for ResizeCrop meta in the mask decoders`.

### Task 3: Crop windows for `resize_masks(output="crop")` (B)

**Files:**
- Modify: `include/fastpipo/masks/decode.hpp`, `src/core/masks.cpp`, `src/bindings/module.cpp`, `python/fastpipo/_decode.py`, `docs/semantics.md`
- Create: `tests/python/test_crop_windows.py`
- Test: `tests/cpp/test_masks.cpp`

**Interfaces:**
- Consumes: Task 1 and Task 2 geometry and fill.
- Produces (C++): `OwnedCrops decode_threshold_crops(const float* maps, std::int32_t n, const DecodeGeometry& g, float threshold, std::uint8_t fill);` returning tight crops identical to `dense_to_crops` of the dense result. Internally `std::array<std::int32_t, 4> threshold_window(const float* map, const DecodeGeometry& g, float threshold, std::uint8_t fill)` gives the conservative canvas window `(c0, r0, c1, r1)`.
- Produces (bindings): `decode_threshold_crops(maps, mid_h, mid_w, top, left, win_h, win_w, out_h, out_w, threshold, mode, place_top, place_left, canvas_h, canvas_w, fill) -> (data, indptr, offsets, shapes)`.

- [ ] **Step 1: C++ tests:** `decode_threshold_crops` equals `dense_to_crops(decode_threshold(...))` field for field on random maps for all three modes and both chains; `test_window_threshold_plateau`: maps whose values are all exactly `threshold` or `nextafter(threshold, -inf)` over a region, plus a few above, on upscales 1.5×–7×, thresholds 0, 0.5, -3 and 1e30; a map with no value above the threshold gives today's empty crop.
- [ ] **Step 2:** FAIL, then implement. Activity rule: a source pixel is active when `value > threshold - margin`, with `margin` derived from the kernel formula in `semantics.md` ("The bilinear kernel") as a bound on how far `fma(h0, fma(w0, a, w1 * b), h1 * fma(w0, c, w1 * d))` can round above `max(a, b, c, d)`; in `two_step` the first resize uses the larger margin needed so that the intermediate stays a valid bound for the second. Nearest uses `margin = 0`. The window per axis is the contiguous range of output indices whose `i0` or `i1` lies in the active range. With `fill = 1` the window also covers the canvas outside the placed rect. Write the margin argument as a comment above the code. Decode each window into a scratch buffer, tighten, append to the CSR.
- [ ] **Step 3:** C++ tests pass (also ASan).
- [ ] **Step 4: Python tests** `test_crop_windows.py`: `resize_masks(output="crop")` equals `CropMasks.from_dense(resize_masks(output="dense"))` field for field over hypothesis-generated maps (sizes, thresholds, modes, chains, `outside=` with crop metas), plus the plateau cases, border-touching masks, full-image masks and empty input.
- [ ] **Step 5:** Switch `resize_masks(output="crop")` to `decode_threshold_crops` (drop the `_CHUNK_PIXELS` loop there; `masks_from_prototypes` keeps it). Tests and existing goldens pass; lint.
- [ ] **Step 6:** Commit `perf: resize_masks(output="crop") decodes one window per mask`.

### Task 4: `fpp.box_iou` (D, HBB and OBB)

**Files:**
- Create: `python/fastpipo/_pairwise.py`, `tests/python/test_pairwise_iou.py`, `tests/python/golden/test_pairwise_iou_golden.py`
- Modify: `src/bindings/module.cpp`, `python/fastpipo/__init__.py` (`__all__`), `tests/python/test_typing.py` if it lists the public names, `docs/semantics.md`

**Interfaces:**
- Produces (bindings): `box_iou_f32(a, b, metric, out)` / `box_iou_f64(...)` returning float32 `(N, M)` via `HbbGeometry<T>::metric_sv` on the concatenated rows (`metric_sv(i, N + j)`); `obb_iou_f32(a, b, metric, same, out)` / `obb_iou_f64(...)` returning float64 `(N, M)` via `ObbGeometry<T>::metric_sv`, with `same=True` computing the upper triangle and mirroring it. GIL released.
- Produces (Python): `box_iou(a: ArrayLike, b: ArrayLike, *, metric: Metric = "iou", out: np.ndarray | None = None) -> np.ndarray`.

- [ ] **Step 1: Probe** (in the golden test module's helpers, not the package): for float32 and float64 input, `sv.box_iou_batch` and `sv.oriented_box_iou_batch` result dtypes; for OBB with `a` not `b`, which of row or column is the clipping subject (compare against `_core._obb_metric_f64` both ways); whether the diagonal of the `a is b` case is computed or set. Record in `semantics.md`.
- [ ] **Step 2: Tests** `test_pairwise_iou.py`: shape dispatch, mixed shapes and `(N, 8)` raise (message mentions `reshape(-1, 4, 2)`), NaN / inf raise, empty `(0, M)` and `(N, 0)`, `metric` validation, `out=` (wrong shape, dtype, non-contiguous, overlapping input → `ValueError`; a valid `out` is filled and returned), integer input converted to float64, integers beyond 2**53 raise, inverted boxes give the clamped-area value. `golden/test_pairwise_iou_golden.py`: bit-exact equality (`np.array_equal` and equal dtype) with supervision on random, touching, nested, zero-size and large-coordinate boxes, IoU and IoS, float32 and float64, OBB `a is b` and `a` vs `a.copy()` separately.
- [ ] **Step 3:** FAIL, then implement bindings and `_pairwise.py`; dtype rule: float32 / float64 boxes stay, every other real dtype goes to float64.
- [ ] **Step 4:** Tests pass; lint; commit `feat: fpp.box_iou, pairwise IoU/IoS on HBB and OBB with supervision semantics`.

### Task 5: `fpp.mask_iou` (D, masks)

**Files:**
- Modify: `include/fastpipo/masks/overlap.hpp`, `src/core/masks.cpp` (or the file that holds `pair_overlaps`), `src/bindings/module.cpp`, `python/fastpipo/_pairwise.py`, `python/fastpipo/__init__.py`
- Test: `tests/cpp/test_masks.cpp`, `tests/python/test_pairwise_iou.py`, `tests/python/golden/test_pairwise_iou_golden.py`

**Interfaces:**
- Consumes: `CropSet`, `count_type`, `overlap_value` (existing).
- Produces (C++): `void cross_overlaps(const CropSet& a, const CropSet& b, Metric metric, CountType type, double* out);` writing `(a.n, b.n)` row-major; pairs whose crop rectangles do not intersect get `overlap_value(0, ...)`.
- Produces (Python): `mask_iou(a: np.ndarray | CropMasks, b: np.ndarray | CropMasks, *, metric: Metric = "iou", out: np.ndarray | None = None) -> np.ndarray` (float64, or the dtype the Task 4 probe shows supervision returns).

- [ ] **Step 1: C++ test:** `cross_overlaps` equals `mask_overlap` on the concatenated set for every pair; zero-area masks give 0.
- [ ] **Step 2: Python tests:** dense / `CropMasks` in all four combinations give the same matrix; different image shapes raise; uint8 masks raise; empty sets; `out=` rules as in Task 4. Goldens: bit-exact against `sv.mask_iou_batch` (dense) and `sv.mask_iou_batch` on `CompactMask` (through `fastpipo.supervision.to_compact_mask`), IoU and IoS, images below and above 2**24 pixels (one small set of masks at 4096 × 4097 for the float64 branch).
- [ ] **Step 3:** FAIL, then implement; tests pass; lint; commit `feat: fpp.mask_iou, pairwise mask IoU/IoS with supervision semantics`.

### Task 6: Mask2Former golden, benchmarks, documents, version (A, E)

**Files:**
- Create: `tests/python/golden/test_mask2former_golden.py`, `benchmarks/results/v0.12/README.md` (+ JSON)
- Modify: `benchmarks/python/bench_masks.py` (new parts `iou`, `modes`, `window`), `README.md`, `CHANGELOG.md`, `docs/semantics.md`, `docs/decisions.md`, `docs/architecture.md` if the decoder description changes, `.kiro/steering/product.md`, `.kiro/steering/structure.md` (new files), version spots (`CMakeLists.txt`, `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`, `tests/python/test_greedy_nmm_validation.py`)

- [ ] **Step 1: Mask2Former golden** (importorskip transformers and torch): random `class_queries_logits` / `masks_queries_logits` in a `SimpleNamespace`, `Mask2FormerImageProcessor.post_process_instance_segmentation(..., target_sizes=[(h, w)], return_binary_maps=True)` against two `resize_masks` calls (bilinear to 384 × 384 with threshold 0, then `mode="nearest"` with threshold 0.5, `chain="direct"`), compared on the kept segments; the bilinear step allows the documented ambiguous pixels, the nearest step none.
- [ ] **Step 2: Benchmarks** in `bench_masks.py`, rows as in design E.1; run, write `benchmarks/results/v0.12/README.md` with machine, versions, threads, median and p95, labeled single-machine and not final.
- [ ] **Step 3: Docs:** README API section (`box_iou`, `mask_iou`, `mode=`, `outside=`), CHANGELOG `## 0.12.0 - unreleased`, decision-log rows for the 7 Dec 2026 decisions in the design (supervision pairwise rule and dtypes, `mode=` naming and the three modes, `outside=` rule and the prototype box rule, float64 for `box_iou`), remove the "does not implement nearest" sentence in `semantics.md`, steering status.
- [ ] **Step 4:** Version 0.12.0 everywhere; `python benchmarks/python/check_dist.py` (or the package job's command) passes.
- [ ] **Step 5: Verification:** C++ tests (normal and ASan), `-DFASTPIPO_WARNINGS_AS_ERRORS=ON` build in `/tmp/b-werror`, lint, full suite, torch / transformers goldens in `/tmp/mlvenv`, NumPy 1.26 venv `/tmp/np126` on the new test files. All green before the commit.
- [ ] **Step 6:** Commits `test: Mask2Former instance chain golden`, `bench: v0.12 pairwise, nearest and crop-window timings`, `docs: v0.12 documents and version 0.12.0`.

### Task 7: CI round on the developer's push

- [ ] The developer pushes and sends the logs. Read them (extract to `/tmp`), fix one commit per cause, repeat until every job is green.
