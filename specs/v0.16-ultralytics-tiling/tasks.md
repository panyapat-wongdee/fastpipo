# v0.16 Ultralytics-compatible Tiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ultralytics 8.4.222's tile layout and tile merge (boxes, xywhr, keypoints, masks, semantic and depth maps) as `fpp.tile_grid(semantics="ultralytics")`, `fpp.merge_tiles(semantics="ultralytics")` and `fpp.merge_tile_maps`, plus `fastpipo.ultralytics.register()` replacing `ultralytics.utils.ops.merge_tiles`, as version 0.16.0 (unreleased).

**Architecture:** Approach 1 of the design. Layout and merge orchestration are NumPy in a new `python/fastpipo/_ultra_tiles.py` (layout in `_tiling.py`); the fragment test and the lone-fragment coverage are one exact float32 C++ kernel; NMS reuses `tv_nms` (xyxy) and `_fast_nms` (xywhr) from v0.13. The adapter `python/fastpipo/ultralytics.py` converts torch payloads to NumPy, calls the native functions with private keywords for the reference's dtypes, and rebuilds the payload dict in torch.

**Tech Stack:** C++17, nanobind 3.1, NumPy ≥ 1.26, pytest, Catch2 v3; reference Ultralytics 8.4.222 with torch 2.11.0 CPU and torchvision 0.26.0 (`requirements-ml.txt`, job `golden-ml`).

**Spec:** `.kiro/specs/v0.16-ultralytics-tiling/design.md` (section letters A–E, the numbered merge steps 1–10 of "Merge of boxes", and probe numbers 1–3 refer to it).

## Global Constraints

- No golden or bit-exact value changes. New parameters are keyword-only; `merge_tiles(method=None)` resolves to `"greedy_nmm"` for SAHI and supervision. If an existing value changes, stop and report.
- Ultralytics is AGPL-3.0: read for behavior and run in tests only; never copy its code. The package never imports ultralytics or torch outside `fastpipo/ultralytics.py`, and there only inside functions. Runtime dependency stays `numpy>=1.26`.
- No Python or nanobind headers in `include/` or `src/core/`. C++17 only. `-ffp-contract=off` / `/fp:precise` stay PUBLIC. The new kernel lives in its own `src/core/*.cpp` (nanobind builds `module.cpp` with `-Os`); the binding releases the GIL.
- Native validation rules of `tech.md` (NaN/inf `ValueError`, N = 0 empty, `TypeError` vs `ValueError` through `_checks.py`); input arrays are never modified.
- Criteria: xyxy results bit-exact (keep, order, boxes, scores, classes, keypoints, mask rois); xywhr as v0.13 (probiou pairs within 1e-5 of the threshold and fragment margins within 1e-4 px are "ambiguous", counted and printed, at most 10 % of rows); maps bit-exact. Ties in score: torchvision's order as `docs/semantics.md` (v0.13 section) records; tied cases are ambiguous.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only. No `secret/`, weights, datasets, home paths or `semantic-review/` in commits. Goldens never download anything (`YOLO_OFFLINE=1`).
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests` (185 cases today); ASan `build/asan`; Ultralytics goldens in `/tmp/mlvenv` through `/tmp/ml_tests.sh <pytest args>`; NumPy 1.26 in `/tmp/v126`; full suite `/tmp/run_full.sh` (background; never run another `pip install .` meanwhile). Write scripts to `/tmp/*.py` instead of heredocs with pipes.
- Lint before each commit that touches C++: `clang-format --dry-run --Werror` on changed files, `clang-tidy -p /tmp/b-tidy --quiet` on changed `src/` files; `python -m mypy` and `tests/python/test_typing.py` on every commit (public functions annotated, `__all__` updated).

## Review Focus

- Objects larger than a tile, touching interior edges on two opposite sides, that no window sees whole: they must stay (not fragments) and survive NMS (Task 3: `test_object_larger_than_tile` golden).
- A fragment whose only covering kept box has a different class: restored, because the class offset separates the extents (Task 3: `test_lone_fragment_other_class` golden).
- `max_det` reached in the first NMS while lone fragments are restored, so the second NMS cuts again (Task 3: `test_max_det_both_passes` golden).
- Windows from another layout (SAHI tiles of unequal size) passed to `merge_tile_maps`, and an image smaller than the tile (pass-through): `ValueError` for unequal windows, input returned unchanged for pass-through (Task 4: `test_maps_unequal_windows`, `test_maps_pass_through`; Task 3: `test_pass_through_keeps_rows`).
- float16 payloads on a wide image: the class offset overflows to `inf` for high classes; the adapter must return what Ultralytics returns, not a float32 result (Task 5: `test_payload_float16_offset` golden).

---

### Task 1: Probes and `tile_grid(semantics="ultralytics")` (A, probes)

**Files:**
- Create: `benchmarks/python/probe_ultralytics_tiles.py`, `tests/python/test_tiling_ultralytics.py`, `tests/python/golden/test_tile_grid_ultralytics_golden.py`
- Modify: `python/fastpipo/_tiling.py`, `python/fastpipo/_types.py`, `docs/semantics.md`

**Interfaces:**
- Produces (Python): `tile_grid(image_shape, tile_size, *, overlap_ratio=None, overlap_px=None, order=None, semantics="sahi") -> Tiles` accepts `semantics="ultralytics"`; `Tiles(semantics="ultralytics")` is valid; `_tiling._SEMANTICS = ("sahi", "supervision", "ultralytics")`; `_types.TileSemantics = Literal["sahi", "supervision", "ultralytics"]` used by `tile_grid` and `Tiles` (the merge-function `Semantics` alias is unchanged).

- [ ] **Step 1: Probes** in `probe_ultralytics_tiles.py` (run in `/tmp/mlvenv`, one-line verdicts recorded in a new `docs/semantics.md` section "v0.16 Ultralytics tiling rules"): probe 1 (depth blend) and 2 (probs mean) of the design rerun; float16 keypoint shift `np.add(kp16, off32, out=kp16, casting="same_kind")` equals torch's in-place add on 100,000 values; float16 depth accumulation (`out16[win] += m16 * w32`) equals the reference; `fp16(c) * 7681` in NumPy equals torch for c = 0..79; `tv_nms_f32` on class-offset boxes equals `torchvision.ops.nms` on 10 random 5,000-box sets. If a probe fails, stop and report.
- [ ] **Step 2: Failing tests.** `test_tiling_ultralytics.py`: `test_ultralytics_validation` (`tile_size=None`, a pair `overlap_ratio`, `overlap_px`, ratio 1.0 or negative → `ValueError` naming the parameter; pair `tile_size` without `order` → `ValueError` as the other layouts); `test_ultralytics_small_image` (one window `(0, 0, W, H)`); `test_ultralytics_default_overlap` (0.2). Golden `test_tile_grid_ultralytics_golden.py`: `tile_windows` equals `tiles.xyxy` (as tuples, same order) for image sizes 1..1500 sampled on both axes (including smaller, equal, larger than the tile), tile sizes 320, 640, `(480, 640)` with `order="hw"`, overlaps 0, 0.1, 0.2, 0.25, 0.5, 0.75, 0.95 and values where `t * (1 - overlap)` ends in .5.
- [ ] **Step 3:** Run: FAIL. **Step 4:** Implement the rule of design "Layout" (Python `round`). **Step 5:** Pass (spike env, `/tmp/v126` native, ML venv golden), mypy, typing test.
- [ ] **Step 6:** Commit `feat: Ultralytics tile layout`.

### Task 2: Fragment kernel (B1 C++ part)

**Files:**
- Create: `include/fastpipo/algorithms/tile_fragments.hpp`, `src/core/tile_fragments.cpp`, `tests/cpp/test_tile_fragments.cpp`, `tests/python/test_tile_fragments_kernel.py`
- Modify: `CMakeLists.txt`, `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp`

**Interfaces:**
- Produces (C++), `namespace fastpipo`:
  - `void tile_fragments(const float* extents, const std::int64_t* window_of_row, std::size_t n, const float* windows, std::size_t t, float width, float height, std::uint8_t* fragment);` steps 4 of the design: candidate test against the row's own window (`x1 <= wx1 + 2`, `y1 <= wy1 + 2`, `x2 >= wx2 - 2`, `y2 >= wy2 - 2`, each only where that window coordinate differs from the border `(0, 0, W, H)`), then a candidate is a fragment when any window `w` has `(wx1 + 2 < x1 or wx1 == 0) and (wy1 + 2 < y1 or wy1 == 0) and (wx2 - 2 > x2 or wx2 == W) and (wy2 - 2 > y2 or wy2 == H)`. Every `+ 2` / `- 2` is a float32 operation. Plain loop over windows (T is small).
  - `void lone_fragments(const float* extents, const float* offsets, const std::int64_t* lone, std::size_t f, const std::int64_t* kept, std::size_t k, std::uint8_t* restore);` step 6: with `e = extent + offset` (all four coordinates, float32), `restore[i] = 1` when no kept row has `overlap > area / 2`, `overlap = max(min(e.x2, k.x2) - max(e.x1, k.x1), 0) * max(min(e.y2, k.y2) - max(e.y1, k.y1), 0)` and `area = (e.x2 - e.x1) * (e.y2 - e.y1)`, both float32, `area / 2` as float32 division.
- Produces (bindings): `_core.tile_fragments(extents (n, 4) f32, window_of_row (n,) i64, windows (t, 4) f32, width: float, height: float) -> bool (n,)`; `_core.lone_fragments(extents (n, 4) f32, offsets (n,) f32, lone (f,) i64, kept (k,) i64) -> bool (f,)`. Indices are checked in range (`std::invalid_argument`, `src/core/checks.hpp`).

- [ ] **Step 1: Failing tests.** Catch2: a box touching an interior edge and seen whole by the neighbor is a fragment; the same box at the image border is not; an object larger than both windows is not; equality at exactly `wx1 + 2` counts as touching (`<=`) and as not inside (`<`); float32 rounding of `+ 2` at 2^24 + 1; lone restore with no kept rows (all restored), with a kept row covering exactly half (not `>`: restored), with a different class offset (restored); n = 0, f = 0, k = 0; out-of-range indices throw. Python `test_tile_fragments_kernel.py`: both bindings against a NumPy brute force written in the test from the design's steps 4 and 6 on 2,000 random boxes over 24 windows, plus `hypothesis` cases.
- [ ] **Step 2:** Run: FAIL. **Step 3:** Implement and bind. **Step 4:** Pass, ASan (`[tile_fragments]`), `-Werror`, lint.
- [ ] **Step 5:** Commit `feat: C++ kernel for the Ultralytics tile fragment rule`.

### Task 3: `merge_tiles(semantics="ultralytics")` (B)

**Files:**
- Create: `python/fastpipo/_ultra_tiles.py`, `tests/python/golden/ultralytics_tiles_reference.py`, `tests/python/test_merge_tiles_ultralytics.py`, `tests/python/golden/test_merge_tiles_ultralytics_golden.py`
- Modify: `python/fastpipo/_tiles.py` (`method=None`, `max_det`, dispatch, overloads, docstring), `python/fastpipo/_types.py`, `tests/python/test_v010_api.py`

**Interfaces:**
- Consumes: `tile_fragments`, `lone_fragments` (Task 2); `_core.tv_nms_f32` and `_decode_detect._fast_nms(boxes, scores, threshold, limit)` (v0.13); `Tiles` (Task 1).
- Produces (Python): `merge_tiles(..., method: str | None = None, ..., max_det: int | None = None)`; `_TILE_METHODS` unchanged, `_METHOD_ONLY`-style check: `max_det` only with `semantics="ultralytics"` (`TypeError`). `_ultra_tiles.merge(boxes, scores, class_ids, *, tile_counts, windows, image_shape, threshold, class_agnostic, max_det, keypoints, masks, _offsets=None) -> MergeResult`, where `_offsets` `(N,)` float32 is the adapter's class offset (when None: `float32(class_ids) * float32(0 if agnostic else 2 * max(H, W) + 1)`). The overload for `semantics="ultralytics"` returns `MergeResult`; `groups` are singletons (as `fpp.nms`), `xyxy` is None.
- Produces (tests): `ultralytics_tiles_reference.py` with `payloads(rng, windows, shape, *, n_per_tile, kind, dtype, classes) -> list[dict]` building torch payloads (seam objects cut by neighbours, objects larger than a tile, border boxes, empty tiles; `kind` in `"xyxy"`, `"xywhr"`, `"pose"`, `"seg_dense"`, `"seg_local"`), `flatten(payloads, windows) -> dict` giving the native arrays, and `compare(result, reference_dict, *, rotated) -> (ambiguous: int)` asserting the criteria of the Global Constraints.

- [ ] **Step 1: Failing native tests** `test_merge_tiles_ultralytics.py`: validation (`method="greedy_nmm"` with ultralytics → `ValueError`; `max_det` with SAHI → `TypeError`; `max_det` 0 / bool / float → `ValueError` / `TypeError`; `(T, 2)` offsets → `ValueError`; `(N, 4, 2)` → `ValueError`; `(N, 5)` with SAHI → `ValueError`; `metric="oks"` → `ValueError`; `image_shape` with a `Tiles` → `ValueError` as today); `method=None` gives today's results for SAHI and supervision on an existing case; `test_pass_through_keeps_rows`; empty tiles and N = 0; inputs unchanged; masks carried as `CropMasks` moved and clipped (against a hand case).
- [ ] **Step 2: Failing goldens** `test_merge_tiles_ultralytics_golden.py` against `ops.merge_tiles` on `payloads(...)`: images 1000 × 700 and 3840 × 2160, tile 320 and 640, overlaps 0.2 and 0.5, per-class and agnostic, `iou` 0.5 and 0.7, `max_det` 300 and 20, xyxy and xywhr, keypoints (K = 17, D = 3), dense and box-local masks (rois and frame equal); named cases `test_object_larger_than_tile`, `test_lone_fragment_other_class`, `test_max_det_both_passes`, `test_border_boxes_are_not_fragments`.
- [ ] **Step 3:** Run: FAIL. **Step 4:** Implement steps 1–10 of the design in `_ultra_tiles.py` (float32 boxes, the shift, extents with NumPy `cos`/`sin` for xywhr in the expression order of `xywhr2xyxyxyxy` as read, the kernel, the two NMS passes, keypoints, masks through the existing crop move/clip of the supervision masks path) and the dispatch in `_tiles.py`. **Step 5:** Pass (spike env, `/tmp/v126`, ML venv), mypy, typing test, `test_v010_api.py` updated for `method=None`.
- [ ] **Step 6:** Commit `feat: merge_tiles with Ultralytics semantics`.

### Task 4: `fpp.merge_tile_maps` (C1, C3)

**Files:**
- Modify: `python/fastpipo/_ultra_tiles.py`, `python/fastpipo/__init__.py`, `python/fastpipo/_types.py`
- Create: `tests/python/test_merge_tile_maps.py`, `tests/python/golden/test_merge_tile_maps_golden.py`

**Interfaces:**
- Produces (Python): `merge_tile_maps(maps: Sequence[ArrayLike], tiles: Tiles | ArrayLike, *, mode: Literal["blend", "center"], image_shape: tuple[int, int] | None = None) -> np.ndarray`, exported; `_types.MapMode = Literal["blend", "center"]`. `blend`: float16 / float32 / float64 maps, accumulate in the maps' dtype, divide by float32 weights (NumPy promotion), other dtypes `TypeError`. `center`: any integer or float dtype, output in that dtype. All maps one dtype (`ValueError`). The docstring states the probabilities rule (C3: `np.mean(probs, axis=0)`, last bits may differ from torch).

- [ ] **Step 1: Failing tests.** Native: `test_maps_unequal_windows`, `test_maps_pass_through` (one full window returns a copy equal to the map), shape mismatch with its window, mixed dtypes, `mode` unknown, bool maps for `blend` → `TypeError`, a `(T, 4)` array without `image_shape` → `ValueError`, inputs unchanged. Golden: `semantic_mask` int32 and uint8 and `depth` float16, float32, float64 against `ops.merge_tiles` on 1000 × 700 and 3840 × 2160 with tiles 320 and 640, bit-exact and same dtype.
- [ ] **Step 2:** Run: FAIL. **Step 3:** Implement (NumPy, window order). **Step 4:** Pass, mypy, typing.
- [ ] **Step 5:** Commit `feat: merge_tile_maps for semantic and depth tiles`.

### Task 5: `fastpipo.ultralytics` adapter (C2)

**Files:**
- Create: `python/fastpipo/ultralytics.py`, `tests/python/test_ultralytics_adapter.py`, `tests/python/golden/test_ultralytics_adapter_golden.py`
- Modify: `benchmarks/python/check_dist.py` only if the module list is checked there, `tests/python/test_typing.py` if modules are enumerated

**Interfaces:**
- Consumes: `_ultra_tiles.merge(..., _offsets=)` (Task 3), `merge_tile_maps` (Task 4).
- Produces (Python): `register() -> Callable` (replaces `ultralytics.utils.ops.merge_tiles`; a second call returns the same original; logs a `logging` warning when `ultralytics.__version__ != "8.4.222"`), `unregister(original: Callable | None = None) -> None`, `merge_tiles_payloads(predictions: list[dict], windows: list[tuple], shape: tuple[int, int], iou: float, agnostic: bool, max_det: int) -> dict` with the reference's signature and output types: boxes `.float()`, `conf`, `cls` and every other key in their dtype indexed with `keep` in torch, keypoints shifted in their dtype, masks as box-local `(rois, masks, frame)` per step 9, `probs` via `torch.stack(...).mean(0)`, other dense keys via `merge_tile_maps` (key chosen as `next(iter(first))`, `semantic_mask` → `"center"`, else `"blend"`), tensors returned on the input device.

- [ ] **Step 1: Failing native tests** `test_ultralytics_adapter.py` (stub `ultralytics.utils.ops` module in `sys.modules`, no torch needed for these): `register` / `unregister` idempotence and restore, the version warning, `unregister()` without `register()` is a no-op; the package imports without torch and ultralytics (`sys.modules["torch"] = None`).
- [ ] **Step 2: Failing goldens** `test_ultralytics_adapter_golden.py`: `merge_tiles_payloads` equals `ops.merge_tiles` on Task 3's payloads (xyxy bit-exact, xywhr with the ambiguity rule) with `feats` and an extra column carried; `test_payload_float16_offset` (float16 payloads on 3840 × 2160 with classes 0..79, including the `inf` offsets); probs and dense keys; `Results.merge_tiles` with results carrying `_loose`, with `register()` against without; `model.predict(source, tile=640, conf=0.001)` with and without `register()` on `YOLO("yolo26n.yaml")`, `-obb`, `-pose`, `-seg`, `-sem`, `-depth`, `-cls` (random weights, `torch.manual_seed(0)`, CPU), comparing every `Results` tensor (boxes, obb, keypoints, masks `data`, semantic, depth, probs); `model.val(data=..., tile=640)` for detect on a two-image dataset written to `tmp_path` (metrics equal).
- [ ] **Step 3:** Run: FAIL. **Step 4:** Implement. **Step 5:** Pass in the ML venv and the spike env (native tests), mypy, typing.
- [ ] **Step 6:** Commit `feat: fastpipo.ultralytics adapter for tiled predict and val`.

### Task 6: Benchmarks, documents, decision log and version (D3, E)

**Files:**
- Create: `benchmarks/python/bench_ultralytics_tiles.py`, `benchmarks/python/summarize_v0_16.py`, `benchmarks/results/v0.16/{ultralytics_tiles.json,README.md}`
- Modify: `docs/{semantics.md,architecture.md,decisions.md}`, `README.md`, `CHANGELOG.md`, `.kiro/steering/{product.md,structure.md}`, version files (`CMakeLists.txt`, `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`, `tests/python/test_greedy_nmm_validation.py`, `tests/cmake/consumer/CMakeLists.txt`)

- [ ] **Step 1: Benchmarks** on a clean tree, levels reported separately, median and p95, machine, library versions, thread count: level 1 the fragment kernel; level 2 `merge_tiles` and `merge_tiles_payloads` against `ops.merge_tiles` at 1k, 2k, 5k, 20k boxes on seam and clustered sets (`benchmarks/datasets/synthetic.py`), CPU; level 3 `model.predict(tile=640)` with and without `register()` on VisDrone images with `~/datasets/models/visdrone-yolo26n.pt` (not committed), GPU if available, else CPU labeled. `summarize_v0_16.py` writes the README tables. No speed gate.
- [ ] **Step 2: Documents.** `docs/semantics.md` v0.16 section complete (layout, steps 1–10, dtypes, maps, probe results, the xywhr and CUDA limits); `docs/architecture.md` the kernel and modules; README an Ultralytics section (array path, `register()`, the measured gain stated with its limits) and "The problem" naming Ultralytics' tiling; CHANGELOG `## 0.16.0 - unreleased`; decision-log rows dated the day of the commit for every item of design E2, each new, none edited; `product.md` (v0.15 CI green 9 Dec 2026; v0.16 implemented, unreleased; scope line), `structure.md` new files.
- [ ] **Step 3: Version** 0.16.0 everywhere 0.15.0 was bumped; `check_dist.py` passes on a built wheel and sdist.
- [ ] **Step 4: Full verification.** `/tmp/run_full.sh` (spike env and ML venv), `/tmp/v126` native suite, the no-cv2 / no-torch simulation (`/tmp/nocv.py`), C++ normal, ASan, `-Werror`, clang-format, clang-tidy, mypy. All green; counts recorded.
- [ ] **Step 5:** Commit `bench: v0.16 Ultralytics tiling results` and `docs: v0.16 documents and version 0.16.0`.

### Task 7: Developer CI round

- [ ] The developer pushes and sends the CI logs. Fix one commit per cause, never push. Likely risks: the YAML-built models on the `golden-ml` runner (memory, time), the wheel test venv without torch (adapter tests must skip on `importorskip("torch")` / `"ultralytics"` where they need them), macOS / Windows float differences in the kernel (none expected: comparisons and float32 adds only).
