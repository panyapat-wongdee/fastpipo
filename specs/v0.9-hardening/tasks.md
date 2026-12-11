# v0.9 Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every place where code, CI or docs contradict the project's own rules, make CI fail when a reference is missing, and make the release workflow safe, as version 0.9.0.

**Architecture:** C++ fixes go into the core (`src/core/`, `include/fastpipo/`) with checks that throw `std::invalid_argument` (nanobind maps it to `ValueError`); binding-only checks go into `src/bindings/module.cpp`. Python validation lives in `python/fastpipo/_api.py` helpers used by the native functions only. CI strictness comes from one pytest hook driven by `FASTPIPO_REQUIRE_REFERENCES`.

**Tech Stack:** C++17, nanobind 3.1, scikit-build-core 1.1.2, CMake ≥ 3.26, Catch2 3.8.1, pytest 9, hypothesis, GitHub Actions, cibuildwheel 4.3.5.

**Spec:** `.kiro/specs/v0.9-hardening/design.md` (section letters A–I below refer to it).

## Global Constraints

- Runtime dependency stays `numpy>=1.26`. No Python or nanobind headers in `include/` or `src/core/`. `-ffp-contract=off` stays.
- English only in the repository. No weights, datasets, home paths or `secret/` content committed.
- No golden or bit-exact result may change. If a fix changes one, stop and report; never loosen a tolerance or add a skip.
- Strict validation (B2, B3) applies to native `fpp.*`, `merge_tiles` and v0.7/v0.8 classes/decoders only; drop-ins (`fastpipo.ensemble_boxes`, `fastpipo.sahi`, `fastpipo.supervision`) keep the reference's handling.
- Reference pins do not change (v0.16). ML pins: `torch==2.11.0`, `torchvision==0.26.0` (CPU index `https://download.pytorch.org/whl/cpu`), `ultralytics==8.4.222`, `transformers==5.26.0`.
- Build pins (`requirements-build.txt`): `scikit-build-core==1.1.2`, `nanobind==3.1.0`, `cmake==4.4.5`, `ninja==1.13.2`. Backend bounds `scikit-build-core>=1.1,<2`, `nanobind>=3.1,<4`.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests`; ASan `build/asan`.

## Review Focus

- A Python list of numbers (`[[0, 0, 1, 1]]`, `[0.9]`) must keep working after B2; only numeric-kind arrays pass, lists are converted first. Test in Task 5.
- An `(N, 4)` int32 or float16 box array (allowed, converted) must not be caught by the new `TypeError`; bool must be. Test in Task 5.
- Drop-ins with truthy options (`ensemble_boxes.weighted_boxes_fusion(..., allows_overflow=1)`, SAHI `class_agnostic=1`) must behave exactly as before. Test in Task 5.
- The new C++ finiteness and range checks must not change results for valid inputs at any N (grid and brute force paths). Covered by the full suite in Task 3, plus a level-1 timing check.
- `FASTPIPO_REQUIRE_REFERENCES` must not fail skips that are not import skips (missing `VD_MODEL`, platform). Test in Task 7.

---

### Task 1: WBF zero-area boxes use brute force (A1, H1)

**Files:**
- Modify: `src/core/fusion.cpp` (around line 234, `eb_fuse` WBF mode `use_index`)
- Test: `tests/cpp/test_fusion.cpp`, `tests/python/golden/test_wbf_eb_golden.py`

**Interfaces:**
- Produces: no API change; `eb_fuse` result is independent of `PairSearch` for any input.

- [ ] **Step 1: Write the failing tests**

C++ (`test_fusion.cpp`, new `TEST_CASE("eb_fuse index equals brute force with zero-area and inverted boxes")`): 100 boxes, half zero-area (`x1==x2`), a quarter inverted (`x2<x1`, signed areas that cancel with a neighbor), distinct scores; run `PairSearch::Brute`, `Grid`, `Auto`; `REQUIRE` identical cluster count, boxes and scores across the three.

Python (`test_wbf_eb_golden.py`, new `test_zero_area_boxes_across_index_threshold`): `b = [[.1,.1,.1,.1],[.5,.5,.5,.5]]*40`, `s = linspace(1,.2,80)`, for `n in (10, 63, 64, 80)`: `fpp.weighted_boxes_fusion(b[:n], s[:n], semantics="ensemble_boxes", iou_threshold=0.5)` equals `ensemble_boxes.weighted_boxes_fusion([b[:n]], [s[:n]], [zeros], iou_thr=0.5)` bit for bit (boxes, scores, labels; NaN positions equal).

- [ ] **Step 2: Run to verify they fail**

Run: `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests "eb_fuse index equals brute force with zero-area and inverted boxes"` and `python -m pytest tests/python/golden/test_wbf_eb_golden.py -k zero_area -q`
Expected: FAIL (64 clusters vs 1 at n=64).

- [ ] **Step 3: Implement** — in `eb_fuse` WBF mode, set `use_index = false` for a bucket when any box has `(x2 - x1) * (y2 - y1) <= 0` in the dtype the IoU uses (same rule as `eb_nms` in `soft_nms.cpp` ~381). Check the oriented and `sv_wbf` paths for the same `0/0` case; apply the same guard if their index can miss a NaN-joined pair.

- [ ] **Step 4: Run tests to verify they pass** (same commands; also `ASan build/asan`). Expected: PASS.

- [ ] **Step 5: Commit** `fix: WBF uses brute force for buckets with zero-area boxes`

### Task 2: Binding bounds checks (A2, A3, A6)

**Files:**
- Modify: `src/bindings/module.cpp` (`decode_threshold_py` ~642, `oriented_result_py` ~462, `join_*_py` ~449–458, casts ~546–746), `src/core/oriented_fusion.cpp` (~220, ~335) if the assigned-row check belongs in the class
- Test: `tests/python/test_v09_bindings.py` (new)

**Interfaces:**
- Produces: `checked_i32(std::int64_t v, const char* name) -> std::int32_t` (static helper in `module.cpp`, throws `std::invalid_argument("<name> exceeds 2**31 - 1")`).

- [ ] **Step 1: Write the failing tests** (`test_v09_bindings.py`, each uses `fastpipo._core` directly):
  - `test_decode_threshold_rejects_out_of_range_bounds`: bounds rows with a negative start, end > size, start > end → `pytest.raises(ValueError)`; run each case in a subprocess (`subprocess.run([sys.executable, "-c", ...])`) so a segfault fails the test instead of killing pytest; assert return code 0 and "ValueError" in the output.
  - `test_oriented_result_rejects_wrong_width`: `result(1000)` on a fusion of width 12 → `ValueError`.
  - `test_oriented_join_rejects_assigned_row`: `join_quad(0, 0)` after row 0 is in a cluster → `ValueError`, then `result()` returns (subprocess with `timeout=30`).
  - `test_int32_overflow_is_value_error`: call one binding that casts a size with a dimension argument of `2**31` (pick the cheapest one that takes a size argument without allocating it) → `ValueError` mentioning the argument name.

- [ ] **Step 2: Run to verify they fail**: `python -m pytest tests/python/test_v09_bindings.py -q` → FAIL (segfault/timeout/no error).

- [ ] **Step 3: Implement** range checks in `decode_threshold_py`, stored-width use and assigned-row rejection for `EbOrientedFusion`, and replace every unchecked `int64 -> int32` cast in `module.cpp` with `checked_i32`.

- [ ] **Step 4: Rebuild and run** the new file plus `tests/python/golden/test_wbf_rotated_golden.py tests/python/golden/test_wbf_quadrangle_golden.py tests/python/test_decode_maps.py` → PASS.

- [ ] **Step 5: Commit** `fix: bounds checks in the bindings (decode_threshold, EbOrientedFusion, int32 sizes)`

### Task 3: Core preconditions (A4)

**Files:**
- Create: `src/core/checks.hpp` (internal, `namespace fastpipo::detail`)
- Modify: `src/core/merge.cpp`, `src/core/soft_nms.cpp`, `src/core/fusion.cpp`, `src/core/fusion_nd.cpp`, `src/core/oriented_fusion.cpp`, `src/core/masks.cpp` (entry points called by the bindings)
- Test: `tests/cpp/test_checks.cpp` (new; add to `tests/cpp/CMakeLists.txt`)

**Interfaces:**
- Produces (`src/core/checks.hpp`):
  - `template <class T> void require_finite(const T* v, std::size_t n, const char* name);`
  - `void require_in_range(double v, double lo, double hi, const char* name);`
  - `void require_indices(const std::int64_t* idx, std::size_t n, std::size_t bound, const char* name);`
  - `void require_permutation(const std::int64_t* p, std::size_t n, const char* name);`
  All throw `std::invalid_argument` with a message naming `name`.

- [ ] **Step 1: Write the failing tests** (`test_checks.cpp`):
  - `merge` with supervision semantics and threshold −0.5 throws `std::invalid_argument` (both `PairSearch::Grid` and `Brute`).
  - `merge`, `eb_nms`, `sv_wbf` with a NaN score throw `std::invalid_argument`.
  - `eb_fuse` with `class_ids == nullptr`: matches the sibling functions' contract (if siblings treat null as one class, assert result equals all-zero class ids; that is the expected choice unless the binding never passes null).
  - A visit order that is not a permutation throws.
  - Each helper: one passing and one throwing case.
  Threshold ranges per entry point are the ones the Python layer enforces today for the same function (read `_check_options` and the fusion/soft-NMS wrappers).

- [ ] **Step 2: Run to verify they fail**: `./build/cpp/tests/cpp/fastpipo_tests "[checks]"` → FAIL.

- [ ] **Step 3: Implement** the helpers and call them at the top of each entry point.

- [ ] **Step 4: Verify**: C++ suite (normal + ASan) passes; full Python suite in the background (`nohup python -m pytest -q -p no:cacheprovider tests/python > /tmp/v09_t3.log 2>&1 &`) → 0 F/E; level 1 timing: `python benchmarks/python/bench_postprocess.py` level 1 on the uniform and seam sets at 5,000 and 20,000 boxes before and after (stash) → within the noise band (≥ 0.95×).

- [ ] **Step 5: Commit** `fix: the C++ core validates its own preconditions`

### Task 4: `pack` clamping and atomic SIMD switches (A5, A7)

**Files:**
- Modify: `include/fastpipo/preprocess/pack.hpp` (~105–141, `simd_enabled` ~114), `src/core/masks.cpp` (~202), `src/bindings/module.cpp` (setters)
- Test: `tests/cpp/test_pack.cpp`, `tests/python/test_pack_kernel.py`

**Interfaces:**
- Produces: `std::atomic<bool>& simd_enabled()` in `pack.hpp` and the masks switch; setters keep their Python names (`_core._masks_set_simd`, and the pack equivalent).

- [ ] **Step 1: Write the failing tests**: C++ `TEST_CASE("pack clamps out-of-range and NaN", "[pack]")` — inputs `{-1e9, -1, 0, 127.5, 255, 300, 1e9, NaN, +inf, -inf}` to uint8, int8, uint16 (all target types `pack` supports), scalar and AVX2 path both: results equal `clamp(round_rule(v), lo, hi)` with NaN → `lo`, and the two paths are equal element-wise. Python `test_pack_clamp_matches_scalar` the same through `_core`.
- [ ] **Step 2: Run** `./build/cpp/tests/cpp/fastpipo_tests "[pack]"` → FAIL (300 → 44 on x86).
- [ ] **Step 3: Implement** clamp before the cast on both paths (keep the existing rounding rule for in-range values), and `std::atomic<bool>` with `memory_order_relaxed` loads/stores for both switches.
- [ ] **Step 4: Verify** C++ (normal + ASan), `tests/python/test_pack_kernel.py tests/python/test_preprocess_cases.py tests/python/golden/test_preprocess_golden.py tests/python/test_bilinear_kernel.py` → PASS (in-range results unchanged).
- [ ] **Step 5: Commit** `fix: pack clamps out-of-range and NaN values the same on every path; atomic SIMD switches`

### Task 5: Python validation (B1–B4)

**Files:**
- Modify: `python/fastpipo/_api.py` (new helpers, `_prepare_boxes`), `_soft_nms.py`, `_fusion.py`, `_fusion_nd.py` (if separate), `_tiles.py`, `_mask_merge.py`, `_meta.py` (`to_original`, `to_input`), `_decode.py`, `_classify.py`, `_preprocess.py` (boolean options), docstrings of `weighted_boxes_fusion` / `non_maximum_weighted`
- Test: `tests/python/test_v09_validation.py` (new)

**Interfaces:**
- Produces (`_api.py`):
  - `_as_numeric(x, name: str) -> np.ndarray` — `np.asarray(x)`; raises `TypeError(f"{name} must be a numeric array, got dtype {dtype}")` unless `dtype.kind in "iuf"`; an empty `(0,)` array is returned as is.
  - `_check_bool(value, name: str) -> bool` — accepts `bool`/`np.bool_`, else `TypeError(f"{name} must be a bool, got {type}")`.
  - Empty rule: an input of shape `(0,)` is treated as `(0, 4)` HBB (or the empty form of the function's geometry).

- [ ] **Step 1: Write the failing tests** (`test_v09_validation.py`, parametrized over `fpp.nms`, `greedy_nmm`, `nmm`, `soft_nms`, `weighted_boxes_fusion`, `non_maximum_weighted`, `merge_tiles` where applicable):
  - `test_empty_list_is_n_zero`: `f([], [])` returns the same as `f(np.zeros((0,4),np.float32), np.zeros(0,np.float32))`; `ImageMeta(...).to_original([])` returns shape `(0, 4)`.
  - `test_non_numeric_dtypes_raise_type_error`: boxes or scores of dtype complex, object, `<U1`, bool → `TypeError`.
  - `test_lists_int_and_float16_still_work`: `[[0,0,10,10]]` lists, int32 and float16 arrays give the same result as float32.
  - `test_truthy_options_raise`: `class_agnostic="no"`, `class_agnostic=1` on native functions → `TypeError`; `np.bool_(True)` works.
  - `test_drop_ins_keep_reference_handling`: `fastpipo.ensemble_boxes.weighted_boxes_fusion(..., allows_overflow=1)` equals the reference's result; SAHI `FastNMSPostprocess(class_agnostic=1)` runs and equals SAHI's `NMSPostprocess(class_agnostic=1)` (importorskip sahi).
  - `test_zero_scores_follow_reference`: native `semantics="ensemble_boxes"` WBF and NMW with all-zero scores equal ensemble-boxes (NaN boxes) and emit `RuntimeWarning`.
- [ ] **Step 2: Run** `python -m pytest tests/python/test_v09_validation.py -q` → FAIL.
- [ ] **Step 3: Implement** helpers and use them in every native entry point; drop-ins convert with `bool(...)` before calling native functions.
- [ ] **Step 4: Verify** the new file and `tests/python/test_*validation*.py tests/python/test_edge_cases.py tests/python/golden/test_adapter_*.py tests/python/golden/test_ensemble_boxes_dropin.py` → PASS.
- [ ] **Step 5: Commit** `fix: N=0 from empty lists, numeric dtypes only, strict booleans in the native API`

### Task 6: Missing golden tests (D3, H2)

**Files:**
- Create: `tests/python/golden/test_nms_torchvision.py`, `tests/python/golden/test_mask_pixel_count_boundary.py`
- Modify: `docs/semantics.md` (torchvision tie at IoU == threshold)

- [ ] **Step 1: Write the tests**
  - `test_nms_torchvision.py` (`pytest.importorskip("torchvision")`): datasets `uniform`, `seam`, `clustered` from `benchmarks/datasets/synthetic.py` at 500 / 2,000 / 5,000 boxes, distinct scores, thresholds 0.5 and 0.7; `fpp.nms(..., semantics="sahi")` keep set equals `torchvision.ops.nms` keep set (agnostic) and `batched_nms` (class-aware). Pairs with `|IoU − thr| < 1e-6` (compute IoU in float32 as torchvision does) are counted as ambiguous and excluded; assert ambiguous count is reported (print) and non-ambiguous sets equal. One explicit case with IoU exactly equal to the threshold documents the difference (torchvision keeps both; assert that fact, mark it in the test name `test_iou_equal_threshold_differs`).
  - `test_mask_pixel_count_boundary.py` (`importorskip("supervision")`): two overlapping dense masks of shape `(4096, 4096)` (H×W = 2²⁴) and `(4096, 4097)`; `fpp.nms(..., masks=)` and `fpp.greedy_nmm(..., masks=, semantics="supervision")` equal supervision 0.32.3's mask NMS / NMM on the same detections; choose overlap so the IoU lies within float32 rounding of the threshold on one side (the case the switch exists for).
- [ ] **Step 2: Run** both files → expected PASS on the current code (they pin existing behavior). If either fails, stop and report: it is a real mismatch.
- [ ] **Step 3: Document** the IoU-equal-threshold rule in `docs/semantics.md` (NMS section).
- [ ] **Step 4: Commit** `test: torchvision NMS golden test; mask pixel-count boundary at 2**24`

### Task 7: Test infrastructure (D1, D9) and the ML requirements

**Files:**
- Modify: `tests/python/conftest.py`, `tests/python/test_performance_guards.py`
- Create: `requirements-ml.txt`, `tests/python/test_require_references.py`

**Interfaces:**
- Produces: env var `FASTPIPO_REQUIRE_REFERENCES` (comma-separated top-level module names or `all`); a skip whose reason starts with `could not import '<mod>'` (pytest's `importorskip` wording) fails when `<mod>`'s top-level name is required. Hooks: `pytest_runtest_makereport` (hookwrapper) and `pytest_collectreport`.

- [ ] **Step 1: Write the failing test** `test_require_references.py` with `pytester`: a test file with `pytest.importorskip("not_a_module_xyz")` and one with `pytest.skip("no VD_MODEL")`; with `FASTPIPO_REQUIRE_REFERENCES=not_a_module_xyz` → the first fails, the second skips; with `all` → same; unset → both skip; module-level `importorskip` (collection skip) also fails when required. Copy the hook into the pytester run via `pytester.makeconftest(Path(conftest).read_text())`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the hook; in `test_performance_guards.py` add `pytestmark = pytest.mark.skipif(os.environ.get("CIBUILDWHEEL") == "1", reason="wall-clock guards do not run in cibuildwheel")`. Create `requirements-ml.txt`:
  ```
  --extra-index-url https://download.pytorch.org/whl/cpu
  torch==2.11.0+cpu
  torchvision==0.26.0+cpu
  ultralytics==8.4.222
  transformers==5.26.0
  ```
- [ ] **Step 4: Verify**: `python -m pytest tests/python/test_require_references.py -q` → PASS. Then the CPU-only ML check: `python3.12 -m venv /tmp/mlvenv && /tmp/mlvenv/bin/pip install -r requirements-build.txt` (Task 8 creates it; if Task 8 is not done, install the pins from Global Constraints) `numpy<2.6 && /tmp/mlvenv/bin/pip install --no-build-isolation . && /tmp/mlvenv/bin/pip install -r requirements-test.txt -r requirements-ml.txt`, then in the background `FASTPIPO_REQUIRE_REFERENCES=all HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 /tmp/mlvenv/bin/python -m pytest tests/python -q -p no:cacheprovider > /tmp/v09_ml.log 2>&1` → 0 F/E. Any golden failure on CPU builds: stop and report.
- [ ] **Step 5: Commit** `test: FASTPIPO_REQUIRE_REFERENCES turns missing references into failures; ML requirements; no wall-clock guards in cibuildwheel`

### Task 8: Build and licenses (C1–C3, E)

**Files:**
- Modify: `CMakeLists.txt` (`cmake_minimum_required`), `pyproject.toml` (`[build-system]`, `[project] license`/`license-files`, `[tool.scikit-build] cmake.version`, `minimum-version = "1.1"`, `[tool.cibuildwheel] environment` with `PIP_CONSTRAINT`), `python/fastpipo/_fusion_exact.py`, `_oriented_fusion.py`, `ensemble_boxes.py` (header comments)
- Create: `requirements-build.txt`, `LICENSES/nanobind.txt`, `LICENSES/robin-map.txt`, `LICENSES/supervision.txt`, `LICENSES/ensemble-boxes.txt`

- [ ] **Step 1: Write the check** as a script `benchmarks/python/check_dist.py` (runs in CI job `package`, Task 9): given a wheel and an sdist, assert both contain `LICENSE` and the four `LICENSES/*` files, the wheel contains no `tests/` or `benchmarks/` paths, and print the file list. Run it on a wheel built from the current tree → FAIL (licenses missing).
- [ ] **Step 2: Implement**: CMake 3.26 in both places; backend bounds; `requirements-build.txt` with the pins from Global Constraints; license texts copied verbatim from the upstream repositories at the versions used (nanobind 3.1.0 `LICENSE`, robin-map at the commit nanobind 3.1.0 vendors, supervision 0.32.3 `LICENSE.md`, ensemble-boxes 1.0.11 `LICENSE`), each starting with a line naming the project and URL; PEP 639 `license = "MIT"` and `license-files = ["LICENSE", "LICENSES/*"]` (remove the `License ::` classifier if scikit-build-core rejects both); source headers point to their `LICENSES/` file; cibuildwheel `environment = { PIP_CONSTRAINT = "{project}/requirements-build.txt" }` (verify the path form cibuildwheel 4.3.5 accepts, and that the build log prints the pinned versions).
- [ ] **Step 3: Verify**: `rm -rf /tmp/dist09 && PIP_CONSTRAINT=requirements-build.txt python -m build --outdir /tmp/dist09 .` then wheel from the sdist, `python -m twine check --strict /tmp/dist09/*`, `python benchmarks/python/check_dist.py /tmp/dist09/*.whl /tmp/dist09/*.tar.gz` → PASS; `abi3audit` on the cp312 wheel (`pip install abi3audit` in a temp venv) → `is_abi3: true`; the build log shows the pinned scikit-build-core and nanobind versions.
- [ ] **Step 4: Commit** `build: CMake 3.26, bounded build backend, pinned build tools, third-party licenses in the wheel`

### Task 9: CI and release workflows (D1–D8, F1–F6)

**Files:**
- Modify: `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.github/workflows/upstream.yml`, `.github/dependabot.yml`, `CONTRIBUTING.md` (new "Releasing" section)

- [ ] **Step 1: ci.yml**:
  - every job: `timeout-minutes` (test 60, test-arm 75, golden-ml 75, cpp-sanitizers 45, package 30), `actions/setup-python` `cache: pip` with `cache-dependency-path` on the requirements files; top-level `concurrency: { group: ci-${{ github.ref }}, cancel-in-progress: ${{ github.ref != 'refs/heads/main' }} }`.
  - build tools from `requirements-build.txt` in every job (the NumPy pin stays a separate install).
  - `FASTPIPO_REQUIRE_REFERENCES: sahi,supervision,numba,ensemble_boxes,hypothesis,shapely,cv2` on `test` and `test-arm` run steps.
  - `test-arm`: after the Python tests, `cmake -S . -B build-cpp -G Ninja -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build-cpp && ctest --test-dir build-cpp --output-on-failure`.
  - `cpp-sanitizers`: matrix `build_type: [Debug, RelWithDebInfo]`.
  - new `golden-ml` (py3.12, `numpy<2.6`, `requirements-test.txt` + `requirements-ml.txt`, env `FASTPIPO_REQUIRE_REFERENCES: all`, `HF_HUB_OFFLINE: 1`, `YOLO_OFFLINE: 1`, full `tests/python`).
  - new `package`: `PIP_CONSTRAINT=requirements-build.txt python -m build`, wheel from the sdist, `twine check --strict`, `abi3audit --strict` on the cp312 wheel, `python benchmarks/python/check_dist.py`.
- [ ] **Step 2: release.yml**:
  - `check-version`: `grep -Eq "^## $tag - [0-9]{4}-[0-9]{2}-[0-9]{2}$" CHANGELOG.md`.
  - `sdist` job builds with `PIP_CONSTRAINT=requirements-build.txt`.
  - new `golden` job (`needs: wheels`): download `wheels-x86_64`, install the cp312 abi3 wheel, `requirements-test.txt` + `requirements-ml.txt`, run full `tests/python` with `FASTPIPO_REQUIRE_REFERENCES: all` and the offline vars; `publish-pypi` and `publish-testpypi` add `golden` to `needs`.
  - `pypa/gh-action-pypi-publish` pinned to the SHA of its newest `v1.x` release (look up with `git ls-remote https://github.com/pypa/gh-action-pypi-publish refs/tags/v1.*`), tag in a comment; TestPyPI step `skip-existing: true`.
  - `github-release`: checkout with `fetch-depth: 0`; `newest=$(git tag -l 'v*' --sort=-v:refname | head -1)`; `--latest=$([ "$newest" = "$GITHUB_REF_NAME" ] && echo true || echo false)`.
  - `timeout-minutes` on every job (wheels 90, golden 75, others 20).
- [ ] **Step 3: upstream.yml**: install newest `sahi supervision ensemble-boxes numba shapely opencv-python ultralytics transformers` and CPU `torch torchvision` (`--index-url https://download.pytorch.org/whl/cpu` for those two), print versions, run with `FASTPIPO_REQUIRE_REFERENCES: all` and offline vars; `timeout-minutes: 90`; build tools from `requirements-build.txt`.
- [ ] **Step 4: dependabot.yml**: add `package-ecosystem: pip`, `directory: /`, monthly, `allow` only for the four build tools (or an `ignore` list for every reference package), so only `requirements-build.txt` pins get PRs.
- [ ] **Step 5: CONTRIBUTING.md "Releasing"**: TestPyPI rehearsal (manual Release run, `target=testpypi`), then tags pushed one at a time oldest first, waiting for each Release run (GitHub starts no workflow for more than three tags pushed at once), or only the newest version tagged; dates in `CHANGELOG.md` (`## X.Y.Z - YYYY-MM-DD`) and `CITATION.cff` set by the developer before tagging. State that the choice between the two tagging options is the developer's.
- [ ] **Step 6: Verify**: `actionlint` if installable (`pip install actionlint-py` in a temp venv, or the release binary), else `python -c "import yaml,sys; [yaml.safe_load(open(f)) for f in sys.argv[1:]]" .github/workflows/*.yml .github/dependabot.yml`; read each changed job once more against D1–D8 and F1–F5.
- [ ] **Step 7: Commit** `ci: strict references, ML golden job, ARM C++ tests, release-mode sanitizers, package check, timeouts; release workflow safety`

### Task 10: Documentation, version and decision rows (G, I)

**Files:**
- Modify: `README.md`, `docs/semantics.md`, `docs/architecture.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`, `benchmarks/results/v0.7/README.md`, `benchmarks/results/v0.8/README.md`, `.kiro/steering/product.md`, `.kiro/steering/structure.md`, `.kiro/steering/tech.md`, `docs/decisions.md`, `pyproject.toml`, `python/fastpipo/__init__.py`

- [ ] **Step 1: Apply G1–G10** exactly as listed in the design (each item names the file and the statement). For G8, find the commit containing the measured code with `git log --oneline -- benchmarks/results/v0.7 benchmarks/results/v0.8 python/ src/` and name it. For G3, the time is the one measured in Task 7 / Task 3's full run on this machine (state CPU class, not a path). For G10, links to repository files become `https://github.com/panyapat-wongdee/fastpipo/blob/main/<path>`.
- [ ] **Step 2: Version**: `0.9.0` in `pyproject.toml` and `__init__.py`; `CHANGELOG.md` gets `## 0.9.0 - unreleased` (Fixed / Changed / CI sections listing A–H in user terms) and headings of 0.3.0–0.8.0 become `## X.Y.Z - unreleased`; `CITATION.cff` `version: 0.2.0`, `date-released: 2026-12-02`.
- [ ] **Step 3: Decision rows** (one each, dated the day of the commit): CMake ≥ 3.26 and backend bounds; pinned build tools and `PIP_CONSTRAINT`; `FASTPIPO_REQUIRE_REFERENCES`; ML golden job in CI (supersedes 6 Dec 2026 "CI does not install torch, torchvision, ultralytics or transformers"); torch 2.11.0 CPU in CI while the bench pin stays 2.13.0; release workflow rules (dated CHANGELOG heading, pinned publish action, latest flag, golden gate, skip-existing); third-party licenses; strict validation scope (native only, drop-ins keep the reference's handling); core preconditions throw `std::invalid_argument`; `pack` clamps; Dependabot watches build tools only.
- [ ] **Step 4: Verify**: `grep -rn "PR #1524" README.md docs .kiro/steering` shows no "open"; `grep -nP '[\x{0E00}-\x{0E7F}]' -r . --include=*.md --exclude-dir=secret --exclude-dir=.superpowers` empty; `python -c "import fastpipo; print(fastpipo.__version__)"` → `0.9.0` after rebuild; full suite in the background → 0 F/E; C++ normal + ASan pass; NumPy 1.26 venv (`/tmp/np126`) on the files touched in Tasks 5–6 → PASS.
- [ ] **Step 5: Commit** `docs: v0.9 documentation fixes, version 0.9.0, decision rows`
