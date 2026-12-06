# Design: v0.9 — correctness, trustworthy CI, release safety

## Intent

The roadmap to 1.0 (decision log, 6 Dec 2026) puts correctness and a trustworthy CI before the API is reshaped (v0.10)
and before new features. A pre-1.0 audit of the Python API, the C++ core and bindings, build/CI/release and the docs
found bugs, CI jobs that pass without testing what the docs claim, missing license texts in the wheel and stale
documents. v0.9 fixes everything that is wrong **against rules the project already states**. Changing conventions
(parameter names, result shapes, typing) is v0.10; macOS, Windows, MSVC, lint and the CMake package are v0.11.

Line drawn: if a stated rule, decision or document says X and the code or CI does not do X, it is v0.9. If the rule
itself should change, it is v0.10 or later.

Nothing is released in v0.9. 0.3.0 to 0.11.0 are released together after v0.11 (decision log, 6 Dec 2026), so the
release workflow must be ready but is only exercised by manual runs.

## Decisions taken in the conversation (6 Dec 2026)

- Scope as listed in Goals, approved by the developer.
- The ML golden job runs on every push, not only weekly (the developer sees CI only after a push).
- CHANGELOG headings of 0.3.0 to 0.8.0 become `- unreleased`; `CITATION.cff` describes the newest real release. The
  developer sets real dates at the combined release.
- Native fusion with all-zero scores keeps following the reference (NaN boxes with the reference's `RuntimeWarning`);
  only the documentation changes. Verified: `fpp.weighted_boxes_fusion(..., semantics="ensemble_boxes")` and
  `fpp.non_maximum_weighted` give the same NaN boxes and warning as ensemble-boxes 1.0.11; supervision semantics
  returns finite boxes as supervision does.

## Goals

### A. Bugs in the C++ core and bindings

1. **WBF with zero-area boxes depends on bucket size** (`src/core/fusion.cpp`, `eb_fuse` WBF mode). For two zero-area
   boxes the IoU is `0/0 = NaN`; brute force joins the cluster, the envelope index (used from 64 boxes,
   `PairSearch::Auto`) never returns such pairs. Repro: 80 alternating zero-area boxes, `semantics="ensemble_boxes"`,
   63 boxes give 1 cluster, 64 give 64. Fix: use brute force for a bucket that has any box with
   `(x2 - x1) * (y2 - y1) <= 0` (the rule `eb_nms` already uses in `soft_nms.cpp`, and the 1D/3D cores use for
   non-positive lengths). The same applies where signed areas can cancel (inverted boxes). Result must equal the
   reference for N below and above 64.
2. **`_core.decode_threshold` segfaults on out-of-range `bounds`** (`masks.cpp` ~296, binding ~640). The binding checks
   only the shape. Fix: range-check every row in the binding (`ValueError`).
3. **`EbOrientedFusion`**: `result(width)` builds a view of the requested width over a smaller buffer; `join_quad` /
   `join_*` on a row already in a cluster links it to itself and `result()` loops forever. Fix: use the stored width
   (reject a mismatching `width` with `ValueError`) and reject already assigned rows (`ValueError`).
4. **Core preconditions are checked only in Python.** Every C++ entry point the bindings call validates its own
   inputs in O(n) and throws `std::invalid_argument` (nanobind maps it to `ValueError`):
   - finite scores where scores are sorted (NaN makes the `std::sort` comparator undefined: `merge.cpp` ~170,
     `eb_nms`, `sv_wbf`, and any other sort on scores);
   - thresholds in the range the Python layer enforces for that function (fixes supervision `merge()` with a negative
     threshold giving 99 boxes with the grid and 1 with brute force, `merge.cpp` ~201);
   - non-null pointers the function dereferences (`eb_fuse` dereferences `class_ids` while its siblings accept null:
     either accept null as "one class" like the siblings, or reject it; the builder picks the one consistent with the
     binding's current contract);
   - permutations and index arrays in range where the core takes them.
   No measurable slowdown at the kernel level (`bench_postprocess.py` level 1, within the noise band).
5. **`pack` float-to-integer conversion** (`include/fastpipo/preprocess/pack.hpp` ~105–107, ~141) is undefined for
   out-of-range or NaN values; x86 wraps (300 → 44), aarch64 saturates (300 → 255), AVX2 and scalar disagree on NaN.
   Fix: clamp to the target type's range on both paths, NaN maps to the lower bound. In-range results must stay bit
   for bit what they are today (existing tests).
6. **Unchecked 64-bit to `int32` casts in the bindings** (`module.cpp` ~546–746). Add one checked cast helper; a value
   above `INT32_MAX` raises `ValueError` naming the argument.
7. **SIMD switches are plain `bool` globals** read by worker threads with the GIL released (`pack.hpp` ~114,
   `masks.cpp` ~201): data race. Use `std::atomic<bool>` (relaxed loads are enough).

### B. Bugs in the Python layer (against `.kiro/steering/tech.md`)

1. **N = 0 from an empty list**: `fpp.nms([], [])`, `np.array([])` and `ImageMeta.to_original([])` raise "got (0,)".
   An input with zero elements whose shape is `(0,)` is accepted as N = 0 by every function that takes boxes (and by
   `to_original`), and returns the same empty result as an `(0, 4)` input. Other shapes keep their current errors.
2. **Non-numeric dtypes are accepted**: complex, object, string and bool boxes or scores. Boxes and scores accept
   only `dtype.kind in "iuf"`; anything else raises `TypeError` naming the argument and the dtype. Python lists of
   numbers still work (converted by `np.asarray` first).
3. **Boolean options accept any truthy value** (`class_agnostic="no"` counts as True). Every boolean option accepts
   only `bool` and `np.bool_` (as `recheck_match` already does), otherwise `TypeError`.
Scope of B2 and B3 (agent's call after the builder check): the native `fpp.*` functions, `fpp.merge_tiles` and the
   v0.7/v0.8 classes and decoders. The drop-ins (`fastpipo.ensemble_boxes`, the SAHI `Fast*Postprocess` classes and
   array entry points in `fastpipo.sahi`, the `fastpipo.supervision` adapters) keep the reference library's handling
   of truthy options and input dtypes, because their promise is to behave like that library; where a drop-in passes a
   value on to a native function, it converts it first (`bool(...)`, as the reference would interpret it). The
   docstrings of `_check_options` and the tech rules say where the rule stops.
4. **All-zero scores in native fusion**: no code change (see Decisions); docstrings of `weighted_boxes_fusion` and
   `non_maximum_weighted` state the behavior.

### C. Build

1. **abi3 tag without stable ABI**: with CMake 3.20–3.25 nanobind silently drops `STABLE_ABI` while `wheel.py-api`
   still tags the wheel abi3. Require CMake ≥ 3.26 in `CMakeLists.txt` and `[tool.scikit-build] cmake.version`.
2. **Build backend bounds**: `scikit-build-core>=1.1,<2`, `nanobind>=3.1,<4` in `[build-system]`, and
   `[tool.scikit-build] minimum-version` set to the scikit-build-core version the project is tested with.
3. **Pinned build tools in CI**: new `requirements-build.txt` with exact versions of scikit-build-core, nanobind,
   cmake and ninja (the versions in the local environment that pass today); every CI job that builds FastPiPo installs
   from it. Isolated builds use it as a constraints file (`PIP_CONSTRAINT`), so the `package` job, the release `sdist`
   job and cibuildwheel (its `environment` / `environment-pass` setting, verified by printing the versions in the
   build log) build with the same tools CI tests (agent's call after the builder check).
   Dependabot gets a `pip` entry for `requirements-build.txt` only; `requirements-test.txt`, `requirements-ml.txt` and
   `requirements-bench.txt` are not watched, because reference versions change only in v0.16 (agent's call).

### D. CI (`.github/workflows/ci.yml`, `upstream.yml`)

1. **Missing references fail instead of skipping.** A `conftest.py` hook (in `tests/python/conftest.py`) turns a skip
   produced by `pytest.importorskip` into a failure when the module's top-level name is in the set named by the
   environment variable `FASTPIPO_REQUIRE_REFERENCES` (comma-separated module names, or `all`). Skips for other
   reasons (local model files such as `VD_MODEL`, platform checks) are unaffected. The 64 existing `importorskip`
   calls stay as they are. Without the variable, behavior is unchanged (local runs still skip).
   - `test` and `test-arm` jobs: `sahi,supervision,numba,ensemble_boxes,hypothesis,shapely,cv2`.
   - The NumPy 1.26 jobs use the same set (they install those references with `--no-deps`).
2. **New job `golden-ml`** (ubuntu-24.04, Python 3.12, NumPy `<2.6`): installs `requirements-test.txt` plus a new
   `requirements-ml.txt` with CPU builds of `torch==2.11.0` and `torchvision==0.26.0` (from
   `https://download.pytorch.org/whl/cpu`, the versions the golden tests were verified on), `ultralytics==8.4.222`
   and `transformers==5.26.0`, and runs the whole `tests/python` suite with `FASTPIPO_REQUIRE_REFERENCES=all` and
   `HF_HUB_OFFLINE=1`, `YOLO_OFFLINE=1` (no test may download anything). Before committing, the builder runs the same
   install in a fresh CPU-only venv locally and gets 0 failures; if a golden test fails on CPU builds, stop and report
   instead of loosening the test.
3. **torchvision NMS golden test** (claimed in `tech.md` and `docs/semantics.md`, missing today): new
   `tests/python/golden/test_nms_torchvision.py` comparing `fpp.nms(..., semantics="sahi")` with
   `torchvision.ops.nms` and `batched_nms` (class-aware) on the synthetic datasets at 500 / 2,000 / 5,000 boxes with
   distinct scores. Pairs with |IoU − threshold| < 1e-6 are reported as ambiguous, not failures (tech rules); the
   known difference at IoU exactly equal to the threshold (torchvision keeps both) is documented in
   `docs/semantics.md`. An exact torchvision mode is v0.13 work.
4. **C++ tests on ARM**: the `test-arm` job also builds the Catch2 suite (`FASTPIPO_BUILD_PYTHON=OFF`, Release) and
   runs it with ctest.
5. **Release-mode sanitizers**: the `cpp-sanitizers` job builds and runs the suite twice, Debug and `RelWithDebInfo`
   (the optimized, vectorized code is sanitized too).
6. **Job hygiene**: `timeout-minutes` on every job in every workflow; `concurrency` per workflow and ref, cancelling
   in-progress runs except on `main`; pip caching through `actions/setup-python` keyed on the requirements files.
7. **New job `package`**: builds the sdist and a wheel from that sdist, `twine check --strict`, `abi3audit` on the
   cp312 wheel, and a check that the wheel contains `LICENSE` and every third-party license file (E) and no `tests/`
   or `benchmarks/` files.
8. **Weekly `upstream.yml`**: installs the newest releases of every reference (SAHI, supervision, ensemble-boxes,
   numba, shapely, opencv-python, torch CPU, torchvision CPU, ultralytics, transformers), prints their versions, and
   runs with `FASTPIPO_REQUIRE_REFERENCES=all`. A failure still means "investigate", as its header says.
9. **Wall-clock guards**: `tests/python/test_performance_guards.py` skips when the environment variable
   `CIBUILDWHEEL` is `1` (cibuildwheel sets it), so slow emulated or shared runners cannot fail a release build. It
   keeps running in `ci.yml`.

### E. Licenses

`_core` statically links nanobind (BSD-3-Clause), which bundles robin-map (MIT); files that follow supervision and
ensemble-boxes code (`_fusion_exact.py`, `_oriented_fusion.py`, `ensemble_boxes.py`) cite a copyright line and a URL
but not the MIT text. Add `LICENSES/` with the full texts (nanobind, robin-map, supervision, ensemble-boxes, each
with its copyright line as published upstream), switch `pyproject.toml` to the PEP 639 form (`license = "MIT"`,
`license-files = ["LICENSE", "LICENSES/*"]`) if the pinned scikit-build-core supports it (otherwise the equivalent
scikit-build-core setting), and point the three source files to their file in `LICENSES/`. Both the sdist and the
wheel contain the files (checked by job D7).

### F. Release workflow (`.github/workflows/release.yml`)

1. **CHANGELOG check**: the tag's heading must be `## <version> - YYYY-MM-DD` (a real date). `## 0.8.0 - unreleased`
   fails the check.
2. **Pinned publish action**: `pypa/gh-action-pypi-publish` pinned to the commit SHA of its newest `v1.x` release,
   with the tag in a comment. Other actions stay on major tags (Dependabot updates them).
3. **"Latest" release**: `gh release create` passes `--latest=true` only when the tag is the highest `v*` version
   (semver sort over all tags; the checkout fetches tags), otherwise `--latest=false`.
4. **TestPyPI**: `skip-existing: true`, so a rehearsal can be repeated for the same version.
5. **Golden tests gate publishing**: new job `golden` that installs the x86_64 cp312 wheel built by the `wheels` job
   plus `requirements-test.txt` and `requirements-ml.txt` and runs the whole suite with
   `FASTPIPO_REQUIRE_REFERENCES=all`. `publish-pypi` and `publish-testpypi` need it.
6. **Releasing procedure** in a new "Releasing" section of `CONTRIBUTING.md`: GitHub starts no workflow when more than
   three tags are pushed at once, so tags are pushed one at a time (wait for each Release run), oldest first, or only
   the newest version is tagged; TestPyPI rehearsal first (decision row "TestPyPI rehearsal for the next release");
   dates in `CHANGELOG.md` and `CITATION.cff` set by the developer. The procedure says which of the two options the
   developer picks is theirs; it describes both.

### G. Documentation fixes

Each statement below is wrong or stale today (audit, 6 Dec 2026):

1. SAHI PR #1524 is called "open" (`README.md` ~396, `docs/semantics.md` ~105 and ~155, `.kiro/steering/product.md`
   SAHI line): it is released in SAHI 0.14.2 (4 Dec 2026). State that, and that FastPiPo's defaults stay on 0.14.1
   until v0.16. The README's statements about SAHI's mask merge (holes filled, 1-pixel lines dropped) say they were
   measured on SAHI 0.14.1 (SAHI #1526 in 0.14.2 changed polygon conversion).
2. `README.md` ~187 says masks are passed to supervision's own method: since 0.8 they are handled natively.
3. Test durations: README ("about 12 minutes") and `CONTRIBUTING.md` ("about 8 minutes") → the measured time
   (about 19 minutes serial on the development machine; state the machine class, not a home path).
4. `docs/architecture.md`: the intro, layer diagram and Tests section date from v0.4; bring them to v0.8 (all
   geometries, preprocessing, masks, classify).
5. `.kiro/steering/structure.md`: list every directory and top-level file that exists (`release.yml`, `upstream.yml`,
   `dependabot.yml`, `LICENSES/`, the new requirements files, v0.7/v0.8 modules, tests and benchmarks).
6. `.kiro/steering/tech.md`: the OBB line (soft-NMS also works on OBB since 0.5); the golden-test line names the
   torchvision NMS test (D3); the CI line names the jobs; the "CI does not install torch …" rule is superseded (new
   decision row).
7. `docs/semantics.md` / README "Detectron2" check: say it tests a torch reimplementation of Detectron2's formula,
   not Detectron2 itself.
8. `benchmarks/results/v0.7/README.md` and `v0.8/README.md`: note that they were measured on code that was not yet
   committed at the time, with the commit that contains the measured code (against the decision "published numbers
   come from published code"; no re-measurement).
9. `CHANGELOG.md`: headings of 0.3.0 to 0.8.0 become `## <version> - unreleased`; new `## 0.9.0 - unreleased` section.
   `CITATION.cff`: `version: 0.2.0`, `date-released: 2026-12-02` (the newest release on PyPI) until the combined
   release.
10. README relative links (they 404 on PyPI): make links to repository files absolute GitHub URLs.
11. Docstrings: all-zero scores in native fusion (B4).

### H. Missing tests

1. Zero-area and inverted boxes in the C++ index-vs-brute-force equivalence tests (`tests/cpp/test_fusion.cpp`) and a
   Python golden case at 63 and 64 boxes against ensemble-boxes (A1).
2. The mask pixel-count switch between float32 and float64 at H × W = 2²⁴: one golden case each side of the boundary
   (H × W = 2²⁴ and a size just above it) against supervision 0.32.3, NMS and greedy NMM.
3. One test per fix in A2–A7 and B1–B3 (C++ where the fix is in C++, Python where it is in Python); the conftest
   hook in D1 gets a `pytester` test.

### I. Version

`0.9.0` in `pyproject.toml` and `python/fastpipo/__init__.py`; decision rows for every rule this version adds or
supersedes (CMake ≥ 3.26, backend bounds, `FASTPIPO_REQUIRE_REFERENCES`, the ML job reversing "CI does not install
torch …", release workflow rules, licenses).

## Non-goals

- Anything that changes the public API's conventions: threshold names, `Groups` meaning, `merge_tiles` signature,
  `class_ids` defaults, dataclass equality, typing, `__all__`, metric defaults, threshold range unification,
  `tile_grid` order (all v0.10).
- macOS, Windows, MSVC, SIMD dispatch on MSVC, clang-format / clang-tidy, `find_package(fastpipo)` (v0.11).
- Python bindings under ASan, pytest-xdist, coverage reporting.
- Per-cluster heap allocations in `eb_fuse`, `seed_neighbors`, `mask_nmm` (not measured to matter).
- Re-measuring the v0.7 / v0.8 benchmarks.
- Updating reference pins (v0.16). The ML job pins the versions the tests were verified on.
- Tagging, pushing or releasing.

## Anti-goals

- A test made to pass by loosening its tolerance or by skipping it. If a fix changes a golden result, stop and report.
- A "fix" that changes in-range results of `pack`, the bilinear kernel or any bit-exact path.
- CI that turns red for reasons other than a real problem (network, flaky timing) — the wall-clock guards and offline
  flags exist for that.
- Committing weights, datasets, home paths or anything from `secret/`.

## Constraints

- Runtime dependency stays `numpy>=1.26`. No Python or nanobind headers in `include/` or `src/core/`.
  `-ffp-contract=off` stays.
- English only in the repository.
- The developer pushes; CI results are seen only after a push. Local verification (full pytest, C++ normal and ASan,
  the CPU-only ML venv, a NumPy 1.26 run of the touched files) must pass before the work is reported done.
- Workflow changes cannot be run locally; they are checked by careful reading, `actionlint` if available, and the
  developer's push.

## Left to the builder

- How the C++ checks are shared (one helper header in `src/core/` or per file), names of helpers, error message
  wording (they name the argument).
- Exact `timeout-minutes` values (a margin over measured job times), cache keys, concurrency group names.
- The exact versions in `requirements-build.txt` (the local passing ones) and the SHA of the publish action.
- Whether the null `class_ids` in `eb_fuse` is accepted or rejected (A4), consistent with the binding's contract.
- Task order, as long as each task carries its tests.
