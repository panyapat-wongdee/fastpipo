# v0.11 Platforms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tested macOS arm64 and Windows x86_64 builds (golden tests included), AVX2 dispatch under MSVC, clang-format / clang-tidy / mypy in CI, and an installable CMake package, as version 0.11.0 (unreleased).

**Architecture:** Platform fixes stay small and local: a dtype test plus explicit dtypes in the Python layer; one CPU-feature header shared by `pack` and the mask loop, with an MSVC branch (`__cpuid`, `_xgetbv`); a hand-written AVX2 bilinear row kernel that MSVC dispatches to and that the Linux C++ tests compare against the baseline loop. CI grows macOS and Windows jobs in `ci.yml`, platform wheels and wheel golden jobs in `release.yml`, and one `lint` job. The CMake package is a guarded `install(EXPORT)` block that the Python build never enables.

**Tech Stack:** C++17, CMake ≥ 3.26, MSVC 2022, GCC/clang, nanobind 3.1, scikit-build-core 1.1.2, cibuildwheel 4.3.5, GitHub Actions (`ubuntu-24.04`, `windows-2025`, `macos-15`), clang-format / clang-tidy / mypy from PyPI.

**Spec:** `.kiro/specs/v0.11-platforms/design.md` (section letters A–G below refer to it).

## Global Constraints

- No golden or bit-exact value changes; no public Python API change. If a value changes, stop and report.
- Runtime dependency stays `numpy>=1.26`. No Python or nanobind headers in `include/` or `src/core/`. C++17 only.
- `-ffp-contract=off` (GCC/clang) and `/fp:precise` (MSVC) stay PUBLIC; no fast-math; no `/arch:AVX2` anywhere.
- Build tools stay pinned through `requirements-build.txt` and `PIP_CONSTRAINT` in every new job and cibuildwheel platform.
- Reference differences between platforms: follow the reference only with a small Python-layer change; otherwise stop and report with the failing input, both outputs and the cause. Never mark a golden mismatch as expected.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only. No `secret/`, weights, datasets, home paths or `semantic-review/` in commits.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests`; ASan `build/asan`. Full suite: `nohup python -m pytest -q -p no:cacheprovider tests/python > /tmp/full.log 2>&1 &` (about 16 min). Shell heredocs with pipes are rejected: write scripts to `/tmp/*.py`.
- The macOS and Windows jobs cannot run locally. Workflow YAML is checked locally with `python -c "import yaml,sys; yaml.safe_load(open(sys.argv[1]))" <file>` and `actionlint` if it installs (`pip install actionlint-py`); real results come from the developer's push.

## Review Focus

- A CPU with AVX but without AVX2, FMA or F16C, or an OS that does not save YMM state, must take the baseline loops on every compiler (Task 3 tests the MSVC bit decoding of `cpu.hpp` through a pure function on fake CPUID values).
- The intrinsic bilinear kernel on widths that are not a multiple of 8, widths below 8, and a column window `[c0, c1)` that starts above 0 must give the baseline bits (Task 3 test sweeps widths 1–40 and offsets 0–9).
- A `pip install .` (Python build) must not put headers, `.a`/`.lib` files or `lib/cmake/` into the wheel (Task 5 extends `check_dist.py` to reject them).
- A CMake consumer must receive the exported FP flag, or its own instantiation of the header templates can contract to FMA (Task 5 consumer asserts the flag in `INTERFACE_COMPILE_OPTIONS`).
- Windows with NumPy 1.26 (int32 default integer): every native index, group and class id array is int64 (Task 2 dtype test; the Windows NumPy 1.26 job runs it).

---

### Task 1: clang-format over the C++ sources (E1)

**Files:**
- Create: `requirements-lint.txt`, `.git-blame-ignore-revs`
- Modify: every `*.hpp` / `*.cpp` under `include/`, `src/`, `tests/cpp/` (formatting only); `.clang-format` only if a rule hurts readability codebase-wide

**Interfaces:**
- Produces: `requirements-lint.txt` with exact pins `clang-format==<latest on PyPI>`, `clang-tidy==<same major>`, `mypy==<latest>`; later tasks and the `lint` job install from it.

- [ ] **Step 1:** Install the pinned tools: `python -m pip install -r requirements-lint.txt`; `clang-format --version` prints the pin.
- [ ] **Step 2:** Run `clang-format -i` on the file set; inspect `git diff --stat` and a sample of hunks.
- [ ] **Step 3:** Verify nothing but whitespace/layout changed: rebuild, C++ tests (109 cases pass), `python -m pytest -q -p no:cacheprovider tests/python --ignore=tests/python/golden` passes, and the full suite in the background passes.
- [ ] **Step 4:** Commit `style: apply clang-format to the C++ sources` (formatting only). Then add that commit's full hash to `.git-blame-ignore-revs` with a comment line, plus `requirements-lint.txt`, in a second commit `build: pin lint tools; ignore the formatting commit in blame`.

### Task 2: Python platform fixes (A1, A2, A3)

**Files:**
- Modify: `tests/python/test_decode_maps.py`; any `python/fastpipo/*.py` spot that returns a platform-default integer (start from `grep -rn "astype(int)\|np.arange(\|np.cumsum(\|np.unique(" python/fastpipo`); any text `open()` in `python/`, `tests/`, `benchmarks/python/check_dist.py`
- Test: `tests/python/test_platform_dtypes.py` (new)

**Interfaces:**
- Produces: nothing new for later tasks.

- [ ] **Step 1: Write `tests/python/test_platform_dtypes.py`.** One parametrized test per public entry point, on a small fixed input with class ids given as `np.int32` (and once as None): assert `keep.dtype == np.int64`, `groups.indptr.dtype == np.int64`, `groups.indices.dtype == np.int64`, `class_ids.dtype == np.int64` where present, for `fpp.nms`, `greedy_nmm`, `nmm` (HBB), `nms`/`greedy_nmm` (OBB), `soft_nms`, `weighted_boxes_fusion` (HBB, 1D, 3D), `non_maximum_weighted`, `merge_tiles` for each method, `classify` (its index fields), the mask merge path (`nms(masks=)`), `fastpipo.sahi.nms` (int64 index array). For the drop-ins (`fastpipo.supervision`, `fastpipo.ensemble_boxes`) assert the dtype equals the reference's dtype on the same input (import the reference with `pytest.importorskip`).
- [ ] **Step 2:** Run it: passes on Linux (int64 is the default there). It is the regression guard for Windows/NumPy 1.26.
- [ ] **Step 3: Fix proactively** every spot found by the grep whose value reaches a public result without an explicit dtype: give it `dtype=np.int64` (or `.astype(np.int64, copy=False)`). Internal-only arrays (sort keys, temporary positions) stay. Do not touch the drop-ins' reference-matching code.
- [ ] **Step 4:** `test_decode_maps.py`: import `resource` in `try/except ImportError`; the memory test calls `pytest.skip("resource is Unix only")` without it (not `importorskip`, so `FASTPIPO_REQUIRE_REFERENCES=all` does not turn it into a failure).
- [ ] **Step 5:** Add `encoding="utf-8"` to every text-mode `open()` / `read_text()` / `write_text()` in the file set.
- [ ] **Step 6:** Non-golden suite and goldens pass; `python -m mypy` clean; commit `fix: platform-independent index dtypes; tests run on Windows`.

### Task 3: CPU detection header, MSVC dispatch, intrinsic bilinear kernel (B1–B6)

**Files:**
- Create: `include/fastpipo/detail/cpu.hpp`, `src/core/bilinear_avx2.hpp`
- Modify: `include/fastpipo/preprocess/pack.hpp`, `src/core/masks.cpp`, `src/bindings/module.cpp`, `CMakeLists.txt`
- Test: `tests/cpp/test_cpu.cpp` (new; add to `tests/cpp/CMakeLists.txt`), `tests/cpp/test_masks.cpp`, `tests/python/test_simd_dispatch.py` (new)

**Interfaces:**
- Produces:
  - `FASTPIPO_X86_DISPATCH` defined in `cpu.hpp` when `!FASTPIPO_NO_DISPATCH && ((x86-64 && (GCC || clang)) || (_MSC_VER && _M_X64 && !_M_ARM64EC && !__clang__))`; `pack.hpp` and `masks.cpp` use it (the separate `FASTPIPO_MASKS_X86_DISPATCH` goes).
  - `FASTPIPO_TARGET(isa)`: `__attribute__((target(isa)))` on GCC/clang, empty on MSVC.
  - `namespace fastpipo::detail { struct CpuFeatures { bool avx2, fma, f16c; }; CpuFeatures decode_cpuid(unsigned leaf1_ecx, unsigned leaf7_ebx, unsigned long long xcr0); const CpuFeatures& cpu_features(); }` — `decode_cpuid` is a pure function (OSXSAVE bit 27 and AVX bit 28 of leaf-1 ECX, `(xcr0 & 0x6) == 0x6`, AVX2 = leaf-7 EBX bit 5, FMA = ECX bit 12, F16C = ECX bit 29; all false unless OSXSAVE, AVX and the XCR0 bits hold). `cpu_features()` reads CPUID through `__get_cpuid`/`__get_cpuid_count` + `_xgetbv` (GCC/clang) or `__cpuid`/`__cpuidex` + `_xgetbv` (MSVC), cached in a function-local static.
  - `src/core/bilinear_avx2.hpp`: `FASTPIPO_TARGET("avx2,fma") inline void bilinear_row_avx2_intrin(const float* p0, const float* p1, float h0, float h1, const masks::Axis& x, std::int32_t c0, std::int32_t c1, float* o)`; per column `top = fma(w0, p0[xa], w1 * p0[xb])`, `bot = fma(w0, p1[xa], w1 * p1[xb])`, `o = fma(h0, top, h1 * bot)`, 8 columns per step with `_mm256_i32gather_ps` (scale 4) and `_mm256_fmadd_ps`, scalar `std::fma` tail.
  - `_core._simd_info() -> dict[str, bool]` with keys `pack_avx2` (AVX2 and F16C usable, dispatch compiled in, `_pack_set_simd` on) and `masks_avx2` (AVX2 and FMA usable, dispatch compiled in, `_masks_set_simd` on).
  - CMake option `FASTPIPO_WARNINGS_AS_ERRORS` (OFF): `-Werror` / `/WX` on target `fastpipo` only; MSVC gets PRIVATE `/W4`.

- [ ] **Step 1: Failing C++ tests.** `test_cpu.cpp`: `decode_cpuid` with all bits set → all true; without OSXSAVE, without AVX, or with `xcr0 = 0x2` → all false; AVX2 bit alone clear → `avx2 == false`, `fma`/`f16c` as their bits. `test_masks.cpp`: when `cpu_features().avx2 && .fma`, for widths 1–40, column offsets `c0` 0–9 (`c1 = width`), random source rows and random `Axis` from `bilinear_axis(in, out)` for `in` in {1, 7, 33} and `out` = width, `bilinear_row_avx2_intrin` output equals `bilinear_row_impl` output bit for bit (compare with `std::memcmp`); otherwise `SKIP`.
- [ ] **Step 2:** Build; the tests fail to compile (headers missing).
- [ ] **Step 3: Implement** `cpu.hpp`, `bilinear_avx2.hpp`; switch `pack.hpp` (`has_avx2()` → `cpu_features().avx2 && .f16c && simd_enabled()`; `store_avx2`/`chunk_avx2` use `FASTPIPO_TARGET("avx2,f16c")`) and `masks.cpp` (on GCC/clang keep the attribute-compiled `bilinear_row_avx2`; on MSVC call `bilinear_row_avx2_intrin`; the check uses `cpu_features()`); `_simd_info` binding; the CMake option and `/W4`.
- [ ] **Step 4:** C++ tests pass (normal and `build/asan`); configure once with `-DFASTPIPO_WARNINGS_AS_ERRORS=ON` and build clean with GCC.
- [ ] **Step 5: Python test** `tests/python/test_simd_dispatch.py`: `_simd_info()` returns both keys as bools; `_masks_set_simd(False)` makes `masks_avx2` false and restoring brings back the previous value (same for pack); with `FASTPIPO_EXPECT_AVX2=1` in the environment both are true, else the test skips that assertion. Run with `FASTPIPO_EXPECT_AVX2=1` locally (this machine has AVX2): passes.
- [ ] **Step 6:** Rebuild the package, `tests/python/test_bilinear_kernel.py`, `test_pack_kernel.py` and the mask goldens pass; regenerate the stub check (`check_dist.py` on a fresh build); commit `feat: AVX2 dispatch under MSVC (shared CPU detection, intrinsic bilinear kernel)`.

### Task 4: CI and wheels on macOS and Windows (C, D, B7)

**Files:**
- Create: `benchmarks/python/bench_simd.py`
- Modify: `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `pyproject.toml` (`[tool.cibuildwheel.macos]`, `[tool.cibuildwheel.windows]`), `README.md` (platform sentence)

**Interfaces:**
- Consumes: `_core._simd_info`, `FASTPIPO_EXPECT_AVX2` (Task 3); `FASTPIPO_WARNINGS_AS_ERRORS` (Task 3).

- [ ] **Step 1: `bench_simd.py`.** Times `fpp` bilinear mask resize (a `(1, 160, 160)` float32 map to `(640, 640)`, the path `test_bilinear_kernel.py` uses) and `pack` uint8 → float16 and uint8 → int8 quantized on a `(1080, 1920, 3)` image, each with SIMD on and off via `_masks_set_simd` / `_pack_set_simd`; median of 30 runs after 3 warm-ups; prints one line per case with both medians and the ratio, plus `_simd_info()`, CPU name (`platform.processor()`) and versions. Runs in under 30 s locally; run it once and keep the output for the CHANGELOG comparison.
- [ ] **Step 2: `ci.yml` jobs.** `test (windows, py3.12, numpy 2.x)` and `test (windows, py3.10, numpy 1.26)` on `windows-2025`; `test (macos-arm64, py3.12, numpy 2.x)` on `macos-15`. Steps as the Linux `test` job (pinned build tools, `--no-build-isolation`, test requirements with the NumPy constraint, the sahi/opencv `--no-deps` workaround for NumPy 1.26 in `bash` shell, full `tests/python`, the three probe scripts), then C++ tests: `cmake -S . -B build-cpp -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF -DFASTPIPO_WARNINGS_AS_ERRORS=ON -DCMAKE_BUILD_TYPE=Release` (Ninja, with `ilammy/msvc-dev-cmd` pinned by hash on Windows so MSVC is on PATH), `ctest -C Release`. Windows jobs set `FASTPIPO_EXPECT_AVX2: "1"` and end with `python benchmarks/python/bench_simd.py`. Add `FASTPIPO_EXPECT_AVX2: "1"` and `-DFASTPIPO_WARNINGS_AS_ERRORS=ON` to the Linux x86_64 `test` and sanitizer jobs, and the warnings option to `test-arm`. Use `shell: bash` for multi-line steps on Windows.
- [ ] **Step 3: `ci.yml` wheel jobs** `wheel (windows, cp312 abi3)` and `wheel (macos-arm64, cp312 abi3)`: `pypa/cibuildwheel@v4.3.5` with `CIBW_BUILD: cp312-*`, then `pip install abi3audit twine`, `abi3audit --strict`, `twine check --strict`, `python benchmarks/python/check_dist.py wheelhouse/*.whl`.
- [ ] **Step 4: `pyproject.toml`.** `[tool.cibuildwheel.macos]`: `archs = ["arm64"]`, `environment = { MACOSX_DEPLOYMENT_TARGET = "11.0", PIP_CONSTRAINT = "{project}/requirements-build.txt" }` (or the path form cibuildwheel 4.3.5 documents for the host platforms; confirm in the first CI log that the pinned versions are installed). `[tool.cibuildwheel.windows]`: `archs = ["AMD64"]`, the same `PIP_CONSTRAINT`.
- [ ] **Step 5: `release.yml`.** `wheels` matrix adds `macos-15` (`arch: arm64`) and `windows-2025` (`arch: AMD64`); a step after cibuildwheel runs `abi3audit --strict` on the abi3 wheels and `check_dist.py` on all. New jobs `golden-macos` and `golden-windows` (download `wheels-arm64` / `wheels-AMD64`, install the `cp312-abi3` wheel, install `requirements-test.txt` with the NumPy constraint, run `tests/python` with `FASTPIPO_REQUIRE_REFERENCES` set to the `ci.yml` list); `publish-testpypi` and `publish-pypi` `needs` both.
- [ ] **Step 6: README** platform sentence: wheels for Linux (glibc ≥ 2.28 and musl, x86_64 and aarch64), macOS arm64 (11.0+) and Windows x86_64, Python 3.10–3.14; remove "not tested in CI yet".
- [ ] **Step 7:** YAML loads with `yaml.safe_load`; `actionlint` clean if available; `pip install cibuildwheel==4.3.5 && cibuildwheel --print-build-identifiers --platform windows` and `--platform macos` list the expected identifiers. Commit `ci: macOS and Windows tests, wheels and wheel golden jobs`.

### Task 5: Installable CMake package (F)

**Files:**
- Create: `cmake/fastpipoConfig.cmake.in`, `tests/cmake/consumer/CMakeLists.txt`, `tests/cmake/consumer/main.cpp`
- Modify: `CMakeLists.txt`, `benchmarks/python/check_dist.py`, `.github/workflows/ci.yml` (consumer step), `pyproject.toml` (sdist includes `cmake/`, `tests/cmake/` if the sdist include list is explicit)

**Interfaces:**
- Produces: `project(fastpipo VERSION 0.11.0 LANGUAGES CXX)`; option `FASTPIPO_INSTALL` defaulting to `PROJECT_IS_TOP_LEVEL AND NOT FASTPIPO_BUILD_PYTHON`; exported target `fastpipo::fastpipo` in `${CMAKE_INSTALL_LIBDIR}/cmake/fastpipo/` with `SameMinorVersion` compatibility.

- [ ] **Step 1: Consumer.** `main.cpp` runs a greedy NMM (sahi semantics, IoS 0.5) on three boxes through the public C++ API (use the call the C++ tests in `tests/cpp/test_merge.cpp` use) and returns non-zero unless the expected keep and group are produced. `CMakeLists.txt`: `find_package(fastpipo 0.11 CONFIG REQUIRED)`, links `fastpipo::fastpipo`, then `get_target_property(opts fastpipo::fastpipo INTERFACE_COMPILE_OPTIONS)` and `message(FATAL_ERROR ...)` unless it contains `-ffp-contract=off` (or `/fp:precise` for MSVC); `enable_testing()` + `add_test`.
- [ ] **Step 2:** Configure the consumer against an empty prefix: fails at `find_package` (no package yet).
- [ ] **Step 3: Implement** the install block in `CMakeLists.txt` (before the Python section): `GNUInstallDirs`, `install(TARGETS fastpipo EXPORT fastpipoTargets ...)`, `install(DIRECTORY include/fastpipo ...)`, `install(EXPORT ... NAMESPACE fastpipo::)`, `configure_package_config_file` + `write_basic_package_version_file(... COMPATIBILITY SameMinorVersion)`; the include directory gets `$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>`.
- [ ] **Step 4:** `cmake -S . -B /tmp/fpp-inst -DFASTPIPO_BUILD_PYTHON=OFF && cmake --build /tmp/fpp-inst && cmake --install /tmp/fpp-inst --prefix /tmp/fpp-prefix`; then configure, build and `ctest` the consumer with `-DCMAKE_PREFIX_PATH=/tmp/fpp-prefix`: passes. A consumer that asks for `find_package(fastpipo 0.12)` fails (check once by hand).
- [ ] **Step 5: `check_dist.py`** rejects any wheel member ending in `.a`, `.lib`, `.hpp`, or under `lib/cmake/` / `include/`, and checks that `project(... VERSION x)` in `CMakeLists.txt` equals the `pyproject.toml` version (when run on an sdist, from the sdist's files). Build a wheel and an sdist and run it: passes; a fake wheel with a `.hpp` member fails (test by hand once).
- [ ] **Step 6: CI.** A step after the C++ tests in the Linux `test-arm`, Windows and macOS jobs and in one Linux x86_64 job: install the core to a prefix and build/test the consumer (`ctest -C Release`).
- [ ] **Step 7:** Commit `build: installable CMake package with an exported target and a consumer test`.

### Task 6: clang-tidy, mypy and the lint job (E2–E4)

**Files:**
- Create: `.clang-tidy`
- Modify: C++ sources with findings; `.github/workflows/ci.yml` (`lint` job); `CONTRIBUTING.md`

**Interfaces:**
- Consumes: `requirements-lint.txt` (Task 1).

- [ ] **Step 1:** `.clang-tidy`: `Checks: 'bugprone-*,performance-*,clang-analyzer-*,portability-*,-<excluded>...'`, `WarningsAsErrors: '*'`, `HeaderFilterRegex: '(include/fastpipo|src/core)/'`, each exclusion with a one-line comment reason.
- [ ] **Step 2:** Configure a Release build with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` (Python extension included, so the bindings are checked); run `clang-tidy -p <build> src/core/*.cpp src/bindings/module.cpp` (or `run-clang-tidy` if the wheel ships it); list the findings.
- [ ] **Step 3:** Fix findings that do not touch arithmetic or evaluation order; suppress the rest with `// NOLINT(<check>): <reason>` (or `NOLINTNEXTLINE`). Rerun: zero findings. Bit-exactness: C++ tests, ASan, and the full Python suite pass.
- [ ] **Step 4:** `lint` job on `ubuntu-24.04`: install `requirements-lint.txt` and the build pins; `clang-format --dry-run --Werror` over the Task 1 file set; build with compile commands and run clang-tidy as in Step 2; install the package with NumPy `<2.6` and run `python -m mypy`. Formatting check also covers files added in Tasks 3 and 5 (run `clang-format -i` on them first).
- [ ] **Step 5:** CONTRIBUTING: a "Checks" paragraph with the three commands. Commit `ci: clang-tidy, clang-format and mypy in a lint job`.

### Task 7: Documents, decision log, version, verification (G)

**Files:**
- Modify: `CHANGELOG.md`, `docs/decisions.md`, `docs/architecture.md`, `README.md` ("Using the C++ library"), `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`, `CITATION.cff` only if it carries the version without a date, `.kiro/steering/structure.md`, `tech.md`, `product.md`

- [ ] **Step 1:** Version 0.11.0 in `pyproject.toml`, `__init__.py`, `_core.version()` (`project(VERSION)` was set in Task 5); a test that already compares versions passes.
- [ ] **Step 2:** CHANGELOG `## 0.11.0 - unreleased`: platforms and wheels, MSVC dispatch (speed numbers: "pending the first Windows CI run" until Task 8), lint, CMake package, platform dtype fixes. Decision rows dated 7 Dec 2026: support level B; AVX2 on MSVC (approach 2, COMDAT reason); reference differences rule; macOS 11.0 target; lint pins and checks; CMake package layout and `SameMinorVersion`; warnings-as-errors on the core in CI; wheel golden jobs as the release gate.
- [ ] **Step 3:** README "Using the C++ library" (install, `find_package`, link, the FP flag note); `docs/architecture.md` dispatch paragraph (one CPU header, MSVC kernel); steering files: new files (`cpu.hpp`, `bilinear_avx2.hpp`, `cmake/`, `tests/cmake/`, `requirements-lint.txt`, `.clang-tidy`, `bench_simd.py`), new CI jobs, v0.11 status "implemented, waiting for CI on macOS and Windows".
- [ ] **Step 4: Full verification:** full suite (main env), np126 non-golden on a rebuilt wheel, C++ normal and ASan, warnings-as-errors build, clang-format/clang-tidy/mypy clean, `python -m build`, `check_dist.py`, `twine check --strict`, consumer test. Commit `docs: v0.11.0 changelog, decisions and steering`.

### Task 8: CI round on the developer's push (C, B7)

- [ ] **Step 1:** The developer pushes and sends the logs. For each failing job: find the cause; fix it in the code or the test, whichever is wrong; a reference that behaves differently on the platform follows the Global Constraints rule (small Python fix, or stop and report). One commit per cause.
- [ ] **Step 2:** From the Windows log of `bench_simd.py`, write the numbers into the CHANGELOG and `benchmarks/results/v0.11/README.md` (runner CPU, versions, medians and ratios; labeled as a GitHub runner, single machine). Record the macOS/Windows test counts.
- [ ] **Step 3:** Repeat until every job is green; then the plan is done and the developer runs the Release workflow with `target=none` to see the platform wheels and wheel golden jobs.
