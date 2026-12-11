# Design: v0.11 — tested macOS and Windows, MSVC with AVX2 dispatch, lint in CI, CMake package

## Intent

The roadmap to 1.0 (decision log, 6 Dec 2026) makes the project complete before upstream work. FastPiPo's selling
point is that its results match SAHI, supervision and ensemble-boxes bit for bit; today that is checked on Linux only
(x86_64 and aarch64). The README says "macOS and Windows builds are not tested in CI yet", the release workflow builds
Linux wheels only, the AVX2 loops compile out under MSVC, the C++ style is not enforced, the type annotations shipped
in v0.10 are not checked in CI, and C++ users have no installable package.

v0.11 closes these gaps so that 0.3.0–0.11.0 can be released together right after it (decision log, 6 Dec 2026,
"Release of 0.3.0 to 0.11.0"). Nothing is released in v0.11; the version becomes 0.11.0 with the heading
`## 0.11.0 - unreleased`.

## Decisions taken in the conversation (7 Dec 2026)

- **Support level B:** the golden tests against SAHI 0.14.1, supervision 0.32.3 and ensemble-boxes 1.0.11 run in
  `ci.yml` on macOS arm64 and Windows x86_64, not only a build with the fast tests (A), and not the model-runtime
  goldens (torch, Ultralytics, transformers) on those platforms (C). Reason: a bit-exact claim that is not tested on a
  platform is not a claim.
- **AVX2 on MSVC: approach 2** (below).
- **Reference differences between platforms:** follow the reference with small Python-layer changes, otherwise stop
  and report (section C).
- The other parts had one sensible way each; the agent stated them and the developer did not object. They are marked
  "agent's call" below.

## Approaches considered for AVX2 on MSVC

Today two loops have an AVX2 build chosen at run time on x86-64, GCC and clang only
(`__attribute__((target(...)))` + `__builtin_cpu_supports`):

- the mask bilinear row loop (`src/core/masks.cpp`, `bilinear_row_avx2`, AVX2 + FMA): plain C++ that the compiler
  vectorizes under the target attribute;
- `pack` (`include/fastpipo/preprocess/pack.hpp`, `chunk_avx2`, AVX2 + F16C): the arithmetic is vectorized by the
  compiler, the float16 and quantized stores (`store_avx2`) are hand-written intrinsics.

MSVC has no target attribute, so both fall back to the baseline loop.

1. **A separate source file compiled with `/arch:AVX2` on MSVC.** Same source as Linux, so the bits match by
   construction. Rejected: inline functions and templates from the standard library instantiated in that file are
   COMDATs; the MSVC linker may keep the AVX2 copy for the baseline code too, which then crashes on CPUs without AVX2.
   This cannot be ruled out.
2. **Hand-written AVX2 intrinsics used on MSVC (chosen).** MSVC accepts AVX2 intrinsics in code compiled without
   `/arch`. Only the bilinear row needs a new kernel (gather + FMA); `store_avx2` is already intrinsics and is enabled
   on MSVC as is. CPU detection on MSVC uses `__cpuid` / `__cpuidex` and `_xgetbv` (OS saves YMM state). The GCC/clang
   path on Linux does not change. Cost: the intrinsic bilinear kernel is a third version of the loop that only the
   Windows CI exercises; the existing tests that compare the SIMD and baseline loops bit for bit run there.
3. **Intrinsics for every compiler.** One SIMD version, but it rewrites the verified Linux path (including the
   stride-3 loads in `pack`) and risks being slower than the compiler's own vectorization. Rejected.

## Goals

Section letters are used by the plan.

### A. Platform fixes in the code and tests

1. Every test file imports and runs on macOS and Windows. Known breakage: `tests/python/test_decode_maps.py` imports
   `resource` (Unix only); the memory check in it is skipped where `resource` is missing (agent's call: skip with a
   reason, not a failure, and the skip is not a "reference" under `FASTPIPO_REQUIRE_REFERENCES`). Other failures are
   found by running the suite on the CI runners and fixed in the code or the test, whichever is wrong.
2. **Index and id dtypes do not depend on the platform.** On Windows with NumPy 1.26 the default integer is int32.
   Every public result that carries indices, group arrays or class ids has the dtype it has on Linux (int64 where
   Linux gives int64). Calls such as `np.arange(n)`, `.astype(int)` and `np.array(list_of_ints)` in
   `python/fastpipo/` that reach a result get an explicit dtype. A test asserts the dtypes of the public results (the
   result classes of `nms`, `greedy_nmm`, `nmm`, `soft_nms`, `weighted_boxes_fusion`, `non_maximum_weighted`,
   `merge_tiles`, `classify`, the mask functions, and the `fastpipo.sahi` index array), so the Windows/NumPy 1.26 job
   catches a regression. The drop-ins keep the reference's dtype; where the reference itself returns the platform
   default integer (for example `np.argsort` output), the drop-in does the same on that platform. Agent's call:
   `fastpipo.supervision` (the `with_*` adapters and the functions that mirror supervision's) and
   `fastpipo.ensemble_boxes` count as drop-ins; `fastpipo.sahi`'s index array is FastPiPo's own and is int64.
3. Text files read by the package or the tests are opened with `encoding="utf-8"` (Windows defaults to cp1252).

### B. MSVC build and AVX2 dispatch

1. The core library, the extension and the C++ tests build with MSVC (Visual Studio 2022, x64). The core target
   gets `/W4` as PRIVATE for MSVC (next to `-Wall -Wextra` for GCC/clang). A new option
   `FASTPIPO_WARNINGS_AS_ERRORS` (default OFF) adds `/WX` or `-Werror` to the core target only (not the bindings,
   the tests or Catch2); every C++ test build in CI turns it ON, on every platform (agent's call). Warnings are
   fixed, not silenced, unless a fix would change results (then a local `#pragma warning` or diagnostic pragma with
   a comment).
2. Floating-point mode: `/fp:precise` stays PUBLIC. Visual Studio 2022 17.0 and later do not contract to FMA under
   `/fp:precise` unless `/fp:contract` is given (Microsoft's `/fp` documentation); the design relies on that and the bit-exact tests verify it. If the
   CI compiler contracts anyway, add the flag that disables it and record it.
3. Dispatch on MSVC x64: `FASTPIPO_X86_DISPATCH` and `FASTPIPO_MASKS_X86_DISPATCH` are defined for
   `_M_X64 && !_M_ARM64EC` with MSVC (not clang-cl unless it is free; agent's call: clang-cl is not a target).
   `has_avx2()` and the masks check share one helper per compiler:
   - GCC/clang: unchanged (`__get_cpuid` + `__builtin_cpu_supports`).
   - MSVC: CPUID leaf 1 ECX bits OSXSAVE (27), AVX (28), FMA (12), F16C (29); `_xgetbv(0) & 0x6 == 0x6`; CPUID leaf 7
     subleaf 0 EBX bit 5 (AVX2).
4. `pack` on MSVC: `chunk_avx2` without the target attribute, so `store_avx2` (intrinsics) runs; the arithmetic part
   stays the baseline code. The float16 path needs F16C, the quantized path AVX2.
5. Bilinear on MSVC: a new `bilinear_row_avx2` written with intrinsics (`_mm256_i32gather_ps`,
   `_mm256_fmadd_ps`, `_mm256_mul_ps`) that computes, per output column, exactly
   `top = fma(w0, p0[xa], w1 * p0[xb])`, `bot = fma(w0, p1[xa], w1 * p1[xb])`, `o = fma(h0, top, h1 * bot)`, with a
   scalar tail using `std::fma`. GCC/clang keep the attribute-compiled loop.
6. A private binding reports which loops are active (agent's call: `_core._simd_info()` returning a dict such as
   `{"pack_avx2": bool, "masks_avx2": bool}`). A test asserts both are true when the environment variable
   `FASTPIPO_EXPECT_AVX2=1` is set; the Windows and Linux x86_64 CI jobs set it, so a dispatch that silently falls back
   fails CI. GitHub's x86_64 runners have AVX2.
7. Speed of the MSVC AVX2 path (agent's call): a short script `benchmarks/python/bench_simd.py` times the bilinear
   loop and the float16/int8 pack with `_core._masks_set_simd` / `_core._pack_set_simd` on and off (median of
   repeated runs, a few seconds in total) and prints the ratios; the Windows CI job runs it as its last step. The
   numbers go into the CHANGELOG and `benchmarks/results/v0.11/README.md` after the developer sends the logs. No
   speed gate; v0.11 is done when those numbers are recorded.

### C. CI on macOS and Windows (`ci.yml`)

Agent's call for the matrix:

- `test (windows, py3.12, numpy 2.x)` and `test (windows, py3.10, numpy 1.26)` on `windows-2025`; the NumPy 1.26 job
  is the one that exercises the int32 default integer.
- `test (macos-arm64, py3.12, numpy 2.x)` on `macos-15`.
- Each runs: build and install with `--no-build-isolation` and the pinned build tools, the full `tests/python` with
  `FASTPIPO_REQUIRE_REFERENCES` as in the Linux jobs, and the C++ tests (`ctest`) in Release.
- The reference probes (`v0_4_step0.py`, `v0_5_step0.py`, `v0_6_step0.py`) run there too.
- **When a reference library gives a different result on macOS or Windows** than on Linux (developer's decision,
  7 Dec 2026): if FastPiPo can follow it with a small change in the Python layer (an explicit dtype, one NumPy call
  changed), it follows the reference on that platform. Anything else (a platform branch in C++, a change to the
  ordering rule, a change larger than a few lines) is not fixed: the agent stops and reports the case to the developer
  with the failing input, both outputs and the cause. Either way the case gets a decision log row. Recording a
  mismatch as expected in a golden test is not an option.
- The `sahi` + `opencv-python` workaround of the Linux NumPy 1.26 job is reused on Windows NumPy 1.26.
- If a reference library has no wheel for a platform and Python version, that job drops the version (recorded in the
  decision log), not the reference.

### D. Wheels for macOS and Windows (`release.yml`, `pyproject.toml`)

1. The `wheels` matrix adds `macos-15` (arm64) and `windows-2025` (AMD64). cibuildwheel builds the same Python list
   (cp310, cp311, cp312 abi3, tested on 3.13 and 3.14) and runs the same fast tests.
2. `[tool.cibuildwheel.macos]`: `archs = ["arm64"]`, `MACOSX_DEPLOYMENT_TARGET = "11.0"` (agent's call: the oldest
   arm64 macOS), `PIP_CONSTRAINT` to the build pins. `[tool.cibuildwheel.windows]`: `archs = ["AMD64"]`,
   `PIP_CONSTRAINT` with a path form that works on Windows (verify in the dry run log that the pinned versions are
   used).
3. `check_dist.py` and `abi3audit` run on every wheel the release builds, in a step of the `wheels` job.
   `_core.pyi` and `py.typed` must be in every wheel.
4. Release gate (agent's call): next to the existing Linux x86_64 golden job, `release.yml` gets golden jobs that
   install the built macOS arm64 and Windows AMD64 cp312 abi3 wheels and run the full `tests/python` with
   `requirements-test.txt` only (no model runtimes, `FASTPIPO_REQUIRE_REFERENCES` as in `ci.yml`). Both publish jobs
   need them. This enforces the anti-goal without querying other workflows.
5. Wheel check on every push (agent's call): `ci.yml` gets a job per new platform that builds only the cp312 abi3
   wheel with cibuildwheel (`CIBW_BUILD=cp312-*`, its fast tests included) and runs `check_dist.py` and `abi3audit` on
   it, so a broken macOS or Windows wheel (missing stub, abi3 violation, delocate or DLL problem) shows on the push,
   not at the release. The full Python matrix stays in `release.yml`.
6. README: the platform sentence lists the new wheels; "not tested in CI yet" goes.

### E. Lint and type checking in CI

1. **clang-format** (agent's call): pin `clang-format` from PyPI in a new `requirements-lint.txt` (with the
   clang-tidy and mypy pins below); run it once over `include/`, `src/` and `tests/cpp/` in a commit that changes
   formatting only; add that commit to `.git-blame-ignore-revs`; a CI job `lint` fails on any diff
   (`clang-format --dry-run --Werror`). The existing `.clang-format` stays; if a rule in it produces a layout that
   hurts readability across the codebase, change the rule in the same commit and say so.
2. **clang-tidy** (agent's call): a `.clang-tidy` with `bugprone-*`, `performance-*`, `clang-analyzer-*` and
   `portability-*`, minus the checks that only fire on deliberate patterns (to be listed with a one-line reason each,
   for example `bugprone-easily-swappable-parameters`). It runs on the core sources and the bindings with the
   compile commands of a Release build. Findings are fixed when the fix does not change results; a change that would
   touch arithmetic or evaluation order is suppressed with `NOLINT(<check>)` and a reason. `WarningsAsErrors: '*'`.
   Tests in `tests/cpp/` are not checked (agent's call).
3. **Type checker:** the `lint` job installs the package and runs `python -m mypy` with the pinned mypy (config in
   `pyproject.toml`, unchanged scope `python/fastpipo`) against NumPy 2.x. `tests/python/test_typing.py` stays.
4. CONTRIBUTING: how to run the three checks locally.

### F. Installable CMake package

1. Option `FASTPIPO_INSTALL` (default ON when `FASTPIPO_BUILD_PYTHON` is OFF and the project is the top-level
   project; OFF otherwise, so the wheel gets only `_core` and the stub). It installs the static library, the public
   headers `include/fastpipo/**` (not `src/core/*.hpp`), and an exported target set with
   `fastpipoConfig.cmake`, `fastpipoConfigVersion.cmake` (`SameMinorVersion` while 0.x; agent's call) and
   `fastpipoTargets.cmake` under `${CMAKE_INSTALL_LIBDIR}/cmake/fastpipo`, using `GNUInstallDirs` and
   `CMakePackageConfigHelpers`.
2. Consumers use `find_package(fastpipo 0.11 CONFIG REQUIRED)` and `target_link_libraries(app PRIVATE
   fastpipo::fastpipo)`. The exported target carries `cxx_std_17`, the include directory and the PUBLIC FP flag
   (`-ffp-contract=off` or `/fp:precise`), because the header templates need it in the consumer's code too.
3. `project(fastpipo VERSION 0.11.0 ...)`; the version is checked against `pyproject.toml` by the existing version
   checks or a new one in the `package` job (agent's call: in `check_dist.py` or a CI step, whichever is shorter).
4. `add_subdirectory` / `FetchContent` keep working (the alias target exists); installing is the new path.
5. A minimal consumer in `tests/cmake/consumer/` (one `main.cpp` that calls one public function, for example a greedy
   NMM on three boxes, and checks the result) is configured against the install prefix and run in CI on Linux,
   macOS and Windows (inside the C++ test steps of the jobs in section C and the Linux sanitizer job or a small new
   step; agent's call where it fits).
6. README and `docs/architecture.md`: a short "Using the C++ library" section.

### G. Documentation, decision log, version

- CHANGELOG `## 0.11.0 - unreleased`: platforms, MSVC dispatch, lint, CMake package, any platform-specific fix.
- Decision log rows: support level B; AVX2 on MSVC (approach 2, with the COMDAT reason for rejecting 1); macOS
  deployment target; lint tool pins and checks; CMake package layout and version compatibility; any platform
  difference found in a reference library.
- Version 0.11.0 in `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp` and `project(VERSION)`.
- Steering files (`structure.md`, `tech.md`, `product.md`) updated for the new files, jobs and roadmap status.

## Non-goals

- Model-runtime goldens (torch, Ultralytics, transformers) on macOS or Windows (level C).
- macOS x86_64, Windows ARM64, Windows 32-bit, clang-cl, MinGW, iOS/Android wheels.
- Any change to results, defaults or the public Python API. Golden and bit-exact values do not change.
- NEON intrinsics or other new SIMD paths; AVX2 on GCC/clang stays as it is.
- ASan/UBSan on macOS or Windows (the Linux sanitizer jobs stay).
- Release, tags, TestPyPI rehearsal, dated CHANGELOG headings: the developer does these after v0.11.
- Formatting or linting Python (no ruff/black in v0.11).

## Anti-goals

- A wheel for a platform that CI never ran the golden tests on.
- A SIMD path that can execute AVX2 instructions on a CPU without AVX2, or that gives different bits from the
  baseline loop.
- Install rules that put headers or the static library into the Python wheel.
- Silencing a clang-tidy finding by changing arithmetic, or "fixing" a finding in a way that changes a golden value.

## Constraints

- Runtime dependency stays `numpy>=1.26`; no new runtime dependency.
- `-ffp-contract=off` (GCC/clang) and `/fp:precise` (MSVC) stay PUBLIC; no fast-math.
- No Python or nanobind headers in `include/` or `src/core/`.
- C++17; no C++20.
- Build tools stay pinned through `requirements-build.txt` and `PIP_CONSTRAINT` on every platform.
- The agent never pushes, tags or releases; CI results arrive when the developer pushes. Platform failures that only
  CI can reveal are expected and fixed in follow-up commits from the logs the developer provides.
- Never commit `secret/`, weights, datasets, home paths or `semantic-review/`.

## Left to the builder

- Exact names of new helpers and files not fixed above, as long as they follow `.kiro/steering/structure.md`.
- The clang-tidy exclusion list and each suppression, with reasons.
- How to split the CI YAML (new jobs or a matrix over operating systems), as long as the job names say the platform,
  Python and NumPy version.
- Order of the work, except that the clang-format commit contains formatting only.
