# v0.21 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every C++ kernel with independent work a parallel path on FastPiPo's own thread pool, on by default
(physical cores, at most 8, at most torch's count when torch is loaded), with the same bits at every thread count, and
publish 1-thread and default-thread numbers.

**Architecture:** One pool in the core (`include/fastpipo/detail/parallel.hpp`, `src/core/parallel.cpp`) with a single
entry point, `detail::parallel_for`, that splits a range into chunks, runs inline when the pool is busy, nested, or the
work is below its threshold, and rethrows the exception of the lowest failing chunk. Kernels only ever write to
disjoint, pre-sized outputs inside a parallel section and merge order-dependent results afterwards on the calling
thread. The default thread count comes from a provider function the bindings install (it reads `sys.modules` for torch
under the GIL); the core sees only a `std::function<std::size_t()>`.

**Tech Stack:** C++17 (`std::thread`, `std::mutex`, `std::condition_variable`, atomics), CMake `Threads::Threads`,
nanobind, pytest, Catch2, ThreadSanitizer, the `benchmarks/run.py` harness.

**Spec:** `specs/v0.21-multithreading/design.md`

## Global Constraints

- Same bits at every thread count (1, 2, 7, 64, default) and equal to 0.20.0; a golden test is never loosened.
- No API change except `fpp.set_num_threads(n: int) -> None` and `fpp.get_num_threads() -> int`.
- Default `min(physical cores available, 8)`; fallback half the logical count, at least 1; with `"torch" in
  sys.modules`, also at most `torch.get_num_threads()`; an explicit setting skips the cap and the torch check.
- `FASTPIPO_NUM_THREADS` strict (invalid raises at first use, naming the variable); `OMP_NUM_THREADS` first element
  only, only lowers the default, invalid ignored with a debug log.
- No OpenMP, TBB or other new runtime dependency; no Python or nanobind types in `include/` or `src/core/`.
- Inside a parallel section: no allocation per box, no shared mutable state except disjoint output slices.
- Small inputs: default threads no slower than 1 thread by more than 5% of the median at any benchmarked size.
- Speed target (not a gate): ≥ 2× at default vs 1 thread at the largest size of each kernel/postprocess row in scope,
  or a measured reason in the benchmark note and a decision row.
- `docs/decisions.md` append-only; CHANGELOG 0.21.0 undated; `AGENTS.md` < 32,768 bytes.
- `-Werror` / `/WX`, clang-format, clang-tidy, mypy, ASan/UBSan stay green; MSVC, macOS arm64, musl, aarch64 build.
- No push, tag or release. Commit identity: Panyapat Wongdee <panyapat_wongdee@hotmail.com>.

## Review Focus

- `fork` after the pool has started (Linux multiprocessing, DataLoader workers): the child must not hang, and must
  return the same bits. Test in Task 1 (C++ `fork` + call) and Task 2 (`multiprocessing` with `fork` context).
- An exception thrown in a worker chunk (NaN found late, `std::invalid_argument` from a check inside the section) must
  surface as the same Python exception type and message as at 1 thread, with no partial write to `out=`. Test in
  Task 1 (C++) and Task 3 (Python, per kernel family).
- Calls from many Python threads at once (the user's own pool, 16 threads × the same call) must all return the bits of
  a single call and never deadlock. Test in Task 2.
- Interpreter exit and module unload while the pool is idle, and on Windows DLL unload: no hang. Test in Task 2
  (subprocess that imports, calls once, exits; checked with a timeout).
- `set_num_threads` called while another thread is inside a parallel section: the running call finishes with the old
  count, the next uses the new one, no crash. Test in Task 1.

---

### Task 1: The pool in the core

**Files:**
- Create: `include/fastpipo/detail/parallel.hpp`, `src/core/parallel.cpp`, `tests/cpp/test_parallel.cpp`
- Modify: `include/fastpipo/detail/cpu.hpp` (physical-core detection), `CMakeLists.txt` (source, `find_package(Threads
  REQUIRED)`, `target_link_libraries(fastpipo PUBLIC Threads::Threads)`), `cmake/fastpipoConfig.cmake.in`
  (`include(CMakeFindDependencyMacro)` + `find_dependency(Threads)`), `tests/cpp/CMakeLists.txt`,
  `.github/workflows/ci.yml` (`cpp-sanitizers` matrix gains `tsan`: `-fsanitize=thread`, RelWithDebInfo)

**Interfaces:**
- Produces (namespace `fastpipo::detail`):
  - `std::size_t available_physical_cores() noexcept;` (Linux: affinity mask ∩ `/sys/devices/system/cpu/*/topology`
    core ids, divided by the cgroup v2 `cpu.max` quota rounded up; macOS `hw.physicalcpu`; Windows
    `GetLogicalProcessorInformationEx(RelationProcessorCore)`; on failure `max(1, hardware_concurrency() / 2)`)
  - `void set_num_threads(std::size_t n);` (`n == 0` throws `std::invalid_argument`); `void reset_num_threads();`
    (back to the default); `std::size_t get_num_threads();` (explicit value, or `default_provider()`)
  - `void set_default_provider(std::function<std::size_t()> f);` (called by the bindings; without one the default
    is `min(available_physical_cores(), 8)`)
  - `template <class F> void parallel_for(std::size_t n, std::size_t min_items, F&& body);` — `body(begin, end)` over
    `[0, n)`; runs `body(0, n)` inline when `n < 2 * min_items`, the thread count is 1, the pool is busy, or the
    caller is already inside a section. Chunks are contiguous and fixed by `(n, threads)` only. The exception of the
    lowest-index failing chunk is rethrown on the caller after all chunks finish.
  - `bool in_parallel_section() noexcept;` (for tests and assertions)

- [ ] **Step 1: Write the failing tests** in `tests/cpp/test_parallel.cpp`: `parallel_for` covers `[0, n)` exactly once
  for `n` in {0, 1, 7, 1000, 1'000'003} and threads in {1, 2, 7, 64}; chunk boundaries are identical across two runs;
  `n < 2 * min_items` runs on the calling thread (`std::this_thread::get_id()`); a nested call runs inline; a second
  `std::thread` calling while the pool is busy runs inline and both finish; chunks 3 and 5 throw → the chunk-3
  exception is rethrown; `set_num_threads(0)` throws; `set_num_threads` from another thread during a running section
  does not affect that section; `available_physical_cores() >= 1`; on POSIX, `fork()` after a parallel call, child
  runs `parallel_for` and `_exit(0)` within 10 s (parent `waitpid` with alarm).
- [ ] **Step 2: Run and see them fail:** `cmake --build build-cpp && ctest --test-dir build-cpp -R parallel` → compile
  error (header missing).
- [ ] **Step 3: Implement** the pool: workers created on first multi-threaded section, kept for the process; one
  `std::mutex` try-lock for "busy"; a thread-local flag for nesting; the owner pid recorded, and a call in another pid
  drops the old pool object without joining (its threads do not exist in the child) and builds a new one. Shutdown:
  the pool is intentionally leaked (never joined from a static destructor; the Windows loader lock would deadlock).
- [ ] **Step 4: Run** `ctest --test-dir build-cpp --output-on-failure` → all pass, also with `-fsanitize=thread`
  locally (`cmake -B build-tsan -DCMAKE_CXX_FLAGS=-fsanitize=thread …`) → no report.
- [ ] **Step 5: Run** `tests/cmake/run_consumer.sh` → passes (the consumer links `Threads::Threads` through the package).
- [ ] **Step 6: Commit** `feat(core): thread pool and parallel_for (detail/parallel.hpp)`.

### Task 2: Thread settings in Python

**Files:**
- Create: `python/fastpipo/_threads.py`, `tests/python/test_threads.py`
- Modify: `src/bindings/module.cpp` (`_core.set_num_threads`, `_core.reset_num_threads`, `_core.get_num_threads`,
  `_core.set_default_provider`), `python/fastpipo/__init__.py` (exports, `__all__`), `docs/api/` (regenerated with
  `tools/gen_api.py`), `tests/python/test_typing.py` (if it lists `__all__`)

**Interfaces:**
- Consumes: Task 1 functions.
- Produces: `fpp.set_num_threads(n: int) -> None` (`check_int(n, "n", minimum=1)`), `fpp.get_num_threads() -> int`;
  `_threads._default() -> int` (env + cap + torch rule; the provider the bindings call with the GIL held). The
  provider is called before the pool's busy lock is taken, and only for a section that would use more than one
  thread.

- [ ] **Step 1: Write the failing tests** in `tests/python/test_threads.py` (each env case in a subprocess):
  `FASTPIPO_NUM_THREADS=3` → `get_num_threads() == 3`; `=12` → 12 (above the cap); `=0`, `=abc`, `=2,1` →
  `ValueError` naming `FASTPIPO_NUM_THREADS` at first `get_num_threads()`; `OMP_NUM_THREADS=2` → 2 (when physical
  cores ≥ 2); `=64` → default unchanged; `=4,2` → `min(default, 4)`; `=x` → default, no error; `set_num_threads(True)`
  and `(2.0)` → `TypeError`, `(0)` → `ValueError`; with a fake `torch` module in `sys.modules` whose
  `get_num_threads()` returns 1 → `get_num_threads() == 1`, and an explicit `set_num_threads(4)` → 4; 16 Python
  threads × `fpp.greedy_nmm` on 5,000 boxes return arrays equal to one call; `multiprocessing` `fork` context: a child
  after a parent call returns equal arrays within 30 s; a subprocess that imports, calls once with 8 threads and exits
  finishes within 30 s; with real torch installed (the `ml` env; skipped otherwise), a `DataLoader(num_workers=2)`
  whose dataset returns `fpp.get_num_threads()` yields 1 from each worker.
- [ ] **Step 2: Run** `/tmp/gt.sh up tests/python/test_threads.py` → FAIL (`AttributeError: set_num_threads`).
- [ ] **Step 3: Implement** `_threads.py` (reads env once, caches the parsed value; torch read as
  `sys.modules.get("torch")`, never imported) and the bindings; install the provider at import.
- [ ] **Step 4: Run** the test file → PASS; `tools/gen_api.py --check` → up to date; `python -m mypy` → clean.
- [ ] **Step 5: Commit** `feat: fpp.set_num_threads / get_num_threads, default from cores, env and torch`.

### Task 3: Thread-count equality harness

**Files:**
- Create: `tests/python/test_thread_equality.py`
- Modify: `.github/workflows/ci.yml` (`test` job, Python 3.12 / NumPy 2.x leg: a second `pytest tests/python/golden`
  run with `FASTPIPO_NUM_THREADS=4`; `golden-ml`: the same)

**Interfaces:**
- Produces: `CASES: list[tuple[str, Callable[[], Any]]]` in `test_thread_equality.py`, one entry per public function
  family, each building an input large enough to cross every threshold (≥ 20,000 boxes, ≥ 256 masks of 160×160,
  batches of 64 for decoders and pack); `assert_same(a, b)` compares every array field (dtype, shape,
  `np.array_equal` on the byte view so `-0.0` and NaN payloads count) and every `Groups` CSR array. The test runs
  each case at `set_num_threads(1)`, 2, 7, 64 and the default, and compares with the 1-thread result. Kernel tasks
  4 to 7 add their cases here first.

- [ ] **Step 1: Write** the harness with the cases of every public function as it is today (they pass trivially
  while the kernels are serial), plus the exception cases: NaN in the last box of 20,000 → same `ValueError` text at
  every count; `out=` buffer untouched after a raising call.
- [ ] **Step 2: Run** `/tmp/gt.sh up tests/python/test_thread_equality.py` → PASS (serial baseline).
- [ ] **Step 3: Commit** `test: equality across thread counts; CI goldens at 4 threads`.

### Task 4: Merge driver and `merge_tiles`

**Files:**
- Modify: `src/core/merge.cpp`, `include/fastpipo/algorithms/greedy_nmm.hpp`, `include/fastpipo/algorithms/nmm.hpp`
  (match lists), `tests/cpp/test_merge.cpp`, `tests/python/test_thread_equality.py`

**Interfaces:**
- Consumes: `detail::parallel_for`.
- Produces: no public change. Inside `merge()`: buckets run in parallel into per-bucket `MergeResult`s concatenated in
  bucket order; candidate search and match predicate evaluated in parallel into a CSR list of matches per rank
  position (in the exact order the serial code visits candidates); the keeper sweep stays serial and reads it;
  phase 2 rows in parallel per keeper into pre-sized outputs.

- [ ] **Step 1: Profile** `merge.greedy_nmm_postprocess.synthetic` and `.real` at 20,000 boxes (`perf record`); write
  the shares (rank, candidates, sweep, phase 2) into the commit message.
- [ ] **Step 2: Add** HBB/OBB × NMS/NMM/greedy NMM × sahi/supervision × class-aware/agnostic cases to the harness and
  a Catch2 test that compares `merge` at 1 and 7 threads on 50,000 seam boxes; run → PASS (still serial).
- [ ] **Step 3: Implement** the three parallel sections; the match lists live in two flat vectors per bucket.
- [ ] **Step 4: Run** `ctest`, `/tmp/gt.sh up tests/python/test_thread_equality.py tests/python/golden -x -q` and
  `FASTPIPO_NUM_THREADS=7 /tmp/gt.sh up tests/python/golden -q` → all pass.
- [ ] **Step 5: Measure** 1 vs default threads at 500 to 20,000 boxes; set `min_items` so 500 is not slower.
- [ ] **Step 6: Commit** `perf(merge): parallel buckets, match lists and phase 2`.

### Task 5: Soft-NMS and fusion

**Files:**
- Modify: `src/core/soft_nms.cpp`, `src/core/fusion.cpp`, `src/core/fusion_nd.cpp`, matching `tests/cpp/test_*.cpp`,
  `tests/python/test_thread_equality.py`

**Interfaces:**
- Consumes: `detail::parallel_for`. Produces: no public change.

- [ ] **Step 1: Profile** `fusion.hbb.*`, `fusion.nd.*` and the soft-NMS rows at their largest sizes; shares in the
  commit message.
- [ ] **Step 2: Add** soft-NMS (linear, gaussian, HBB, OBB corners), ensemble-boxes NMS, WBF (supervision and
  ensemble-boxes rules, experimental seed), NMW, 1D and 3D WBF cases; run → PASS.
- [ ] **Step 3: Implement** parallel pair lists and neighbour searches; every decay sum and cluster sum keeps its
  serial order (each sum is computed by one chunk in the serial order, or not parallelized).
- [ ] **Step 4: Run** `ctest`, equality harness, goldens at 1 and 7 threads → all pass.
- [ ] **Step 5: Measure** and set thresholds as in Task 4; **Commit** `perf(fusion): parallel pair and neighbour search`.

### Task 6: Masks

**Files:**
- Modify: `src/core/masks.cpp` (and `src/core/bilinear_avx2.hpp` call sites), `tests/cpp/test_masks.cpp`,
  `tests/python/test_thread_equality.py`

- [ ] **Step 1: Profile** `masks.*` rows; **Step 2: Add** cases for `semantic_masks`, `resize_masks` (every `mode`,
  `output="crop"`), `masks_from_prototypes`, `paste_masks`, `mask_iou`, mask `nms` / `greedy_nmm` / `soft_nms`; run →
  PASS.
- [ ] **Step 3: Implement** parallel sections per mask and per output row band (the AVX2 and baseline loops stay as
  they are; dispatch decided once before the section).
- [ ] **Step 4: Run** `ctest`, harness, goldens at 1 and 7 threads, `tools/bench_simd.py` → all pass.
- [ ] **Step 5: Measure**, set thresholds; **Commit** `perf(masks): parallel decoding and overlap`.

### Task 7: Decoding, keypoints, pose, preprocessing, pairwise IoU

**Files:**
- Modify: `src/core/scores.cpp`, `tv_nms.cpp`, `oks_nms.cpp`, `heatmaps.cpp`, `pose.cpp`, `rtmlib_nms.cpp`,
  `pack.cpp`, `tile_fragments.cpp` where profiled worthwhile; the box IoU binding in `src/bindings/module.cpp` calls
  a core function; matching `tests/cpp/test_*.cpp`, `tests/python/test_thread_equality.py`

- [ ] **Step 1: Profile** `decode.*`, `keypoints.*`, `top_down.*`, `preprocess.*`, `tiling.*` rows; kernels under 5%
  of their row's time are left serial and listed in the commit message.
- [ ] **Step 2: Add** cases (`decode_yolo` incl. OBB and pose, `decode_end2end`, `decode_detr`, `decode_detr_topk`,
  torchvision decoders, `nms(semantics="torchvision")`, `oks_nms`, `soft_oks_nms`, `decode_keypoint_rcnn`,
  `decode_simcc`, `decode_vitpose`, RTMO, `Preprocessor` with `workers=1` and `workers=4`, `box_iou`); run → PASS.
- [ ] **Step 3: Implement** parallel sections: score scans by row chunks with per-chunk candidate lists concatenated
  in row order before top-k; per map / per box for heatmaps and pose; pack by output rows; `box_iou` by row bands.
- [ ] **Step 4: Run** `ctest`, harness, goldens (`up`, `ml`, `v126`) at 1 and 7 threads → all pass.
- [ ] **Step 5: Measure**, set thresholds, and check that `Preprocessor(workers=4)` at default threads is not slower
  than at 1 thread (the busy-pool rule must keep the two pools from multiplying); **Commit** `perf(decode, pose,
  pack): parallel sections`.

### Task 8: Benchmarks with thread counts

**Files:**
- Modify: `benchmarks/harness/runner.py` (calls `fastpipo.set_num_threads(ctx.threads)` around each case; records
  `fastpipo_threads` and `available_physical_cores`), `benchmarks/harness/report.py`, `benchmarks/harness/page.py`
  (header sentence: FastPiPo's thread count per table; the row label shows `1 thread` / `N threads`), every suite file
  of a benchmark in scope (a `threads` variant: `1` and `"default"`), `benchmarks/README.md`, `tests/python/` harness
  tests that pin the page format

**Interfaces:**
- Consumes: `fpp.set_num_threads`, `fpp.get_num_threads`. Produces: variant key `threads` in the result JSON; the
  existing variants' rows keep their keys (they become the `threads=1` rows).

- [ ] **Step 1: Write the failing test** that a smoke run records `fastpipo_threads` per case and that a page renders
  both rows with their labels; run → FAIL.
- [ ] **Step 2: Implement**; run the test and `python benchmarks/run.py run --suite quick --smoke` → PASS, page renders.
- [ ] **Step 3: Commit** `bench: thread-count variants and FastPiPo's thread count on the page`.

### Task 9: v0.21 run, claims and records

**Files:**
- Create: `benchmarks/results/v0.21/` (JSON), `docs/guide/threads.md` (+ `mkdocs.yml` nav)
- Modify: `.gitignore` (`!benchmarks/results/v0.21/`), `docs/benchmarks.md` (rendered from v0.21, v0.20, v0.19),
  `.github/workflows/ci.yml` (the `page --check` line gains `benchmarks/results/v0.21`), `README.md`, `docs/guide/`,
  `AGENTS.md` (Selling point, Roadmap, the rule "parallel sections go through `detail::parallel_for`; results never
  depend on the thread count" next to the GIL rule, the 6 Dec 2026 non-goal note), `benchmarks/README.md`,
  `docs/architecture.md` (pool section and source layout), `docs/decisions.md` (rows below), `CHANGELOG.md` (0.21.0,
  undated), version 0.21.0 in `pyproject.toml`, `CMakeLists.txt`, `src/bindings/module.cpp`,
  `python/fastpipo/__init__.py`, `tests/cmake/consumer/CMakeLists.txt`, `CITATION.cff` if it carries the version

- [ ] **Step 1: Run** on the measuring machine, kernel and postprocess benchmarks in scope and the end-to-end
  pipelines behind the claims except MONAI 3D and the sparse images: `python benchmarks/run.py run <names> --out
  benchmarks/results/v0.21`, under the v0.19 busy rule (rerun a case whose header shows load from other users).
- [ ] **Step 2: Check** both targets per row (≥ 2× at the largest size; ≤ 5% slower at the smallest); a missed one
  gets a measured reason in its `notes=`.
- [ ] **Step 3: Render** `python benchmarks/run.py page benchmarks/results/v0.21 benchmarks/results/v0.20
  benchmarks/results/v0.19 --out docs/benchmarks.md`; update the CI check line.
- [ ] **Step 4: Write** claims (1-thread and default-thread numbers, each labeled; FastPiPo's thread count stated
  whenever a reference is single-threaded), the guide page, `AGENTS.md`, architecture, CHANGELOG, version bump.
  Decision rows: the pool and the default (replaces the "not multi-threading inside the C++ kernel" part of the 6 Dec
  2026 row), cap 8, the busy-pool rule, the torch rule, the `OMP_NUM_THREADS` rule, each missed target.
- [ ] **Step 5: Verify** `/tmp/verify20.sh` equivalent for v0.21 (ctest; `up`, `ml`, `spike`, `v126` suites, also at
  `FASTPIPO_NUM_THREADS=7`), clang-format, clang-tidy, mypy, `tools/gen_api.py --check`, `mkdocs build --strict`,
  `run_consumer.sh`, `test_agent_files.py`, `test_repo_versions.py`, `page --check` → all clean.
- [ ] **Step 6: Commit** `docs: v0.21 measurement and claims; CHANGELOG 0.21.0 (undated); decision rows`.
