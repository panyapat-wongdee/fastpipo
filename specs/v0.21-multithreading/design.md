# Design: v0.21 — multithreading

## Intent

The developer wants ordinary users to get the speed of every core without writing their own thread pool, and
FastPiPo to use the machine's resources fully, as other libraries already do (developer, 11 Dec 2026). Today the C++
core is single-threaded. Every entry point releases the GIL, so a user who builds a thread pool can run calls on
several images at once, but a user who calls `fpp.greedy_nmm` on one dense image gets one core. The only built-in
parallelism is `Preprocessor(workers=N)`, a Python thread pool (decision row of 6 Dec 2026, which also made
"multi-threading inside the C++ kernel" a non-goal; v0.21 replaces that part of the row).

## Decisions (developer, 11 Dec 2026)

- **Default: on, capped (option C).** With no setting, FastPiPo uses the number of physical cores, at most a cap
  (8, agent's call), and drops to one thread where threads would compete with the caller's own parallelism. Users
  can change it through an environment variable and a function. Rejected: on with every core (oversubscription next
  to torch and in DataLoader workers) and off by default (most users would never turn it on).
- **Mechanism: FastPiPo's own C++ thread pool (approach 1).** A persistent pool of `std::thread` workers inside the
  core library, created on first use. Rejected: OpenMP (AppleClang has none, so the macOS wheel would have to bundle
  `libomp`, and a bundled `libgomp` / `libomp` next to torch's or MKL's runtime in one process is a known source of
  crashes and oversubscription, the problem option C exists to avoid) and a Python-level pool like
  `Preprocessor(workers=)` (it only helps work that is already several calls, its 0.1–0.4 ms fixed cost per call
  eats the gain, and the dense single-image merge, the pitch, would not get faster).

## Goals

1. **Same bits at every thread count.** For every function, the output with 1 thread, 2 threads, the default and
   64 threads is identical, bit for bit, and equal to what 0.20.0 returns today (so the goldens keep passing
   unchanged). Work is split only where pieces are independent, and every result that depends on order (CSR groups,
   output rows, floating-point sums, tie-breaks) is assembled in the same fixed order as the single-threaded code.
2. **Configuration.**
   - `fpp.set_num_threads(n)` and `fpp.get_num_threads()` (process-wide, `n >= 1`, `check_int` rules: `TypeError`
     for a wrong type, `ValueError` below 1). `get_num_threads()` returns the number FastPiPo will use.
   - Environment, read once on first use: `FASTPIPO_NUM_THREADS` wins and is strict (an invalid value raises at
     first use, naming the variable). Otherwise `OMP_NUM_THREADS` can only lower the default: FastPiPo reads its
     first element (OpenMP allows lists such as `4,2`), ignores a value it cannot parse (a debug-level log message),
     and never lets it raise the default above the cap, because other libraries own this variable and HPC jobs set
     it to 32 or 64 for BLAS (agent's call).
   - Default: `min(physical cores available to the process, 8)`. "Available" honours CPU affinity and cgroup limits
     where the platform exposes them (Linux `sched_getaffinity` and the cgroup CPU quota; macOS `hw.physicalcpu`;
     Windows the processor information API); when physical cores cannot be determined, half the logical count, at
     least 1 (agent's call).
   - An explicit setting (variable or function) may exceed the cap; the cap only bounds the default.
3. **No competition with the caller's parallelism.**
   - Concurrent calls: the pool serves one call at a time. A call that finds it busy (for example, the user's own
     thread pool running eight FastPiPo calls) runs on its own thread, single-threaded. This replaces "detect that
     we were called from a thread pool": it gives the same result without guessing, and a call from a web server's
     worker thread still gets the pool when nothing else is using it (agent's call).
   - Nested calls (a parallel section inside a parallel section) run inline.
   - Other processes (developer, 11 Dec 2026): when torch is already imported (`"torch" in sys.modules`; FastPiPo
     never imports it), the default is at most `torch.get_num_threads()`. torch sets that to 1 in every DataLoader
     worker (`torch/utils/data/_utils/worker.py`), so workers get one thread, and next to torch FastPiPo uses no more
     threads than torch does. The check runs in the Python layer when the thread count is first resolved and again
     after a fork; an explicit setting skips it. Other multiprocessing setups without torch get at most the cap per
     process, and the guide says to set `FASTPIPO_NUM_THREADS=1` there.
   - `fork`: the child process (DataLoader workers, multiprocessing on Linux) must not hang on pool threads it did
     not inherit. The pool records its owner process and is rebuilt lazily in a child; `pthread_atfork` or a pid
     check, builder's choice.
   - `Preprocessor(workers=N)` keeps its meaning. While its Python pool runs several images, each image's pack call
     finds the C++ pool busy or inline and runs single-threaded, so the two do not multiply (agent's call; the
     builder confirms by measurement).
4. **Small inputs never get slower.** Each parallel section has a minimum amount of work below which it runs on the
   calling thread. The thresholds are measured on the benchmark machine and on a CI runner, not guessed. Target: at
   every benchmarked size, the default thread count is no slower than one thread by more than the measurement noise
   (5% of the median).
5. **Speed target.** Every kernel and postprocess row in scope (below) at its largest benchmarked size is at least
   2× faster with the default threads (8 on the benchmark machine) than with one thread, or its benchmark note
   states the measured reason it is not (for example, "the sequential keeper sweep is 70% of the time"). This is a
   target, not a gate, as in v0.20.
6. **Scope: every C++ kernel with independent work.** The builder profiles first and parallelizes where the profile
   shows the time is; candidates, in the order the pitch cares about:
   - Merge driver (`src/core/merge.cpp`, HBB and OBB): class buckets run in parallel; candidate search and the
     metric of every candidate pair are computed in parallel into per-box match lists (then the keeper sweep of
     phase 1 stays sequential and reads them); phase 2 rows are independent per keeper. The sequential sweep is the
     part that cannot be split; how much of the time it is decides the gain.
   - `merge_tiles` (all methods) through the same drivers.
   - Soft-NMS pair lists and decay sums (`src/core/soft_nms.cpp`), ensemble-boxes NMS.
   - Fusion (`src/core/fusion.cpp`, `fusion_nd.cpp`): pair and neighbour search; the clustering visit order and every
     sum stay sequential where the reference's order decides the bits.
   - Masks (`src/core/masks.cpp`): per-mask decoding, pasting, bilinear resize, pairwise mask overlap.
   - Decoding: score scans (`scores.cpp`) by row chunks, torchvision NMS (`tv_nms.cpp`) IoU work, heatmap argmax
     and pose decoding per map and per box (`heatmaps.cpp`, `pose.cpp`), OKS pairs (`oks_nms.cpp`).
   - Preprocessing pack (`pack.cpp`) by rows or images; `box_iou` and `mask_iou` matrices.
   - Out of scope: the stepwise oriented fusion state (Python drives it one box per call; logged exception of 4 Dec
     2026), and every part that runs in NumPy for exactness (the OBB merged corners, the soft-NMS `exp` calls, the
     NumPy steps of oriented fusion). The SAHI and supervision adapters gain only through the core calls they make.
7. **Tests.**
   - A thread-count equality test: every public function, on inputs large enough to cross the thresholds, returns
     identical arrays with `set_num_threads(1)`, `2`, `7` and `64` (odd counts catch chunking errors).
   - The golden suite runs once more in CI with `FASTPIPO_NUM_THREADS` set above the runner's core count (agent's
     call: 4 on the `test` job), so the goldens prove the multithreaded path, not only the default.
   - Unit tests of the pool: busy pool runs inline, nesting, exceptions thrown in a worker reach the caller as the
     same `std::invalid_argument` / Python exception as today, `fork` in a child, thread count after
     `set_num_threads`, environment parsing (an invalid `FASTPIPO_NUM_THREADS` raises at first use with the variable named; `OMP_NUM_THREADS` lists, invalid values and values above the cap).
   - A ThreadSanitizer job in CI (`cpp-sanitizers` gains a TSan configuration of the C++ tests, which also run the
     pool at several thread counts).
8. **Benchmarks.** Every benchmark in scope gains a thread-count variant: FastPiPo at 1 thread and at the default.
   Existing variants keep what they measure; the 1-thread row is the comparison with v0.20. The end-to-end
   pipelines behind the claims are rerun too, at 1 thread and at the default (developer, 11 Dec 2026), except those
   where inference takes almost all the time (MONAI 3D, the sparse images), whose notes already say so. Each row states
   FastPiPo's thread count next to the references' (the run header already records numba's and torch's). The
   page's sentence "FastPiPo is single-threaded" changes. The run is `benchmarks/results/v0.21/` with the v0.19
   pins, on the measuring machine, under the v0.19 busy rule; benchmarks v0.21 does not touch are not rerun.
9. **Claims and records.** Claims in `README.md`, `docs/guide/`, `AGENTS.md` ("Selling point") and
   `benchmarks/README.md` state single-thread and default-thread numbers separately, each labeled. A guide section
   "Threads" documents the defaults, the variables, the busy-pool rule and how to pin to 1 thread. Decision rows: the
   pool and default (replacing the C++ non-goal of 6 Dec 2026), the cap, the busy rule, and any missed target with its
   reason. CHANGELOG 0.21.0 (undated), version 0.21.0. `AGENTS.md` gains the rule "parallel sections go through the
   pool, never change results with the thread count" next to the GIL rule.

## Non-goals

- GPU kernels, running inference, OpenMP, TBB or any new runtime dependency.
- A per-call `threads=` parameter on every function (agent's call: the process-wide setting and the environment
  variable cover the users this targets; a per-call option can be added later without breaking anything).
- Parallelizing NumPy code that the package runs for exactness, or moving it to C++ to parallelize it if that would
  change a bit.
- Changing the reference variants of a benchmark to make the ratio look better.

## Anti-goals

- Any result that depends on the thread count or on timing, even in the last bit or in tie order.
- A default that makes a small call slower, or that oversubscribes when the user runs FastPiPo inside their own
  thread pool, a DataLoader worker or next to torch.
- A hang after `fork`, at interpreter exit, or at DLL unload on Windows (the pool must not join threads from a
  static destructor at a point where that deadlocks; the builder chooses how it shuts down).
- Speed numbers that compare multithreaded FastPiPo with a single-threaded reference without saying so.

## Constraints

- Everything in the decision log stays binding; C++17 (`std::thread`, `std::mutex`, `std::condition_variable`,
  atomics are enough); nanobind; no NumPy C API; one wheel for NumPy 1.26 and 2.x; abi3.
- The core keeps no Python or nanobind types. The pool lives in `include/fastpipo/` and `src/core/`; the bindings
  only expose set/get.
- The core already throws `std::invalid_argument` for its own preconditions; exceptions from worker threads must
  reach the calling thread unchanged.
- Linux x86_64 and aarch64 (glibc and musl), macOS arm64, Windows x86_64 with MSVC stay green, with `-Werror` /
  `/WX`, clang-tidy and ASan/UBSan.
- The measuring machine is shared (Xeon Gold 5218, 2 × 16 cores, 64 logical): the v0.19 busy rule applies, and
  multithreaded runs are more sensitive to other users' load, so each run header records the load average.
- The developer pushes; CI results arrive after a push. No release.

## Left to the builder

- The pool's internals: work splitting (static chunks or a shared counter), how the per-box match lists are stored
  without per-box heap allocation, wake-up and shutdown, fork handling.
- Which kernels get parallel sections, in what order, once profiled, and their minimum-work thresholds.
- Where the physical-core detection lives (`include/fastpipo/detail/cpu.hpp` is the natural place).
- The exact names of internal symbols, test files and benchmark variants, and the wording of the guide section.
