# Threads

FastPiPo's C++ kernels can run on their own thread pool, but by default they use 1 thread. Every function returns the
same bits at every thread count.

```python
import fastpipo as fpp

fpp.get_num_threads()   # 1 unless set
fpp.set_num_threads(8)  # up to 8 threads, for the whole process
fpp.set_num_threads(1)  # back to the calling thread only
```

## Turning threads on

- `fpp.set_num_threads(n)` takes 1 to 1024 and wins over everything.
- `FASTPIPO_NUM_THREADS=n` sets the count for the process. An invalid value makes `import fastpipo` raise
  `ValueError`. It is read once per process, and again in a forked child.
- `OMP_NUM_THREADS` and torch's thread count do not change FastPiPo's count.

The default is 1 because threads did not pay off in the pipelines FastPiPo targets: every end-to-end pipeline on the
benchmark machine measured 0.90× to 1.07× at 8 threads. Turn them on where your own measurement shows a gain,
typically batch jobs that call FastPiPo back to back, or calls that take tens of milliseconds.

## When a call stays on one thread

- Its input is small: each parallel section has a measured minimum size (500 to 5,000 boxes, a few small masks).
- Another call is using the pool: calls from your own threads run side by side, each single-threaded, so threads
  never multiply.
- It runs inside a parallel section of FastPiPo.

`Preprocessor(workers=N)` is separate: it runs the images of a batch on N Python threads.

## Where threads help

8 threads against 1 on the benchmark machine (2 × Xeon Gold 5218; `benchmarks/results/v0.21/`, on the
[benchmark page](../benchmarks.md)):

| Work | 8 threads vs 1 |
| --- | --- |
| Mask crop windows (`resize_masks(output="crop")`), 100 to 300 masks at 1080×1920 | 1.47× to 1.84× |
| Mask `with_nmm` after `InferenceSlicer(overlap_filter=NONE)`, dense masks | 1.59× |
| Heatmap smoothing; transformers-rule `decode_vitpose`, 8 and 32 boxes | 1.59× to 2.6× |
| ensemble-boxes NMS / soft-NMS / NMW at 20,000 boxes | 1.61× to 1.64× / 1.16× to 1.57× / 1.13× to 1.43× |
| Below the size thresholds (every real VisDrone and DOTA set) | 0.93× to 1.07× |
| End to end (SAHI, supervision, TTA, Ultralytics, DOTA, THUMOS14) | 0.90× to 1.07× |

Greedy NMM, NMS, soft-NMS and WBF visit boxes in score order, and that order decides the result, so each class runs
on one thread; different classes and images run at once.

## Limits

- **The first call after a pause.** Idle workers sleep after 200 ms. On a machine whose idle cores clock down, a
  5 to 20 ms call that follows single-threaded work wakes them on slow cores and can be slower than on 1 thread
  (0.63× to 0.93× in the benchmark run; the same merge back to back was 2× faster). Measure your own calls at both
  counts.
- **BLAS.** NumPy's OpenBLAS threads keep spinning briefly after a matrix product (for example inside
  `masks_from_prototypes`); `OPENBLAS_NUM_THREADS=1` removes the contention.
- **Processes.** With many worker processes (multiprocessing, `DataLoader` workers), set `FASTPIPO_NUM_THREADS=1` in
  the workers.
- **Daemon threads at exit.** On Python 3.11 and 3.12 the process aborts (`terminate called without an active
  exception`) when the interpreter exits while a daemon thread is inside a FastPiPo call, at any thread count. Python
  stops such threads in a way C++ code cannot survive, and torch and OpenCV abort too. Join the threads before exit;
  Python 3.13 and 3.14 did not abort.
- Worker threads use the calling thread's floating-point environment (rounding, flush-to-zero), so the bits stay the
  same at every count.

## See also

- API: [threads](../api/threads.md).
