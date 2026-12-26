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

The default is 1 because threads did not pay off in the pipelines FastPiPo targets: every end-to-end pipeline of the
benchmark run measured 0.97× to 1.09× at 4 threads. Turn them on where your own measurement shows a gain,
typically batch jobs that call FastPiPo back to back, or calls that take tens of milliseconds.

## When a call stays on one thread

- Its input is small: each parallel section has a measured minimum size (500 to 5,000 boxes, a few small masks).
- Another call is using the pool: calls from your own threads run side by side, each single-threaded, so threads
  never multiply.
- It runs inside a parallel section of FastPiPo.

`Preprocessor(workers=N)` is separate: it runs the images of a batch on N Python threads.

## Where threads help

4 threads against 1 on a Google Colab T4 High-RAM runtime with 4 physical cores (`benchmarks/results/v0.25/`, on the
[benchmark page](../benchmarks.md)):

| Work | 4 threads vs 1 |
| --- | --- |
| Greedy NMM and NMS of 20,000 boxes on arrays / through the SAHI drop-in classes | 2.0× to 2.5× / 1.1× to 1.8× |
| WBF and NMW of 20,000 boxes | 1.8× to 2.4× (the kernels alone 2.5× to 2.9×) |
| Soft-NMS of 20,000 boxes | 1.3× to 1.8× |
| 1D fusion of 12,000 candidates (THUMOS14) | 1.4× to 1.8× |
| Mask crop windows (`resize_masks(output="crop")`), 100 to 300 masks at 1080×1920 / 20 masks at 2160×3840 | 1.4× to 2.0× / 1.1× to 1.2× |
| Mask `with_nmm` after `InferenceSlicer(overlap_filter=NONE)`, dense masks | 2.2× |
| supervision's `with_fusion` on 50 and 200 dense masks | 1.7× to 2.7× |
| Heatmap smoothing (`gaussian_reflect`), 136 and 1,064 maps | 2.1× to 2.7× |
| Below the size thresholds (every real VisDrone and DOTA set) | 0.92× to 1.06×, which is noise |
| End to end (SAHI, supervision, TTA, Ultralytics, DOTA, THUMOS14) | 0.97× to 1.09× |

Greedy NMM, NMS, soft-NMS and WBF visit boxes in score order, and that order decides the result, so each class runs
on one thread; different classes and images run at once.

## Limits

- **The first call after a pause.** Idle workers sleep after 200 ms. On a machine whose idle cores clock down, a
  5 to 20 ms call that follows single-threaded work wakes them on slow cores and can be slower than on 1 thread.
  The Colab run did not show it. Measure your own calls at both counts.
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
