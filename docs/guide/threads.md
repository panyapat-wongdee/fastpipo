# Threads

Since 0.21 the C++ kernels of FastPiPo can run on their own thread pool. By default they do not: FastPiPo uses 1
thread unless you ask for more. Every function returns the same bits at every thread count, so a result computed on 1
thread equals the result on 8.

```python
import fastpipo as fpp

fpp.get_num_threads()   # 1 unless set
fpp.set_num_threads(8)  # use up to 8 threads, for the whole process
fpp.set_num_threads(1)  # back to every kernel on the calling thread
```

## The default and how to change it

The default is 1 because threads did not pay off in the pipelines FastPiPo targets: on the benchmark machine every
end-to-end pipeline measured 0.90× to 1.07× at 8 threads, and a short call after a pause was slower (see "The first call
after a pause" below). Turn threads on where your own measurement shows a gain, typically batch jobs that call
FastPiPo back to back or calls that take tens of milliseconds:

- `fpp.set_num_threads(n)` takes 1 to 1024 and wins over everything.
- `FASTPIPO_NUM_THREADS=n` in the environment sets the count for the process. It is strict: a value that is not an
  integer from 1 to 1024 makes `import fastpipo` raise `ValueError`, naming the variable (a check at the first parallel
  section would let small inputs pass and fail on large ones). It is read once per process, and again in a forked
  child.

The benchmarks use 8 threads (the machine has 32 physical cores). `OMP_NUM_THREADS` and torch's thread count do not
change FastPiPo's count.

Worker threads run every piece of work in the calling thread's floating-point environment (rounding mode, and on x86
flush-to-zero and denormals-are-zero), so `torch.set_flush_denormal(True)` or any other change of that state gives the
same bits at every thread count.

## When threads are not used

A call runs on the calling thread when

- its input is small: every parallel section has a minimum amount of work, measured on the benchmark machine, below
  which threads cost more than they save (500 to 5,000 boxes, a few small masks);
- another call is already using the pool: calls from your own thread pool run side by side, each single-threaded, so
  the threads never multiply (8 of your threads × 8 of FastPiPo's would be 64);
- it runs inside a parallel section of FastPiPo (nested sections run inline).

`Preprocessor(workers=N)` keeps its meaning: it runs the images of a batch on N Python threads. The pack kernel itself
is memory-bound and stays on one thread (row chunks on the pool were slower).

## Where threads help

The gain is large where the work splits into independent pieces and small where an ordered sweep decides the result.
8 threads against 1 on the benchmark machine (2 × Xeon Gold 5218, `powersave` governor; `benchmarks/results/v0.21/`,
rendered in [benchmarks](../benchmarks.md); the two counts of each row run back to back after the same calls):

| Work | 8 threads vs 1 |
| --- | --- |
| Mask crop windows (`resize_masks(output="crop")`), 100 to 300 masks at 1080×1920 | 1.47× to 1.84× |
| Mask `with_nmm` after `InferenceSlicer(overlap_filter=NONE)`, dense masks | 1.59× |
| Heatmap Gaussian smoothing, 136 and 1,064 maps; transformers-rule `decode_vitpose`, 8 and 32 boxes | 1.59× to 2.6× |
| ensemble-boxes NMS / soft-NMS / NMW at 20,000 boxes | 1.61× to 1.64× / 1.16× to 1.57× / 1.13× to 1.43× |
| Below the size thresholds (merging, fusion and soft-NMS under 12,000 boxes, every real VisDrone and DOTA set) | 0.93× to 1.07× |
| End to end (SAHI, supervision, TTA, Ultralytics, DOTA, THUMOS14 pipelines) | 0.90× to 1.07× |

The keeper sweep of greedy NMM and NMS, the selection loop of soft-NMS and the clustering of WBF visit boxes in score
order, and that order decides the result, so each class runs on one thread. Different classes and different images run
at once.

## The first call after a pause

Idle workers poll for 200 ms after their last piece of work and then sleep. On a machine whose idle cores clock down
quickly (the `powersave` governor of the benchmark machine), a call that comes after more than 200 ms of other,
single-threaded work wakes its workers on slow cores. A call that takes 5 to 20 ms then gains nothing or loses: in the
benchmark run, merging and supervision-rule WBF of 20,000 boxes measured 0.84× to 0.93× and 20 crop windows at
2160×3840 0.63× to 0.69×, because a slow reference ran just before half of the 8-thread calls. The same merge called
back to back is 2× faster at 8 threads (6.4 ms against 3.0 ms on 20,000 boxes). Longer calls let the cores speed up: the
dense mask `with_nmm` above (40 to 63 ms) runs right after the model and still gains 1.59×.

This is why the default is 1. If you turn threads on, measure your own calls at both counts.

## Next to other libraries

- **BLAS.** NumPy's OpenBLAS keeps its threads spinning for a moment after a matrix product. A FastPiPo call right after
  one (for example `masks_from_prototypes`, which multiplies the coefficients by the prototypes in NumPy) then shares the
  cores with them and gains little. `OPENBLAS_NUM_THREADS=1` (or `threadpoolctl`) removes the effect.
- **Processes.** With threads turned on and many worker processes (multiprocessing, `DataLoader` workers), each process
  starts its own threads; set `FASTPIPO_NUM_THREADS=1` in the workers.
- **Benchmarks.** Results under `benchmarks/results/v0.21/` show every FastPiPo row at 1 thread and at 8, labeled; the
  references keep their own thread counts, which the run header records.
