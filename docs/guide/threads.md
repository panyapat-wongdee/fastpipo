# Threads

Since 0.21 the C++ kernels of FastPiPo run on their own thread pool. Nothing in your code changes: every function
returns the same bits at every thread count, so a result computed on 1 thread equals the result on 8.

```python
import fastpipo as fpp

fpp.get_num_threads()   # the count FastPiPo uses, e.g. 8
fpp.set_num_threads(1)  # every kernel on the calling thread, for the whole process
fpp.set_num_threads(4)  # an explicit count; it may exceed the default's cap
```

## The default

Without a setting, FastPiPo uses the physical cores available to the process, at most 8. "Available" honours the CPU
affinity mask and the cgroup CPU quota on Linux (a container limited to 2 CPUs gets 2), `hw.physicalcpu` on macOS and
the processor-core list on Windows. When the physical cores cannot be determined, it uses half the logical CPUs, at
least 1.

Two rules lower the default so FastPiPo does not compete with your own parallelism:

- **torch.** When `torch` is already imported, the default is at most `torch.get_num_threads()`. torch sets that to 1
  in every `DataLoader` worker, so a worker gets 1 thread. FastPiPo never imports torch.
- **`OMP_NUM_THREADS`.** Its first element (OpenMP allows lists such as `4,2`) can lower the default but never raise
  it above the cap: HPC jobs often set it to 32 or 64 for BLAS. A value that is not a positive integer is ignored with a
  debug-level log message.

`FASTPIPO_NUM_THREADS` sets the count directly and wins over both rules. It is strict: a value that is not an integer
from 1 to 1024 makes `import fastpipo` raise `ValueError`, naming the variable (a check at the first parallel section
would let small inputs pass and fail on large ones). `fpp.set_num_threads(n)` takes 1 to 1024 and wins over
everything. The default is resolved once per process, and again in a forked child.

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

If your program calls FastPiPo once in a while for short pieces of work, measure both counts and use
`fpp.set_num_threads(1)` where 1 is faster; it restores the 0.20.0 times.

## Next to other libraries

- **BLAS.** NumPy's OpenBLAS keeps its threads spinning for a moment after a matrix product. A FastPiPo call right after
  one (for example `masks_from_prototypes`, which multiplies the coefficients by the prototypes in NumPy) then shares the
  cores with them and gains little. `OPENBLAS_NUM_THREADS=1` (or `threadpoolctl`) removes the effect.
- **multiprocessing without torch.** Each process gets the default (up to 8 threads). With many worker processes, set
  `FASTPIPO_NUM_THREADS=1` in them.
- **Benchmarks.** Results under `benchmarks/results/v0.21/` show every FastPiPo row at 1 thread and at the default
  count, labeled; the references keep their own thread counts, which the run header records.
