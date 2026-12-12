"""The timing protocol: interleaved variants, median and p95, guarded warm-up (moved unchanged from bench_common.py)."""

from __future__ import annotations

import numpy as np


def cuda_sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()



def interleaved(variants, warmup, repeats, setups=None, sync_names=(), sync=None, twins=None):
    """Time several callables in alternating order and return samples in ms per variant.

    ``variants`` maps name -> callable. ``setups`` maps name -> callable returning the
    positional arguments for that call (run untimed before every call, warm-ups included).
    Variants in ``sync_names`` are bracketed by ``sync()`` (for GPU work). The order rotates
    each repeat (A B C, B C A, ...) to spread machine drift evenly. Garbage collection is
    disabled inside each timed call and run just before it.

    ``twins`` maps a name of ``variants`` to the name of a second entry of ``variants`` (v0.21: the
    same call at another FastPiPo thread count). A twin is not rotated on its own: it runs right
    next to its variant, first or second so that both follow every other variant equally often.
    """
    import time

    twins = twins or {}
    names = [n for n in variants if n not in set(twins.values())]
    setups = setups or {}

    import gc

    def one(name, timed):
        args = setups[name]() if name in setups else ()
        use_sync = sync is not None and name in sync_names
        # Like timeit: collect garbage outside the timed region and keep the collector off
        # inside it. Otherwise a full collection (100+ ms with many ObjectPrediction objects
        # alive) lands on whichever variant happens to allocate next.
        gc.collect()
        gc.disable()
        try:
            if use_sync:
                sync()
            t0 = time.perf_counter()
            variants[name](*args)
            if use_sync:
                sync()
            dt = (time.perf_counter() - t0) * 1e3
        finally:
            gc.enable()
        return dt if timed else None

    # The member of a pair that the call just before has preceded less often goes first, so both members follow every
    # variant equally often (to within one) whatever the rotation.
    led = {}
    last = [None]

    def turn(name):
        if name not in twins:
            order = [name]
        else:
            a, b = name, twins[name]
            order = [a, b] if led.get((a, last[0]), 0) <= led.get((b, last[0]), 0) else [b, a]
            led[(order[0], last[0])] = led.get((order[0], last[0]), 0) + 1
        last[0] = order[-1]
        return order

    for _ in range(warmup):
        for name in names:
            for n in turn(name):
                one(n, False)
    samples = {name: [] for name in variants}
    for i in range(repeats):
        k = i % len(names)
        for name in names[k:] + names[:k]:
            for n in turn(name):
                samples[n].append(one(n, True))
    return samples


def summarize(samples):
    a = np.asarray(samples, dtype=np.float64)
    med = float(np.median(a))
    p95 = float(np.percentile(a, 95))
    return {"median_ms": med, "p95_ms": p95, "mean_ms": float(a.mean()), "min_ms": float(a.min()),
            "n": int(a.size), "noisy": bool(p95 > 3.0 * med)}


def guarded_warmup(fn, args=(), limit_s=60.0):
    """Run ``fn`` once. Returns (ok, seconds, reason). Python cannot interrupt numba code,
    so the limit is checked after the call returns (Requirement 5.11)."""
    import time

    t0 = time.perf_counter()
    try:
        fn(*args)
    except MemoryError:
        return False, time.perf_counter() - t0, "MemoryError"
    dt = time.perf_counter() - t0
    if dt > limit_s:
        return False, dt, f"warm-up call took {dt:.1f} s (> {limit_s:.0f} s)"
    return True, dt, ""


def use_backend(name, fn):
    """Wrap ``fn`` so SAHI's postprocess backend is set before every call."""
    from sahi.postprocess.backends import set_postprocess_backend

    def run(*args):
        set_postprocess_backend(name)
        return fn(*args)

    return run
