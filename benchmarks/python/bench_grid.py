"""Kernel timing of greedy NMM pair search (grid vs brute force) on the day 2 sets.

Used for the before/after comparison of the multi-level grid (v0.1 task 2). Protocol as in
bench_postprocess.py: gc.collect() before and gc.disable() during each timed call, median and p95
over --repeats runs. FastPiPo only; single-threaded.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
from benchmarks.harness import synthetic as datasets  # noqa: E402

SYNTHETIC = ("uniform", "seam", "clustered", "mixed_scale")


def cases(work_dir, sizes):
    for name in SYNTHETIC:
        for n in sizes:
            a = getattr(datasets, name)(n, seed=1)
            yield f"{name}_{n}", a[:, :4], a[:, 4], a[:, 5].astype(np.int64)
    for f in sorted(Path(work_dir).glob("real_visdrone_mosaic_*.npz")):
        z = np.load(f)
        yield f.stem, z["boxes"], z["scores"], z["class_ids"]


def time_call(fn, repeats):
    ts = []
    for _ in range(repeats):
        gc.collect()
        gc.disable()
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
        gc.enable()
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n": repeats}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=int, default=[20000])
    p.add_argument("--work-dir", default="/tmp/fastpipo-day2")
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows = []
    for name, b, s, c in cases(args.work_dir, args.sizes):
        b = np.ascontiguousarray(b, dtype=np.float32)
        s = np.ascontiguousarray(s, dtype=np.float32)
        for metric in ("iou", "ios"):
            row = {"case": name, "n": int(b.shape[0]), "metric": metric}
            for ps in ("auto", "brute_force"):
                if ps == "brute_force" and b.shape[0] > 5000:
                    continue
                kw = dict(threshold=0.5, metric=metric, pair_search=ps)
                fn = lambda: fpp._api._greedy_nmm_impl(b, s, c, **kw)  # noqa: E731
                fn()
                row[ps] = time_call(fn, args.repeats)
            rows.append(row)
            print(name, metric, {k: round(v["median_ms"], 2) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    Path(args.out).write_text(json.dumps({"fastpipo": fpp.__version__, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
