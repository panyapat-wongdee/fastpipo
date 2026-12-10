"""v0.5 step 0: probe the exact behavior of the references before any implementation exists.

Each probe checks one assumption that the bit-for-bit plan of v0.5 depends on and stores PASS/FAIL with numbers.
The probes read ensemble-boxes 1.0.11 and supervision 0.32.3 as installed. `timing` only reports.

    python tests/python/reference/probes_v0_5.py --out /tmp/probes.json
    python tests/python/reference/probes_v0_5.py --probe vectorize --probe sum8 --probe axis0 --probe floor_mod
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from importlib import metadata

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

# ---------------------------------------------------------------------------------------------------------------------
# helpers


def versions() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("ensemble-boxes", "supervision", "numba", "pandas"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _rotated():
    import ensemble_boxes.ensemble_boxes_wbf_rotated as module

    return module


def _quad():
    import ensemble_boxes.ensemble_boxes_wbf_quadrangle as module

    return module


def rotated_corners_batched(cx, cy, w, h, angle_deg):
    """The vectorized form of `rotated_box_corners` that the implementation uses: a batched `np.matmul`.

    The explicit form `lx*cos - ly*sin` is NOT equivalent (the reference's `np.dot` goes through BLAS, which
    fuses multiplies and adds): the `vectorize` probe records the mismatch count of both forms.
    """
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    dx = w / 2.0
    dy = h / 2.0
    local = np.stack(
        [np.stack([-dx, -dy], 1), np.stack([dx, -dy], 1), np.stack([dx, dy], 1), np.stack([-dx, dy], 1)], 1
    )
    rot = np.stack([np.stack([cos_t, -sin_t], 1), np.stack([sin_t, cos_t], 1)], 1)
    return np.matmul(local, np.transpose(rot, (0, 2, 1))) + np.stack([cx, cy], 1)[:, None, :]


def rotated_corners_explicit(cx, cy, w, h, angle_deg):
    theta = np.radians(angle_deg)
    c = np.cos(theta)
    s = np.sin(theta)
    dx = w / 2.0
    dy = h / 2.0
    lx = np.stack([-dx, dx, dx, -dx], 1)
    ly = np.stack([-dy, -dy, dy, dy], 1)
    x = lx * c[:, None] + ly * (-s[:, None])
    y = lx * s[:, None] + ly * c[:, None]
    return np.stack([x, y], 2) + np.stack([cx, cy], 1)[:, None, :]


def order_quadrangle_batched(pts):
    """Vectorized `order_quadrangle` for `(n, 4, 2)` float64 points. Returns `(n, 4, 2)`."""
    n = pts.shape[0]
    offsets = pts - np.add.reduce(pts, axis=1)[:, None, :] * 0.25
    angles = np.arctan2(offsets[:, :, 1], offsets[:, :, 0])
    order = np.argsort(angles, axis=1)
    pts = np.take_along_axis(pts, order[:, :, None], axis=1)
    # lexicographic minimum of (y, x), first index on exact ties (what `np.lexsort(pts.T)[0]` returns)
    ys = pts[:, :, 1]
    xs = pts[:, :, 0]
    start = np.zeros(n, dtype=np.int64)
    best_y = ys[:, 0].copy()
    best_x = xs[:, 0].copy()
    for k in range(1, 4):
        better = (ys[:, k] < best_y) | ((ys[:, k] == best_y) & (xs[:, k] < best_x))
        start = np.where(better, k, start)
        best_y = np.where(better, ys[:, k], best_y)
        best_x = np.where(better, xs[:, k], best_x)
    idx = (start[:, None] + np.arange(4)[None, :]) % 4
    return np.take_along_axis(pts, idx[:, :, None], axis=1)


def _mismatches(ref, got) -> int:
    ref = np.asarray(ref)
    got = np.asarray(got)
    return int((ref != got).reshape(len(ref), -1).any(axis=1).sum())


# ---------------------------------------------------------------------------------------------------------------------
# probe: vectorized NumPy equals the reference's per-box calls


def probe_vectorize() -> dict:
    rotated, quad = _rotated(), _quad()
    rng = np.random.default_rng(5)
    n = 100_000
    cx, cy = rng.random(n), rng.random(n)
    w, h = rng.random(n) * 1.5, rng.random(n) * 1.5
    angle = rng.uniform(-180.0, 180.0, n)
    special = rng.random(n) < 0.05
    angle[special] = rng.choice([0.0, 45.0, -45.0, 90.0, -90.0, 135.0, 180.0, -180.0], special.sum())
    ref = np.stack([rotated.rotated_box_corners(cx[i], cy[i], w[i], h[i], angle[i]) for i in range(n)])
    matmul_bad = _mismatches(ref, rotated_corners_batched(cx, cy, w, h, angle))
    explicit_bad = _mismatches(ref, rotated_corners_explicit(cx, cy, w, h, angle))
    ref_radius = np.array([np.hypot(w[i], h[i]) / 2.0 for i in range(n)])
    radius_bad = int((ref_radius != np.hypot(w, h) / 2.0).sum())
    # per-element transcendental calls on arrays against scalars
    theta = np.radians(angle)
    trig_bad = sum(
        int((np.array([f(x) for x in theta]) != f(theta)).sum()) for f in (np.cos, np.sin)
    )
    # quadrangles: random, plus degenerate ones (equal y, repeated points, collinear)
    pts = rng.random((n, 4, 2))
    pts[: n // 10, 1, 1] = pts[: n // 10, 0, 1]  # equal y
    pts[n // 10 : n // 5, 2] = pts[n // 10 : n // 5, 0]  # repeated point
    pts[n // 5 : n // 4, :, 1] = 0.5  # all collinear (horizontal)
    pts = np.round(pts * 64.0) / 64.0 * (rng.random((n, 1, 1)) < 0.5) + pts * (rng.random((n, 1, 1)) >= 0.5)
    ref_quad = np.stack([quad.order_quadrangle(pts[i]) for i in range(n)])
    quad_bad = _mismatches(ref_quad, order_quadrangle_batched(pts))
    # the reference also accepts a flat length-8 list: same bits as the (4, 2) array
    flat_bad = sum(
        int(not np.array_equal(quad.order_quadrangle(pts[i]), quad.order_quadrangle(pts[i].reshape(-1).tolist())))
        for i in range(2000)
    )
    ok = matmul_bad == 0 and radius_bad == 0 and trig_bad == 0 and quad_bad == 0 and flat_bad == 0
    return {
        "pass": ok,
        "detail": {
            "rows": n,
            "rotated_corners_matmul_mismatch": matmul_bad,
            "rotated_corners_explicit_mismatch": explicit_bad,
            "hypot_mismatch": radius_bad,
            "cos_sin_array_vs_scalar_mismatch": trig_bad,
            "order_quadrangle_batched_mismatch": quad_bad,
            "order_quadrangle_flat_vs_array_mismatch": flat_bad,
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# probe: summation orders used by the references


def probe_sum8() -> dict:
    """`((np.roll(p, -k, axis=0) - r) ** 2).sum()` on a `(4, 2)` array: which order does NumPy add the 8 values?"""
    rng = np.random.default_rng(7)
    n = 200_000
    a = rng.normal(0.0, 1.0, (n, 8)) * np.exp(rng.uniform(-8, 8, (n, 8)))  # wide dynamic range exposes the order
    ref = np.array([a[i].reshape(4, 2).sum() for i in range(n)])
    candidates = {
        "pairwise_unrolled": ((a[:, 0] + a[:, 1]) + (a[:, 2] + a[:, 3])) + ((a[:, 4] + a[:, 5]) + (a[:, 6] + a[:, 7])),
        "rows_then_sum": None,
        "sequential": None,
    }
    seq = a[:, 0].copy()
    for k in range(1, 8):
        seq = seq + a[:, k]
    candidates["sequential"] = seq
    row = a.reshape(n, 4, 2)
    candidates["rows_then_sum"] = ((row[:, 0, 0] + row[:, 0, 1]) + (row[:, 1, 0] + row[:, 1, 1])) + (
        (row[:, 2, 0] + row[:, 2, 1]) + (row[:, 3, 0] + row[:, 3, 1])
    )
    # also the exact expression of the reference on shifted differences
    mism = {name: int((ref != value).sum()) for name, value in candidates.items()}
    # the reference's own call (1-D sum over the flattened 8 elements gives the same as the (4, 2) sum?)
    flat = np.array([a[i].sum() for i in range(n)])
    mism["flat_vs_4x2"] = int((flat != ref).sum())
    ok = mism["pairwise_unrolled"] == 0 and mism["flat_vs_4x2"] == 0
    return {"pass": ok, "detail": {"rows": n, "mismatches": mism, "rule": "pairwise_unrolled" if ok else "unknown"}}


def probe_axis0() -> dict:
    """`np.add.reduce(pts, axis=0)` on `(4, 2)` (the centroid sum of `order_quadrangle`) and the batched form."""
    rng = np.random.default_rng(8)
    n = 200_000
    pts = rng.normal(0.0, 1.0, (n, 4, 2)) * np.exp(rng.uniform(-8, 8, (n, 4, 2)))
    ref = np.array([np.add.reduce(pts[i], axis=0) for i in range(n)])
    seq = ((pts[:, 0] + pts[:, 1]) + pts[:, 2]) + pts[:, 3]
    batched = np.add.reduce(pts, axis=1)
    detail = {
        "rows": n,
        "sequential_mismatch": _mismatches(ref, seq),
        "batched_axis1_mismatch": _mismatches(ref, batched),
    }
    return {"pass": detail["sequential_mismatch"] == 0 and detail["batched_axis1_mismatch"] == 0, "detail": detail}


def probe_floor_mod() -> dict:
    """`wrap_angle`: Python float `%` and `np.float64 %` against a C `fmod` with the sign fix."""
    rng = np.random.default_rng(9)
    values = np.concatenate(
        [
            rng.uniform(-400.0, 400.0, 500_000),
            rng.choice([0.0, -0.0, 90.0, -90.0, 180.0, -180.0, 270.0, -270.0, -450.0, 1e-300, -1e-300, 1e15, -1e15], 100_000),
            rng.normal(0.0, 1.0, 400_000) * np.exp(rng.uniform(-30, 30, 400_000)),
        ]
    )

    def c_style(a, b=180.0):
        m = math.fmod(a, b)
        if m == 0.0:
            return math.copysign(0.0, b)  # Python returns the sign of the divisor for a zero remainder
        if (m < 0.0) != (b < 0.0):
            m += b
        return m

    shifted = values + 90.0
    py = np.array([x % 180.0 for x in shifted.tolist()])
    npf = np.array([np.float64(x) % 180.0 for x in shifted])
    c = np.array([c_style(x) for x in shifted.tolist()])
    arr = np.remainder(shifted, 180.0)  # the array loop used by the vectorized prefilter
    detail = {
        "values": int(len(values)),
        "python_vs_numpy_mismatch": int((py != npf).sum()),
        "python_vs_array_remainder_mismatch": int((py != arr).sum()),
        "python_vs_c_style_mismatch": int((py != c).sum()),
        "zero_sign_mismatch": int((np.signbit(py) != np.signbit(c)).sum() + (np.signbit(py) != np.signbit(arr)).sum()),
    }
    ok = (
        detail["python_vs_numpy_mismatch"] == 0
        and detail["python_vs_array_remainder_mismatch"] == 0
        and detail["python_vs_c_style_mismatch"] == 0
        and detail["zero_sign_mismatch"] == 0
    )
    return {"pass": ok, "detail": detail}


def probe_sv_operands() -> dict:
    """In `oriented_box_iou_batch(a, a)` (same object), which operand of v0.3's metric gives `[i, j]`?"""
    from supervision import OverlapMetric

    from fastpipo import _sv_compat

    found = _sv_compat.private("oriented_box_iou_batch")
    if found is None:
        raise ImportError("supervision has no oriented_box_iou_batch", name="supervision")
    (oriented_box_iou_batch,) = found

    from benchmarks.harness.synthetic import obb_clustered

    from fastpipo import _core

    corners, _, _ = obb_clustered(400, seed=3)
    corners = corners.astype(np.float32)
    n = len(corners)
    matrix = oriented_box_iou_batch(corners, corners, OverlapMetric.IOU)
    rows, cols = np.triu_indices(n, k=1)
    keep = matrix[rows, cols] > 0.0
    rows, cols = rows[keep][:20000], cols[keep][:20000]
    first = _core._obb_metric_f32(np.ascontiguousarray(corners[rows]), np.ascontiguousarray(corners[cols]), 0)
    second = _core._obb_metric_f32(np.ascontiguousarray(corners[cols]), np.ascontiguousarray(corners[rows]), 0)
    upper = matrix[rows, cols]
    lower = matrix[cols, rows]
    detail = {
        "pairs": int(len(rows)),
        "upper_vs_subject_i_clip_j_mismatch": int((upper != first).sum()),
        "upper_vs_subject_j_clip_i_mismatch": int((upper != second).sum()),
        "matrix_is_symmetric_mismatch": int((upper != lower).sum()),
        "pair_orders_differ": int((first != second).sum()),
    }
    ok = detail["upper_vs_subject_i_clip_j_mismatch"] == 0 and detail["matrix_is_symmetric_mismatch"] == 0
    return {"pass": ok, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
# timing (reports only): lower bound of the approach-A time, with C++ steps counted as free


def _count_calls(function, counter, key):
    def wrapper(*args, **kwargs):
        counter[key] = counter.get(key, 0) + 1
        return function(*args, **kwargs)

    return wrapper


def _best_of(function, repeats=3):
    best = math.inf
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - started)
    return best


def _timing_case(kind: str, total_boxes: int) -> dict:
    from benchmarks.harness.synthetic import ensemble_quad_lists, ensemble_rotated_lists

    module = _rotated() if kind == "rotated" else _quad()
    make = ensemble_rotated_lists if kind == "rotated" else ensemble_quad_lists
    function = module.weighted_boxes_fusion_rotated if kind == "rotated" else module.weighted_boxes_fusion_quadrangle
    boxes, scores, labels = make(total_boxes // 3, n_models=3, seed=11)
    args = (boxes, scores, labels)
    reference_time = _best_of(lambda: function(*args, iou_thr=0.55))

    # counts: joins (get_weighted_box calls with more than one member) and IoU calls
    counter: dict = {}
    original = {}
    for name in ("get_weighted_box", "find_matching_box"):
        original[name] = getattr(module, name)
        setattr(module, name, _count_calls(original[name], counter, name))
    try:
        function(*args, iou_thr=0.55)
    finally:
        for name, value in original.items():
            setattr(module, name, value)
    joins = counter["get_weighted_box"]
    matches = counter["find_matching_box"]

    # cost of the parts that stay in NumPy under approach A, timed with the reference's own calls
    rng = np.random.default_rng(1)
    if kind == "rotated":
        rows = rng.random((2000, 5)) * [1, 1, 0.3, 0.2, 360] + [0, 0, 0.05, 0.02, -180]
        per_box = _best_of(lambda: [module.rotated_box_corners(*r) for r in rows]) / len(rows)
        radius = _best_of(lambda: [np.hypot(r[2], r[3]) / 2.0 for r in rows]) / len(rows)
        ref_row = rows[0]
        align = _best_of(
            lambda: [module.align_to_reference(r[2], r[3], r[4], ref_row[2], ref_row[3], ref_row[4]) for r in rows]
        ) / len(rows)
        per_input = per_box + radius
        per_join = align + per_box + radius
    else:
        quads = rng.random((2000, 4, 2))
        per_input = _best_of(lambda: [module.order_quadrangle(q) for q in quads]) / len(quads)
        per_join = per_input
    python_overhead = 3e-6  # one Python-level step per box: a call, a few scalar ops (assumed, not measured)
    estimate = total_boxes * (per_input + python_overhead) + joins * per_join
    return {
        "kind": kind,
        "boxes": total_boxes,
        "reference_seconds": reference_time,
        "joins": joins,
        "iou_search_calls": matches,
        "numpy_per_input_seconds": per_input,
        "numpy_per_join_seconds": per_join,
        "estimate_seconds_lower_bound": estimate,
        "speedup_upper_bound": reference_time / estimate,
    }


def probe_timing() -> dict:
    cases = [_timing_case(kind, total) for kind in ("rotated", "quadrangle") for total in (1000, 3000, 10000)]
    return {
        "pass": True,
        "detail": {
            "note": "estimate = per-input NumPy + per-join NumPy + 3 us Python per box; C++ steps counted as free, "
            "so speedup_upper_bound is an upper bound on the real speedup",
            "cases": cases,
        },
    }


PROBES = {
    "vectorize": probe_vectorize,
    "sum8": probe_sum8,
    "axis0": probe_axis0,
    "floor_mod": probe_floor_mod,
    "sv_operands": probe_sv_operands,
    "timing": probe_timing,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", choices=sorted(PROBES), action="append", help="run only these probes")
    parser.add_argument("--out", help="write the results as JSON")
    args = parser.parse_args()

    names = args.probe or list(PROBES)
    results = {}
    exit_code = 0
    for name in names:
        started = time.perf_counter()
        try:
            result = PROBES[name]()
        except Exception as exc:  # a probe that cannot run is a finding, not a crash
            result = {"pass": False, "detail": {"error": f"{type(exc).__name__}: {exc}"}}
        result["seconds"] = round(time.perf_counter() - started, 1)
        results[name] = result
        status = "PASS" if result["pass"] else "FAIL"
        print(f"[{status}] {name} ({result['seconds']} s)")
        print("   ", json.dumps(result["detail"], sort_keys=True))
        exit_code |= 0 if result["pass"] else 1

    report = {"versions": versions(), "machine": platform.platform(), "processor": platform.processor(), "probes": results}
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
