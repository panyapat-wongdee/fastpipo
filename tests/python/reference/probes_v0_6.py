"""v0.6 step 0: probe the exact behavior of the 3D and 1D WBF references before any implementation exists.

Each probe checks one assumption that the bit-for-bit plan of v0.6 depends on and stores PASS/FAIL with numbers.
The probes read ensemble-boxes 1.0.11 (and its numba kernel) as installed.

    python tests/python/reference/probes_v0_6.py --out /tmp/probes.json
    python tests/python/reference/probes_v0_6.py --probe numba_nan --probe iou_1d
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import warnings
from importlib import metadata

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

NAN = float("nan")


def versions() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("ensemble-boxes", "numba"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _wbf3d():
    import ensemble_boxes.ensemble_boxes_wbf_3d as module

    return module


def _wbf1d():
    import ensemble_boxes.ensemble_boxes_wbf_1d as module

    return module


def _same(a: float, b: float) -> bool:
    """Bit equality for float64 values, NaN equal to NaN."""
    return (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1.0, a) == math.copysign(1.0, b))


# ---------------------------------------------------------------------------------------------------------------------
# probe: numba types and bit equality of the 3D IoU against a NumPy-scalar oracle


def iou3d_oracle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`bb_intersection_over_union_3d` for rows `a` (float32 or float64) and `b` (float64), as NumPy array ops.

    Types as numba infers them: the six intersection terms and `interVol` are float64 (a float64 operand is always
    present), `boxAVol` has the dtype of `a`, `boxBVol` is float64. Elementwise array operations round like scalars.
    """
    a0, a1, a2, a3, a4, a5 = (a[:, k] for k in range(6))
    b0, b1, b2, b3, b4, b5 = (b[:, k] for k in range(6))
    f64 = np.float64
    xa = np.maximum(a0.astype(f64), b0)
    ya = np.maximum(a1.astype(f64), b1)
    za = np.maximum(a2.astype(f64), b2)
    xb = np.minimum(a3.astype(f64), b3)
    yb = np.minimum(a4.astype(f64), b4)
    zb = np.minimum(a5.astype(f64), b5)
    inter = np.maximum(f64(0), xb - xa) * np.maximum(f64(0), yb - ya) * np.maximum(f64(0), zb - za)
    vol_a = (a3 - a0) * (a4 - a1) * (a5 - a2)  # the dtype of `a`
    vol_b = (b3 - b0) * (b4 - b1) * (b5 - b2)
    with np.errstate(all="ignore"):
        iou = inter / ((vol_a.astype(f64) + vol_b) - inter)
    return np.where(inter == 0, f64(0.0), iou)


def _random_boxes(rng, n):
    lo = rng.random((n, 3))
    size = rng.random((n, 3)) * 0.5 + 1e-3
    return np.concatenate([lo, lo + size], axis=1)


def probe_numba_types() -> dict:
    from numba import jit

    module = _wbf3d()
    f = module.bb_intersection_over_union_3d
    rng = np.random.default_rng(11)
    n = 200_000
    a = _random_boxes(rng, n)
    b = _random_boxes(rng, n)
    # touching, identical, nested and near-threshold pairs
    b[: n // 20] = a[: n // 20]
    b[n // 20 : n // 10, :3] = a[n // 20 : n // 10, 3:]  # touching corners: zero intersection
    b[n // 10 : n // 8, 0] = a[n // 10 : n // 8, 3]  # touching along x
    # pairs whose IoU is within 1e-7 of 0.55: shrink a copy of `a` along x so that inter / union is 0.55
    m = n // 8
    a[-m:] = _random_boxes(rng, m)
    b[-m:] = a[-m:]
    lx = a[-m:, 3] - a[-m:, 0]
    b[-m:, 3] = a[-m:, 0] + lx * 0.55 * (1.0 + rng.uniform(-1e-7, 1e-7, m))

    @jit(nopython=True)
    def run(aa, bb):
        out = np.empty(aa.shape[0])
        for i in range(aa.shape[0]):
            out[i] = f(aa[i], bb[i])
        return out

    # the signature of the reference: a joined row is float32, a new box float64
    a32 = a.astype(np.float32)
    got32 = run(a32, b)
    got64 = run(a, b)
    bad32 = int((~np.array([_same(x, y) for x, y in zip(got32, iou3d_oracle(a32, b))])).sum())
    bad64 = int((~np.array([_same(x, y) for x, y in zip(got64, iou3d_oracle(a, b))])).sum())
    # the same pairs with a float64 volume for A would change some results: this is why the type matters
    differs = int((got32 != iou3d_oracle(a, b.astype(np.float64))).sum())

    types = {}
    for signature, overload in f.overloads.items():
        typemap = overload.type_annotation.typemap
        key = ", ".join(str(t) for t in signature)
        types[key] = {k: str(v) for k, v in sorted(typemap.items()) if not k.startswith(("$", ".", "arg."))}
    ok = bad32 == 0 and bad64 == 0
    return {
        "pass": ok,
        "detail": {
            "pairs": n,
            "oracle_mismatch_float32_a": bad32,
            "oracle_mismatch_float64_a": bad64,
            "pairs_where_float32_volume_changes_the_iou": differs,
            "inferred_types": types,
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# probe: numba max/min with NaN, and the IoU with NaN coordinates


def nb_max(a, b):
    """numba's `max(a, b)` on floats: `b if b > a else a`."""
    return b if b > a else a


def nb_min(a, b):
    """numba's `min(a, b)` on floats: `b if b < a else a`."""
    return b if b < a else a


def iou3d_scalar(a, b, a_is_f32: bool) -> float:
    """The IoU of numba as scalar Python with the NaN rule above (float64 arithmetic; `a_is_f32` rounds A's volume)."""
    xa, ya, za = nb_max(a[0], b[0]), nb_max(a[1], b[1]), nb_max(a[2], b[2])
    xb, yb, zb = nb_min(a[3], b[3]), nb_min(a[4], b[4]), nb_min(a[5], b[5])
    inter = nb_max(0.0, xb - xa) * nb_max(0.0, yb - ya) * nb_max(0.0, zb - za)
    if inter == 0:
        return 0.0
    if a_is_f32:
        f = np.float32
        vol_a = float((f(a[3]) - f(a[0])) * (f(a[4]) - f(a[1])) * (f(a[5]) - f(a[2])))
    else:
        vol_a = (a[3] - a[0]) * (a[4] - a[1]) * (a[5] - a[2])
    vol_b = (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2])
    try:
        return inter / ((vol_a + vol_b) - inter)
    except ZeroDivisionError:
        return NAN


def probe_numba_nan() -> dict:
    from numba import jit

    f = _wbf3d().bb_intersection_over_union_3d

    @jit(nopython=True)
    def jmax(a, b):
        return max(a, b)

    @jit(nopython=True)
    def jmin(a, b):
        return min(a, b)

    @jit(nopython=True)
    def jmax0(x):
        return max(0, x)

    table = {}
    bad = 0
    for a, b in [(NAN, 1.0), (1.0, NAN), (NAN, NAN), (1.0, 2.0), (2.0, 1.0)]:
        for kind in ("float64", "float32_first"):
            aa = np.float32(a) if kind == "float32_first" else a
            got_max, got_min = float(jmax(aa, b)), float(jmin(aa, b))
            want_max, want_min = nb_max(float(aa), b), nb_min(float(aa), b)
            bad += (not _same(got_max, want_max)) + (not _same(got_min, want_min))
            table[f"{kind} a={a} b={b}"] = {"max": got_max, "min": got_min}
    for x in (NAN, -1.0, 0.0, 2.0):
        got = float(jmax0(x))
        bad += not _same(got, nb_max(0.0, x))
        table[f"max(0, {x})"] = got

    # IoU with NaN in each coordinate of A (the cluster row) and of B (the new box)
    iou = {}
    base_a = np.array([0, 0, 0, 1, 1, 1], np.float64)
    base_b = np.array([0.5, 0.5, 0.5, 2, 2, 2], np.float64)
    for which in "AB":
        for i in range(6):
            for a_is_f32 in (False, True):
                a = base_a.copy()
                b = base_b.copy()
                (a if which == "A" else b)[i] = NAN
                a_in = a.astype(np.float32) if a_is_f32 else a
                got = float(f(a_in, b))
                want = iou3d_scalar([float(x) for x in a_in], [float(x) for x in b], a_is_f32)
                bad += not _same(got, want)
                iou[f"{which}[{i}]{'_f32' if a_is_f32 else ''}"] = got
    # inf coordinates (a zero-total-score fused row has inf or NaN entries)
    for value in (math.inf, -math.inf):
        for i in range(6):
            a = base_a.copy()
            a[i] = value
            for a_is_f32 in (False, True):
                a_in = a.astype(np.float32) if a_is_f32 else a
                got = float(f(a_in, base_b))
                want = iou3d_scalar([float(x) for x in a_in], [float(x) for x in base_b], a_is_f32)
                bad += not _same(got, want)
                iou[f"A[{i}]={value}{'_f32' if a_is_f32 else ''}"] = got
    nan_a_always_zero = all(v == 0.0 for k, v in iou.items() if k.startswith("A[") and "=" not in k)
    nan_b_nan = all(math.isnan(v) for k, v in iou.items() if k.startswith("B["))
    return {
        "pass": bad == 0 and nan_a_always_zero,
        "detail": {
            "rule": "max(a, b) = b if b > a else a; min(a, b) = b if b < a else a; a NaN in A (the cluster row) "
            "gives interVol 0 and IoU 0.0; a NaN in B (the new box) gives NaN",
            "oracle_mismatch": bad,
            "nan_in_a_always_zero": nan_a_always_zero,
            "nan_in_b_always_nan": nan_b_nan,
            "max_min": table,
            "iou": iou,
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# probe: the 1D IoU


def probe_iou_1d() -> dict:
    """`bb_iou_array` equals the scalar float64 expression `inter / ((la + lb) - inter)`, NaN where the sum is zero."""
    module = _wbf1d()
    source = None
    # `bb_iou_array` is nested in `find_matching_line_segment_quickly`: probe through the public function with a
    # table of one row per segment and no label mismatch.
    rng = np.random.default_rng(12)
    n = 50_000
    lo = rng.random((n, 2))
    boxes = np.stack([lo[:, 0], lo[:, 0] + rng.random(n) * 0.5 + 1e-3], 1)
    new = np.stack([lo[:, 1], lo[:, 1] + rng.random(n) * 0.5 + 1e-3], 1)
    new[: n // 10] = boxes[: n // 10]  # identical
    new[n // 10 : n // 5, 0] = boxes[n // 10 : n // 5, 1]  # touching
    boxes[n // 5 : n // 4, 1] = boxes[n // 5 : n // 4, 0]  # zero-length cluster row
    new[n // 4 : n // 3] = boxes[n // 4 : n // 3]
    new[n // 4 : n // 3, 1] = new[n // 4 : n // 3, 0]  # both zero length: 0 / 0
    # rows [label, score, weight, model, x1, x2]
    bad = 0
    nan_cases = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n):
            table = np.array([[0.0, 1.0, 1.0, 0.0, boxes[i, 0], boxes[i, 1]]])
            nb = np.array([0.0, 1.0, 1.0, 0.0, new[i, 0], new[i, 1]])
            # a threshold below -1 so that the single IoU always wins unless it is NaN
            idx, best = module.find_matching_line_segment_quickly(table, nb, -2.0)
            x_a, x_b = max(boxes[i, 0], new[i, 0]), min(boxes[i, 1], new[i, 1])
            inter = max(x_b - x_a, 0.0)
            denominator = ((boxes[i, 1] - boxes[i, 0]) + (new[i, 1] - new[i, 0])) - inter
            want = inter / denominator if denominator != 0 else NAN
            if math.isnan(want):
                nan_cases += 1
            bad += not _same(float(best) if idx != -1 else float("-inf"), want) if idx != -1 else (not math.isnan(want))
    # the label mismatch: IoU -1 still takes part in argmax
    table = np.array([[1.0, 1, 1, 0, 0.0, 1.0], [0.0, 1, 1, 0, 0.0, 1.0]])
    nb = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    first = module.find_matching_line_segment_quickly(table, nb, 0.5)
    mismatch_only = module.find_matching_line_segment_quickly(table[:1], nb, -2.0)
    mismatch_rule = first[0] == 1 and mismatch_only == (0, -1.0)
    del source
    return {
        "pass": bad == 0 and mismatch_rule,
        "detail": {
            "pairs": n,
            "mismatch": bad,
            "nan_cases": nan_cases,
            "label_mismatch_takes_part_in_argmax_with_minus_one": bool(mismatch_rule),
            "rule": "iou = inter / ((la + lb) - inter) in float64; a zero sum gives NaN, and the first NaN wins argmax",
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# probe: the 3D confidence rescale and the output dtype


def _fuse3d(boxes_list, scores_list, labels_list, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _wbf3d().weighted_boxes_fusion_3d(boxes_list, scores_list, labels_list, **kwargs)


def probe_rescale_3d() -> dict:
    """Pre-rescale scores are a float32 row score (a joined cluster) or a float64 one (a singleton); the rescale is
    `v * min(ws, n) / ws` or `v * n / ws`, stored back in the row's dtype."""
    rng = np.random.default_rng(13)
    results = {}
    bad = 0
    for weight_name, weights in {
        "float64": np.array([1.0, 2.0, 0.5]),
        "float32": np.array([1.0, 2.0, 0.5], np.float32),
        "float16": np.array([1.0, 2.0, 0.5], np.float16),
        "int64": np.array([1, 2, 3]),
    }.items():
        for overflow in (False, True):
            joined_bad = single_bad = trials = 0
            dtypes = set()
            for _ in range(300):
                # model 0 and 1 see the same box (a pair), model 2 sees a far box (a singleton)
                lo = rng.random(3) * 0.4
                box = np.concatenate([lo, lo + 0.3]).tolist()
                far = (np.concatenate([lo, lo + 0.3]) * 0.1 + 0.6).tolist()
                s = rng.random(3) * 0.9 + 0.05
                out_boxes, out_scores, _ = _fuse3d(
                    [[box], [box], [far]], [[s[0]], [s[1]], [s[2]]], [[0], [0], [0]],
                    weights=weights, allows_overflow=overflow,
                )
                ws = weights.sum()
                # the pair: float32 row score, `conf / len` with conf = sum of float(score) * weights[t]
                # `float(score) * weights[t]` takes the weights' dtype (NEP 50), and the row table is float64
                conf = 0 + np.float64(float(s[0]) * weights[0])
                conf += np.float64(float(s[1]) * weights[1])
                pre = np.float32(conf / 2)
                post = pre * min(ws, 2) / ws if not overflow else pre * 2 / ws
                dtypes.add(str(type(post).__name__))
                want_joined = np.float32(post)
                # the singleton: float64 row score
                pre_single = np.float64(float(s[2]) * weights[2])
                post_single = pre_single * min(ws, 1) / ws if not overflow else pre_single * 1 / ws
                want_single = np.float64(post_single)
                got = {float(v) for v in out_scores}
                trials += 1
                joined_bad += float(want_joined) not in got
                single_bad += float(want_single) not in got
            bad += joined_bad + single_bad
            results[f"weights={weight_name} allows_overflow={overflow}"] = {
                "trials": trials,
                "joined_mismatch": joined_bad,
                "singleton_mismatch": single_bad,
                "expression_result_types": sorted(dtypes),
            }
    return {"pass": bad == 0, "detail": results}


def probe_dtype_3d() -> dict:
    box_a = [0.1, 0.1, 0.1, 0.5, 0.5, 0.5]
    box_far = [0.6, 0.6, 0.6, 0.9, 0.9, 0.9]
    cases = {
        "all_joined": ([[box_a], [box_a]], [[0.9], [0.8]], [[0], [0]], "float32"),
        "one_singleton": ([[box_a, box_far], [box_a]], [[0.9, 0.7], [0.8]], [[0, 0], [0]], "float64"),
        # label 0 all joined, label 1 a singleton: the concatenation is float64
        "two_labels_mixed": ([[box_a, box_far], [box_a]], [[0.9, 0.7], [0.8]], [[0, 1], [0]], "float64"),
    }
    out, ok = {}, True
    for name, (boxes, scores, labels, expected) in cases.items():
        got_boxes, got_scores, got_labels = _fuse3d(boxes, scores, labels)
        got = {"boxes": str(got_boxes.dtype), "scores": str(got_scores.dtype), "labels": str(got_labels.dtype)}
        out[name] = got
        ok &= got["boxes"] == expected and got["scores"] == expected and got["labels"] == expected
    empty = _fuse3d([[]], [[]], [[]])
    out["empty"] = [str(x.dtype) for x in empty]
    ok &= all(d == "float64" for d in out["empty"])
    return {"pass": bool(ok), "detail": out}


# ---------------------------------------------------------------------------------------------------------------------
# probe: divisions by a zero total score


def _record(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return [{"category": w.category.__name__, "message": str(w.message)} for w in caught]


def probe_division_warnings() -> dict:
    m3, m1 = _wbf3d(), _wbf1d()
    row3 = [np.array([0, 0.0, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5]), np.array([0, 0.0, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5])]
    row1 = [np.array([0, 0.0, 1.0, 0, 0.1, 0.5]), np.array([0, 0.0, 1.0, 0, 0.1, 0.5])]
    out = {
        "get_weighted_box_3d_zero_conf": _record(lambda: m3.get_weighted_box(row3, "avg")),
        "get_weighted_box_1d_zero_conf": _record(lambda: m1.get_weighted_box(row1, "avg")),
    }
    zero_sum = np.array([0.0, 0.0])
    zero_sum_pos = np.array([0.5, -0.5])

    def rescale(ws, value):
        return lambda: np.float64(value) * min(ws, 2) / ws

    out["rescale_scalar_zero_over_zero"] = _record(rescale(zero_sum.sum(), 0.0))
    out["rescale_scalar_value_over_zero"] = _record(rescale(zero_sum_pos.sum(), 0.4))
    out["rescale_float32_scalar_zero_over_zero"] = _record(rescale(zero_sum.sum(), np.float32(0.0)))
    # the full call: a zero weight, so weights.sum() == 0 for the rescale
    out["full_3d_zero_weights"] = _record(
        lambda: m3.weighted_boxes_fusion_3d([[[0.1, 0.1, 0.1, 0.5, 0.5, 0.5]]], [[0.5]], [[0]], weights=[0.0])
    )
    out["full_1d_zero_weights"] = _record(
        lambda: m1.weighted_boxes_fusion_1d([[[0.1, 0.5]]], [[0.5]], [[0]], weights=[0.0])
    )
    expected_text = ("divide",)
    seen = [w["message"] for values in out.values() for w in values]
    ok = all(w["category"] == "RuntimeWarning" for values in out.values() for w in values) and any(
        any(t in m for t in expected_text) for m in seen
    )
    return {"pass": bool(ok), "detail": out}


PROBES = {
    "numba_types": probe_numba_types,
    "numba_nan": probe_numba_nan,
    "iou_1d": probe_iou_1d,
    "rescale_3d": probe_rescale_3d,
    "dtype_3d": probe_dtype_3d,
    "division_warnings": probe_division_warnings,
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
        print("   ", json.dumps(result["detail"], sort_keys=True)[:1500])
        exit_code |= 0 if result["pass"] else 1

    report = {"versions": versions(), "machine": platform.platform(), "processor": platform.processor(), "probes": results}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
