"""v0.4 step 0: probe the exact behavior of the references before any implementation exists.

Each probe checks one assumption that the bit-for-bit plan depends on and stores PASS/FAIL with numbers.
The probes read supervision 0.32.3 and ensemble-boxes 1.0.11 as installed; `--probe nep50` needs NumPy only.

    python tests/python/reference/probes_v0_4.py --out /tmp/probes.json
    python tests/python/reference/probes_v0_4.py --probe nep50
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from importlib import metadata

import numpy as np

# ---------------------------------------------------------------------------------------------------------------------
# helpers


def division_rule() -> str:
    """Which rule does `float32_array /= np.float64(c)` follow? 'f64' computes in float64, 'f32' in float32."""
    rng = np.random.default_rng(3)
    a = rng.random(200_000).astype(np.float32)
    c = np.float64(rng.random() * 3 + 0.5)
    actual = a.copy()
    actual /= c
    via_f64 = (a.astype(np.float64) / c).astype(np.float32)
    via_f32 = a / np.float32(c)
    ok64 = np.array_equal(actual, via_f64)
    ok32 = np.array_equal(actual, via_f32)
    if ok64 and not ok32:
        return "f64"
    if ok32 and not ok64:
        return "f32"
    raise RuntimeError(f"division rule is ambiguous (f64={ok64}, f32={ok32})")


def f32(x):
    return np.float32(x)


def divide_into_f32(value: float, conf: float, rule: str) -> float:
    """Scalar emulation of `coords /= conf` for a float32 element and a float64 `conf`."""
    if rule == "f64":
        return float(np.float32(value / conf))
    return float(np.float32(value) / np.float32(conf))


def numpy_pairwise_sum(a: np.ndarray) -> float:
    """NumPy's pairwise summation of a 1-D float64 array (the unrolled-by-8 scheme of `pairwise_sum`)."""
    n = len(a)
    if n < 8:
        res = 0.0
        for i in range(n):
            res += float(a[i])
        return res
    if n <= 128:
        r = [float(a[j]) for j in range(8)]
        i = 8
        while i < n - (n % 8):
            for j in range(8):
                r[j] += float(a[i + j])
            i += 8
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while i < n:
            res += float(a[i])
            i += 1
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return numpy_pairwise_sum(a[:n2]) + numpy_pairwise_sum(a[n2:])


def versions() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("numba", "ensemble-boxes", "supervision", "pandas"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


# ---------------------------------------------------------------------------------------------------------------------
# probe 1: np.exp does not depend on slice length or alignment


def probe_exp() -> dict:
    rng = np.random.default_rng(1)
    detail = {}
    ok_all = True
    for dtype in (np.float32, np.float64):
        base = rng.uniform(-40.0, 0.0, 1_000_000).astype(dtype)
        expected = np.exp(base)
        bad = 0
        checked = 0
        for length in range(1, 4097):
            offsets = range(64)
            for off in offsets:
                start = off + 64 * int(rng.integers(0, (len(base) - length - off) // 64))
                part = np.exp(base[start : start + length])
                fresh = np.exp(base[start : start + length].copy())
                checked += 1
                if not (np.array_equal(part, expected[start : start + length]) and np.array_equal(fresh, part)):
                    bad += 1
        detail[np.dtype(dtype).name] = {"slices_checked": checked, "mismatching_slices": bad}
        ok_all &= bad == 0
    return {"pass": ok_all, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
# probe 2: summation order of the supervision soft-NMS decay


def probe_sum_order() -> dict:
    from fastpipo import _sv_compat

    found = _sv_compat.private("box_iou_batch")
    if found is None:
        raise ImportError("supervision has no box_iou_batch", name="supervision")
    (box_iou_batch,) = found  # 0.32.3: utils.iou_and_nms, 0.33: overlap.iou

    rng = np.random.default_rng(2)
    detail = {}
    ok_all = True
    for n in (8, 9, 16, 31, 100, 333, 1000, 3000):
        centers = rng.random((n, 2)) * 60
        size = rng.random((n, 2)) * 30 + 5
        boxes = np.hstack([centers, centers + size])
        categories = rng.integers(0, 3, n)
        ious = box_iou_batch(boxes, boxes)
        same = categories[:, None] == categories[None, :]
        precedes = np.triu(np.ones((n, n), dtype=bool), k=1)
        reference = np.where(precedes & same, ious**2, 0.0).sum(axis=0)
        # sequential row-order accumulation in the dtype of `ious`
        mask = precedes & same
        squared = ious**2
        acc = np.zeros(n, dtype=squared.dtype)
        for i in range(n):
            acc += np.where(mask[i], squared[i], 0.0).astype(squared.dtype)
        match = bool(np.array_equal(reference, acc))
        detail[str(n)] = {"iou_dtype": str(ious.dtype), "sum_dtype": str(reference.dtype), "sequential_equal": match}
        ok_all &= match
        # the same check on a float64 matrix
        ious64 = ious.astype(np.float64)
        reference64 = np.where(precedes & same, ious64**2, 0.0).sum(axis=0)
        acc64 = np.zeros(n)
        for i in range(n):
            acc64 += np.where(mask[i], ious64[i] ** 2, 0.0)
        match64 = bool(np.array_equal(reference64, acc64))
        detail[str(n)]["sequential_equal_float64"] = match64
        ok_all &= match64
    return {"pass": ok_all, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
# probe 3: NEP 50 in `float32_array /= np.float64(c)`


def probe_nep50() -> dict:
    rule = division_rule()
    rng = np.random.default_rng(4)
    a = rng.random(1_000_000).astype(np.float32)
    c = np.float64(rng.random() * 3 + 0.5)
    actual = a.copy()
    actual /= c
    via_f64 = (a.astype(np.float64) / c).astype(np.float32)
    via_f32 = a / np.float32(c)
    # in-place float32 += float64 array is also checked: float32(float64(a) + b)
    b = rng.random(a.size)
    added = a.copy()
    added += b
    add_via_f64 = (a.astype(np.float64) + b).astype(np.float32)
    detail = {
        "numpy": np.__version__,
        "rule": rule,
        "differing_values_between_rules": int(np.count_nonzero(via_f64 != via_f32)),
        "inplace_add_f32_plus_f64_array_is_f64": bool(np.array_equal(added, add_via_f64)),
    }
    return {"pass": True, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
# probe 4: numba typing of nms_float_fast on float32 input


def hand_nms_overlap(box_i: np.ndarray, box_j: np.ndarray, dtype) -> float:
    """ovr of `nms_float_fast` for one pair, with the typing numba gives it for `dtype` input."""
    x1i, y1i, x2i, y2i = (dtype(v) for v in box_i)
    x1j, y1j, x2j, y2j = (dtype(v) for v in box_j)
    area_i = (x2i - x1i) * (y2i - y1i)
    area_j = (x2j - x1j) * (y2j - y1j)
    xx1 = max(x1i, x1j)
    yy1 = max(y1i, y1j)
    xx2 = min(x2i, x2j)
    yy2 = min(y2i, y2j)
    w = max(0.0, float(dtype(xx2 - xx1)))
    h = max(0.0, float(dtype(yy2 - yy1)))
    inter = w * h
    total = dtype(area_i + area_j)
    return inter / (float(total) - inter)


def probe_nms_typing() -> dict:
    from ensemble_boxes.ensemble_boxes_nms import nms_float_fast

    rng = np.random.default_rng(5)
    detail = {}
    ok_all = True
    scores = np.array([0.9, 0.5])
    for dtype in (np.float32, np.float64):
        mismatches = 0
        zero_or_one = 0
        pairs = 100_000
        scores_t = scores.astype(dtype)
        for _ in range(pairs):
            lo = rng.random(2) * 0.8
            size = rng.random(2) * 0.2 + 0.01
            box_i = np.array([lo[0], lo[1], lo[0] + size[0], lo[1] + size[1]])
            shift = (rng.random(2) - 0.5) * 0.1
            box_j = box_i + np.array([shift[0], shift[1], shift[0] * 0.5, shift[1] * 1.5])
            dets = np.stack([box_i, box_j]).astype(dtype)
            hand = hand_nms_overlap(dets[0], dets[1], dtype)
            keeps_at = list(nms_float_fast(dets, scores_t, hand))
            keeps_below = list(nms_float_fast(dets, scores_t, np.nextafter(hand, -np.inf)))
            # at thr == ovr the second box stays (ovr <= thr); just below, it is suppressed
            if keeps_at != [0, 1] or keeps_below != [0]:
                mismatches += 1
            if hand in (0.0, 1.0):
                zero_or_one += 1
        detail[np.dtype(dtype).name] = {"pairs": pairs, "mismatches": mismatches, "degenerate_pairs": zero_or_one}
        ok_all &= mismatches == 0
    return {"pass": ok_all, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
# probe 5: dtype path and order of cpu_soft_nms_float


def emulate_soft_nms(boxes, scores, Nt, sigma, thresh, method):
    """C-style soft-NMS of the reference: float64 dets, float64 IoU/weights, scores stored in their own dtype."""
    d = np.concatenate((boxes, np.arange(len(boxes))[:, None]), axis=1)  # float64, as the reference
    d = d.astype(np.float64)
    n = len(d)
    sc = scores.copy()
    x1, y1, x2, y2 = d[:, 0].copy(), d[:, 1].copy(), d[:, 2].copy(), d[:, 3].copy()
    idx = d[:, 4].copy()
    area = (x2 - x1) * (y2 - y1)
    for i in range(n):
        pos = i + 1
        if i != n - 1:
            maxpos = int(np.argmax(sc[pos:]))
            maxscore = sc[pos + maxpos]
        else:
            maxscore = sc[-1]
            maxpos = 0
        t = sc[i]
        if t < maxscore:
            s = pos + maxpos
            for arr in (x1, y1, x2, y2, idx, area):
                arr[i], arr[s] = arr[s], arr[i]
            sc[i], sc[s] = sc[s], t
        count = n - pos
        ovr = np.empty(count)
        for k in range(count):
            j = pos + k
            h = max(0.0, min(y2[i], y2[j]) - max(y1[i], y1[j]))
            w = max(0.0, min(x2[i], x2[j]) - max(x1[i], x1[j]))
            inter = h * w
            ovr[k] = inter / ((area[i] + area[j]) - inter)
        if method == 1:
            weight = np.ones(count)
            mask = ovr > Nt
            weight[mask] = 1.0 - ovr[mask]
        else:
            weight = np.exp(-(ovr * ovr) / sigma)
        sc[pos:] = weight * sc[pos:]
    cond = sc > thresh
    return idx[cond].astype(int), sc[cond]


def probe_soft_nms_dtypes() -> dict:
    from ensemble_boxes.ensemble_boxes_nms import cpu_soft_nms_float

    rng = np.random.default_rng(6)
    detail = {}
    ok_all = True
    for box_dtype in (np.float32, np.float64):
        for score_dtype in (np.float32, np.float64):
            for method in (1, 2):
                mismatches = 0
                out_dtype = None
                for trial in range(300):
                    n = int(rng.integers(1, 40))
                    lo = rng.random((n, 2)) * 0.7
                    size = rng.random((n, 2)) * 0.25 + 0.02
                    boxes = np.hstack([lo, lo + size]).astype(box_dtype)
                    scores = rng.random(n).astype(score_dtype)
                    if trial % 3 == 0:  # ties
                        scores = np.round(scores * 4) / 4
                        scores = scores.astype(score_dtype)
                    keep, kept = cpu_soft_nms_float(
                        boxes.copy(), scores.copy(), Nt=0.3, sigma=0.5, thresh=0.001, method=method
                    )
                    keep2, kept2 = emulate_soft_nms(boxes, scores, 0.3, 0.5, 0.001, method)
                    out_dtype = str(kept.dtype)
                    if not (np.array_equal(keep, keep2) and np.array_equal(kept, kept2) and kept.dtype == kept2.dtype):
                        mismatches += 1
                key = f"boxes={np.dtype(box_dtype).name},scores={np.dtype(score_dtype).name},method={method}"
                detail[key] = {"trials": 300, "mismatches": mismatches, "stored_score_dtype": out_dtype}
                ok_all &= mismatches == 0
    # an integer or float16 box array goes through a different dtype path
    boxes16 = np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.5, 0.52]], dtype=np.float16)
    keep, kept = cpu_soft_nms_float(boxes16.copy(), np.array([0.9, 0.8]), Nt=0.3, sigma=0.5, thresh=0.001, method=2)
    detail["float16_boxes_scores_dtype"] = str(kept.dtype)
    return {"pass": ok_all, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
# probe 6: ensemble-boxes fused-box arithmetic (WBF, NMW, experimental WBF)


def random_cluster_rows(rng, k: int):
    """k member rows [label, score*w, w, model, x1, y1, x2, y2] of one cluster, in float64."""
    center = rng.random(2) * 0.6 + 0.1
    rows = []
    for _ in range(k):
        j = (rng.random(2) - 0.5) * 0.08
        size = rng.random(2) * 0.2 + 0.05
        lo = center + j
        w = float(rng.random() * 0.9 + 0.1)
        score = float(rng.random())
        rows.append([1.0, score * w, w, float(rng.integers(0, 4)), lo[0], lo[1], lo[0] + size[0], lo[1] + size[1]])
    return np.array(rows, dtype=np.float64)


def emulate_wbf_box(rows: np.ndarray, conf_type: str, rule: str) -> np.ndarray:
    coords = [0.0] * 4  # float32 values held as Python floats that are exactly float32
    conf = 0.0
    w = 0.0
    best = -math.inf
    for b in rows:
        score = float(b[1])
        for k in range(4):
            product = score * float(b[4 + k])
            coords[k] = float(np.float32(coords[k] + product))
        conf += score
        best = max(best, score)
        w += float(b[2])
    out = np.zeros(8, dtype=np.float32)
    out[0] = rows[0][0]
    out[1] = conf / len(rows) if conf_type != "max" else best
    out[2] = w
    out[3] = -1
    for k in range(4):
        out[4 + k] = divide_into_f32(coords[k], conf, rule)
    return out


def emulate_nmw_box(rows: np.ndarray, rule: str) -> np.ndarray:
    # rows: [label, score, x1, y1, x2, y2]
    def iou(a, b):
        xa, ya = max(a[0], b[0]), max(a[1], b[1])
        xb, yb = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, xb - xa) * max(0.0, yb - ya)
        if inter == 0:
            return 0.0
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / float(area_a + area_b - inter)

    best = rows[0]
    coords = [0.0] * 4
    conf = 0.0
    for b in rows:
        weight = float(b[1]) * iou([float(v) for v in b[2:]], [float(v) for v in best[2:]])
        for k in range(4):
            coords[k] = float(np.float32(coords[k] + weight * float(b[2 + k])))
        conf += weight
    out = np.zeros(6, dtype=np.float32)
    out[0] = best[0]
    out[1] = best[1]
    for k in range(4):
        out[2 + k] = divide_into_f32(coords[k], conf, rule)
    return out


def emulate_experimental_box(rows: np.ndarray, conf_type: str, rule: str) -> np.ndarray:
    n = len(rows)
    conf = numpy_pairwise_sum(np.ascontiguousarray(rows[:, 1]))
    wsum = numpy_pairwise_sum(np.ascontiguousarray(rows[:, 2]))
    sums = [0.0] * 4
    for r in range(n):  # sum over axis 0 of (k, 4): row by row
        for k in range(4):
            sums[k] += float(rows[r, 1]) * float(rows[r, 4 + k])
    out = np.zeros(8, dtype=np.float32)
    out[0] = rows[0, 0]
    out[1] = float(rows[:, 1].max()) if conf_type == "max" else conf / n
    out[2] = wsum
    out[3] = -1
    for k in range(4):
        out[4 + k] = np.float32(sums[k])
    for k in range(4):
        out[4 + k] = divide_into_f32(float(out[4 + k]), conf, rule)
    return out


def probe_ensemble_arithmetic() -> dict:
    from ensemble_boxes import ensemble_boxes_nmw, ensemble_boxes_wbf, ensemble_boxes_wbf_experimental

    rule = division_rule()
    rng = np.random.default_rng(7)
    detail = {"division_rule": rule}
    ok_all = True
    # WBF: members are accumulated one at a time, as the reference does after each join
    for conf_type in ("avg", "max"):
        bad = 0
        trials = 10_000
        for _ in range(trials):
            rows = random_cluster_rows(rng, int(rng.integers(1, 12)))
            ref = ensemble_boxes_wbf.get_weighted_box([r.copy() for r in rows], conf_type)
            got = emulate_wbf_box(rows, conf_type, rule)
            if ref.dtype != np.float32 or not np.array_equal(ref, got, equal_nan=True):
                bad += 1
        detail[f"wbf_{conf_type}"] = {"clusters": trials, "mismatches": bad}
        ok_all &= bad == 0
    # NMW
    bad = 0
    trials = 10_000
    for _ in range(trials):
        full = random_cluster_rows(rng, int(rng.integers(1, 12)))
        rows = np.hstack([full[:, :2], full[:, 4:]])
        ref = ensemble_boxes_nmw.get_weighted_box([r.copy() for r in rows])
        got = emulate_nmw_box(rows, rule)
        if ref.dtype != np.float32 or not np.array_equal(ref, got, equal_nan=True):
            bad += 1
    detail["nmw"] = {"clusters": trials, "mismatches": bad}
    ok_all &= bad == 0
    # experimental WBF: (score * coords).sum(axis=0) on (k, 4), k up to 50, and pairwise sums of the columns
    for conf_type in ("avg", "max"):
        bad = 0
        trials = 5_000
        for _ in range(trials):
            rows = random_cluster_rows(rng, int(rng.integers(1, 51)))
            ref = ensemble_boxes_wbf_experimental.get_weighted_box(rows, conf_type)
            got = emulate_experimental_box(rows, conf_type, rule)
            if ref.dtype != np.float32 or not np.array_equal(ref, got, equal_nan=True):
                bad += 1
        detail[f"experimental_{conf_type}"] = {"clusters": trials, "mismatches": bad}
        ok_all &= bad == 0
    # NumPy's pairwise sum of a strided column, for k up to 400
    bad = 0
    for k in range(1, 401):
        rows = random_cluster_rows(rng, k)
        if rows[:, 1].sum() != numpy_pairwise_sum(np.ascontiguousarray(rows[:, 1])):
            bad += 1
    detail["pairwise_sum_k_1_to_400_mismatches"] = bad
    ok_all &= bad == 0
    return {"pass": ok_all, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
# probe 7: supervision overlap and fused-box arithmetic


def sv_overlap(fused, box) -> float:
    xa, ya = max(fused[0], box[0]), max(fused[1], box[1])
    xb, yb = min(fused[2], box[2]), min(fused[3], box[3])
    w = max(0.0, xb - xa)
    h = max(0.0, yb - ya)
    inter = w * h
    area_f = (fused[2] - fused[0]) * (fused[3] - fused[1])
    area_b = (box[2] - box[0]) * (box[3] - box[1])
    norm = area_f + area_b - inter
    return inter / norm if norm > 0 else 0.0


def emulate_sv_fusion(boxes: np.ndarray, scores: np.ndarray, thr: float):
    n = len(boxes)
    order = np.argsort(-scores, kind="stable")
    fused: list[list[float]] = []
    origin: list[list[float]] = []
    exps: list[int] = []
    wsum: list[float] = []
    osum: list[list[float]] = []
    wosum: list[list[float]] = []
    size: list[int] = []
    for bi in order:
        box = [float(v) for v in boxes[bi]]
        score = float(scores[bi])
        best, best_v = -1, -math.inf
        for c in range(len(fused)):  # argmax, first index on ties
            v = sv_overlap(fused[c], box)
            if v > best_v:
                best, best_v = c, v
        if best >= 0 and best_v > thr:
            c = best
        else:
            c = len(fused)
            fused.append(list(box))
            origin.append(list(box))
            exps.append(math.frexp(score)[1])
            wsum.append(0.0)
            osum.append([0.0] * 4)
            wosum.append([0.0] * 4)
            size.append(0)
        weight = math.ldexp(score, -exps[c])
        wsum[c] += weight
        size[c] += 1
        offset = [box[k] - origin[c][k] for k in range(4)]
        for k in range(4):
            wosum[c][k] += weight * offset[k]
            osum[c][k] += offset[k]
        if size[c] == 1:
            continue
        if wsum[c] > 0:
            mean = [wosum[c][k] / wsum[c] for k in range(4)]
        else:
            mean = [osum[c][k] / size[c] for k in range(4)]
        fused[c] = [origin[c][k] + mean[k] for k in range(4)]
    means = [math.ldexp(wsum[c] / size[c], exps[c]) for c in range(len(fused))]
    return np.array(fused).reshape(-1, 4), np.array(means), np.array(size, dtype=np.int64)


def probe_supervision_fusion() -> dict:
    from supervision import OverlapMetric

    from fastpipo import _sv_compat

    found = _sv_compat.private("_fuse_single_class_boxes")
    if found is None:
        raise ImportError("supervision has no _fuse_single_class_boxes", name="supervision")
    (_fuse_single_class_boxes,) = found

    rng = np.random.default_rng(8)
    bad = 0
    trials = 4_000
    tie_trials = 0
    zero_trials = 0
    for t in range(trials):
        n = int(rng.integers(1, 41))
        centers = rng.random((3, 2)) * 40
        pick = rng.integers(0, 3, n)
        size = rng.random((n, 2)) * 12 + 4
        lo = centers[pick] + (rng.random((n, 2)) - 0.5) * 5
        boxes = np.hstack([lo, lo + size])
        scores = rng.random(n)
        if t % 4 == 1:
            scores = np.round(scores * 3) / 3
            tie_trials += 1
        if t % 10 == 2:
            scores = np.zeros(n)
            zero_trials += 1
        thr = (0.3, 0.5, 0.7)[t % 3]
        ref = _fuse_single_class_boxes(boxes, scores, thr, OverlapMetric.IOU)
        got = emulate_sv_fusion(boxes, scores, thr)
        if not all(np.array_equal(a, b) for a, b in zip(ref, got)):
            bad += 1
    return {
        "pass": bad == 0,
        "detail": {"problems": trials, "mismatches": bad, "tie_problems": tie_trials, "all_zero_problems": zero_trials},
    }


# ---------------------------------------------------------------------------------------------------------------------

PROBES = {
    "exp": probe_exp,
    "sum_order": probe_sum_order,
    "nep50": probe_nep50,
    "nms_typing": probe_nms_typing,
    "soft_nms_dtypes": probe_soft_nms_dtypes,
    "ensemble_arithmetic": probe_ensemble_arithmetic,
    "supervision_fusion": probe_supervision_fusion,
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
