"""Probes behind the v0.14 keypoint rules (docs/semantics.md, "v0.14 keypoint rules").

Each probe prints one verdict line. Run: `python benchmarks/python/probe_keypoints.py [probe ...]`.
The mmpose probes need FASTPIPO_MMPOSE_WHEEL (the mmpose 1.3.2 wheel).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "python" / "golden"))


def _mmpose():
    import mmpose_reference

    return mmpose_reference.load()


def probe_tie_order() -> None:
    """Order of equal scores in `scores.argsort()[::-1]` (mmpose's order), per N."""
    rng = np.random.default_rng(0)
    for n in (10, 16, 17, 100, 5000):
        for dtype in (np.float32, np.float64):
            scores = np.full(n, 0.5, dtype)
            order = scores.argsort()[::-1]
            descending = bool(np.array_equal(order, np.arange(n)[::-1]))
            mixed = rng.integers(0, 4, n).astype(dtype)
            got = mixed.argsort()[::-1]
            stable = np.argsort(mixed, kind="stable")[::-1]
            print(
                f"tie_order N={n} {np.dtype(dtype).name}: all-equal descending-index={descending}; "
                f"4 distinct values equal to stable reversed={bool(np.array_equal(got, stable))}"
            )


def probe_exp() -> None:
    """Does libm exp (math.exp) instead of np.exp change the float32-stored mean of exp(-e)?"""
    rng = np.random.default_rng(1)
    pairs, differ_exp, differ_f32, worst = 0, 0, 0, 0.0
    for _ in range(100):
        e = rng.exponential(0.3, size=(100_000, 17))
        a = np.exp(-e)
        b = np.array([[math.exp(-v) for v in row] for row in e[:1000]])
        differ_exp += int((a[:1000] != b).sum())
        sa = np.stack([np.sum(r) for r in a[:1000]]) / 17
        sb = np.stack([np.sum(r) for r in b]) / 17
        differ_f32 += int((sa.astype(np.float32) != sb.astype(np.float32)).sum())
        pairs += 1000
        worst = max(worst, float(np.abs(sa - sb).max()))
    print(
        f"exp: {pairs} pairs (K=17): float64 exp elements differing {differ_exp}; "
        f"float32-stored mean differing {differ_f32}; worst float64 gap {worst:.3g}"
    )


def probe_area_promotion() -> None:
    """Dtype of the denominator `(a_g + a_d) / 2 + np.spacing(1)` for float32 and float64 area scalars."""
    for dtype in (np.float32, np.float64):
        a = np.array([3.3, 4.4], dtype)
        d = (a[0] + a[1]) / 2 + np.spacing(1)
        half = (a[0] + a[1]) / 2
        print(f"area_promotion numpy {np.__version__} {np.dtype(dtype).name}: half={type(half).__name__} denominator={type(d).__name__}")


def _pairwise(a: np.ndarray) -> float:
    n = a.shape[0]
    if n < 8:
        res = 0.0
        for i in range(n):
            res += float(a[i])
        return res
    if n <= 128:
        r = [float(a[i]) for i in range(8)]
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
    return _pairwise(a[:n2]) + _pairwise(a[n2:])


def probe_pairwise_sum() -> None:
    rng = np.random.default_rng(2)
    for k in (7, 8, 9, 17, 133, 200):
        bad = 0
        for _ in range(20000):
            x = np.exp(-rng.exponential(0.5, k))
            bad += int(np.sum(x) != _pairwise(x))
        print(f"pairwise_sum K={k}: {bad} of 20000 differ from the reimplementation")


def probe_oks_mmpose_tie() -> None:
    """mmpose's own tie order on tied scores against the stable rule, via oks_nms on identical poses."""
    mm = _mmpose()
    rng = np.random.default_rng(3)
    for n in (10, 16, 17, 100):
        base = rng.uniform(0, 100, (17, 2))
        kpts = np.concatenate([base[None] + rng.normal(0, 30, (n, 1, 2)), np.zeros((n, 17, 1))], axis=2).astype(np.float32)
        db = [{"keypoints": kpts[i], "score": 0.5, "area": 100.0} for i in range(n)]
        keep = mm.oks_nms(db, 0.99)
        print(f"oks_nms ties N={n}: first kept index {int(keep[0])} (descending index would be {n - 1})")


def probe_soft_exp() -> None:
    """ULP distance between NumPy's float32 `exp` and libm `expf` on [-1/sigma, 0] (soft OKS rescore)."""
    import ctypes

    libm = ctypes.CDLL("libm.so.6")
    libm.expf.restype = ctypes.c_float
    libm.expf.argtypes = [ctypes.c_float]
    rng = np.random.default_rng(4)
    for sigma in (0.9, 0.5):
        x = (-rng.uniform(0, 1.0 / sigma, 2_000_000)).astype(np.float32)
        a = np.exp(x)
        b = np.array([libm.expf(float(v)) for v in x], dtype=np.float32)
        ulp = np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))
        print(f"soft_exp sigma={sigma}: 2,000,000 values, max ulp {int(ulp.max())}, differing {int((ulp > 0).sum())}")


# ---- torch bicubic (Keypoint R-CNN heatmaps); run with the ML environment (torch installed) ----
#
# Finding (torch 2.11 CPU, x86-64): torch's float32 bicubic is reproduced bit for bit by the formula in
# `include/fastpipo/decode/heatmaps.hpp`: the source index and some of the cubic-coefficient and tap-sum
# steps are fused multiply-adds (the compiler contracted them), so a plain float32 evaluation differs in
# most outputs by a few ulp. `probe_bicubic` runs both a plain and the fused NumPy emulation.


def _fma32(a, b, c):
    # exact for float32 products (24 + 24 bits fit in a double); the sum rounds twice at worst
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(np.float32)


def _axis(in_size, out_size, fused):
    f = np.float32
    A, one = f(-0.75), f(1)
    d = np.arange(out_size)
    scale = f(in_size) / f(out_size)
    half_d = d.astype(f) + f(0.5)
    src = _fma32(scale, half_d, f(-0.5)) if fused else scale * half_d - f(0.5)
    idx = np.minimum(np.floor(src).astype(np.int64), in_size - 1)
    lam = np.clip(src - idx.astype(f), f(0), f(1)).astype(f)

    def c1(x):
        u = _fma32(f(A + f(2)), x, f(-(A + f(3)))) if fused else (f(A + f(2)) * x - f(A + f(3))).astype(f)
        return ((u * x).astype(f) * x + one).astype(f)

    def c2(x):
        if fused:
            u = _fma32(A, x, f(-(f(5) * A)))
            v = _fma32(u, x, f(f(8) * A))
            return (v * x + f(-(f(4) * A))).astype(f)
        return ((((A * x - f(5) * A) * x + f(8) * A) * x) - f(4) * A).astype(f)

    x1, x2 = lam, (one - lam).astype(f)
    w = np.stack([c2((x1 + one).astype(f)), c1(x1), c1(x2), c2((x2 + one).astype(f))], axis=1)
    taps = np.clip(idx[:, None] - 1 + np.arange(4)[None, :], 0, in_size - 1)
    return taps, w


def _pass(x, taps, w, axis, fused):
    g = [np.take(x, taps[:, j], axis=axis) for j in range(4)]
    shape = [1, 1, 1]
    shape[axis] = -1
    ws = [w[:, j].reshape(shape) for j in range(4)]
    if fused:
        out = _fma32(g[0], ws[0], (g[1] * ws[1]).astype(np.float32))
        out = _fma32(g[2], ws[2], out)
        return _fma32(g[3], ws[3], out)
    out = (g[0] * ws[0]).astype(np.float32)
    for j in range(1, 4):
        out = (out + g[j] * ws[j]).astype(np.float32)
    return out


def bicubic_candidate(x, out_h, out_w, fused):
    ty, wy = _axis(x.shape[1], out_h, fused)
    tx, wx = _axis(x.shape[2], out_w, fused)
    return _pass(_pass(x, tx, wx, 2, fused), ty, wy, 1, fused)


def probe_bicubic() -> None:
    """Does the NumPy emulation (plain or fused) reproduce torch's CPU float32 bicubic bit for bit?"""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(5)
    sizes = [(1, 1), (1, 7), (3, 3), (10, 20), (28, 28), (56, 56), (57, 89), (112, 200), (300, 150), (600, 400)]
    for fused in (False, True):
        bad = total = 0
        for oh, ow in sizes:
            x = rng.normal(0, 3, (4, 56, 56)).astype(np.float32)
            ref = F.interpolate(torch.from_numpy(x)[:, None], size=(oh, ow), mode="bicubic", align_corners=False)[:, 0].numpy()
            got = bicubic_candidate(x, oh, ow, fused)
            bad += int((got.view(np.int32) != ref.view(np.int32)).sum())
            total += ref.size
        print(f"bicubic fused={fused}: {bad} of {total} values differ from torch {torch.__version__}")


def probe_argmax_ties() -> None:
    """torch `argmax(dim=1)` on a flattened map with ties: the first index?"""
    import torch

    rng = np.random.default_rng(6)
    bad = 0
    for n in (10, 100, 1000, 3136, 90000):
        x = np.round(rng.normal(0, 1, (17, n)) * 4).astype(np.float32) / 4
        got = torch.from_numpy(x).argmax(dim=1).numpy()
        want = x.argmax(axis=1)  # NumPy: first maximum
        bad += int((got != want).sum())
    print(f"argmax_ties: {bad} of {17 * 5} rows differ from the first maximum")


PROBES = {k[len("probe_"):]: v for k, v in globals().items() if k.startswith("probe_")}

if __name__ == "__main__":
    names = sys.argv[1:] or list(PROBES)
    for name in names:
        PROBES[name]()
