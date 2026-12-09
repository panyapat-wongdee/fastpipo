"""Test-only NumPy reference for FastPiPo's bilinear kernel (torch's float32 CPU formula, torch 2.15).

`fma32` is a correctly rounded float32 fused multiply-add built from exact float64 steps, so the
reference needs neither torch nor hardware FMA and gives the same bits on every platform. The source index
`scale * (j + 0.5) - 0.5` is two float32 roundings (torch 2.12 to 2.14 fused them); the row kernel uses the
fused multiply-add.
"""

from __future__ import annotations

import numpy as np

_F32 = np.float32
_F64 = np.float64


def fma32(a, b, c) -> np.ndarray:
    """float32(a * b + c) with a single rounding. Inputs are float32 arrays or scalars."""
    a64 = np.asarray(a, dtype=_F32).astype(_F64)
    b64 = np.asarray(b, dtype=_F32).astype(_F64)
    c64 = np.asarray(c, dtype=_F32).astype(_F64)
    p = a64 * b64  # exact: 24 + 24 bits fit in 53
    s = p + c64
    # TwoSum: s + e == p + c64 exactly.
    bb = s - p
    e = (p - (s - bb)) + (c64 - bb)
    # Round to odd in float64, then the final nearest-even cast to float32 cannot double-round.
    bits = s.view(np.int64) if s.ndim else np.atleast_1d(s).view(np.int64)
    even = (np.atleast_1d(bits) & 1) == 0
    e1 = np.atleast_1d(e)
    s1 = np.atleast_1d(s)
    adj = np.where(e1 > 0, np.nextafter(s1, np.inf), np.nextafter(s1, -np.inf))
    s1 = np.where((e1 != 0) & even, adj, s1)
    out = s1.astype(_F32)
    return out.reshape(np.shape(s))


def axis(in_size: int, out_size: int):
    """`i0, i1, l0, l1` for each output index (torch `align_corners=False`, float32)."""
    s = _F32(in_size) / _F32(out_size)
    j = np.arange(out_size, dtype=_F32) + _F32(0.5)
    src = np.maximum(((s * j).astype(_F32) - _F32(0.5)).astype(_F32), _F32(0))
    i0 = np.minimum(np.floor(src).astype(np.int64), in_size - 1)
    i1 = np.minimum(i0 + 1, in_size - 1)
    l1 = (src - i0.astype(_F32)).astype(_F32)
    l0 = (_F32(1) - l1).astype(_F32)
    return i0, i1, l0, l1


def resize(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize `(N, h, w)` float32 maps to `(N, out_h, out_w)`."""
    src = np.asarray(src, dtype=_F32)
    n, h, w = src.shape
    y0, y1, hy0, hy1 = axis(h, out_h)
    x0, x1, wx0, wx1 = axis(w, out_w)
    r0, r1 = src[:, y0], src[:, y1]
    a, b = r0[:, :, x0], r0[:, :, x1]
    c, d = r1[:, :, x0], r1[:, :, x1]
    w0, w1 = wx0[None, None, :], wx1[None, None, :]
    h0, h1 = hy0[None, :, None], hy1[None, :, None]
    top = fma32(w0, a, (w1 * b).astype(_F32))
    bot = fma32(w0, c, (w1 * d).astype(_F32))
    return fma32(h0, top, (h1 * bot).astype(_F32))
