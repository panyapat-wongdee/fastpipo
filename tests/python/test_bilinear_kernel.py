from fractions import Fraction

import numpy as np
import pytest

from bilinear_reference import fma32, resize


def _round_f32(x: Fraction) -> np.float32:
    """Round an exact rational to the nearest float32, ties to even."""
    if x == 0:
        return np.float32(0)
    sign = -1 if x < 0 else 1
    x = abs(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    while Fraction(2) ** e > x:
        e -= 1
    while Fraction(2) ** (e + 1) <= x:
        e += 1
    quantum = Fraction(2) ** (max(e, -126) - 23)
    q = x / quantum
    n = q.numerator // q.denominator
    rem = q - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2 == 1):
        n += 1
    return np.float32(sign * float(n * quantum))


def _triples():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2**32, size=(20000, 3), dtype=np.uint64).astype(np.uint32)
    f = bits.view(np.float32)
    ok = np.isfinite(f).all(axis=1) & (np.abs(f) > 1e-15).all(axis=1) & (np.abs(f) < 1e15).all(axis=1)
    out = [tuple(r) for r in f[ok]]
    # Normal-range values with close exponents so the sum has cancellation.
    u = rng.normal(size=(5000, 3)).astype(np.float32)
    out += [tuple(r) for r in u]
    # Constructed halfway and near-halfway cases (round-to-nearest-even and double rounding).
    one = np.float32(1)
    eps = np.float32(2.0**-23)
    for c in rng.normal(size=300).astype(np.float32):
        ulp = np.float32(np.spacing(np.abs(c)))
        half = np.float32(ulp / 2)
        for a in (one, one + eps, one - eps):
            for bm in (one, one + eps, one - eps):
                for sa in (1, -1):
                    out.append((np.float32(sa) * a, half * bm, c))
                    out.append((a, np.float32(sa) * half * bm, c))
    return out


def test_fma32_is_correctly_rounded():
    bad = 0
    triples = _triples()
    arr = np.array(triples, dtype=np.float32)
    got = fma32(arr[:, 0], arr[:, 1], arr[:, 2])
    for (a, b, c), g in zip(triples, got):
        want = _round_f32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))
        if np.float32(g).view(np.uint32) != want.view(np.uint32) and not (g == 0 and want == 0):
            bad += 1
    assert bad == 0


def test_fma32_differs_from_double_rounding_somewhere():
    # The constructed cases must exercise the correction: a plain float64 sum double-rounds.
    triples = _triples()
    arr = np.array(triples, dtype=np.float32)
    naive = (arr[:, 0].astype(np.float64) * arr[:, 1] + arr[:, 2]).astype(np.float32)
    assert (naive != fma32(arr[:, 0], arr[:, 1], arr[:, 2])).any()


SIZES = [
    ((1, 1), (1, 1)),
    ((1, 1), (5, 5)),
    ((5, 5), (1, 1)),
    ((28, 28), (137, 137)),
    ((30, 30), (211, 77)),
    ((160, 160), (640, 640)),
    ((160, 160), (427, 640)),
    ((137, 137), (28, 28)),
    ((640, 480), (333, 250)),
    ((3, 3), (2, 2)),
    ((2, 2), (3, 3)),
    ((17, 23), (17, 23)),
]


@pytest.mark.parametrize("src_shape,out_shape", SIZES)
def test_kernel_equals_reference(src_shape, out_shape):
    from fastpipo import _core

    rng = np.random.default_rng(1)
    src = rng.normal(size=(2, *src_shape)).astype(np.float32)
    got = _core.bilinear_f32(src, *out_shape)
    want = resize(src, *out_shape)
    assert got.dtype == np.float32 and got.shape == want.shape
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_equal_size_is_identity():
    from fastpipo import _core

    src = np.random.default_rng(2).normal(size=(1, 9, 11)).astype(np.float32)
    assert np.array_equal(_core.bilinear_f32(src, 9, 11), src)


@pytest.mark.parametrize("src_shape,out_shape", SIZES)
def test_baseline_loop_gives_the_same_bits(src_shape, out_shape):
    from fastpipo import _core

    src = np.random.default_rng(3).normal(size=(2, *src_shape)).astype(np.float32)
    fast = _core.bilinear_f32(src, *out_shape)
    prev = _core._masks_set_simd(False)  # the AVX2 + FMA loop is the default where the CPU has it
    try:
        base = _core.bilinear_f32(src, *out_shape)
    finally:
        _core._masks_set_simd(prev)
    assert np.array_equal(fast.view(np.uint32), base.view(np.uint32))
    assert np.array_equal(base.view(np.uint32), resize(src, *out_shape).view(np.uint32))
