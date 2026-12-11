"""v0.20: `CropMasks.to_dense` writes only the crop rows into a zeroed (calloc) buffer; the result must not change.

Round trips on dense masks with empty masks, one mask, masks touching every image edge and full masks, and the dense
result of `fastpipo.supervision.with_nmm` against supervision on masks (the goldens cover the reference).
"""

import numpy as np
import pytest

import fastpipo as fpp


def _masks(n, h, w, seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((n, h, w), bool)
    for i in range(n):
        y0, x0 = rng.integers(0, h), rng.integers(0, w)
        m[i, y0 : y0 + rng.integers(1, h + 1), x0 : x0 + rng.integers(1, w + 1)] = rng.random() < 0.9
    return m


@pytest.mark.parametrize("shape", [(1, 5, 7), (6, 40, 33), (3, 1, 1), (4, 300, 200)])
def test_round_trip(shape):
    m = _masks(*shape, seed=sum(shape))
    m[0] = False  # an empty mask
    if shape[0] > 2:
        m[1, :, 0] = m[1, :, -1] = m[1, 0, :] = m[1, -1, :] = True  # every edge
        m[2] = True  # a full mask
    back = fpp.CropMasks.from_dense(m).to_dense()
    assert back.dtype == np.bool_ and back.shape == m.shape and back.flags.c_contiguous
    assert np.array_equal(back, m)
    back[...] = True  # the result is a writable, owned array
    assert np.array_equal(fpp.CropMasks.from_dense(m).to_dense(), m)


def test_no_masks():
    empty = fpp.CropMasks.from_dense(np.zeros((0, 8, 9), bool)).to_dense()
    assert empty.shape == (0, 8, 9) and empty.dtype == np.bool_


def test_with_nmm_dense_masks_equal_supervision():
    sv = pytest.importorskip("supervision")
    from fastpipo import supervision as fsv

    rng = np.random.default_rng(3)
    m = _masks(30, 120, 90, seed=3)
    m[:, 0, 0] = True  # no empty mask
    xyxy = np.array([[np.flatnonzero(mi.any(0))[0], np.flatnonzero(mi.any(1))[0], np.flatnonzero(mi.any(0))[-1] + 1,
                      np.flatnonzero(mi.any(1))[-1] + 1] for mi in m], dtype=np.float32)
    det = sv.Detections(xyxy=xyxy, mask=m, confidence=rng.permutation(np.linspace(0.3, 0.9, 30)).astype(np.float32),
                        class_id=rng.integers(0, 2, 30))
    got = fsv.with_nmm(det, 0.3, False, "IOS")
    want = det.with_nmm(0.3, False, sv.OverlapMetric.IOS)
    assert np.array_equal(got.xyxy, want.xyxy)
    assert got.mask.dtype == np.bool_ and np.array_equal(got.mask, want.mask)


def test_a_result_too_large_to_address_raises():
    from fastpipo import _core

    n, side = 16, 2**30  # 16 * 2**60 bytes wraps a 64-bit size to 0
    with pytest.raises((ValueError, MemoryError, OverflowError)):
        _core.crops_to_dense(np.zeros(0, np.uint8), np.zeros(n + 1, np.int64), np.zeros((n, 2), np.int32),
                             np.zeros((n, 2), np.int32), side, side)
