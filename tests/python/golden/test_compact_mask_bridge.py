import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import supervision as fsv

sv = pytest.importorskip("supervision")
from supervision.detection.compact_mask import CompactMask  # noqa: E402


def _masks():
    rng = np.random.default_rng(3)
    m = np.zeros((5, 30, 40), bool)
    m[0, 5:15, 8:20] = rng.random((10, 12)) > 0.3
    m[1, 2:6, 30:39] = True
    m[2, 10:25, 5:12] = rng.random((15, 7)) > 0.5
    m[3, 28, 39] = True
    # m[4] stays empty
    return m


def _boxes(kind):
    tight = np.array([[8, 5, 19, 14], [30, 2, 38, 5], [5, 10, 11, 24], [39, 28, 39, 28], [0, 0, 0, 0]], np.float32)
    if kind == "tight":
        return tight
    if kind == "loose":
        return tight + np.array([-3, -2, 3, 2], np.float32)
    return tight + np.array([2, 1, -2, -1], np.float32)  # cuts the mask


@pytest.mark.parametrize("kind", ["tight", "loose", "cutting"])
def test_bridge_round_trip(kind):
    m = _masks()
    cm = CompactMask.from_dense(m, _boxes(kind), (30, 40))
    cr = fsv.from_compact_mask(cm)
    assert isinstance(cr, fpp.CropMasks)
    assert np.array_equal(cr.to_dense(), cm.to_dense())
    assert np.array_equal(cr.offsets, cm.offsets)
    for i in range(len(cm)):
        assert np.array_equal(cr.crop(i), cm.crop(i))
    back = fsv.to_compact_mask(cr)
    assert np.array_equal(back.to_dense(), cm.to_dense())
    assert np.array_equal(back.offsets, cm.offsets)
    for i in range(len(cm)):
        assert np.array_equal(back.crop(i), cm.crop(i))
        assert np.array_equal(back._rles[i], cm._rles[i])


def test_empty_compact_mask():
    cm = CompactMask.from_dense(np.zeros((0, 4, 5), bool), np.zeros((0, 4), np.float32), (4, 5))
    cr = fsv.from_compact_mask(cm)
    assert len(cr) == 0 and cr.image_shape == (4, 5)
    assert len(fsv.to_compact_mask(cr)) == 0


def test_dense_crops_convert_to_compact_mask():
    m = _masks()
    back = fsv.to_compact_mask(fpp.CropMasks.from_dense(m))
    assert np.array_equal(back.to_dense(), m)


def test_to_compact_mask_random_crops_round_trip():
    rng = np.random.default_rng(8)
    for h, w in [(1, 1), (7, 3), (16, 16), (1, 40), (33, 1)]:
        dense = rng.random((6, h, w)) > rng.random((6, 1, 1))
        dense[0] = False
        dense[1] = True
        crops = fpp.CropMasks.from_dense(dense)
        back = fsv.to_compact_mask(crops)
        assert np.array_equal(back.to_dense(), dense)
        for i in range(len(back)):
            assert np.array_equal(back.crop(i), crops.crop(i))
