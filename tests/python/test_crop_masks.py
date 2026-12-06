import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import fastpipo as fpp
from fastpipo._masks import _as_crops, _like_input


@settings(max_examples=150, deadline=None)
@given(
    hnp.arrays(
        np.bool_,
        st.tuples(st.integers(0, 6), st.integers(1, 40), st.integers(1, 40)),
    )
)
def test_dense_round_trip(m):
    c = fpp.CropMasks.from_dense(m)
    assert len(c) == m.shape[0]
    assert np.array_equal(c.to_dense(), m)
    assert c.to_dense().dtype == np.bool_


def test_empty_mask_has_zero_shape():
    m = np.zeros((2, 5, 7), bool)
    m[1, 1, 2] = True
    c = fpp.CropMasks.from_dense(m)
    assert c.shapes[0].tolist() == [0, 0]
    assert c.offsets[0].tolist() == [0, 0]
    assert c.crop(0).shape == (0, 0)
    assert c.area().tolist() == [0, 1]
    assert c.tight_boxes()[1].tolist() == [2.0, 1.0, 3.0, 2.0]


def test_area_matches_sum():
    rng = np.random.default_rng(1)
    m = rng.random((5, 20, 30)) > 0.7
    c = fpp.CropMasks.from_dense(m)
    assert c.area().tolist() == m.sum(axis=(1, 2)).tolist()


def test_select_and_crop_view():
    m = np.zeros((4, 8, 8), bool)
    m[0, 1:3, 1:3] = True
    m[2, 4:7, 2:5] = True
    m[3, 0, 7] = True
    c = fpp.CropMasks.from_dense(m)
    s = c.select([3, 0, 2])
    assert np.array_equal(s.to_dense(), m[[3, 0, 2]])
    assert np.array_equal(c.select(np.array([True, False, False, True])).to_dense(), m[[0, 3]])
    assert len(c.select([])) == 0
    v = c.crop(2)
    assert v.shape == (3, 3) and v.base is not None and np.shares_memory(v, c.data)


def _ok():
    return dict(
        data=np.ones(4, bool),
        indptr=np.array([0, 4], np.int64),
        offsets=np.array([[1, 1]], np.int32),
        shapes=np.array([[2, 2]], np.int32),
        image_shape=(4, 4),
    )


def test_constructor_validates():
    fpp.CropMasks(**_ok())
    bad = [
        dict(offsets=np.array([[3, 1]], np.int32)),  # crop outside image
        dict(image_shape=(2, 4)),
        dict(indptr=np.array([0, 3], np.int64), data=np.ones(3, bool)),  # h * w mismatch
        dict(shapes=np.array([[-2, -2]], np.int32)),
        dict(offsets=np.array([[-1, 1]], np.int32)),
        dict(data=np.ones(4, np.uint8)),
        dict(indptr=np.array([0, 4], np.int32)),
        dict(offsets=np.array([[1, 1]], np.int64)),
        dict(shapes=np.array([[2, 2]], np.int64)),
        dict(data=np.ones(5, bool)),
        dict(offsets=np.array([[1, 1], [0, 0]], np.int32)),
    ]
    for patch in bad:
        with pytest.raises(ValueError):
            fpp.CropMasks(**{**_ok(), **patch})


def test_as_crops_rejects_non_bool():
    with pytest.raises(ValueError, match=r"\.astype\(bool\)"):
        _as_crops(np.zeros((1, 4, 4), np.uint8), 1)
    with pytest.raises(ValueError):
        _as_crops(np.zeros((2, 4, 4), bool), 1)
    with pytest.raises(ValueError):
        _as_crops(np.zeros((4, 4), bool), 1)
    c = fpp.CropMasks(**_ok())
    out, was_dense = _as_crops(c, 1)
    assert out is c and not was_dense
    with pytest.raises(ValueError):
        _as_crops(c, 2)
    d, was_dense = _as_crops(np.zeros((1, 4, 4), bool), 1)
    assert was_dense and isinstance(d, fpp.CropMasks)
    assert isinstance(_like_input(d, True), np.ndarray) and _like_input(d, False) is d


def test_to_dense_rejects_arrays_changed_after_construction():
    m = np.zeros((1, 6, 6), bool)
    m[0, 0, 0:4] = True
    c = fpp.CropMasks.from_dense(m)
    c.offsets[0] = (4, 0)  # the crop now ends past the image width
    with pytest.raises(ValueError):
        c.to_dense()
