import numpy as np
from hypothesis import given, settings, strategies as st

from fastpipo._meta import ImageMeta

dim = st.integers(1, 4000)


@st.composite
def metas(draw):
    h, w = draw(dim), draw(dim)
    sx = draw(st.floats(0.01, 20.0))
    sy = draw(st.floats(0.01, 20.0))
    crop = (draw(st.integers(0, 300)), draw(st.integers(0, 300)))
    pad = tuple(draw(st.integers(0, 500)) for _ in range(4))
    return ImageMeta((h, w), (max(1, round(h * sy)), max(1, round(w * sx))), (sx, sy), crop, pad, (0, 0), (640, 640))


finite = st.floats(-1e5, 1e5, allow_nan=False, allow_infinity=False)


@settings(max_examples=200, deadline=None)
@given(metas(), st.lists(st.tuples(finite, finite, finite, finite), min_size=0, max_size=20))
def test_hbb_round_trip_float64(meta, rows):
    boxes = np.array(rows, dtype=np.float64).reshape(-1, 4)
    back = meta.to_original(meta.to_input(boxes))
    assert back.dtype == np.float64
    assert np.allclose(back, boxes, rtol=1e-12, atol=1e-9)


@settings(max_examples=100, deadline=None)
@given(metas(), st.lists(st.tuples(*[finite] * 8), min_size=0, max_size=10))
def test_obb_round_trip_float64(meta, rows):
    corners = np.array(rows, dtype=np.float64).reshape(-1, 4, 2)
    back = meta.to_original(meta.to_input(corners))
    assert back.shape == corners.shape
    assert np.allclose(back, corners, rtol=1e-12, atol=1e-9)


@settings(max_examples=100, deadline=None)
@given(metas(), st.lists(st.tuples(finite, finite, finite, finite), min_size=1, max_size=10))
def test_float32_stays_float32(meta, rows):
    boxes = np.array(rows, dtype=np.float32)
    assert meta.to_original(boxes).dtype == np.float32
    assert meta.to_input(boxes).dtype == np.float32
