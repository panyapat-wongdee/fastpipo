"""`fpp.box_iou`: validation and shape rules (the values are checked against supervision in the golden tests)."""

import numpy as np
import pytest

import fastpipo as fpp

A = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], np.float32)
B = np.array([[0, 0, 10, 5], [100, 100, 101, 101]], np.float32)


def square(x, y, s=2.0, dtype=np.float32):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype)


def test_hbb_values_and_dtype():
    got = fpp.box_iou(A, B)
    assert got.shape == (3, 2) and got.dtype == np.float32
    assert got[0, 0] == np.float32(0.5) and got[1, 0] == 0 and got[2, 1] == 0
    ios = fpp.box_iou(A, B, metric="ios")
    assert ios[0, 0] == 1.0 and ios[1, 0] == 0


def test_obb_values_and_dtype():
    a = np.stack([square(0, 0), square(10, 10)])
    b = np.stack([square(1, 0), square(50, 50)])
    got = fpp.box_iou(a, b)
    assert got.shape == (2, 2) and got.dtype == np.float64
    assert abs(got[0, 0] - 1 / 3) < 1e-6 and got[0, 1] == 0 and got[1, 0] == 0
    assert fpp.box_iou(a, b, metric="ios")[0, 0] == pytest.approx(0.5)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float16, np.uint8])
def test_other_dtypes_are_computed_in_float64(dtype):
    a = A.astype(dtype)
    b = B.astype(dtype)
    assert np.array_equal(fpp.box_iou(a, b), fpp.box_iou(A.astype(np.float64), B.astype(np.float64)))


def test_lists_are_accepted():
    assert np.array_equal(fpp.box_iou(A.tolist(), B.tolist()), fpp.box_iou(A, B))


@pytest.mark.parametrize(
    "a,b",
    [
        (np.zeros((3, 8)), np.zeros((2, 8))),
        (np.zeros((3, 4)), np.zeros((2, 4, 2))),
        (np.zeros((3, 5)), np.zeros((3, 5))),
        (np.zeros(4), np.zeros((1, 4))),
        (np.zeros((2, 3, 2)), np.zeros((2, 3, 2))),
    ],
)
def test_wrong_shapes_raise(a, b):
    with pytest.raises(ValueError, match="shape"):
        fpp.box_iou(a, b)


def test_flat_obb_message_mentions_reshape():
    with pytest.raises(ValueError, match=r"reshape\(-1, 4, 2\)"):
        fpp.box_iou(np.zeros((3, 8)), np.zeros((2, 8)))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_raises(bad):
    a = A.copy()
    a[1, 2] = bad
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.box_iou(a, B)
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.box_iou(B, a)


@pytest.mark.parametrize("bad", [np.array([[True, False, True, True]]), np.zeros((1, 4), complex), np.array([["a"] * 4]), np.zeros((1, 4), object)])
def test_wrong_kinds_raise_type_error(bad):
    with pytest.raises(TypeError):
        fpp.box_iou(bad, B)


def test_integers_beyond_2_pow_53_raise():
    big = np.array([[0, 0, 2**53 + 1, 5]], np.int64)
    with pytest.raises(ValueError, match="2\\*\\*53"):
        fpp.box_iou(big, B.astype(np.int64))
    ok = np.array([[0, 0, 2**53, 5]], np.int64)
    assert fpp.box_iou(ok, ok)[0, 0] == 1.0


@pytest.mark.parametrize("n,m", [(0, 3), (3, 0), (0, 0)])
def test_empty_inputs(n, m):
    a = np.zeros((n, 4), np.float32)
    b = np.zeros((m, 4), np.float32)
    got = fpp.box_iou(a, b)
    assert got.shape == (n, m) and got.dtype == np.float32
    o = fpp.box_iou(np.zeros((n, 4, 2)), np.zeros((m, 4, 2)))
    assert o.shape == (n, m) and o.dtype == np.float64


def test_metric_is_validated():
    with pytest.raises(ValueError, match="metric"):
        fpp.box_iou(A, B, metric="giou")
    with pytest.raises(TypeError):
        fpp.box_iou(A, B, metric=1)


def test_out_is_filled_and_returned():
    out = np.full((3, 2), 7, np.float32)
    got = fpp.box_iou(A, B, out=out)
    assert got is out and np.array_equal(out, fpp.box_iou(A, B))
    oo = np.full((2, 2), 7, np.float64)
    a = np.stack([square(0, 0), square(10, 10)])
    assert fpp.box_iou(a, a, out=oo) is oo and oo[0, 0] == 1.0


@pytest.mark.parametrize(
    "out",
    [
        np.zeros((2, 3), np.float32),  # wrong shape
        np.zeros((3, 2), np.float64),  # wrong dtype
        np.zeros((2, 3), np.float32).T,  # not C-contiguous
        np.zeros((6, 2), np.float32)[::2],  # not contiguous
    ],
)
def test_bad_out_raises(out):
    with pytest.raises(ValueError, match="out"):
        fpp.box_iou(A, B, out=out)


def test_out_must_not_overlap_the_inputs():
    buf = np.zeros((6, 4), np.float32)
    a = buf[:3]
    a[:] = A
    with pytest.raises(ValueError, match="out"):
        fpp.box_iou(a, B, out=buf.reshape(-1)[: 3 * 2].reshape(3, 2))


def test_out_must_be_an_array():
    with pytest.raises(TypeError, match="out"):
        fpp.box_iou(A, B, out=[[0.0, 0.0]] * 3)


def test_arguments_after_the_boxes_are_keyword_only():
    with pytest.raises(TypeError):
        fpp.box_iou(A, B, "iou")  # type: ignore[misc]
