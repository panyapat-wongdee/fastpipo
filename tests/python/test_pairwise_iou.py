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


def test_two_empty_lists_are_an_empty_hbb_matrix():
    got = fpp.box_iou([], [])
    assert got.shape == (0, 0) and got.dtype == np.float32
    assert fpp.box_iou([], B).shape == (0, 2) and fpp.box_iou(A, []).shape == (3, 0)


def test_integers_beyond_2_pow_53_only_matter_when_supervision_is_exact():
    big = np.array([[0, 0, 2**60, 2**60]], np.int64)
    floats = np.array([[0.0, 0.0, 2.0**59, 2.0**59]])
    # HBB: supervision uses its exact path only when both inputs are integers; with a float input it casts
    assert fpp.box_iou(big, floats)[0, 0] == np.float32(0.25)
    with pytest.raises(ValueError, match="2\\*\\*53"):
        fpp.box_iou(big, big)
    # OBB: supervision subtracts integer corners exactly, which float64 cannot reproduce
    corners = np.array([[[0, 0], [2**60, 0], [2**60, 2**60], [0, 2**60]]], np.int64)
    with pytest.raises(ValueError, match="2\\*\\*53"):
        fpp.box_iou(corners, corners.astype(np.float64))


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


# ---- fpp.mask_iou ----


def _dense(seed=0, n=5, h=30, w=40):
    rng = np.random.default_rng(seed)
    m = np.zeros((n, h, w), bool)
    for i in range(n):
        y, x = rng.integers(0, 12), rng.integers(0, 15)
        m[i, y : y + rng.integers(6, 18), x : x + rng.integers(6, 24)] = rng.random() > 0.2
    m[1] &= rng.random((h, w)) > 0.3
    return m


def test_mask_iou_hand_values():
    a = np.zeros((2, 4, 4), bool)
    a[0, :2, :2] = True  # 4 px
    b = np.zeros((2, 4, 4), bool)
    b[0, :3, :3] = True  # 9 px
    got = fpp.mask_iou(a, b)
    assert got.shape == (2, 2) and got.dtype == np.float64
    assert got[0, 0] == pytest.approx(4 / 9)  # float32 quotient widened
    assert got[0, 0] == float(np.float32(4) / np.float32(9))
    assert fpp.mask_iou(a, b, metric="ios")[0, 0] == 1.0
    assert (got[1] == 0).all() and (got[:, 1] == 0).all()  # empty masks overlap nothing


@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_dense_and_crop_masks_give_the_same_matrix(metric):
    a, b = _dense(1, 6), _dense(2, 4)
    ca, cb = fpp.CropMasks.from_dense(a), fpp.CropMasks.from_dense(b)
    ref = fpp.mask_iou(a, b, metric=metric)
    for x, y in ((ca, cb), (ca, b), (a, cb)):
        assert np.array_equal(fpp.mask_iou(x, y, metric=metric), ref)
    assert (ref > 0).sum() > 5
    assert np.array_equal(fpp.mask_iou(a, a, metric=metric), fpp.mask_iou(ca, ca, metric=metric))
    nonempty = a.reshape(len(a), -1).any(axis=1)
    assert np.array_equal(np.diag(fpp.mask_iou(a, a)), nonempty.astype(np.float64))  # 0 / 0 is 0


def test_mask_iou_image_shapes_must_match():
    with pytest.raises(ValueError, match="image shape"):
        fpp.mask_iou(_dense(h=30, w=40), _dense(h=30, w=41))
    with pytest.raises(ValueError, match="image shape"):
        fpp.mask_iou(fpp.CropMasks.from_dense(_dense()), _dense(h=31, w=40))


def test_mask_iou_input_validation():
    with pytest.raises(ValueError, match="bool"):
        fpp.mask_iou(_dense().astype(np.uint8) * 255, _dense())
    with pytest.raises(ValueError, match=r"\(N, H, W\)"):
        fpp.mask_iou(np.zeros((4, 4), bool), _dense())
    with pytest.raises(ValueError, match="metric"):
        fpp.mask_iou(_dense(), _dense(), metric="giou")


def test_mask_iou_empty_sets():
    a, none = _dense(), np.zeros((0, 30, 40), bool)
    for x, y, shape in ((a, none, (5, 0)), (none, a, (0, 5)), (none, none, (0, 0))):
        got = fpp.mask_iou(x, y)
        assert got.shape == shape and got.dtype == np.float64
    assert fpp.mask_iou(fpp.CropMasks.from_dense(none), a).shape == (0, 5)


def test_mask_iou_out_rules():
    a, b = _dense(1, 5), _dense(2, 3)
    out = np.full((5, 3), 9.0)
    assert fpp.mask_iou(a, b, out=out) is out and np.array_equal(out, fpp.mask_iou(a, b))
    for bad in (np.zeros((3, 5)), np.zeros((5, 3), np.float32), np.zeros((3, 5)).T, np.zeros((10, 3))[::2]):
        with pytest.raises(ValueError, match="out"):
            fpp.mask_iou(a, b, out=bad)
    with pytest.raises(TypeError, match="out"):
        fpp.mask_iou(a, b, out=[[0.0] * 3] * 5)


def test_mask_iou_out_must_not_share_memory_with_crop_arrays():
    crops = fpp.CropMasks.from_dense(_dense(1, 3))
    assert crops.indptr.shape == (4,)
    out = crops.indptr.view(np.float64)[:3].reshape(3, 1)  # overlaps the int64 indptr buffer
    other = fpp.CropMasks.from_dense(_dense(2, 2))
    with pytest.raises(ValueError, match="out"):
        fpp.mask_iou(crops, other, out=out)


def test_mask_iou_union_is_exact_above_the_float32_sum():
    # 4096 x 4096 pixels still count in float32. Areas 12,000,001 and 8,000,000 sum to an odd number above 2**24, which
    # float32 rounds; supervision 0.33 subtracts first (a + (b - inter)), so the union is the exact 16,000,001.
    flat = np.zeros((2, 4096 * 4096), bool)
    flat[0, :12000001] = True
    flat[1, 8000001:16000001] = True
    masks = flat.reshape(2, 4096, 4096)
    got = fpp.mask_iou(masks, masks)
    assert got[0, 1] == float(np.float32(4000000) / np.float32(16000001))
    assert got[0, 1] == got[1, 0]
