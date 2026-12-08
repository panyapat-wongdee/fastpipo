"""Native cases for decode_simcc and PoseResult (no reference library; cv2 builds the rtmlib matrices)."""

import numpy as np
import pytest

import fastpipo as fpp

pytest.importorskip("cv2")

BOXES = np.array([[50.0, 40.0, 150.0, 200.0], [10.0, 10.0, 60.0, 30.0]], dtype=np.float32)
IN_HW = (256, 192)


@pytest.fixture(scope="module")
def meta():
    return fpp.TopDownMeta.from_boxes(BOXES, input_size=IN_HW, rule="rtmlib")


def blobs(n=2, k=3, dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, k, 384)).astype(dtype)
    y = rng.random((n, k, 512)).astype(dtype)
    return x, y


def test_hand_checked_decode(meta):
    x = np.zeros((2, 1, 384), np.float32)
    y = np.zeros((2, 1, 512), np.float32)
    x[0, 0, 100] = 0.8
    y[0, 0, 200] = 0.6
    x[1, 0, 0] = 0.5  # row 1: occluded joint, all maxima 0 -> location -1, score 0
    r = fpp.decode_simcc(x, y, meta)
    assert isinstance(r, fpp.PoseResult)
    assert r.keypoints.shape == (2, 1, 2) and r.scores.shape == (2, 1)
    assert r.scores.dtype == np.float32
    np.testing.assert_allclose(r.scores[0], [0.7], rtol=1e-6)
    cx, cy = meta.centers[0]
    sx, sy = meta.scales[0]
    want = np.array([100 / 2 / 192 * sx + cx - sx / 2, 200 / 2 / 256 * sy + cy - sy / 2])
    np.testing.assert_allclose(r.keypoints[0, 0], want, rtol=1e-12)
    assert r.keypoints.dtype == np.float64


def test_split_ratio_and_dtypes(meta):
    x, y = blobs(dtype=np.float64)
    r = fpp.decode_simcc(x, y, meta, split_ratio=1.0)
    assert r.scores.dtype == np.float64 and r.keypoints.dtype == np.float64
    r2 = fpp.decode_simcc(x, y, meta, split_ratio=2.0)
    assert not np.array_equal(r.keypoints, r2.keypoints)
    xi, yi = blobs()
    assert fpp.decode_simcc(xi.astype(np.float16), yi.astype(np.float16), meta).scores.dtype == np.float32


def test_validation(meta):
    x, y = blobs()
    with pytest.raises(ValueError):
        fpp.decode_simcc(x[:, :2], y, meta)  # K differs
    with pytest.raises(ValueError):
        fpp.decode_simcc(x[:1], y[:1], meta)  # N differs from the meta
    with pytest.raises(ValueError):
        fpp.decode_simcc(x.reshape(2, 3, 384, 1), y, meta)
    with pytest.raises(ValueError):
        fpp.decode_simcc(x, y.astype(np.float64), meta)  # mixed dtypes
    bad = x.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fpp.decode_simcc(bad, y, meta)
    bad[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        fpp.decode_simcc(bad, y, meta)
    tv = fpp.TopDownMeta.from_boxes(BOXES, input_size=IN_HW, rule="transformers")
    with pytest.raises(ValueError, match="rtmlib"):
        fpp.decode_simcc(x, y, tv)
    for bad_ratio in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fpp.decode_simcc(x, y, meta, split_ratio=bad_ratio)
    with pytest.raises(TypeError):
        fpp.decode_simcc(x, y, meta, split_ratio=True)
    with pytest.raises(TypeError):
        fpp.decode_simcc(x, y, "meta")
    with pytest.raises(TypeError):
        fpp.decode_simcc(x.astype(bool), y, meta)
    with pytest.raises(ValueError):
        fpp.decode_simcc(np.zeros((2, 0, 384), np.float32), np.zeros((2, 0, 512), np.float32), meta)
    with pytest.raises(ValueError):
        fpp.decode_simcc(np.zeros((2, 3, 0), np.float32), y, meta)


def test_empty(meta):
    empty = fpp.TopDownMeta.from_boxes([], input_size=IN_HW, rule="rtmlib")
    for x, y in ((np.zeros((0, 17, 384), np.float32), np.zeros((0, 17, 512), np.float32)), ([], [])):
        r = fpp.decode_simcc(x, y, empty)
        assert r.keypoints.shape[0] == 0 and r.scores.shape[0] == 0
    r = fpp.decode_simcc(np.zeros((0, 17, 384), np.float32), np.zeros((0, 17, 512), np.float32), empty)
    assert r.keypoints.shape == (0, 17, 2) and r.scores.shape == (0, 17)


def test_inputs_unchanged_and_non_contiguous(meta):
    x, y = blobs()
    x0, y0 = x.copy(), y.copy()
    a = fpp.decode_simcc(x, y, meta)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(y, y0)
    xf, yf = np.asfortranarray(x), np.asfortranarray(y)
    b = fpp.decode_simcc(xf, yf, meta)
    np.testing.assert_array_equal(a.keypoints, b.keypoints)
    np.testing.assert_array_equal(a.scores, b.scores)


def test_keypoints_with_scores_layout(meta):
    x, y = blobs()
    r = fpp.decode_simcc(x, y, meta)
    kws = r.keypoints_with_scores()
    assert kws.shape == (2, 3, 3) and kws.dtype == r.keypoints.dtype
    np.testing.assert_array_equal(kws[..., :2], r.keypoints)
    np.testing.assert_array_equal(kws[..., 2], r.scores)


def test_pose_result_is_identity_compared():
    a = fpp.PoseResult(np.zeros((1, 2, 2)), np.zeros((1, 2)))
    b = fpp.PoseResult(np.zeros((1, 2, 2)), np.zeros((1, 2)))
    assert a != b and a == a
