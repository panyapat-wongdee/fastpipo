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


def test_3d_hand_checked(meta):
    x, y, z = np.zeros((2, 1, 384), np.float32), np.zeros((2, 1, 512), np.float32), np.zeros((2, 1, 512), np.float32)
    x[:, 0, 100], y[:, 0, 200], z[:, 0, 384] = 0.8, 0.6, 9.0
    r = fpp.decode_simcc_3d(x, y, z, meta, z_range=2.0)
    assert isinstance(r, fpp.Pose3DResult) and isinstance(r, fpp.PoseResult)
    np.testing.assert_array_equal(r.keypoints, fpp.decode_simcc(x, y, meta).keypoints)
    np.testing.assert_allclose(r.scores, 0.6)  # the lower of the two maxima; z does not count
    np.testing.assert_array_equal(r.keypoints_simcc[0, 0], [50, 100, 192])
    np.testing.assert_array_equal(r.keypoints_3d[0, 0], [50, 100, 1.0])  # (192 / (256 / 2) - 1) * 2
    assert r.keypoints_with_scores().shape == (2, 1, 3)


def test_3d_validation(meta):
    x, y = blobs()
    with pytest.raises(ValueError, match="simcc_z"):
        fpp.decode_simcc_3d(x, y, y[:, :2], meta)
    with pytest.raises(ValueError, match="same dtype"):
        fpp.decode_simcc_3d(x, y, y.astype(np.float64), meta)
    with pytest.raises(ValueError, match="simcc_z contains NaN or inf"):
        fpp.decode_simcc_3d(x, y, np.full_like(y, np.inf), meta)
    for bad in (0, -1.0, np.nan):
        with pytest.raises(ValueError, match="z_range"):
            fpp.decode_simcc_3d(x, y, y, meta, z_range=bad)
    empty = fpp.TopDownMeta.from_boxes(np.zeros((0, 4), np.float32), input_size=IN_HW, rule="rtmlib")
    r = fpp.decode_simcc_3d(x[:0], y[:0], y[:0], empty)
    assert r.keypoints.shape == (0, 3, 2) and r.keypoints_3d.shape == r.keypoints_simcc.shape == (0, 3, 3)
