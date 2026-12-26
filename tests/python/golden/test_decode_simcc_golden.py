"""decode_simcc against rtmlib 0.0.16 (RTMPose.postprocess and RTMPose3d.postprocess per box, bit-exact)."""

import numpy as np
import pytest

import fastpipo as fpp
import rtmlib_reference
from test_top_down_crop_golden import make_boxes

pytest.importorskip("cv2")

SIZES = [(256, 192), (384, 288)]


def synthetic(n, k, in_hw, dtype, seed, occluded=0.1):
    """Gaussian blobs plus noise on Wx = 2 * in_w, Wy = 2 * in_h; some rows with no positive maximum."""
    rng = np.random.default_rng(seed)
    wx, wy = in_hw[1] * 2, in_hw[0] * 2

    def axis(width):
        centers = rng.uniform(0, width, (n, k, 1))
        grid = np.arange(width)[None, None, :]
        sigma = rng.uniform(2, 12, (n, k, 1))
        out = np.exp(-0.5 * ((grid - centers) / sigma) ** 2) * rng.uniform(0.2, 1.0, (n, k, 1))
        out += rng.normal(0, 0.01, out.shape)
        return out

    x, y = axis(wx), axis(wy)
    dead = rng.random((n, k)) < occluded
    x[dead] = -np.abs(x[dead])  # all-nonpositive rows: locs become -1
    y[dead] = -np.abs(y[dead])
    return x.astype(dtype), y.astype(dtype)


def reference(rt, x, y, meta, in_hw):
    tool = rtmlib_reference.tool(rt.rtmpose.RTMPose, (in_hw[1], in_hw[0]))
    ks, ss = [], []
    for i in range(x.shape[0]):
        k, s = tool.postprocess((x[i : i + 1], y[i : i + 1]), meta.centers[i], meta.scales[i])
        ks.append(k)
        ss.append(s)
    return np.concatenate(ks), np.concatenate(ss)


@pytest.mark.parametrize("in_hw", SIZES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("k", [17, 133])
def test_simcc_bit_exact(in_hw, dtype, k):
    rt = rtmlib_reference.load()
    boxes = make_boxes("inside", n=12)
    for variant in (boxes.astype(np.float32), boxes):
        meta = fpp.TopDownMeta.from_boxes(variant, input_size=in_hw, rule="rtmlib")
        x, y = synthetic(len(boxes), k, in_hw, dtype, seed=k)
        got = fpp.decode_simcc(x, y, meta)
        ref_k, ref_s = reference(rt, x, y, meta, in_hw)
        assert got.keypoints.dtype == ref_k.dtype and got.scores.dtype == ref_s.dtype
        np.testing.assert_array_equal(got.keypoints, ref_k)
        np.testing.assert_array_equal(got.scores, ref_s)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_simcc_nonpositive_rows(dtype):
    """Rows whose maxima are all <= 0: location -1 goes through the rtmlib expression, the score is unchanged."""
    rt = rtmlib_reference.load()
    in_hw = (256, 192)
    meta = fpp.TopDownMeta.from_boxes(make_boxes("inside", n=3), input_size=in_hw, rule="rtmlib")
    x = -np.random.default_rng(1).random((3, 5, 384)).astype(dtype)
    y = -np.random.default_rng(2).random((3, 5, 512)).astype(dtype)
    x[:, 1] = 0  # exactly zero: vals == 0 also gives -1
    y[:, 1] = 0
    x[:, 2, 7] = 0.5  # one positive axis, one negative: the mean can be either sign
    got = fpp.decode_simcc(x, y, meta)
    ref_k, ref_s = reference(rt, x, y, meta, in_hw)
    np.testing.assert_array_equal(got.keypoints, ref_k)
    np.testing.assert_array_equal(got.scores, ref_s)
    assert (got.scores <= 0).any()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("in_hw, k, z_range", [((384, 288), 133, None), ((256, 192), 17, 1.5)])
def test_simcc_3d_bit_exact(in_hw, k, z_range, dtype):
    rt = rtmlib_reference.load()
    tool = rtmlib_reference.tool(rt.rtmpose3d.RTMPose3d, (in_hw[1], in_hw[0]))
    tool.z_range = 2.1744869 if z_range is None else z_range  # RTMPose3d.__init__
    options = {} if z_range is None else {"z_range": z_range}
    boxes = make_boxes("inside", n=12)
    for variant in (boxes.astype(np.float32), boxes):
        meta = fpp.TopDownMeta.from_boxes(variant, input_size=in_hw, rule="rtmlib")
        x, y = synthetic(len(boxes), k, in_hw, dtype, seed=k)
        z, _ = synthetic(len(boxes), k, in_hw, dtype, seed=k + 1)
        x[0, 0] = 0  # a score of exactly 0
        got = fpp.decode_simcc_3d(x, y, z, meta, **options)
        rows = [tool.postprocess((x[i : i + 1], y[i : i + 1], z[i : i + 1]), meta.centers[i], meta.scales[i])
                for i in range(len(boxes))]
        want = [np.concatenate(part) for part in zip(*rows)]
        for name, a, b in zip(("keypoints_3d", "scores", "keypoints_simcc", "keypoints"),
                              (got.keypoints_3d, got.scores, got.keypoints_simcc, got.keypoints), want):
            assert a.dtype == b.dtype, name
            np.testing.assert_array_equal(a, b, err_msg=name)
