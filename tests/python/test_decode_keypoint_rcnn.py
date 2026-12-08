"""fpp.decode_keypoint_rcnn without a reference library (the torchvision comparison is in golden/)."""

import numpy as np
import pytest

import fastpipo as fpp

H = W = 56


def det(boxes, index=None):
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    n = len(boxes)
    return fpp.DetectionResult(
        boxes=boxes, scores=np.linspace(0.9, 0.5, n).astype(np.float32), class_ids=np.ones(n, np.int64),
        index=np.arange(n, dtype=np.int64) if index is None else index,
    )


def peak_maps(n, nk, peaks, seed=0):
    """(n, nk, H, W) logits with a smooth peak at `peaks[i][k] = (y, x)`."""
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.zeros((n, nk, H, W), np.float32)
    for i in range(n):
        for k in range(nk):
            y0, x0 = peaks[i][k]
            out[i, k] = 5 * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / 8.0)
    return out


def test_keypoint_positions_and_scores_follow_the_roi():
    boxes = [[10, 20, 30, 60]]  # 20 x 40 pixels
    peaks = [[(14, 28), (42, 7)]]
    (r,) = fpp.decode_keypoint_rcnn(peak_maps(1, 2, peaks), [det(boxes)], [(100, 100)])
    assert r.keypoints.shape == (1, 2, 3) and r.keypoints.dtype == np.float32
    assert r.keypoint_scores.shape == (1, 2) and r.keypoint_scores.dtype == np.float32
    for k, (y0, x0) in enumerate(peaks[0]):
        assert r.keypoints[0, k, 0] == pytest.approx(10 + (x0 + 0.5) * 20 / W, abs=0.6)
        assert r.keypoints[0, k, 1] == pytest.approx(20 + (y0 + 0.5) * 40 / H, abs=0.8)
    assert np.all(r.keypoints[..., 2] == 1)
    assert np.all(r.keypoint_scores > 4.5)
    assert np.array_equal(r.boxes, det(boxes).boxes) and np.array_equal(r.index, [0])
    assert r.extra is None


def test_batch_split_and_an_image_without_detections():
    maps = peak_maps(3, 1, [[(10, 10)], [(20, 20)], [(30, 30)]])
    a, b, c = det([[0, 0, 56, 56], [10, 10, 66, 66]]), det(np.zeros((0, 4))), det([[5, 5, 40, 40]])
    out = fpp.decode_keypoint_rcnn(maps, [a, b, c], [(80, 80)] * 3)
    assert [len(r.boxes) for r in out] == [2, 0, 1]
    assert out[0].keypoints.shape == (2, 1, 3) and out[1].keypoints.shape == (0, 1, 3)
    assert out[1].keypoint_scores.shape == (0, 1)
    assert out[2].keypoints.shape == (1, 1, 3)


def test_heatmaps_tiny_roi():
    # width and height are clamped to at least 1 before the ceil, so a sub-pixel or inverted box gets a 1 x 1 map
    maps = peak_maps(3, 2, [[(5, 5), (9, 9)]] * 3)
    boxes = [[10.0, 10.0, 10.3, 10.2], [20.0, 20.0, 15.0, 12.0], [30.0, 30.0, 30.0, 30.0]]
    (r,) = fpp.decode_keypoint_rcnn(maps, [det(boxes)], [(64, 64)])
    for i, (x1, y1) in enumerate([(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]):
        assert np.all(r.keypoints[i, :, 0] == np.float32(0.5) + np.float32(x1))
        assert np.all(r.keypoints[i, :, 1] == np.float32(0.5) + np.float32(y1))
    assert np.all(np.isfinite(r.keypoint_scores))


def test_original_sizes_and_meta_map_boxes_and_keypoints():
    boxes = [[10, 20, 30, 60], [100, 40, 140, 90]]
    maps = peak_maps(2, 3, [[(14, 28), (42, 7), (30, 30)]] * 2)
    base = fpp.decode_keypoint_rcnn(maps, [det(boxes)], [(200, 300)])[0]
    (r,) = fpp.decode_keypoint_rcnn(maps, [det(boxes)], [(200, 300)], original_sizes=[(400, 450)])
    rh, rw = np.float32(400) / np.float32(200), np.float32(450) / np.float32(300)
    assert np.array_equal(r.keypoints[..., 0], base.keypoints[..., 0] * rw)
    assert np.array_equal(r.keypoints[..., 1], base.keypoints[..., 1] * rh)
    assert np.array_equal(r.keypoints[..., 2], base.keypoints[..., 2])
    assert np.array_equal(r.boxes[:, [0, 2]], base.boxes[:, [0, 2]] * rw)
    assert np.array_equal(r.keypoint_scores, base.keypoint_scores)
    meta = fpp.ImageMeta(
        orig_shape=(480, 640), resized_shape=(320, 640), scale=(1.0, 2 / 3), crop=(0, 0), pad=(0, 160, 0, 160),
        batch_pad=(0, 0), output_shape=(640, 640),
    )
    (m,) = fpp.decode_keypoint_rcnn(maps, [det(boxes)], [(640, 640)], meta=meta)
    raw = fpp.decode_keypoint_rcnn(maps, [det(boxes)], [(640, 640)])[0]
    assert np.array_equal(m.keypoints, meta.points_to_original(raw.keypoints, clip=True))
    assert np.array_equal(m.boxes, meta.to_original(raw.boxes, clip=True))
    with pytest.raises(ValueError, match="original_sizes"):
        fpp.decode_keypoint_rcnn(maps, [det(boxes)], [(640, 640)], original_sizes=[(480, 640)], meta=meta)


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        (dict(keypoint_logits=np.zeros((2, 3, 56))), ValueError),  # not 4-D
        (dict(keypoint_logits=np.zeros((3, 2, 8, 8))), ValueError),  # rows != detections
        (dict(keypoint_logits=np.zeros((2, 0, 8, 8))), ValueError),  # no keypoints
        (dict(keypoint_logits=np.zeros((2, 2, 0, 8))), ValueError),
        (dict(keypoint_logits=np.full((2, 2, 8, 8), np.nan)), ValueError),
        (dict(image_sizes=[(10, 10), (10, 10)]), ValueError),  # length
        (dict(image_sizes=[(10, 0)]), ValueError),
        (dict(detections=[det(np.zeros((2, 4)))] * 2), ValueError),  # detections vs image_sizes length
        (dict(detections=["boxes"]), TypeError),
        (dict(detections=[fpp.DetectionResult(boxes=np.zeros((2, 5), np.float32), scores=np.zeros(2, np.float32),
                                                class_ids=np.zeros(2, np.int64), index=np.zeros(2, np.int64))]), ValueError),
        (dict(original_sizes=[(10, 10)], meta=fpp.BatchMeta([])), ValueError),
    ],
)
def test_validation(kwargs, exc):
    args = dict(keypoint_logits=np.zeros((2, 2, 8, 8), np.float32), detections=[det([[0, 0, 5, 5], [1, 1, 6, 6]])],
                image_sizes=[(10, 10)])
    args.update(kwargs)
    with pytest.raises(exc):
        fpp.decode_keypoint_rcnn(**args)


def test_input_policy_and_empty():
    maps = peak_maps(1, 2, [[(4, 4), (8, 8)]]).astype(np.float64)
    (r,) = fpp.decode_keypoint_rcnn(maps, [det([[0, 0, 56, 56]])], [(56, 56)])
    ref = fpp.decode_keypoint_rcnn(maps.astype(np.float32), [det([[0, 0, 56, 56]])], [(56, 56)])[0]
    assert np.array_equal(r.keypoints, ref.keypoints)
    nc = np.asfortranarray(maps.astype(np.float32))
    assert np.array_equal(fpp.decode_keypoint_rcnn(nc, [det([[0, 0, 56, 56]])], [(56, 56)])[0].keypoints, ref.keypoints)
    out = fpp.decode_keypoint_rcnn(np.zeros((0, 2, 8, 8), np.float32), [det(np.zeros((0, 4)))], [(10, 10)])
    assert out[0].keypoints.shape == (0, 2, 3)


def test_non_finite_boxes_raise_a_value_error():
    maps = peak_maps(2, 1, [[(5, 5)], [(6, 6)]])
    for bad in (np.nan, np.inf, -np.inf):
        boxes = [[0, 0, 10, 10], [0, 0, bad, 10]]
        with pytest.raises(ValueError, match="NaN or inf"):
            fpp.decode_keypoint_rcnn(maps, [det(boxes)], [(64, 64)])


def test_a_huge_roi_raises_before_allocating():
    maps = peak_maps(1, 1, [[(5, 5)]])
    for box in ([0, 0, 5e7, 1], [0, 0, 1e9, 1e9], [0, 0, 1e30, 1]):
        with pytest.raises(ValueError, match="upsampled ROI"):
            fpp.decode_keypoint_rcnn(maps, [det([box])], [(64, 64)])
    # one 400 x 400 ROI is fine
    (r,) = fpp.decode_keypoint_rcnn(maps, [det([[0, 0, 400, 400]])], [(500, 500)])
    assert np.all(np.isfinite(r.keypoints))
