"""Native cases for decode_rtmo (no reference library)."""

import numpy as np
import pytest

import fastpipo as fpp


def outputs(n=6, k=17, b=1, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 500, (b, n, 2))
    wh = rng.uniform(20, 120, (b, n, 2))
    det = np.concatenate([xy, xy + wh, rng.uniform(0, 1, (b, n, 1))], axis=2).astype(np.float32)
    pose = np.concatenate([rng.uniform(0, 500, (b, n, k, 2)), rng.uniform(0, 1, (b, n, k, 1))], axis=3).astype(np.float32)
    return det, pose


def test_hand_checked_nms_and_score_filter():
    det = np.array([[[10, 10, 50, 50, 0.9], [12, 12, 52, 52, 0.8], [200, 200, 240, 240, 0.75], [300, 300, 340, 340, 0.5]]], np.float32)
    pose = np.zeros((1, 4, 2, 3), np.float32)
    pose[0, :, 0, 0] = [1, 2, 3, 4]
    pose[0, :, 1, 2] = [0.1, 0.2, 0.3, 0.4]
    (r,) = fpp.decode_rtmo(det, pose)
    assert r.index.tolist() == [0, 2]  # row 1 overlaps row 0; row 3 is below 0.7
    assert r.boxes.dtype == np.float32 and r.boxes.shape == (2, 4)
    assert r.scores.tolist() == pytest.approx([0.9, 0.75])
    assert r.class_ids.tolist() == [0, 0] and r.class_ids.dtype == np.int64
    assert r.keypoints.shape == (2, 2, 2) and r.keypoints.dtype == np.float32
    assert r.keypoint_scores.shape == (2, 2) and r.keypoint_scores.dtype == np.float32
    assert r.keypoints[:, 0, 0].tolist() == [1, 3]
    assert r.keypoint_scores[:, 1].tolist() == pytest.approx([0.1, 0.3])


def test_ratio_divides_boxes_and_keypoints():
    det, pose = outputs()
    det[..., 4] = 0.99
    (a,) = fpp.decode_rtmo(det, pose, threshold=1.0, score_threshold=0.5)
    (b,) = fpp.decode_rtmo(det, pose, threshold=1.0, score_threshold=0.5, ratio=0.5)
    np.testing.assert_array_equal(b.boxes, a.boxes / np.float32(0.5))
    np.testing.assert_array_equal(b.keypoints, a.keypoints / np.float32(0.5))
    np.testing.assert_array_equal(b.keypoint_scores, a.keypoint_scores)
    assert sorted(a.index.tolist()) == list(range(6))


def test_batch_with_one_ratio_per_row():
    det, pose = outputs(b=2)
    det[..., 4] = 0.99
    r = fpp.decode_rtmo(det, pose, threshold=1.0, ratio=[1.0, 2.0])
    assert len(r) == 2
    (one,) = fpp.decode_rtmo(det[1:], pose[1:], threshold=1.0, ratio=2.0)
    np.testing.assert_array_equal(r[1].boxes, one.boxes)


def test_rtmo_empty_and_ties():
    det, pose = outputs()
    det[..., 4] = 0.1
    (r,) = fpp.decode_rtmo(det, pose)
    assert r.boxes.shape == (0, 4) and r.boxes.dtype == np.float32
    assert r.scores.shape == (0,) and r.class_ids.shape == (0,) and r.index.shape == (0,)
    assert r.keypoints.shape == (0, 17, 2) and r.keypoint_scores.shape == (0, 17)
    # identical boxes with tied scores: the stable reversed order visits the highest index first
    det = np.tile(np.array([10, 10, 50, 50, 0.9], np.float32), (4, 1))[None]
    pose = np.zeros((1, 4, 3, 3), np.float32)
    (r,) = fpp.decode_rtmo(det, pose)
    assert r.index.tolist() == [3]
    empty = fpp.decode_rtmo(np.zeros((1, 0, 5), np.float32), np.zeros((1, 0, 17, 3), np.float32))
    assert empty[0].boxes.shape == (0, 4) and empty[0].keypoints.shape == (0, 17, 2)


def test_validation():
    det, pose = outputs()
    with pytest.raises(ValueError):
        fpp.decode_rtmo(det[0], pose)
    with pytest.raises(ValueError):
        fpp.decode_rtmo(det, pose[0])
    with pytest.raises(ValueError):
        fpp.decode_rtmo(det[:, :, :4], pose)
    with pytest.raises(ValueError):
        fpp.decode_rtmo(det, pose[:, :, :, :2])
    with pytest.raises(ValueError):
        fpp.decode_rtmo(det, pose[:, :3])  # N differs
    with pytest.raises(ValueError):
        fpp.decode_rtmo(np.concatenate([det, det]), pose)  # B differs
    for bad in (np.nan, np.inf):
        d = det.copy()
        d[0, 0, 0] = bad
        with pytest.raises(ValueError):
            fpp.decode_rtmo(d, pose)
        p = pose.copy()
        p[0, 0, 0, 0] = bad
        with pytest.raises(ValueError):
            fpp.decode_rtmo(det, p)
    for r in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fpp.decode_rtmo(det, pose, ratio=r)
    with pytest.raises(ValueError):
        fpp.decode_rtmo(det, pose, ratio=[1.0, 2.0])  # B = 1
    with pytest.raises(TypeError):
        fpp.decode_rtmo(det, pose, ratio=True)
    with pytest.raises(TypeError):
        fpp.decode_rtmo(det.astype(bool), pose)
    with pytest.raises(ValueError):
        fpp.decode_rtmo(det, pose, threshold=float("nan"))
    with pytest.raises(TypeError):
        fpp.decode_rtmo(det, pose, score_threshold="x")


def test_ratio_and_meta_together_raise_type_error():
    det, pose = outputs()
    pre = fpp.Preprocessor(resize=fpp.Letterbox(640, center=False), normalize="none", input_order="bgr", output_order="bgr", dtype="float32")
    _, meta = pre([np.zeros((480, 640, 3), np.uint8)])
    with pytest.raises(TypeError, match="ratio"):
        fpp.decode_rtmo(det, pose, ratio=1.0, meta=meta)


def test_meta_maps_like_to_original_and_points_to_original():
    pytest.importorskip("cv2")  # the 333 x 500 image is resized
    det, pose = outputs(n=4)
    det[..., 4] = 0.99
    pre = fpp.Preprocessor(resize=fpp.Letterbox(640, center=False, rounding="floor", pad_value=114), normalize="none", input_order="bgr", output_order="bgr", dtype="float32")
    _, meta = pre([np.zeros((333, 500, 3), np.uint8)])
    (r,) = fpp.decode_rtmo(det, pose, threshold=1.0, meta=meta)
    (plain,) = fpp.decode_rtmo(det, pose, threshold=1.0)
    m = meta[0]
    np.testing.assert_array_equal(r.boxes, m.to_original(plain.boxes, clip=True).astype(np.float32))
    np.testing.assert_array_equal(r.keypoints, m.points_to_original(plain.keypoints, clip=True))
    (single,) = fpp.decode_rtmo(det, pose, threshold=1.0, meta=m)  # an ImageMeta works for B = 1
    np.testing.assert_array_equal(single.boxes, r.boxes)
    with pytest.raises(TypeError):
        fpp.decode_rtmo(det, pose, meta="meta")


def test_inputs_unchanged_and_non_contiguous():
    det, pose = outputs()
    det0, pose0 = det.copy(), pose.copy()
    a = fpp.decode_rtmo(det, pose, ratio=0.5)
    np.testing.assert_array_equal(det, det0)  # rtmlib divides det_outputs in place; FastPiPo does not
    np.testing.assert_array_equal(pose, pose0)
    b = fpp.decode_rtmo(np.asfortranarray(det), np.asfortranarray(pose), ratio=0.5)
    np.testing.assert_array_equal(a[0].boxes, b[0].boxes)


def test_float64_outputs_are_decoded():
    det, pose = outputs()
    (a,) = fpp.decode_rtmo(det.astype(np.float64), pose.astype(np.float64))
    assert a.boxes.dtype == np.float32 and a.keypoints.dtype == np.float32


def test_zero_dimensional_ratio_is_accepted():
    det, pose = outputs()
    (a,) = fpp.decode_rtmo(det, pose, ratio=np.array(2.0))
    (b,) = fpp.decode_rtmo(det, pose, ratio=2.0)
    np.testing.assert_array_equal(a.boxes, b.boxes)
