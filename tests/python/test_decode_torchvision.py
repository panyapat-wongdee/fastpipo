"""Native cases for the torchvision decoders (no reference library needed)."""

import numpy as np
import pytest

import fastpipo as fpp

ANCHORS = np.array([[10, 10, 50, 50], [10, 10, 50, 50], [60, 60, 100, 100]], np.float32)


def head(logits, reg=None):
    logits = np.asarray(logits, np.float32)[None]
    reg = np.zeros((1, logits.shape[1], 4), np.float32) if reg is None else np.asarray(reg, np.float32)[None]
    return logits, reg


def test_retinanet_hand_checked():
    logits, reg = head([[-9, 4], [-9, 2], [3, -9]])
    (r,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)])
    # anchor 1 repeats anchor 0 with the same class and a lower score: suppressed; anchor 2 is class 0
    assert r.index.tolist() == [0, 2] and r.class_ids.tolist() == [1, 0]
    assert r.boxes.tolist() == [[10, 10, 50, 50], [60, 60, 100, 100]]
    assert r.boxes.dtype == np.float32 and r.scores.dtype == np.float32 and r.extra is None
    assert r.scores[0] > r.scores[1] > 0.9


def test_retinanet_clips_to_the_image_size_of_each_image():
    logits, reg = head([[-9, 4], [-9, -9], [-9, -9]])
    (r,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(30, 40)])
    assert r.boxes.tolist() == [[10, 10, 40, 30]]  # x clipped to width 40, y to height 30


def test_retinanet_levels_apply_topk_per_level_and_offsets_index():
    logits = np.full((1, 4, 1), -9.0, np.float32)
    logits[0, :, 0] = [3.0, 2.0, 1.5, 4.0]
    anchors = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]], np.float32)
    reg = np.zeros((1, 4, 4), np.float32)
    (r,) = fpp.decode_retinanet(logits, reg, anchors, [3, 1], [(100, 100)], topk_candidates=2)
    # level 0 (anchors 0-2) keeps its 2 best (0, 1); level 1 (anchor 3) keeps 1; the index is global
    assert sorted(r.index.tolist()) == [0, 1, 3]
    assert r.index.tolist() == [3, 0, 1]


def test_fcos_hand_checked():
    anchors = np.array([[0, 0, 16, 16], [32, 32, 48, 48]], np.float32)
    logits = np.array([[[4.0]], [[-9.0]]], np.float32).reshape(1, 2, 1)
    ctr = np.array([[[2.0], [2.0]]], np.float32)
    reg = np.array([[[0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1]]], np.float32)
    (r,) = fpp.decode_fcos(logits, reg, ctr, anchors, [2], [(64, 64)])
    assert r.index.tolist() == [0] and r.class_ids.tolist() == [0]
    assert r.boxes.tolist() == [[0, 0, 16, 16]]  # centre 8 -+ 0.5 * 16
    want = np.sqrt(np.float32(1 / (1 + np.exp(-4.0))) * np.float32(1 / (1 + np.exp(-2.0))))
    assert r.scores[0] == pytest.approx(float(want), rel=1e-6)


def test_ssd_hand_checked():
    anchors = np.array([[10, 10, 50, 50], [10, 10, 50, 50], [60, 60, 100, 100]], np.float32)
    logits = np.array([[[0.0, 5.0, -5.0], [0.0, 3.0, -5.0], [0.0, -5.0, 4.0]]], np.float32)
    reg = np.zeros((1, 3, 4), np.float32)
    (r,) = fpp.decode_ssd(logits, reg, anchors, [(120, 120)])
    assert r.index.tolist() == [0, 2] and r.class_ids.tolist() == [1, 2]
    assert r.boxes.tolist() == [[10, 10, 50, 50], [60, 60, 100, 100]]


def test_faster_rcnn_hand_checked_with_class_specific_boxes():
    proposals = [np.array([[0, 0, 100, 100], [200, 200, 300, 300]], np.float32)]
    logits = np.array([[0, 0, 6], [6, 0, 0]], np.float32)  # proposal 1 is background
    reg = np.zeros((2, 12), np.float32)
    reg[0, 8:12] = [0.0, 0.0, 0.0, 0.0]
    (r,) = fpp.decode_faster_rcnn(logits, reg, proposals, [(250, 250)])
    assert r.index.tolist() == [0] and r.class_ids.tolist() == [2]
    assert r.boxes.tolist() == [[0, 0, 100, 100]]
    shifted = reg.copy()
    shifted[0, 8:12] = [1.0, 0.0, 0.0, 0.0]  # dx = 1 / 10 of the width
    (s,) = fpp.decode_faster_rcnn(logits, shifted, proposals, [(250, 250)])
    assert np.allclose(s.boxes, [[10, 0, 110, 100]], atol=1e-4)


def test_faster_rcnn_two_images_and_an_empty_one():
    proposals = [np.array([[0, 0, 50, 50]], np.float32), np.zeros((0, 4), np.float32)]
    logits = np.array([[0, 5]], np.float32)
    reg = np.zeros((1, 8), np.float32)
    a, b = fpp.decode_faster_rcnn(logits, reg, proposals, [(60, 60), (60, 60)])
    assert len(a.scores) == 1 and len(b.scores) == 0 and b.boxes.shape == (0, 4)


def test_original_sizes_resize_like_resize_boxes_and_exclude_meta():
    logits, reg = head([[-9, 4], [-9, -9], [-9, -9]])
    (r,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(100, 100)], original_sizes=[(200, 400)])
    ratio_h, ratio_w = np.float32(200) / np.float32(100), np.float32(400) / np.float32(100)
    assert np.array_equal(r.boxes[0], np.array([10, 10, 50, 50], np.float32) * [ratio_w, ratio_h, ratio_w, ratio_h])
    meta = fpp.ImageMeta((100, 100), (100, 100), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (100, 100))
    with pytest.raises(ValueError, match="meta"):
        fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(100, 100)], original_sizes=[(200, 400)], meta=meta)
    (m,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(100, 100)], meta=meta)
    assert m.boxes.tolist() == [[10, 10, 50, 50]]


def test_shape_validation():
    logits, reg = head([[-9, 4], [-9, 2], [3, -9]])
    with pytest.raises(ValueError, match="level_sizes"):
        fpp.decode_retinanet(logits, reg, ANCHORS, [2], [(120, 120)])
    with pytest.raises(ValueError, match="anchors"):
        fpp.decode_retinanet(logits, reg, ANCHORS[:2], [3], [(120, 120)])
    with pytest.raises(ValueError, match="image_sizes"):
        fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120), (120, 120)])
    with pytest.raises(ValueError, match="bbox_regression"):
        fpp.decode_retinanet(logits, reg[:, :2], ANCHORS, [3], [(120, 120)])
    with pytest.raises(ValueError, match="bbox_ctrness"):
        fpp.decode_fcos(logits, reg, np.zeros((1, 2, 1), np.float32), ANCHORS, [3], [(120, 120)])
    with pytest.raises(ValueError, match="default_boxes"):
        fpp.decode_ssd(logits, reg, ANCHORS[:2], [(120, 120)])
    with pytest.raises(ValueError, match="at least 2"):
        fpp.decode_ssd(np.zeros((1, 3, 1), np.float32), reg, ANCHORS, [(120, 120)])
    with pytest.raises(ValueError, match="proposals"):
        fpp.decode_faster_rcnn(np.zeros((2, 3), np.float32), np.zeros((2, 12), np.float32), [ANCHORS[:1]], [(10, 10)])
    with pytest.raises(ValueError, match="box_regression"):
        fpp.decode_faster_rcnn(np.zeros((1, 3), np.float32), np.zeros((1, 8), np.float32), [ANCHORS[:1]], [(10, 10)])
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.decode_retinanet(np.full((1, 3, 2), np.nan, np.float32), reg, ANCHORS, [3], [(120, 120)])
    with pytest.raises(TypeError):
        fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)], 0.05)  # options are keyword-only


def test_tv_limits():
    logits, reg = head([[-9, 4], [-9, 2], [3, -9]])
    (many,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)], topk_candidates=10_000)
    assert len(many.scores) == 2
    (one,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)], max_det=1)
    assert one.index.tolist() == [0]
    (none,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)], score_threshold=0.9999999)
    assert none.boxes.shape == (0, 4) and none.index.dtype == np.int64
    with pytest.raises(ValueError):
        fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)], topk_candidates=0)


def test_tv_input_policy_and_mixed_batch():
    rng = np.random.default_rng(0)
    n = 200
    xy = rng.random((n, 2), dtype=np.float32) * 300
    anchors = np.concatenate([xy, xy + 40], 1).astype(np.float32)
    logits = rng.normal(-3, 1.5, (2, n, 5)).astype(np.float32)
    logits[0] = -20  # the first image has no candidate
    reg = rng.normal(0, 0.1, (2, n, 4)).astype(np.float32)
    ref = fpp.decode_retinanet(logits, reg, anchors, [100, 100], [(400, 400), (400, 400)])
    assert len(ref[0].scores) == 0 and len(ref[1].scores) > 0
    half = fpp.decode_retinanet(logits.astype(np.float16), reg.astype(np.float16), anchors, [100, 100], [(400, 400)] * 2)
    want = fpp.decode_retinanet(
        logits.astype(np.float16).astype(np.float32), reg.astype(np.float16).astype(np.float32), anchors, [100, 100],
        [(400, 400)] * 2,
    )
    for a, b in zip(half, want):
        assert np.array_equal(a.boxes, b.boxes) and np.array_equal(a.scores, b.scores)
    strided = np.ascontiguousarray(logits.transpose(0, 2, 1)).transpose(0, 2, 1)
    assert not strided.flags["C_CONTIGUOUS"]
    for a, b in zip(fpp.decode_retinanet(strided, reg, anchors, [100, 100], [(400, 400)] * 2), ref):
        assert np.array_equal(a.index, b.index) and np.array_equal(a.boxes, b.boxes)
    per_image = fpp.decode_retinanet(logits, reg, [anchors, anchors], [100, 100], [(400, 400)] * 2)
    assert np.array_equal(per_image[1].boxes, ref[1].boxes)


# ---- review fixes ----


def test_faster_rcnn_accepts_empty_proposals_in_any_empty_form():
    logits = np.array([[0, 5]], np.float32)
    reg = np.zeros((1, 8), np.float32)
    props = [np.array([[0, 0, 50, 50]], np.float32)]
    for empty in ([], [[]], np.zeros((0, 4), np.float32)):
        a, b = fpp.decode_faster_rcnn(logits, reg, props + [empty], [(60, 60), (60, 60)])
        assert len(a.scores) == 1 and len(b.scores) == 0


def test_huge_topk_candidates_means_every_candidate():
    logits, reg = head([[-9, 4], [-9, 2], [3, -9]])
    (a,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)], topk_candidates=2**70)
    (b,) = fpp.decode_retinanet(logits, reg, ANCHORS, [3], [(120, 120)], topk_candidates=10_000)
    assert a.index.tolist() == b.index.tolist()
    (c,) = fpp.decode_ssd(np.array([[[0.0, 5.0], [0.0, -5.0]]], np.float32), np.zeros((1, 2, 4), np.float32),
                          ANCHORS[:2], [(120, 120)], topk_candidates=2**63)
    assert c.index.tolist() == [0]


def test_level_sizes_must_be_a_sequence_of_ints():
    logits, reg = head([[-9, 4], [-9, 2], [3, -9]])
    with pytest.raises(ValueError, match="level_sizes"):
        fpp.decode_retinanet(logits, reg, ANCHORS, None, [(120, 120)])
