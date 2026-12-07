"""Hand-checked NMS cases and validation (no reference library needed)."""

import numpy as np
import pytest

import fastpipo as fpp

A = [0, 0, 10, 10]
HALF = [0, 0, 10, 5]  # IoU with A is exactly 0.5, IoS is 1.0
FAR = [100, 100, 110, 110]


def nms(boxes, scores, classes=None, **kw):
    return fpp.nms(np.array(boxes, dtype=np.float32), np.array(scores, dtype=np.float32), classes, **kw).keep


def test_empty_input():
    out = fpp.nms(np.zeros((0, 4), np.float32), np.zeros(0, np.float32)).keep
    assert out.dtype == np.int64 and out.shape == (0,)


def test_equality_sahi_suppresses_supervision_keeps():
    assert nms([A, HALF], [0.9, 0.8], threshold=0.5).tolist() == [0]
    assert nms([A, HALF], [0.9, 0.8], threshold=0.5, semantics="supervision").tolist() == [0, 1]
    # just below equality both suppress
    assert nms([A, HALF], [0.9, 0.8], threshold=0.49, semantics="supervision").tolist() == [0]


def test_threshold_zero():
    # sahi: metric >= 0 is always true, so only the first box of the bucket survives
    assert nms([A, FAR, HALF], [0.9, 0.8, 0.7], threshold=0.0).tolist() == [0]
    # supervision: needs metric > 0, so the disjoint box survives
    assert nms([A, FAR, HALF], [0.9, 0.8, 0.7], threshold=0.0, semantics="supervision").tolist() == [0, 1]


def test_threshold_one():
    dup = [A, A]
    assert nms(dup, [0.9, 0.8], threshold=1.0).tolist() == [0]
    assert nms([A, HALF], [0.9, 0.8], threshold=1.0).tolist() == [0, 1]
    # supervision requires strictly greater than 1, so nothing is suppressed
    assert nms(dup, [0.9, 0.8], threshold=1.0, semantics="supervision").tolist() == [0, 1]


def test_class_buckets():
    boxes, scores, classes = [A, A], [0.9, 0.8], [0, 1]
    assert nms(boxes, scores, classes).tolist() == [0, 1]
    assert nms(boxes, scores, classes, class_agnostic=True).tolist() == [0]
    assert nms(boxes, scores, None).tolist() == [0]


def test_output_order_sahi_is_score_descending_across_classes():
    boxes, scores, classes = [A, FAR, [200, 200, 210, 210]], [0.5, 0.9, 0.7], [0, 1, 2]
    assert nms(boxes, scores, classes).tolist() == [1, 2, 0]
    assert nms(boxes, scores, classes, semantics="supervision").tolist() == [1, 2, 0]


def test_equal_scores_across_classes_keep_class_order():
    boxes, scores, classes = [FAR, A], [0.5, 0.5], [1, 0]
    # sahi: stable sort over (class ascending, rank), so class 0 (input index 1) comes first
    assert nms(boxes, scores, classes).tolist() == [1, 0]
    assert nms(boxes, scores, classes, semantics="supervision").tolist() == [1, 0]


def test_tie_break_uses_coordinates_then_index():
    # equal scores and IoU 0.5: the smaller x1 box ranks first and wins
    left, right = [0, 0, 10, 10], [5, 0, 15, 10]  # IoU = 50 / 150 = 1/3
    assert nms([right, left], [0.5, 0.5], threshold=0.3).tolist() == [1]
    assert nms([left, left], [0.5, 0.5], threshold=0.3).tolist() == [0]


def test_ios_metric():
    # HALF is inside A: IoS 1.0, IoU 0.5
    assert nms([A, HALF], [0.9, 0.8], threshold=0.9, metric="ios").tolist() == [0]
    assert nms([A, HALF], [0.9, 0.8], threshold=0.9, metric="iou").tolist() == [0, 1]


def test_groups_list_suppressed_boxes():
    r = fpp.nms(
        np.array([A, A, FAR, A], np.float32), np.array([0.9, 0.8, 0.7, 0.6], np.float32), threshold=0.5
    )
    assert r.keep.tolist() == [0, 2]
    assert r.groups.indptr.tolist() == [0, 3, 4]
    assert r.groups.indices.tolist() == [0, 1, 3, 2]  # the keeper first, then the boxes it suppressed
    assert r.groups.merged.tolist() == [True, False, False, True]
    assert np.array_equal(r.boxes, np.array([A, FAR], np.float32))
    assert r.scores.tolist() == pytest.approx([0.9, 0.7])


def test_zero_area_and_inverted_boxes_never_suppress():
    zero, inverted = [5, 5, 5, 5], [10, 10, 0, 0]
    assert nms([A, zero, inverted], [0.9, 0.8, 0.7], threshold=0.5).tolist() == [0, 1, 2]


def test_float64_input():
    keep = fpp.nms(np.array([A, A], np.float64), np.array([0.9, 0.8], np.float64)).keep
    assert keep.tolist() == [0]


def test_validation():
    b, s = np.array([A, A], np.float32), np.array([0.9, 0.8], np.float32)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fpp.nms(b, s, threshold=1.5, semantics="supervision").keep
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fpp.nms(b, s, threshold=-0.1, semantics="supervision").keep
    with pytest.raises(ValueError, match="unknown semantics"):
        fpp.nms(b, s, semantics="other").keep
    with pytest.raises(ValueError, match="unknown metric"):
        fpp.nms(b, s, metric="giou").keep
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.nms(np.array([[np.nan, 0, 1, 1]], np.float32), np.array([0.5], np.float32)).keep


def test_sahi_threshold_may_exceed_one():
    # SAHI does not validate the threshold; nothing matches above 1. The drop-in entry point keeps that;
    # the native function takes [0, 1] only.
    arr = np.array([[*A, 0.9, 0], [*A, 0.8, 0]], np.float32)
    assert fpp.sahi.nms(arr, threshold=1.5).tolist() == [0, 1]
    with pytest.raises(ValueError, match="threshold"):
        nms([A, A], [0.9, 0.8], threshold=1.5)


def test_sahi_array_entry_point():
    arr = np.array([[*A, 0.9, 0], [*A, 0.8, 0], [*FAR, 0.7, 1]], np.float32)
    assert fpp.sahi.nms(arr).tolist() == [0, 2]
    with pytest.raises(ValueError, match=r"\(N, 6\)"):
        fpp.sahi.nms(arr[:, :5])


def test_merge_tiles_nms():
    # two tiles, the second shifted by 5 px so that the duplicate lines up with the first
    boxes = np.array([[5, 0, 15, 10], [0, 0, 10, 10]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=[1, 1], tiles=[[0, 0], [5, 0]], method="nms", threshold=0.5)
    assert r.keep.tolist() == [0]
    assert r.boxes.tolist() == [[5, 0, 15, 10]]
    assert r.groups.indices.tolist() == [0, 1]
    assert r.groups.merged.tolist() == [True, False]
