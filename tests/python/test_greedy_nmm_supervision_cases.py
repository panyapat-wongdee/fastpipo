"""Hand-checked greedy NMM cases with semantics="supervision" (no reference library needed)."""

import numpy as np
import pytest

import fastpipo as fpp

A = [0, 0, 10, 10]


def run(boxes, scores, classes=None, dtype=np.float32, **kw):
    kw.setdefault("metric", "iou")
    return fpp.greedy_nmm(
        np.array(boxes, dtype), np.array(scores, np.float32), classes, semantics="supervision", **kw
    )


def members(r, t):
    return r.groups.indices[r.groups.indptr[t] + 1 : r.groups.indptr[t + 1]].tolist()  # without the keeper


def test_area_weighted_score():
    half = [0, 0, 10, 5]  # IoU with A is exactly 0.5; areas 100 and 50
    r = run([A, half], [0.9, 0.6], threshold=0.5)
    assert r.keep.tolist() == [0]
    expected = np.float32((100 * float(np.float32(0.9)) + 50 * float(np.float32(0.6))) / 150)
    assert r.scores.dtype == np.float32 and r.scores[0] == expected
    assert r.scores[0] == pytest.approx(0.8, abs=1e-6)
    assert r.boxes.tolist() == [A]
    assert members(r, 0) == [1] and r.groups.merged.tolist() == [True, True]


def test_union_box_and_keeper_class():
    r = run([A, [5, 0, 15, 10]], [0.9, 0.8], [3, 4], threshold=0.3, class_agnostic=True)
    assert r.boxes.tolist() == [[0, 0, 15, 10]]
    assert r.class_ids.tolist() == [3]  # the highest score wins the class


def test_singleton_keeps_its_score_and_box():
    r = run([A, [100, 100, 110, 110]], [0.9, 0.8], threshold=0.5)
    assert r.keep.tolist() == [0, 1]
    assert r.scores.tolist() == pytest.approx([0.9, 0.8])
    assert r.boxes.tolist() == [A, [100, 100, 110, 110]]


def test_no_chaining():
    # A-B and B-C match at IoU 0.5, A-C does not: C stays alone because B was taken by A.
    b, c = [3, 0, 13, 10], [6, 0, 16, 10]
    r = run([A, b, c], [0.9, 0.8, 0.7], threshold=0.5)
    assert r.keep.tolist() == [0, 2]


def test_every_member_merges_without_recheck():
    # SAHI until 0.15.0 re-checks against the grown box and would drop the third box; supervision merges it.
    boxes, scores = [A, [0, 0, 20, 10], [0, 0, 10, 5]], [0.9, 0.8, 0.7]
    r = run(boxes, scores, threshold=0.5)
    assert r.keep.tolist() == [0]
    assert members(r, 0) == [1, 2] and r.groups.merged.tolist() == [True, True, True]
    s = fpp.greedy_nmm(
        np.array(boxes, np.float32), np.array(scores, np.float32), threshold=0.5, metric="iou",
        semantics="sahi_0_15",
    )
    assert s.groups.merged.tolist() == [True, True, False]


def test_threshold_zero_requires_positive_overlap():
    far, touching, tiny = [100, 100, 110, 110], [10, 0, 20, 10], [9, 9, 12, 12]
    r = run([A, far, touching, tiny], [0.9, 0.8, 0.7, 0.6], threshold=0.0)
    # far and touching have metric 0 and are never grouped; tiny overlaps A and is
    assert r.keep.tolist() == [0, 1, 2]
    assert members(r, 0) == [3]


def test_threshold_one_merges_only_identical_boxes():
    r = run([A, A, [0, 0, 10, 9]], [0.9, 0.8, 0.7], threshold=1.0)
    assert r.keep.tolist() == [0, 2]


def test_zero_area_boxes_stay_singletons():
    zero = [5, 5, 5, 5]
    r = run([A, zero, zero], [0.9, 0.8, 0.7], threshold=0.0)
    assert r.keep.tolist() == [0, 1, 2]


def test_output_order_is_class_buckets_then_rank():
    far = [100, 100, 110, 110]
    r = run([far, A, A], [0.9, 0.5, 0.8], [1, 0, 0], threshold=0.5)
    assert r.keep.tolist() == [2, 0]  # class 0 first, then class 1
    assert r.class_ids.tolist() == [0, 1]


def test_float64_boxes_keep_dtype_and_round_scores_to_float32():
    r = run([A, [0, 0, 10, 5]], [0.9, 0.6], dtype=np.float64, threshold=0.5)
    assert r.boxes.dtype == np.float64
    assert r.scores[0] == float(np.float32(r.scores[0]))


def test_threshold_range_and_nmm_errors():
    b, s = np.array([A, A], np.float32), np.array([0.9, 0.8], np.float32)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fpp.greedy_nmm(b, s, threshold=1.1, semantics="supervision")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fpp.greedy_nmm(b, s, threshold=-0.5, semantics="supervision")


def test_merge_tiles_supervision():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 5]], np.float32)
    scores = np.array([0.9, 0.6], np.float32)
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=[1, 1], tiles=[[0, 0], [0, 0]], threshold=0.5, metric="iou", semantics="supervision")
    assert r.keep.tolist() == [0] and r.scores[0] == pytest.approx(0.8, abs=1e-6)
