"""Hand-checked cases for greedy NMM (sahi semantics). No SAHI needed."""

import numpy as np

import fastpipo as fpp


def f32(rows):
    return np.asarray(rows, dtype=np.float32)


def test_abc_example():
    boxes = f32([[0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 8, 10]])
    scores = f32([0.9, 0.8, 0.7])
    for rule, c_merges in (("sahi", True), ("sahi_0_15", False)):  # SAHI dropped C until 0.15.0
        r = fpp.greedy_nmm(boxes, scores, threshold=0.5, metric="iou", semantics=rule)
        assert r.boxes.tolist() == [[0, 0, 20, 10]]
        assert r.scores.tolist() == [np.float32(0.9)]
        assert r.keep.tolist() == [0]
        assert r.groups.indptr.tolist() == [0, 3]
        assert r.groups.indices.tolist() == [0, 1, 2]
        assert r.groups.merged.tolist() == [True, True, c_merges]


def test_equal_scores_ordered_by_coordinates():
    # Disjoint boxes with equal scores: keepers come out ordered by x1, y1, x2, y2.
    boxes = f32([[30, 0, 40, 10], [0, 20, 10, 30], [0, 0, 10, 10], [0, 0, 5, 5]])
    scores = f32([0.5] * 4)
    r = fpp.greedy_nmm(boxes, scores, threshold=0.9, metric="iou")
    # (0,0,5,5) < (0,0,10,10) < (0,20,10,30) < (30,0,40,10)
    assert r.keep.tolist() == [3, 2, 1, 0]


def test_exact_duplicates_ordered_by_index():
    boxes = f32([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]])
    scores = f32([0.5, 0.5, 0.5])
    r = fpp.greedy_nmm(boxes, scores, threshold=0.5, metric="iou")
    assert r.keep.tolist() == [0]
    assert r.groups.indices.tolist() == [0, 1, 2]
    assert r.groups.merged.tolist() == [True, True, True]


def test_zero_area_boxes_never_match():
    boxes = f32([[0, 0, 100, 100], [50, 50, 50, 50], [10, 10, 10, 20]])
    scores = f32([0.9, 0.8, 0.7])
    for metric in ("iou", "ios"):
        r = fpp.greedy_nmm(boxes, scores, threshold=0.5, metric=metric)
        assert r.keep.tolist() == [0, 1, 2]
        assert r.groups.indices.tolist() == [0, 1, 2]  # three keepers, no other members


def test_threshold_one_requires_identical_boxes():
    boxes = f32([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 9]])
    scores = f32([0.9, 0.8, 0.7])
    r = fpp.greedy_nmm(boxes, scores, threshold=1.0, metric="iou")
    assert r.keep.tolist() == [0, 2]
    assert r.groups.indices.tolist() == [0, 1, 2]


def test_threshold_zero_matches_everything_in_class():
    boxes = f32([[0, 0, 10, 10], [100, 100, 110, 110], [200, 0, 210, 10], [0, 0, 1, 1]])
    scores = f32([0.9, 0.8, 0.7, 0.6])
    classes = np.array([0, 0, 0, 1])
    r = fpp.greedy_nmm(boxes, scores, classes, threshold=0.0, metric="iou")
    assert r.keep.tolist() == [0, 3]
    assert r.boxes.tolist() == [[0, 0, 210, 110], [0, 0, 1, 1]]
    assert r.groups.indices.tolist() == [0, 1, 2, 3]
    assert r.groups.merged.tolist() == [True, True, True, True]
    assert r.scores.tolist() == [np.float32(0.9), np.float32(0.6)]
    # Same result without the grid being involved at all.
    r2 = fpp._api._greedy_nmm_impl(
        boxes, scores, classes, threshold=0.0, metric="iou", pair_search="grid"
    )
    assert r2.boxes.tolist() == r.boxes.tolist() and r2.keep.tolist() == r.keep.tolist()


def test_class_tie_takes_member_class():
    # Equal scores: keeper is the one with smaller x1; on a score tie the member's class wins.
    boxes = f32([[0, 0, 10, 10], [1, 0, 11, 10]])
    scores = f32([0.5, 0.5])
    r = fpp.greedy_nmm(boxes, scores, np.array([1, 2]), threshold=0.5, metric="iou", class_agnostic=True)
    assert r.keep.tolist() == [0]
    assert r.class_ids.tolist() == [2]


def test_class_agnostic_picks_higher_score_class():
    boxes = f32([[0, 0, 10, 10], [1, 0, 11, 10]])
    scores = f32([0.9, 0.5])
    classes = np.array([1, 2])
    agn = fpp.greedy_nmm(boxes, scores, classes, threshold=0.5, metric="iou", class_agnostic=True)
    assert agn.class_ids.tolist() == [1] and agn.scores.tolist() == [np.float32(0.9)]
    aware = fpp.greedy_nmm(boxes, scores, classes, threshold=0.5, metric="iou")
    assert aware.keep.tolist() == [0, 1] and aware.class_ids.tolist() == [1, 2]


def test_classes_processed_in_ascending_order():
    boxes = f32([[0, 0, 10, 10], [50, 50, 60, 60], [100, 100, 110, 110]])
    scores = f32([0.9, 0.8, 0.7])
    r = fpp.greedy_nmm(boxes, scores, np.array([5, 1, 3]), threshold=0.5)
    assert r.class_ids.tolist() == [1, 3, 5]
    assert r.keep.tolist() == [1, 2, 0]


def test_float64_input_keeps_dtype():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 8, 10]], dtype=np.float64)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float64)
    r = fpp.greedy_nmm(boxes, scores, threshold=0.5, metric="iou")
    assert r.boxes.dtype == np.float64 and r.scores.dtype == np.float64
    assert r.boxes.tolist() == [[0, 0, 20, 10]]
    assert r.scores.tolist() == [0.9]
