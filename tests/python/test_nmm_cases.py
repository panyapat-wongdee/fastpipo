"""Hand-checked transitive NMM cases (SAHI 0.14.1 semantics, no reference library needed)."""

import numpy as np
import pytest

import fastpipo as fpp


def run(boxes, scores, classes=None, **kw):
    kw.setdefault("metric", "iou")
    return fpp.nmm(np.array(boxes, np.float32), np.array(scores, np.float32), classes, **kw)


def members(r, t):
    return r.groups.indices[r.groups.indptr[t] + 1 : r.groups.indptr[t + 1]].tolist()  # without the keeper


# A overlaps B, B overlaps C, A does not overlap C enough (IoU 0.25).
A, B, C = [0, 0, 10, 10], [3, 0, 13, 10], [6, 0, 16, 10]


def test_chain_joins_phase_1_but_phase_2_drops_the_far_member():
    r = run([A, B, C], [0.9, 0.8, 0.7], threshold=0.5, recheck_match=True)
    assert r.keep.tolist() == [0]
    assert members(r, 0) == [1, 2]  # C joined through B
    assert r.groups.merged.tolist() == [True, True, False]  # SAHI 0.14.1 drops C in phase 2
    assert r.boxes.tolist() == [[0, 0, 13, 10]]
    assert r.scores.tolist() == pytest.approx([0.9])


def test_greedy_nmm_does_not_chain():
    r = fpp.greedy_nmm(
        np.array([A, B, C], np.float32), np.array([0.9, 0.8, 0.7], np.float32), threshold=0.5, metric="iou"
    )
    assert r.keep.tolist() == [0, 2]


def test_equal_scores_with_different_boxes_do_not_claim_each_other():
    r = run([A, B], [0.9, 0.9], threshold=0.5)
    assert r.keep.tolist() == [0, 1]
    assert r.groups.indices.tolist() == [0, 1]


def test_exact_duplicate_is_claimed():
    r = run([A, A], [0.9, 0.9], threshold=0.5)
    assert r.keep.tolist() == [0]
    assert members(r, 0) == [1]
    assert r.groups.merged.tolist() == [True, True]


def test_same_box_different_score_is_claimed_by_dominance():
    r = run([A, A], [0.9, 0.8], threshold=0.5)
    assert r.keep.tolist() == [0]


def test_claims_are_listed_in_input_index_order():
    # input order: low score first. Rank order is index 3, 2, 1, 0.
    low, mid, high = [0, 0, 10, 10], [0, 0, 10, 9], [0, 0, 10, 10]
    r = run([low, mid, [0, 0, 10, 8], high], [0.5, 0.6, 0.7, 0.9], threshold=0.5)
    assert r.keep.tolist() == [3]
    assert members(r, 0) == [0, 1, 2]  # greedy NMM would list them in rank order 2, 1, 0
    g = fpp.greedy_nmm(
        np.array([low, mid, [0, 0, 10, 8], high], np.float32),
        np.array([0.5, 0.6, 0.7, 0.9], np.float32),
        threshold=0.5,
        metric="iou",
    )
    assert g.groups.indices.tolist() == [3, 2, 1, 0]


def test_threshold_zero_claims_all_lower_scores():
    boxes = [[0, 0, 10, 10], [100, 100, 110, 110], [50, 50, 60, 60], [5, 5, 6, 6]]
    r = run(boxes, [0.9, 0.8, 0.8, 0.1], threshold=0.0, metric="ios", class_agnostic=True)
    assert r.keep.tolist() == [0]
    assert members(r, 0) == [1, 2, 3]
    assert r.boxes.tolist() == [[0, 0, 110, 110]]


def test_class_buckets():
    r = run([A, A], [0.9, 0.8], [0, 1], threshold=0.5)
    assert r.keep.tolist() == [0, 1]
    r = run([A, A], [0.9, 0.8], [0, 1], threshold=0.5, class_agnostic=True)
    assert r.keep.tolist() == [0]


def test_empty_and_float64():
    r = fpp.nmm(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    assert r.keep.size == 0
    r = fpp.nmm(np.array([A, A], np.float64), np.array([0.9, 0.8], np.float64))
    assert r.boxes.dtype == np.float64 and r.keep.tolist() == [0]


def test_supervision_semantics_rejected():
    b, s = np.array([A, B], np.float32), np.array([0.9, 0.8], np.float32)
    with pytest.raises(ValueError, match="greedy_nmm"):
        fpp.nmm(b, s, semantics="supervision")


def test_sahi_array_entry_point_and_merge_tiles():
    arr = np.array([[*A, 0.9, 0], [*B, 0.8, 0], [*C, 0.7, 0]], np.float32)
    r = fpp.sahi.nmm(arr, threshold=0.5, metric="iou")
    assert r.keep.tolist() == [0] and members(r, 0) == [1, 2]
    t = fpp.merge_tiles(arr[:, :4], arr[:, 4], arr[:, 5], tile_counts=[3], tiles=[[0, 0]], method="nmm", threshold=0.5, metric="iou")
    assert t.keep.tolist() == [0] and t.groups.indices.tolist() == [0, 1, 2]


# SAHI PR #1524 example: IoU(A, B) = IoU(B, C) = 1/3, IoU(A, C) = 0.
PR = [[0, 0, 10, 10], [5, 0, 15, 10], [10, 0, 20, 10]]


def test_pr1524_example_under_sahi_0_14_1():
    r = run(PR, [0.9, 0.8, 0.7], threshold=0.3, recheck_match=True)
    assert members(r, 0) == [1, 2]
    assert r.groups.merged.tolist() == [True, True, False]  # the third box is dropped
    assert r.boxes.tolist() == [[0, 0, 15, 10]]


def test_pr1524_example_is_the_default_since_sahi_0_14_2():
    default = run(PR, [0.9, 0.8, 0.7], threshold=0.3)
    explicit = run(PR, [0.9, 0.8, 0.7], threshold=0.3, recheck_match=False)
    assert default.groups.merged.tolist() == explicit.groups.merged.tolist() == [True, True, True]
    assert default.boxes.tolist() == [[0, 0, 20, 10]]


def test_pr1524_example_without_recheck():
    r = run(PR, [0.9, 0.8, 0.7], threshold=0.3, recheck_match=False)
    assert r.groups.merged.tolist() == [True, True, True]
    assert r.boxes.tolist() == [[0, 0, 20, 10]]
    assert r.scores.tolist() == pytest.approx([0.9])


def test_without_recheck_class_follows_the_higher_score_and_the_member_on_ties():
    r = run(PR, [0.9, 0.9, 0.9], [1, 1, 1], threshold=0.3, recheck_match=False)
    assert r.keep.tolist() == [0, 1, 2]  # equal scores, different boxes: no claims
    dup = run([PR[0], PR[0]], [0.5, 0.5], [3, 4], threshold=0.3, class_agnostic=True, recheck_match=False)
    assert dup.class_ids.tolist() == [4]  # tie: the member's class, as merge_object_prediction_pair
