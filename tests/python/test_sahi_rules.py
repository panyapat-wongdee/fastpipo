"""The three SAHI merge rules behind ``semantics=``, on fixed examples (no reference library needed).

``"sahi"`` is SAHI 0.16.0, ``"sahi_0_15"`` is SAHI 0.14.2 to 0.15.0 and ``"sahi_0_14_1"`` is SAHI 0.14.1. The golden
tests compare each with SAHI itself, for the releases the test environments install.
"""

import numpy as np
import pytest

import fastpipo as fpp

RULES = ("sahi", "sahi_0_15", "sahi_0_14_1")
# B grows A to (0, 0, 20, 10); C matches A (IoU 0.8) and no longer the grown box (0.4).
GROWN = np.array([[0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 8, 10]], dtype=np.float32)
# C joins A only through B (IoU(A, C) = 0).
CHAIN = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [10, 0, 20, 10]], dtype=np.float32)
SCORES = np.array([0.9, 0.8, 0.7], dtype=np.float32)


@pytest.mark.parametrize("rule,merged", [("sahi", [True] * 3), ("sahi_0_15", [True, True, False]),
                                         ("sahi_0_14_1", [True, True, False])])
def test_greedy_nmm_member_that_no_longer_matches_the_grown_box(rule, merged):
    r = fpp.greedy_nmm(GROWN, SCORES, threshold=0.5, metric="iou", semantics=rule)
    assert r.keep.tolist() == [0]
    assert r.groups.indices.tolist() == [0, 1, 2]
    assert r.groups.merged.tolist() == merged


@pytest.mark.parametrize("rule,box", [("sahi", [0, 0, 20, 10]), ("sahi_0_15", [0, 0, 20, 10]),
                                      ("sahi_0_14_1", [0, 0, 15, 10])])
def test_nmm_member_that_joined_through_another_member(rule, box):
    assert fpp.nmm(CHAIN, SCORES, threshold=0.3, metric="iou", semantics=rule).boxes.tolist() == [box]


@pytest.mark.parametrize("rule,keep", [("sahi", [0]), ("sahi_0_15", [0, 1]), ("sahi_0_14_1", [0, 1])])
def test_nmm_equal_scores(rule, keep):
    boxes = np.array([[0, 0, 10, 10], [3, 0, 13, 10]], dtype=np.float32)
    assert fpp.nmm(boxes, [0.9, 0.9], threshold=0.5, metric="iou", semantics=rule).keep.tolist() == keep


@pytest.mark.parametrize("rule,keep", [("sahi", [0]), ("sahi_0_15", [0, 1]), ("sahi_0_14_1", [0, 1])])
def test_nmm_threshold_zero_with_a_tied_top_score(rule, keep):
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [80, 0, 90, 10]], dtype=np.float32)
    r = fpp.nmm(boxes, [0.9, 0.9, 0.5], threshold=0.0, semantics=rule)
    assert r.keep.tolist() == keep


@pytest.mark.parametrize("function", [fpp.nms, fpp.greedy_nmm, fpp.nmm])
def test_the_default_is_the_newest_rule(function):
    for boxes in (GROWN, CHAIN):
        a, b = function(boxes, SCORES, threshold=0.3), function(boxes, SCORES, threshold=0.3, semantics="sahi")
        assert a.boxes.tolist() == b.boxes.tolist() and a.groups.merged.tolist() == b.groups.merged.tolist()


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("method", ["nms", "greedy_nmm", "nmm"])
def test_merge_tiles_takes_every_rule(method, rule):
    tiles = fpp.tile_grid((64, 64), 64)
    r = fpp.merge_tiles(GROWN, SCORES, None, tile_counts=[3], tiles=tiles, method=method, threshold=0.5, metric="iou",
                        semantics=rule)
    direct = getattr(fpp, method)(GROWN, SCORES, threshold=0.5, metric="iou", semantics=rule)
    assert r.keep.tolist() == direct.keep.tolist()
    assert r.groups.merged.tolist() == direct.groups.merged.tolist()
    outside = np.array([[-5, 0, 80, 10]], dtype=np.float32)  # clamped to the image of the Tiles, as SAHI does
    r = fpp.merge_tiles(outside, [0.9], None, tile_counts=[1], tiles=tiles, method=method, semantics=rule)
    assert r.boxes.tolist() == [[0, 0, 64, 10]]


@pytest.mark.parametrize("rule", RULES)
def test_metric_defaults_to_ios(rule):
    boxes = np.array([[0, 0, 20, 10], [0, 0, 5, 10]], dtype=np.float32)  # IoS 1, IoU 0.25
    for function in (fpp.greedy_nmm, fpp.nmm):
        assert len(function(boxes, [0.9, 0.8], semantics=rule).keep) == 1


@pytest.mark.parametrize("rule", RULES)
def test_oriented_boxes_have_no_sahi_rule(rule):
    corners = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32)
    with pytest.raises(ValueError, match="oriented"):
        fpp.greedy_nmm(corners, [0.9], semantics=rule)


@pytest.mark.parametrize("function", [fpp.nmm, fpp.merge_tiles, fpp.sahi.nmm])
def test_recheck_match_is_gone(function):
    with pytest.raises(TypeError, match="recheck_match"):
        function(CHAIN, SCORES, recheck_match=True)
