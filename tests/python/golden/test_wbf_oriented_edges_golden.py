"""Edge cases of the rotated and quadrangle fusion against ensemble-boxes 1.0.11: labels that float32 cannot hold, NaN
fused scores in the final sort, the RuntimeWarnings of zero-confidence clusters and totals beyond float32 range."""

import warnings

import numpy as np
import pytest

from ensemble_reference import assert_same, import_reference
from fastpipo import ensemble_boxes as fpp_eb

KINDS = ["rotated", "quadrangle"]


@pytest.fixture(scope="module")
def eb():
    return import_reference()


def _box(kind, cx, cy, tilt=0.0):
    if kind == "rotated":
        return [cx, cy, 0.2, 0.1, 10.0 + tilt]
    return [cx - 0.1, cy - 0.05 + tilt, cx + 0.1, cy - 0.05, cx + 0.1, cy + 0.05, cx - 0.1, cy + 0.05 + tilt]


def _functions(eb, kind):
    name = f"weighted_boxes_fusion_{kind}"
    return getattr(eb, name), getattr(fpp_eb, name)


def _lists(kind, positions, scores, labels):
    """One list per model: positions[m] is a list of (cx, cy)."""
    boxes = [np.array([_box(kind, *p, tilt=0.001 * i) for i, p in enumerate(model)]) for model in positions]
    return boxes, [np.array(s, dtype=np.float64) for s in scores], [np.array(l, dtype=np.int64) for l in labels]


def _both(eb, kind, lists, **kwargs):
    ref_fn, got_fn = _functions(eb, kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref, got = ref_fn(*lists, **kwargs), got_fn(*lists, **kwargs)
    assert_same(ref, got)
    return ref


@pytest.mark.parametrize("kind", KINDS)
def test_label_that_float32_cannot_hold_leaves_orphan_clusters_like_the_reference(eb, kind):
    # the fused row stores the label as float32, so a label above 2**24 no longer equals the new box's label
    label = 2**24 + 1
    lists = _lists(kind, [[(0.5, 0.5)]] * 4, [[0.9], [0.8], [0.7], [0.6]], [[label]] * 4)
    ref = _both(eb, kind, lists, iou_thr=0.3)
    assert len(ref[1]) > 1  # the reference does not merge them all


@pytest.mark.parametrize("kind", KINDS)
def test_labels_above_2_pow_53_stay_separate_groups(eb, kind):
    big = 2**53
    lists = _lists(kind, [[(0.5, 0.5), (0.5, 0.5), (0.5, 0.5)]] * 2, [[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]],
                   [[big, big + 1, 3], [big, big + 1, 3]])
    ref = _both(eb, kind, lists, iou_thr=0.3)
    assert len(ref[1]) == 3


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("conf_type", ["avg", "box_and_model_avg"])
def test_nan_fused_scores_sort_first_like_the_reference(eb, kind, conf_type):
    # model 0 has weight 0: its two overlapping boxes fuse to a cluster with total score 0 (NaN coordinates)
    lists = _lists(kind, [[(0.3, 0.3), (0.3, 0.3)], [(0.7, 0.7), (0.7, 0.7)]], [[0.9, 0.8], [0.7, 0.6]],
                   [[0, 0], [0, 0]])
    ref = _both(eb, kind, lists, weights=[0, 1], iou_thr=0.3, conf_type=conf_type)
    assert np.isnan(ref[0]).any()


def test_nan_fused_scores_sort_first_for_hbb_fusion_too(eb):
    boxes = [np.array([[0.1, 0.1, 0.3, 0.3], [0.1, 0.1, 0.3, 0.3]]), np.array([[0.6, 0.6, 0.9, 0.9]] * 2)]
    lists = (boxes, [np.array([0.9, 0.8]), np.array([0.7, 0.6])], [np.zeros(2, dtype=int)] * 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = eb.weighted_boxes_fusion(*lists, weights=[0, 1], iou_thr=0.3, conf_type="box_and_model_avg")
        got = fpp_eb.weighted_boxes_fusion(*lists, weights=[0, 1], iou_thr=0.3, conf_type="box_and_model_avg")
    assert np.isnan(ref[1]).any()
    assert_same(ref, got)


def _recorded(function, lists, **kwargs):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        function(*lists, **kwargs)
    return [(w.category, str(w.message)) for w in record]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("conf_type", ["avg", "max", "box_and_model_avg"])
def test_zero_confidence_warnings_match_the_reference(eb, kind, conf_type):
    lists = _lists(kind, [[(0.3, 0.3), (0.3, 0.3), (0.3, 0.3)], [(0.7, 0.7), (0.7, 0.7)]],
                   [[0.9, 0.8, 0.7], [0.7, 0.6]], [[0, 0, 0], [0, 0]])
    ref_fn, got_fn = _functions(eb, kind)
    ref = _recorded(ref_fn, lists, weights=[0, 1], iou_thr=0.3, conf_type=conf_type)
    got = _recorded(got_fn, lists, weights=[0, 1], iou_thr=0.3, conf_type=conf_type)
    assert any(issubclass(c, RuntimeWarning) for c, _ in ref)
    assert got == ref


def test_quadrangle_total_score_beyond_float32_range_matches(eb):
    # NumPy 1.x divides a float32 array by a float64 scalar in float64 when the scalar does not fit float32
    kind = "quadrangle"
    lists = _lists(kind, [[(0.3, 0.3)], [(0.3, 0.3)], [(0.3, 0.3)]], [[0.9], [0.8], [0.7]], [[0], [0], [0]])
    _both(eb, kind, lists, weights=[4e38, 4e38, 4e38], iou_thr=0.3)


def test_hbb_fusion_total_score_beyond_float32_range_matches(eb):
    boxes = [np.array([[0.1, 0.1, 0.3, 0.3]]), np.array([[0.1, 0.1, 0.3, 0.3]]), np.array([[0.1, 0.1, 0.3, 0.3]])]
    lists = (boxes, [np.array([0.9]), np.array([0.8]), np.array([0.7])], [np.zeros(1, dtype=int)] * 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("weighted_boxes_fusion", "non_maximum_weighted"):
            ref = getattr(eb, name)(*lists, weights=[4e38, 4e38, 4e38], iou_thr=0.3)
            got = getattr(fpp_eb, name)(*lists, weights=[4e38, 4e38, 4e38], iou_thr=0.3)
            assert_same(ref, got)
