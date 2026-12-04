"""`fastpipo.ensemble_boxes.weighted_boxes_fusion_quadrangle` against ensemble-boxes 1.0.11, bit for bit."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

from ensemble_reference import assert_same, import_reference  # noqa: E402
from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402

CONF_TYPES = ["avg", "max", "box_and_model_avg", "absent_model_aware_avg"]


@pytest.fixture(scope="module")
def eb():
    return import_reference()


def _own_function():
    doc = fpp_eb.weighted_boxes_fusion_quadrangle.__doc__ or ""
    assert not doc.startswith("Forwards to"), "weighted_boxes_fusion_quadrangle still forwards to ensemble-boxes"
    return fpp_eb.weighted_boxes_fusion_quadrangle


def _both(eb, boxes, scores, labels, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = eb.weighted_boxes_fusion_quadrangle(boxes, scores, labels, **kwargs)
        got = _own_function()(boxes, scores, labels, **kwargs)
    assert_same(ref, got)
    return ref


def _warnings_of(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    return [(w.category, str(w.message)) for w in record], result


@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("allows_overflow", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quad_matches(eb, conf_type, allows_overflow, dtype):
    boxes, scores, labels = synthetic.ensemble_quad_lists(300, seed=1, dtype=dtype)
    ref = _both(eb, boxes, scores, labels, weights=[2, 1, 1], iou_thr=0.55, conf_type=conf_type,
                allows_overflow=allows_overflow)
    assert len(ref[1]) < 900  # some boxes were fused


@pytest.mark.parametrize("iou_thr", [0.1, 0.55, 0.9])
@pytest.mark.parametrize("skip_box_thr", [0.0, 0.2])
def test_quad_thresholds_match(eb, iou_thr, skip_box_thr):
    boxes, scores, labels = synthetic.ensemble_quad_lists(300, seed=2)
    _both(eb, boxes, scores, labels, weights=[2, 1, 1], iou_thr=iou_thr, skip_box_thr=skip_box_thr)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quad_dense_matches(eb, dtype):
    boxes, scores, labels = synthetic.ensemble_quad_lists(1500, seed=3, dtype=dtype)
    _both(eb, boxes, scores, labels, iou_thr=0.5)


def test_quad_out_of_range_input_matches(eb):
    boxes, scores, labels = synthetic.ensemble_quad_lists(300, seed=4, out_of_range=True)
    function = _own_function()
    ref_warnings, ref = _warnings_of(eb.weighted_boxes_fusion_quadrangle, boxes, scores, labels, iou_thr=0.5)
    got_warnings, got = _warnings_of(function, boxes, scores, labels, iou_thr=0.5)
    assert got_warnings == ref_warnings and len(ref_warnings) > 20
    assert_same(ref, got)


def test_quad_degenerate_matches(eb):
    square = [0.2, 0.2, 0.4, 0.2, 0.4, 0.4, 0.2, 0.4]
    boxes = [np.array([
        square,
        [0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.4],  # four collinear points: zero area, skipped
        [0.5, 0.5, 0.5, 0.5, 0.7, 0.5, 0.6, 0.7],  # a repeated point: a triangle
        [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3],  # one point
        [-0.2, 0.5, -0.1, 0.6, -0.3, 0.7, -0.4, 0.2],  # clamps to the x = 0 edge: zero area after clamping
        [0.2, 0.2, 0.2, 0.4, 0.4, 0.4, 0.4, 0.2],  # the square with the opposite winding
    ])]
    scores = [np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])]
    labels = [np.zeros(6, dtype=int)]
    function = _own_function()
    ref_warnings, ref = _warnings_of(eb.weighted_boxes_fusion_quadrangle, boxes, scores, labels, iou_thr=0.3)
    got_warnings, got = _warnings_of(function, boxes, scores, labels, iou_thr=0.3)
    assert got_warnings == ref_warnings
    assert sum("Zero area" in m for _, m in ref_warnings) >= 3
    assert_same(ref, got)


def test_quad_start_corner_and_winding_matches(eb):
    # one object whose corners start at a different vertex and wind the other way in each model
    base = np.array([[0.2, 0.2], [0.5, 0.25], [0.52, 0.5], [0.18, 0.45]])
    models = []
    for shift in range(4):
        for reverse in (False, True):
            pts = np.roll(base, -shift, axis=0)
            models.append((pts[::-1] if reverse else pts).reshape(1, 8) + 0.001 * len(models))
    scores = [np.array([0.9 - 0.01 * i]) for i in range(len(models))]
    labels = [np.zeros(1, dtype=int)] * len(models)
    for conf_type in CONF_TYPES:
        ref = _both(eb, models, scores, labels, iou_thr=0.5, conf_type=conf_type)
        assert len(ref[1]) == 1


def test_quad_negative_threshold_matches(eb):
    boxes, scores, labels = synthetic.ensemble_quad_lists(60, seed=5)
    for thr in (-1.0, 0.0):
        _both(eb, boxes, scores, labels, iou_thr=thr)


def _distinct_products(scores, weights):
    """Scores on a grid every dtype represents (multiples of 1/1024), such that `score * weight` is distinct across
    all rows: the reference sorts equal weighted scores unstably, and a tie changes the join order."""
    rng = np.random.default_rng(0)
    total = sum(len(s) for s in scores)
    while True:
        levels = rng.permutation(np.arange(100, 100 + 4 * total))[:total] / 1024.0
        out, start = [], 0
        for s, w in zip(scores, weights):
            out.append(levels[start : start + len(s)])
            start += len(s)
        products = np.concatenate([o * w for o, w in zip(out, weights)])
        if len(np.unique(products)) == total:
            return out


@pytest.mark.parametrize("weight_dtype", [np.float32, np.int32, np.float16])
def test_quad_weight_dtypes_match(eb, weight_dtype):
    boxes, scores, labels = synthetic.ensemble_quad_lists(40, seed=6)
    weights = np.array([2, 1, 4], dtype=weight_dtype)
    scores = _distinct_products(scores, [2.0, 1.0, 4.0])
    for conf_type in ("avg", "box_and_model_avg"):
        _both(eb, boxes, scores, labels, weights=weights, conf_type=conf_type)


def test_quad_empty_matches(eb):
    empty = [np.zeros((0, 8))] * 2
    _both(eb, empty, [np.zeros(0)] * 2, [np.zeros(0, dtype=int)] * 2)
    boxes, scores, labels = synthetic.ensemble_quad_lists(30, seed=7)
    ref = _both(eb, boxes, scores, labels, skip_box_thr=1.0)  # everything filtered out
    assert ref[0].shape == (0, 8)
    mixed = [boxes[0], np.zeros((0, 8)), boxes[2]]
    _both(eb, mixed, [scores[0], np.zeros(0), scores[2]], [labels[0], np.zeros(0, dtype=int), labels[2]])


def test_quad_errors_match(eb):
    boxes, scores, labels = synthetic.ensemble_quad_lists(10, seed=8)
    function = _own_function()
    with pytest.raises(ValueError, match="Unknown conf_type"):
        function(boxes, scores, labels, conf_type="median")
    with pytest.raises(ValueError, match="Length of boxes arrays not equal to length of labels array"):
        function(boxes, scores, [labels[0][:5]] + labels[1:])
    bad = [b.copy() for b in boxes]
    bad[0][0, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        function(bad, scores, labels)
