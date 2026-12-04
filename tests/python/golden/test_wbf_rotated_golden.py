"""`fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` against ensemble-boxes 1.0.11, bit for bit."""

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
    doc = fpp_eb.weighted_boxes_fusion_rotated.__doc__ or ""
    assert not doc.startswith("Forwards to"), "weighted_boxes_fusion_rotated still forwards to ensemble-boxes"
    return fpp_eb.weighted_boxes_fusion_rotated


def _both(eb, boxes, scores, labels, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = eb.weighted_boxes_fusion_rotated(boxes, scores, labels, **kwargs)
        got = _own_function()(boxes, scores, labels, **kwargs)
    assert_same(ref, got)
    return ref


@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("allows_overflow", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rotated_matches(eb, conf_type, allows_overflow, dtype):
    boxes, scores, labels = synthetic.ensemble_rotated_lists(300, seed=1, dtype=dtype)
    ref = _both(eb, boxes, scores, labels, weights=[2, 1, 1], iou_thr=0.55, conf_type=conf_type,
                allows_overflow=allows_overflow)
    assert len(ref[1]) < 900  # some boxes were fused


@pytest.mark.parametrize("iou_thr", [0.1, 0.55, 0.9])
@pytest.mark.parametrize("skip_box_thr", [0.0, 0.2])
def test_rotated_thresholds_match(eb, iou_thr, skip_box_thr):
    boxes, scores, labels = synthetic.ensemble_rotated_lists(300, seed=2)
    _both(eb, boxes, scores, labels, weights=[2, 1, 1], iou_thr=iou_thr, skip_box_thr=skip_box_thr)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rotated_dense_matches(eb, dtype):
    boxes, scores, labels = synthetic.ensemble_rotated_lists(1500, seed=3, dtype=dtype)
    _both(eb, boxes, scores, labels, iou_thr=0.5)


def test_rotated_out_of_range_input_matches(eb):
    boxes, scores, labels = synthetic.ensemble_rotated_lists(300, seed=4, out_of_range=True)
    _both(eb, boxes, scores, labels, iou_thr=0.5)


def test_rotated_wrap_and_swap_matches(eb):
    # one object seen at -89.9 and 89.9 degrees (same rectangle up to 0.2 degrees), a near-square pair 90 degrees
    # apart, angles outside [-90, 90) and w < h
    b0 = np.array([[0.5, 0.5, 0.20, 0.10, -89.9], [0.3, 0.3, 0.10, 0.099, 10.0], [0.7, 0.7, 0.20, 0.20, 0.0],
                   [0.2, 0.8, 0.15, 0.05, 179.0], [0.8, 0.2, 0.15, 0.05, -181.0]])
    b1 = np.array([[0.5, 0.5, 0.20, 0.10, 89.9], [0.3, 0.3, 0.099, 0.10, 100.0], [0.7, 0.7, 0.20, 0.20, 90.0],
                   [0.2, 0.8, 0.05, 0.15, 89.0], [0.8, 0.2, 0.15, 0.05, 179.0]])
    s0 = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    s1 = np.array([0.85, 0.75, 0.65, 0.55, 0.45])
    labels = [np.zeros(5, dtype=int), np.zeros(5, dtype=int)]
    for conf_type in CONF_TYPES:
        ref = _both(eb, [b0, b1], [s0, s1], labels, iou_thr=0.3, conf_type=conf_type)
        assert len(ref[1]) == 5


def test_rotated_clamp_warnings_match(eb):
    boxes = [np.array([[-0.1, 0.5, 0.1, 0.1, 10.0], [1.2, 0.5, 0.1, 0.1, 10.0], [0.5, -0.2, 0.1, 0.1, 20.0],
                       [0.5, 1.3, 0.1, 0.1, 20.0], [0.5, 0.5, 1.6, 0.1, 30.0], [0.5, 0.5, 0.1, 1.9, 30.0],
                       [0.5, 0.5, -0.1, 0.1, 40.0], [0.5, 0.5, 0.1, -0.3, 40.0], [0.4, 0.4, 0.0, 0.1, 50.0],
                       [0.6, 0.6, 0.2, 0.1, 60.0]])]
    scores = [np.linspace(0.9, 0.3, 10)]
    labels = [np.zeros(10, dtype=int)]
    function = _own_function()
    with warnings.catch_warnings(record=True) as ref_warnings:
        warnings.simplefilter("always")
        ref = eb.weighted_boxes_fusion_rotated(boxes, scores, labels)
    with warnings.catch_warnings(record=True) as got_warnings:
        warnings.simplefilter("always")
        got = function(boxes, scores, labels)
    assert [(w.category, str(w.message)) for w in got_warnings] == [(w.category, str(w.message)) for w in ref_warnings]
    assert len(ref_warnings) >= 10
    assert_same(ref, got)


def test_rotated_negative_threshold_matches(eb):
    boxes, scores, labels = synthetic.ensemble_rotated_lists(60, seed=5)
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
def test_rotated_weight_dtypes_match(eb, weight_dtype):
    boxes, scores, labels = synthetic.ensemble_rotated_lists(40, seed=6)
    weights = np.array([2, 1, 4], dtype=weight_dtype)
    scores = _distinct_products(scores, [2.0, 1.0, 4.0])
    for conf_type in ("avg", "box_and_model_avg"):
        _both(eb, boxes, scores, labels, weights=weights, conf_type=conf_type)


def test_rotated_empty_matches(eb):
    empty = [np.zeros((0, 5))] * 2
    _both(eb, empty, [np.zeros(0)] * 2, [np.zeros(0, dtype=int)] * 2)
    boxes, scores, labels = synthetic.ensemble_rotated_lists(30, seed=7)
    ref = _both(eb, boxes, scores, labels, skip_box_thr=1.0)  # everything filtered out
    assert ref[0].shape == (0, 5)
    mixed = [boxes[0], np.zeros((0, 5)), boxes[2]]
    _both(eb, mixed, [scores[0], np.zeros(0), scores[2]], [labels[0], np.zeros(0, dtype=int), labels[2]])


def test_rotated_errors_match(eb):
    boxes, scores, labels = synthetic.ensemble_rotated_lists(10, seed=8)
    function = _own_function()
    with pytest.raises(ValueError, match="Unknown conf_type"):
        function(boxes, scores, labels, conf_type="median")
    with pytest.raises(ValueError, match="Length of boxes arrays not equal to length of scores array"):
        function(boxes, [scores[0][:5]] + scores[1:], labels)
    bad = [b.copy() for b in boxes]
    bad[0][0, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        function(bad, scores, labels)
