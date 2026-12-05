"""Tied scores: the ensemble-boxes drop-ins return the reference's bits (its own `argsort` order)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402
from ensemble_reference import assert_same_run, import_reference, run_recorded  # noqa: E402

eb = import_reference()

CONF_TYPES = ["avg", "max", "box_and_model_avg", "absent_model_aware_avg"]


def _both(name, *args, **kwargs):
    ref = run_recorded(getattr(eb, name), *args, **kwargs)
    got = run_recorded(getattr(fpp_eb, name), *args, **kwargs)
    assert_same_run(ref, got, ties=False)


def _rounded(lists, decimals):
    boxes_list, scores_list, labels_list = lists
    return boxes_list, [np.round(s, decimals) for s in scores_list], labels_list


@pytest.mark.parametrize("weights_kind", ["none", "first_double"])
@pytest.mark.parametrize("size", [(300, 3), (2000, 2)])
@pytest.mark.parametrize("decimals", [1, 2])
def test_nmw_tied_scores_match(decimals, size, weights_kind):
    n, m = size
    lists = _rounded(synthetic.ensemble_lists(n, m, seed=3), decimals)
    weights = None if weights_kind == "none" else [2.0] + [1.0] * (m - 1)
    _both("non_maximum_weighted", *lists, weights=weights, iou_thr=0.55, skip_box_thr=0.05)


def test_nmw_tied_scores_interleaved_labels_match():
    boxes_list, scores_list, _ = _rounded(synthetic.ensemble_lists(300, 2, seed=3), 1)
    pattern = np.array([3, 0, 3, 1, 0])
    labels_list = [np.resize(pattern, len(b)) for b in boxes_list]
    _both("non_maximum_weighted", boxes_list, scores_list, labels_list, weights=[1, 1], iou_thr=0.55,
          skip_box_thr=0.05)


@pytest.mark.parametrize("conf_type", [c for c in CONF_TYPES if c != "max"])  # the reference raises IndexError on "max"
@pytest.mark.parametrize("decimals", [1, 2])
def test_experimental_tied_scores_match(decimals, conf_type):
    lists = _rounded(synthetic.ensemble_lists(300, 3, seed=3), decimals)
    _both("weighted_boxes_fusion_experimental", *lists, iou_thr=0.55, skip_box_thr=0.05, conf_type=conf_type)


def test_experimental_tied_scores_float_labels_match():
    boxes_list, scores_list, _ = _rounded(synthetic.ensemble_lists(300, 3, seed=3), 1)
    pool = np.array([1.2, 1.7, 3.0])
    labels_list = [pool[np.arange(len(b)) % 3] for b in boxes_list]
    _both("weighted_boxes_fusion_experimental", boxes_list, scores_list, labels_list, iou_thr=0.55,
          skip_box_thr=0.05)


@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("decimals", [1, 2])
def test_rotated_tied_scores_match(decimals, conf_type):
    lists = _rounded(synthetic.ensemble_rotated_lists(300, 3, seed=3), decimals)
    _both("weighted_boxes_fusion_rotated", *lists, iou_thr=0.55, skip_box_thr=0.05, conf_type=conf_type)


@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("decimals", [1, 2])
def test_quadrangle_tied_scores_match(decimals, conf_type):
    lists = _rounded(synthetic.ensemble_quad_lists(300, 3, seed=3), decimals)
    _both("weighted_boxes_fusion_quadrangle", *lists, iou_thr=0.55, skip_box_thr=0.05, conf_type=conf_type)


def _zeroed(lists):
    boxes_list, scores_list, labels_list = lists
    return ([b[:40] for b in boxes_list], [np.zeros(40) for _ in scores_list], [lab[:40] for lab in labels_list])


def test_rotated_zero_scores_match():
    lists = _zeroed(synthetic.ensemble_rotated_lists(60, 3, seed=3))
    _both("weighted_boxes_fusion_rotated", *lists, iou_thr=0.55, skip_box_thr=0.0)


def test_quadrangle_zero_scores_match():
    lists = _zeroed(synthetic.ensemble_quad_lists(60, 3, seed=3))
    _both("weighted_boxes_fusion_quadrangle", *lists, iou_thr=0.55, skip_box_thr=0.0)


def _nms_lists(dtype, decimals=2):
    boxes_list, scores_list, labels_list = synthetic.ensemble_lists(1000, 2, seed=3, dtype=dtype)
    return boxes_list, [np.round(s, decimals).astype(s.dtype) for s in scores_list], labels_list


@pytest.mark.parametrize("weights", [None, [2, 1]])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nms_tied_scores_match(dtype, weights):
    _both("nms", *_nms_lists(dtype), iou_thr=0.5, weights=weights)


@pytest.mark.parametrize("iou_thr", [0.3, 0.5])
def test_nms_method3_tied_scores_match(iou_thr):
    _both("nms_method", *_nms_lists(np.float64), method=3, iou_thr=iou_thr)


def test_nms_without_numba_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)
    monkeypatch.setattr(fpp_eb, "_ARGSORT_CACHE", {})
    distinct = synthetic.ensemble_lists(1000, 2, seed=3)
    ref = run_recorded(eb.nms, *distinct, iou_thr=0.5)
    got = run_recorded(fpp_eb.nms, *distinct, iou_thr=0.5)
    assert_same_run(ref, got, ties=False)
    tied = _nms_lists(np.float64)
    with pytest.warns(UserWarning, match="numba"):
        boxes, scores, labels = fpp_eb.nms(*tied, iou_thr=0.5)  # no error, a valid NMS result
    assert len(boxes) == len(scores) == len(labels) > 0


@pytest.mark.parametrize("method", [1, 2])
def test_soft_nms_ties_unchanged(method):
    _both("nms_method", *_nms_lists(np.float64), method=method, iou_thr=0.5)


def test_nms_float16_scores_raise_like_the_reference():
    boxes_list, scores_list, labels_list = synthetic.ensemble_lists(50, 1, seed=3)
    scores_list = [s.astype(np.float16) for s in scores_list]
    with pytest.raises(Exception) as ref:
        eb.nms(boxes_list, scores_list, labels_list, iou_thr=0.5)
    with pytest.raises(type(ref.value)):
        fpp_eb.nms(boxes_list, scores_list, labels_list, iou_thr=0.5)


def test_nms_without_numba_warns_when_scores_tie(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)
    monkeypatch.setattr(fpp_eb, "_ARGSORT_CACHE", {})
    with pytest.warns(UserWarning, match="numba"):
        fpp_eb.nms(*_nms_lists(np.float64), iou_thr=0.5)


def test_nms_without_numba_does_not_warn_for_distinct_scores(monkeypatch):
    import warnings

    monkeypatch.setitem(sys.modules, "numba", None)
    monkeypatch.setattr(fpp_eb, "_ARGSORT_CACHE", {})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fpp_eb.nms(*synthetic.ensemble_lists(300, 2, seed=3), iou_thr=0.5)


def test_nms_visit_order_many_labels_match():
    boxes_list, scores_list, _ = _nms_lists(np.float64)
    rng = np.random.default_rng(5)
    labels_list = [rng.integers(0, 400, len(b)) for b in boxes_list]
    _both("nms", boxes_list, scores_list, labels_list, iou_thr=0.5)
