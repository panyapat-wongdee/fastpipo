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
