import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

import fastpipo as fpp  # noqa: E402

eb = pytest.importorskip("ensemble_boxes")

CONF_TYPES = ["avg", "max", "box_and_model_avg", "absent_model_aware_avg"]


def _problem(n_per_model, n_models, weights_kind, seed=0, num_classes=3):
    boxes_list, scores_list, labels_list = synthetic.ensemble_lists(
        n_per_model, n_models=n_models, num_classes=num_classes, seed=seed
    )
    if weights_kind == "none":
        weights = None
        model_weights = np.ones(n_models)
    else:
        weights = list(np.random.default_rng(seed + 1).random(n_models) * 2 + 0.25)
        model_weights = np.array(weights)
    boxes = np.concatenate(boxes_list)
    scores = np.concatenate(scores_list)
    labels = np.concatenate(labels_list).astype(np.int64)
    model_ids = np.repeat(np.arange(n_models), n_per_model).astype(np.int64)
    return boxes_list, scores_list, labels_list, weights, (boxes, scores, labels, model_ids, model_weights)


@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("allows_overflow", [False, True])
@pytest.mark.parametrize("n_models", [1, 3, 9])
@pytest.mark.parametrize("weights_kind", ["none", "random"])
@pytest.mark.parametrize("n_per_model", [60, 700])
def test_wbf_eb_golden(conf_type, allows_overflow, n_models, weights_kind, n_per_model):
    boxes_list, scores_list, labels_list, weights, (b, s, c, ids, mw) = _problem(n_per_model, n_models, weights_kind)
    ref = eb.weighted_boxes_fusion(
        boxes_list, scores_list, labels_list, weights=weights, iou_thr=0.55, conf_type=conf_type,
        allows_overflow=allows_overflow,
    )
    got = fpp.weighted_boxes_fusion(
        b, s, c, iou_threshold=0.55, semantics="ensemble_boxes", model_ids=ids, model_weights=mw,
        conf_type=conf_type, allows_overflow=allows_overflow,
    )
    assert got.boxes.dtype == ref[0].dtype and got.scores.dtype == ref[1].dtype
    assert np.array_equal(got.boxes, ref[0])
    assert np.array_equal(got.scores, ref[1])
    assert np.array_equal(got.class_ids.astype(np.float64), ref[2])
    assert sorted(got.groups.indices.tolist()) == list(range(len(b)))


@pytest.mark.parametrize("thr", [0.0, 0.3, 0.8])
def test_wbf_eb_thresholds(thr):
    boxes_list, scores_list, labels_list, weights, (b, s, c, ids, mw) = _problem(400, 3, "random", seed=4)
    ref = eb.weighted_boxes_fusion(boxes_list, scores_list, labels_list, weights=weights, iou_thr=thr)
    got = fpp.weighted_boxes_fusion(b, s, c, iou_threshold=thr, semantics="ensemble_boxes", model_ids=ids, model_weights=mw)
    assert np.array_equal(got.boxes, ref[0]) and np.array_equal(got.scores, ref[1])


@pytest.mark.parametrize("n_models", [1, 3, 5])
@pytest.mark.parametrize("weights_kind", ["none", "random"])
@pytest.mark.parametrize("n_per_model", [60, 700])
def test_nmw_eb_golden(n_models, weights_kind, n_per_model):
    boxes_list, scores_list, labels_list, weights, (b, s, c, ids, mw) = _problem(n_per_model, n_models, weights_kind, seed=2)
    ref = eb.non_maximum_weighted(boxes_list, scores_list, labels_list, weights=weights, iou_thr=0.55)
    got = fpp.non_maximum_weighted(b, s, c, iou_threshold=0.55, model_ids=ids, model_weights=mw)
    assert got.boxes.dtype == ref[0].dtype == np.float32
    assert got.scores.dtype == ref[1].dtype
    assert np.array_equal(got.boxes, ref[0])
    assert np.array_equal(got.scores, ref[1])
    assert np.array_equal(got.class_ids.astype(np.float32), ref[2])


@pytest.mark.parametrize("conf_type", ["avg", "box_and_model_avg", "absent_model_aware_avg"])
@pytest.mark.parametrize("allows_overflow", [False, True])
@pytest.mark.parametrize("n_models", [1, 4])
@pytest.mark.parametrize("n_per_model", [50, 500])
def test_wbf_experimental_golden(conf_type, allows_overflow, n_models, n_per_model):
    boxes_list, scores_list, labels_list, weights, (b, s, c, ids, mw) = _problem(n_per_model, n_models, "random", seed=3)
    ref = eb.weighted_boxes_fusion_experimental(
        boxes_list, scores_list, labels_list, weights=weights, iou_thr=0.55, conf_type=conf_type,
        allows_overflow=allows_overflow,
    )
    got = fpp.weighted_boxes_fusion(
        b, s, c, iou_threshold=0.55, semantics="ensemble_boxes", clustering="seed", model_ids=ids,
        model_weights=mw, conf_type=conf_type, allows_overflow=allows_overflow,
    )
    assert got.boxes.dtype == ref[0].dtype == np.float32
    assert np.array_equal(got.boxes, ref[0])
    assert np.array_equal(got.scores, ref[1])
    assert np.array_equal(got.class_ids.astype(np.float32), ref[2])


def test_wbf_eb_all_duplicates():
    rows = 600
    box = np.array([[0.1, 0.1, 0.4, 0.5]])
    ref = eb.weighted_boxes_fusion(
        [np.tile(box, (rows, 1))], [np.linspace(0.9, 0.2, rows)], [np.zeros(rows)], iou_thr=0.55
    )
    got = fpp.weighted_boxes_fusion(
        np.tile(box, (rows, 1)), np.linspace(0.9, 0.2, rows), None, iou_threshold=0.55, semantics="ensemble_boxes"
    )
    assert np.array_equal(got.boxes, ref[0]) and np.array_equal(got.scores, ref[1])
    # 5,000 duplicates: one cluster (the reference needs minutes for this size)
    big = fpp.weighted_boxes_fusion(
        np.tile(box, (5000, 1)), np.linspace(0.9, 0.2, 5000), None, iou_threshold=0.55, semantics="ensemble_boxes"
    )
    assert big.groups.indptr.tolist() == [0, 5000]


def test_wbf_eb_zero_scores_match_reference_nan():
    boxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.52, 0.5], [0.11, 0.1, 0.51, 0.5], [0.7, 0.7, 0.9, 0.9]])
    scores = np.array([0.0, 0.0, 0.0, 0.5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = eb.weighted_boxes_fusion([boxes], [scores], [np.zeros(4)], iou_thr=0.5)
        got = fpp.weighted_boxes_fusion(boxes, scores, None, iou_threshold=0.5, semantics="ensemble_boxes")
    assert np.isnan(ref[0]).any()
    assert np.array_equal(got.boxes, ref[0], equal_nan=True)
    assert np.array_equal(got.scores, ref[1], equal_nan=True)
