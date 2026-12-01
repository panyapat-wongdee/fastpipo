"""Input validation, dtype policy and empty-input handling."""

import logging

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _api


def test_version():
    assert fpp.__version__ == "0.1.0"
    assert fpp._core.version() == fpp.__version__  # Python package and C++ module agree


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_input(dtype):
    r = fpp.greedy_nmm(np.zeros((0, 4), dtype=dtype), np.zeros(0, dtype=dtype))
    assert r.boxes.shape == (0, 4) and r.boxes.dtype == dtype
    assert r.scores.shape == (0,) and r.scores.dtype == dtype
    assert r.class_ids.shape == (0,) and r.class_ids.dtype == np.int64
    assert r.keep.shape == (0,) and r.keep.dtype == np.int64
    assert r.groups.indptr.tolist() == [0] and r.groups.indptr.dtype == np.int64
    assert r.groups.indices.shape == (0,) and r.groups.merged.dtype == np.bool_


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_rejected(bad):
    boxes = np.array([[0, 0, 10, 10], [0, 0, 5, 5]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    b = boxes.copy()
    b[1, 2] = bad
    with pytest.raises(ValueError):
        fpp.greedy_nmm(b, scores)
    s = scores.copy()
    s[0] = bad
    with pytest.raises(ValueError):
        fpp.greedy_nmm(boxes, s)


def test_nan_threshold_rejected():
    with pytest.raises(ValueError):
        fpp.greedy_nmm(np.zeros((1, 4), np.float32), np.zeros(1, np.float32), threshold=float("nan"))


@pytest.mark.parametrize(
    "boxes_shape,scores_shape",
    [((3,), (3,)), ((3, 5), (3,)), ((3, 4), (3, 1)), ((3, 4), (2,))],
)
def test_wrong_shapes(boxes_shape, scores_shape):
    with pytest.raises(ValueError):
        fpp.greedy_nmm(np.zeros(boxes_shape, np.float32), np.zeros(scores_shape, np.float32))


def test_obb_not_implemented():
    with pytest.raises(NotImplementedError, match="v0.3"):
        fpp.greedy_nmm(np.zeros((2, 4, 2), np.float32), np.zeros(2, np.float32))


def test_unknown_metric_and_semantics():
    b, s = np.zeros((1, 4), np.float32), np.zeros(1, np.float32)
    with pytest.raises(ValueError):
        fpp.greedy_nmm(b, s, metric="giou")
    with pytest.raises(ValueError):
        fpp.greedy_nmm(b, s, semantics="other")
    assert fpp.greedy_nmm(b, s, metric="IoU").boxes.shape == (1, 4)  # case-insensitive


def test_integer_boxes_converted_with_debug_log(caplog):
    boxes = np.array([[0, 0, 10, 10], [0, 0, 20, 10]], dtype=np.int32)
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        r = fpp.greedy_nmm(boxes, np.array([0.9, 0.8]), threshold=0.5, metric="iou")
    assert r.boxes.dtype == np.float32
    assert any("boxes" in m and "float32" in m for m in caplog.messages)


def test_non_contiguous_boxes_copied_with_debug_log(caplog):
    base = np.zeros((4, 8), dtype=np.float32)
    base[:, 2:4] = 10.0
    view = base[:, :4]
    assert not view.flags["C_CONTIGUOUS"]
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        r = fpp.greedy_nmm(view, np.linspace(0.9, 0.5, 4, dtype=np.float32))
    assert r.boxes.dtype == np.float32
    assert any("boxes" in m and "contiguous" in m for m in caplog.messages)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_contiguous_float_input_is_zero_copy(dtype, caplog):
    boxes = np.array([[0, 0, 10, 10], [0, 0, 20, 10]], dtype=dtype)
    scores = np.array([0.9, 0.8], dtype=dtype)
    assert _api._prepare_boxes(boxes) is boxes
    assert _api._prepare_scores(scores, 2, boxes.dtype) is scores
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        fpp.greedy_nmm(boxes, scores)
    assert caplog.messages == []


def test_class_ids_handling():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    # integer-valued floats and int32 are accepted
    for ids in (np.array([0.0, 1.0]), np.array([0, 1], dtype=np.int32)):
        r = fpp.greedy_nmm(boxes, scores, ids)
        assert r.keep.tolist() == [0, 1] and r.class_ids.tolist() == [0, 1]
    for bad in (np.array([0.5, 1.0]), np.array([np.nan, 1.0]), np.array(["a", "b"])):
        with pytest.raises(ValueError):
            fpp.greedy_nmm(boxes, scores, bad)
    with pytest.raises(ValueError):
        fpp.greedy_nmm(boxes, scores, np.array([0, 1, 2]))


def test_no_class_ids_gives_zero_classes():
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    r = fpp.greedy_nmm(boxes, np.array([0.9, 0.8], dtype=np.float32))
    assert r.class_ids.tolist() == [0, 0]


def test_inverted_boxes_never_match():
    boxes = np.array([[0, 0, 100, 100], [60, 60, 40, 40]], dtype=np.float32)
    r = fpp.greedy_nmm(boxes, np.array([0.9, 0.8], dtype=np.float32), threshold=0.1)
    assert r.keep.tolist() == [0, 1]


def test_sahi_entry_point():
    preds = np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 20, 10, 0.8, 0], [0, 0, 8, 10, 0.7, 0]], dtype=np.float32)
    r = fpp.sahi.greedy_nmm(preds, threshold=0.5, metric="iou")
    assert r.boxes.tolist() == [[0, 0, 20, 10]]
    with pytest.raises(ValueError):
        fpp.sahi.greedy_nmm(preds[:, :5])
