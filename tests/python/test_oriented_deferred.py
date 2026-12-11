"""v0.20: the oriented fusion loop with deferred corners equals the stepwise loop bit for bit.

`_loop_deferred` (C++ joins, corners computed in batches only when a later step needs them, quadrangle orders decided
in C++ away from near-ties) must give the result of `_loop_rotated` / `_loop_quadrangle`, which equal ensemble-boxes
1.0.11 (the goldens). The stepwise loop is forced by making `_deferrable` return False.
"""

import warnings

import numpy as np
import pytest

from benchmarks.harness.synthetic import ensemble_quad_lists, ensemble_rotated_lists
from fastpipo import _oriented_fusion as of
from fastpipo import ensemble_boxes as fpp_eb

KINDS = ["rotated", "quadrangle"]


def _run(kind, lists, monkeypatch, deferred, **kw):
    fn = getattr(fpp_eb, f"weighted_boxes_fusion_{kind}")
    if not deferred:
        monkeypatch.setattr(of, "_deferrable", lambda rows, rotated: False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = fn(*lists, **kw)
    monkeypatch.undo()
    return out


def _same(a, b):
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert x.tobytes() == y.tobytes()


def _lists(kind, n, seed, jitter=0.02):
    make = ensemble_rotated_lists if kind == "rotated" else ensemble_quad_lists
    boxes, scores, labels = make(n, n_models=3, num_classes=2, seed=seed, jitter=jitter)
    return boxes, scores, labels


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("thr", [0.1, 0.55, 0.9])
def test_deferred_equals_stepwise(kind, seed, thr, monkeypatch):
    lists = _lists(kind, 400, seed, jitter=0.01 if seed % 2 else 0.04)
    for conf_type in ("avg", "max", "box_and_model_avg"):
        kw = dict(iou_thr=thr, skip_box_thr=0.05, conf_type=conf_type)
        _same(_run(kind, lists, monkeypatch, True, **kw), _run(kind, lists, monkeypatch, False, **kw))


@pytest.mark.parametrize("kind", KINDS)
def test_deferred_equals_stepwise_with_weights_and_dense_clusters(kind, monkeypatch):
    boxes, scores, labels = _lists(kind, 1500, 7, jitter=0.005)
    kw = dict(iou_thr=0.55, skip_box_thr=0.1, weights=[2, 1, 0.5])
    _same(_run(kind, (boxes, scores, labels), monkeypatch, True, **kw),
          _run(kind, (boxes, scores, labels), monkeypatch, False, **kw))


def test_square_rotated_boxes_45_degrees_apart_take_the_numpy_alignment(monkeypatch):
    # both parametrizations cost the same: C++ leaves the choice to NumPy (the ALIGN code)
    boxes = [np.array([[0.5, 0.5, 0.2, 0.2, 0.0], [0.2, 0.2, 0.1, 0.1, 10.0]]),
             np.array([[0.5, 0.5, 0.2, 0.2, 45.0], [0.2, 0.2, 0.1, 0.1, 55.0]]),
             np.array([[0.5, 0.5, 0.2, 0.2, -45.0]])]
    scores = [np.array([0.9, 0.8]), np.array([0.85, 0.75]), np.array([0.7])]
    labels = [np.zeros(2), np.zeros(2), np.zeros(1)]
    lists = (boxes, scores, labels)
    _same(_run("rotated", lists, monkeypatch, True, iou_thr=0.1), _run("rotated", lists, monkeypatch, False, iou_thr=0.1))


def test_quadrangles_with_vertices_on_one_ray_take_the_numpy_order(monkeypatch):
    # degenerate quadrangles (three collinear vertices through the mean): C++ leaves the order to NumPy
    q = np.array([[0.1, 0.1, 0.2, 0.2, 0.5, 0.1, 0.1, 0.5], [0.1, 0.1, 0.2, 0.2, 0.5, 0.1, 0.1, 0.5]])
    lists = ([q, q.copy(), q + 0.001], [np.array([0.9, 0.8]), np.array([0.7, 0.6]), np.array([0.5, 0.4])],
             [np.zeros(2), np.zeros(2), np.zeros(2)])
    _same(_run("quadrangle", lists, monkeypatch, True, iou_thr=0.1),
          _run("quadrangle", lists, monkeypatch, False, iou_thr=0.1))


@pytest.mark.parametrize("kind", KINDS)
def test_zero_scores_take_the_stepwise_loop(kind):
    rows = np.zeros((4, 9 if kind == "rotated" else 12))
    rows[:, 1] = [0.5, 0.0, 0.2, 0.1]
    rows[:, 6:8] = 0.1
    assert not of._deferrable(rows, kind == "rotated")
    rows[1, 1] = 0.3
    assert of._deferrable(rows, kind == "rotated")


def test_overflowing_sums_warn_like_the_stepwise_loop_also_on_the_numpy_alignment_path(monkeypatch):
    # squares 45 degrees apart (the alignment C++ leaves to NumPy) whose weighted sums overflow to inf (huge weights)
    boxes = [np.array([[0.5, 0.5, 0.2, 0.2, 0.0]]), np.array([[0.5, 0.5, 0.2, 0.2, 45.0]])]
    scores, labels = [np.array([0.9]), np.array([0.8])], [np.zeros(1), np.zeros(1)]

    def run(deferred):
        if not deferred:
            monkeypatch.setattr(of, "_deferrable", lambda rows, rotated: False)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            out = fpp_eb.weighted_boxes_fusion_rotated(boxes, scores, labels, weights=[1e308, 1e308], iou_thr=0.0,
                                                       skip_box_thr=0.0)
        monkeypatch.undo()
        return out, sorted(str(w.message) for w in record if issubclass(w.category, RuntimeWarning))

    (a, wa), (b, wb) = run(True), run(False)
    _same(a, b)
    assert wb and wa == wb
