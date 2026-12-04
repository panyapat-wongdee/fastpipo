import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import fastpipo as fpp
from fastpipo import _core
from fastpipo._fusion_nd import _tie_order_nd


@st.composite
def _problem(draw):
    dim = draw(st.sampled_from([1, 3]))
    n = draw(st.integers(1, 120))
    rng = np.random.default_rng(draw(st.integers(0, 10_000)))
    lo = rng.random((n, dim)) * draw(st.sampled_from([1.0, 5.0]))
    size = rng.random((n, dim)) * draw(st.sampled_from([0.05, 0.3, 1.0])) + 0.01
    boxes = np.hstack([lo, lo + size])
    scores = rng.permutation(n) / n + 0.01  # distinct, so the order of the input cannot matter
    labels = rng.integers(0, draw(st.integers(1, 3)), n).astype(np.int64)
    models = rng.integers(0, 3, n).astype(np.int64)
    thr = draw(st.sampled_from([-0.5, 0.0, 0.2, 0.5, 0.8]))
    return dim, boxes, scores, labels, models, thr


def _as_native(dim, boxes):
    return boxes if dim == 1 else boxes.reshape(len(boxes), 2, 3)


def _run(dim, boxes, scores, labels, models, thr):
    conf = "avg"
    return fpp.weighted_boxes_fusion(
        _as_native(dim, boxes), scores, labels, iou_threshold=thr, conf_type=conf, model_ids=models,
        model_weights=np.array([1.0, 0.7, 1.3]),
    )


@settings(max_examples=60, deadline=None)
@given(_problem())
def test_clusters_partition_the_input(problem):
    dim, boxes, scores, labels, models, thr = problem
    result = _run(dim, boxes, scores, labels, models, thr)
    members = np.sort(result.groups.indices)
    assert np.array_equal(members, np.arange(len(boxes)))
    for k in range(len(result.scores)):
        group = result.groups.indices[result.groups.indptr[k] : result.groups.indptr[k + 1]]
        assert np.all(labels[group] == result.class_ids[k])


@settings(max_examples=60, deadline=None)
@given(_problem(), st.integers(0, 1000))
def test_result_does_not_depend_on_input_order(problem, seed):
    dim, boxes, scores, labels, models, thr = problem
    base = _run(dim, boxes, scores, labels, models, thr)
    perm = np.random.default_rng(seed).permutation(len(boxes))
    other = _run(dim, boxes[perm], scores[perm], labels[perm], models[perm], thr)
    assert np.array_equal(base.boxes, other.boxes, equal_nan=True)
    assert np.array_equal(base.scores, other.scores, equal_nan=True)
    assert np.array_equal(base.class_ids, other.class_ids)


@settings(max_examples=80, deadline=None)
@given(_problem())
def test_index_equals_brute_force(problem):
    dim, boxes, scores, labels, models, thr = problem
    weights = np.ones(len(boxes))
    order = _tie_order_nd(boxes, scores, labels).astype(np.int64)
    grid = _core.eb_fuse_nd(dim, boxes, scores, weights, labels, order, thr, False, False, 1)
    brute = _core.eb_fuse_nd(dim, boxes, scores, weights, labels, order, thr, False, False, 2)
    for a, b in zip(grid, brute):
        assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("dim", [1, 3])
def test_empty_input(dim):
    shape = (0, 2) if dim == 1 else (0, 2, 3)
    result = fpp.weighted_boxes_fusion(np.zeros(shape), np.zeros(0))
    assert result.boxes.shape == shape and result.scores.shape == (0,)
