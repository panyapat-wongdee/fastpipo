"""The envelope index of the oriented fusion state returns a superset of the reference candidates: fusing with the index
forced equals fusing with every cluster scanned (the scan evaluates the same prefilter and IoU)."""

import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

from fastpipo import _oriented_fusion  # noqa: E402


def _prefiltered(kind, boxes, scores, labels, weights):
    from fastpipo import ensemble_boxes as eb

    prefilter = eb._oriented_prefilter_rotated if kind == "rotated" else eb._oriented_prefilter_quadrangle
    return prefilter(boxes, scores, labels, 0.0, weights)


@st.composite
def _problem(draw):
    kind = draw(st.sampled_from(["rotated", "quadrangle"]))
    n = draw(st.integers(1, 60))
    seed = draw(st.integers(0, 10_000))
    jitter = draw(st.sampled_from([0.01, 0.05, 0.3]))
    models = draw(st.integers(1, 4))
    thr = draw(st.sampled_from([-1.0, 0.0, 0.1, 0.5, 0.9]))
    conf_type = draw(st.sampled_from(["avg", "max", "box_and_model_avg"]))
    make = synthetic.ensemble_rotated_lists if kind == "rotated" else synthetic.ensemble_quad_lists
    boxes, scores, labels = make(n, n_models=models, seed=seed, jitter=jitter, num_classes=2)
    return kind, boxes, scores, labels, thr, conf_type


@settings(max_examples=60, deadline=None)
@given(_problem())
def test_index_equals_scan(problem):
    kind, boxes, scores, labels, thr, conf_type = problem
    weights = np.ones(len(boxes))
    rows, row_labels = _prefiltered(kind, boxes, scores, labels, weights)
    index = _oriented_fusion.fuse(kind, rows, row_labels, weights, thr, conf_type, False, pair_search=1)
    scan = _oriented_fusion.fuse(kind, rows, row_labels, weights, thr, conf_type, False, pair_search=2)
    for a, b in zip(index, scan):
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)
