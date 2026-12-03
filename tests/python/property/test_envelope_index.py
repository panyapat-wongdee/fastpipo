import numpy as np
from hypothesis import given, settings, strategies as st

from fastpipo import _core


@st.composite
def _problem(draw):
    n = draw(st.integers(1, 120))
    seed = draw(st.integers(0, 10_000))
    spread = draw(st.sampled_from([5.0, 20.0, 100.0]))
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2)) * spread
    wh = rng.random((n, 2)) * draw(st.sampled_from([1.0, 6.0, 40.0])) + 0.1
    boxes = np.hstack([xy, xy + wh])
    scores = np.round(rng.random(n) * draw(st.sampled_from([3, 50, 1000]))) / 1000.0
    classes = rng.integers(0, draw(st.integers(1, 3)), n).astype(np.int64)
    thr = draw(st.sampled_from([0.0, 0.2, 0.5, 0.8, 1.0]))
    metric = draw(st.sampled_from([0, 1]))
    return boxes, scores, classes, thr, metric


@settings(max_examples=120)
@given(_problem())
def test_sv_wbf_index_equals_brute_force(problem):
    boxes, scores, classes, thr, metric = problem
    index = _core.sv_wbf(boxes, scores, classes, metric, thr, 1)  # envelope index forced
    brute = _core.sv_wbf(boxes, scores, classes, metric, thr, 2)
    for a, b in zip(index, brute):
        assert np.array_equal(a, b)
