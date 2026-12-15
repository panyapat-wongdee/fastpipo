"""Guards against quadratic behavior on inputs that once were slow. The limits are several times the
measured time, so they only fail on a real regression."""

import os
import time

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import ensemble_boxes as fpp_eb

pytestmark = [
    pytest.mark.skipif(os.environ.get("CIBUILDWHEEL") == "1", reason="wall-clock guards do not run inside cibuildwheel"),
    # CI runs these serially, after the pytest-xdist run of everything else (`-m wallclock`): with every core busy,
    # their limits would measure the load of the machine.
    pytest.mark.wallclock,
]


def _timed(fn):
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def test_wbf_many_duplicates_is_not_quadratic():
    n = 20000
    box = np.array([[0.1, 0.1, 0.4, 0.5]])
    result, seconds = _timed(
        lambda: fpp_eb.weighted_boxes_fusion([np.tile(box, (n, 1))], [np.linspace(0.9, 0.2, n)], [np.zeros(n)])
    )
    assert len(result[1]) == 1
    assert seconds < 0.3, f"{seconds:.2f} s"


def test_soft_nms_cost_does_not_grow_with_the_number_of_classes():
    """The same boxes split into four times as many classes must not cost much more. Every bucket
    once allocated an array of the size of the whole input (2.4 times slower with 12,000 classes)."""
    rng = np.random.default_rng(0)
    n = 400000
    xy = rng.random((n, 2)) * 0.9
    boxes = np.hstack([xy, xy + 0.01])
    scores = rng.random(n)

    def run(classes):
        ids = np.random.default_rng(1).integers(0, classes, n)
        return min(_timed(lambda: fpp.soft_nms(boxes, scores, ids, semantics="ensemble_boxes"))[1] for _ in range(3))

    few, many = run(3000), run(12000)
    assert many < 1.8 * few, f"3000 classes {few:.2f} s, 12000 classes {many:.2f} s"


def test_fusion_with_one_huge_box_is_not_quadratic():
    rng = np.random.default_rng(1)
    n = 40000
    xy = rng.random((n, 2)) * 0.9
    boxes = np.vstack([np.hstack([xy, xy + 0.005]), [[-5e7, 0.0, 5e7, 1.0]]])
    scores = rng.random(n + 1)
    for semantics in ("ensemble_boxes", "supervision"):
        _, seconds = _timed(lambda: fpp.weighted_boxes_fusion(boxes, scores, None, semantics=semantics))
        assert seconds < 0.4, f"{semantics}: {seconds:.2f} s"


def test_oriented_fusion_cost_does_not_grow_with_the_number_of_labels():
    """Rows were once split by label with one mask per label over all rows (20 s for 100,000 boxes in 50,000
    labels, 1 s after grouping once)."""
    import sys
    from pathlib import Path

    from benchmarks.harness import synthetic

    for make, fuse in ((synthetic.ensemble_rotated_lists, fpp_eb.weighted_boxes_fusion_rotated),
                       (synthetic.ensemble_quad_lists, fpp_eb.weighted_boxes_fusion_quadrangle)):
        boxes, scores, _ = make(20000, 3, seed=1)
        labels = [np.random.default_rng(i).integers(0, 30000, len(b)) for i, b in enumerate(boxes)]
        _, seconds = _timed(lambda: fuse(boxes, scores, labels))
        assert seconds < 6.0, f"{make.__name__}: {seconds:.2f} s"
