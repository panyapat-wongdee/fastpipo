"""Arrays in the other byte order (read from big-endian files) give the result of the same values in native order."""

import numpy as np
import pytest

import fastpipo as fpp

BOXES = np.array([[1e6 + 0.123456, 0, 1e6 + 10.1, 10], [1e6 + 1.123456789, 0, 1e6 + 11, 10], [50, 5, 59.3, 9]])
SCORES = np.array([0.9, 0.8, 0.7])


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("name", ["nms", "greedy_nmm", "nmm", "weighted_boxes_fusion", "non_maximum_weighted"])
def test_boxes_and_scores(name, dtype):
    function = getattr(fpp, name)
    native = function(BOXES.astype("<" + dtype), SCORES.astype("<" + dtype))
    swapped = function(BOXES.astype(">" + dtype), SCORES.astype(">" + dtype))
    assert swapped.boxes.dtype == native.boxes.dtype
    assert np.array_equal(swapped.boxes, native.boxes) and np.array_equal(swapped.scores, native.scores)


def test_classify_logits():
    logits = np.array([[1.0, 1.0 + 1e-12, 0.5]])
    native, swapped = (fpp.classify(logits.astype(t), activation="none", top_k=3) for t in ("<f8", ">f8"))
    assert swapped.scores.dtype == native.scores.dtype
    assert np.array_equal(swapped.indices, native.indices) and np.array_equal(swapped.scores, native.scores)
