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


@pytest.mark.parametrize("mode", ["blend", "center"])
def test_merge_tile_maps(mode):
    maps = [np.arange(16, dtype="<f4").reshape(4, 4) + k for k in range(2)]
    windows = np.array([[0, 0, 4, 4], [2, 0, 6, 4]])
    native = fpp.merge_tile_maps(maps, windows, mode=mode, image_shape=(4, 6))
    swapped = fpp.merge_tile_maps([m.astype(">f4") for m in maps], windows, mode=mode, image_shape=(4, 6))
    assert swapped.dtype == native.dtype and np.array_equal(swapped, native)


def test_weight_boxes_of_oriented_boxes():
    corners = np.array([[[0, 0], [10, 0], [10, 5], [0, 5]], [[1, 0], [11, 0], [11, 5], [1, 5]]], np.float32)
    weights = np.array([[0, 0, 10, 5], [1, 0, 11, 5]], "<f4")
    scores = np.array([0.9, 0.8], np.float32)
    native, swapped = (fpp.greedy_nmm(corners, scores, threshold=0.5, weight_boxes=w) for w in (weights, weights.astype(">f4")))
    assert swapped.xyxy.dtype == native.xyxy.dtype == np.float32
    assert np.array_equal(swapped.xyxy, native.xyxy) and np.array_equal(swapped.scores, native.scores)
