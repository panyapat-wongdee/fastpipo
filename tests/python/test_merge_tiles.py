"""merge_tiles: shift, clamp, validity filter, index mapping and validation. No SAHI needed."""

import logging

import numpy as np
import pytest

import fastpipo as fpp


def f32(rows):
    return np.asarray(rows, dtype=np.float32)


def test_shift_by_tile_offset():
    boxes = f32([[0, 0, 10, 10], [1, 2, 11, 12]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8]), None, [1, 1], [[0, 0], [100, 200]], threshold=0.5)
    assert r.boxes.tolist() == [[0, 0, 10, 10], [101, 202, 111, 212]]
    assert r.keep.tolist() == [0, 1]


def test_duplicates_across_tiles_merge():
    # The same object seen by two overlapping tiles.
    boxes = f32([[100, 0, 110, 10], [0, 0, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8]), None, [1, 1], [[0, 0], [100, 0]], metric="iou")
    assert r.keep.tolist() == [0]
    assert r.boxes.tolist() == [[100, 0, 110, 10]]
    assert r.groups.indices.tolist() == [1] and r.groups.merged.tolist() == [True]


def test_tile_order_is_the_final_tie_break():
    # Identical boxes and scores after the shift: the earlier row wins.
    boxes = f32([[100, 0, 110, 10], [0, 0, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.5, 0.5]), None, [1, 1], [[0, 0], [100, 0]], metric="iou")
    assert r.keep.tolist() == [0] and r.groups.indices.tolist() == [1]
    r = fpp.merge_tiles(boxes[::-1], f32([0.5, 0.5]), None, [1, 1], [[100, 0], [0, 0]], metric="iou")
    assert r.keep.tolist() == [0] and r.groups.indices.tolist() == [1]


def test_clamp_to_full_shape_in_tile_coordinates():
    # full_shape = (height 50, width 200). SAHI clamps before shifting.
    boxes = f32([[190, 0, 260, 10], [250, 0, 300, 10], [-5, -5, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8, 0.7]), None, [3], [[0, 0]], full_shape=(50, 200), threshold=0.99)
    # row 1 starts past the right edge: x1 = x2 = 200 after clamping, so it is dropped
    assert r.keep.tolist() == [0, 2]
    assert r.boxes.tolist() == [[190, 0, 200, 10], [0, 0, 10, 10]]


def test_clamp_applies_before_the_shift():
    # x2 = 260 is clamped to 200 first, then the offset 100 is added.
    r = fpp.merge_tiles(f32([[190, 0, 260, 10]]), f32([0.9]), None, [1], [[100, 0]], full_shape=(50, 200))
    assert r.boxes.tolist() == [[290, 0, 300, 10]]


def test_without_full_shape_only_lower_clamp_and_validity():
    boxes = f32([[-5, -5, 10, 10], [250, 0, 300, 10], [5, 5, 5, 9], [8, 8, 3, 3]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8, 0.7, 0.6]), None, [4], [[0, 0]], threshold=0.99)
    assert r.keep.tolist() == [0, 1]
    assert r.boxes.tolist() == [[0, 0, 10, 10], [250, 0, 300, 10]]


def test_indices_refer_to_input_rows_after_drops(caplog):
    # row 1 is dropped (zero width); row 3 duplicates row 2 and merges into it.
    boxes = f32([[0, 0, 10, 10], [5, 5, 5, 9], [50, 50, 60, 60], [50, 50, 60, 60]])
    scores = f32([0.9, 0.8, 0.7, 0.6])
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        r = fpp.merge_tiles(boxes, scores, None, [4], [[0, 0]], metric="iou")
    assert r.keep.tolist() == [0, 2]
    assert r.groups.indptr.tolist() == [0, 0, 1]
    assert r.groups.indices.tolist() == [3]
    assert any("dropped 1 of 4" in m for m in caplog.messages)


def test_nothing_dropped_equals_greedy_nmm_on_shifted_boxes():
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 400, (300, 2))
    wh = rng.uniform(5, 60, (300, 2))
    tile_boxes = np.round(np.concatenate([base, base + wh], axis=1) * 64) / 64
    boxes = tile_boxes.astype(np.float32)
    scores = rng.uniform(0.1, 0.99, 300).astype(np.float32)
    cls = rng.integers(0, 3, 300)
    counts = [100, 100, 100]
    offsets = np.array([[0, 0], [300, 0], [0, 300]])
    shifted = boxes + np.repeat(offsets, counts, axis=0).astype(np.float32)[:, [0, 1, 0, 1]]
    expected = fpp.greedy_nmm(shifted, scores, cls, threshold=0.5, metric="ios")
    got = fpp.merge_tiles(boxes, scores, cls, counts, offsets, threshold=0.5, metric="ios")
    for name in ("boxes", "scores", "class_ids", "keep"):
        assert np.array_equal(getattr(got, name), getattr(expected, name)), name
    assert np.array_equal(got.groups.indptr, expected.groups.indptr)
    assert np.array_equal(got.groups.indices, expected.groups.indices)
    assert np.array_equal(got.groups.merged, expected.groups.merged)


def test_empty_tiles_in_counts():
    boxes = f32([[0, 0, 10, 10], [0, 0, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8]), None, [0, 2, 0], [[5, 5], [0, 0], [9, 9]], metric="iou")
    assert r.keep.tolist() == [0]


def test_all_rows_dropped_gives_empty_result():
    r = fpp.merge_tiles(f32([[5, 5, 5, 9]]), f32([0.9]), None, [1], [[0, 0]])
    assert r.boxes.shape == (0, 4) and r.boxes.dtype == np.float64  # sahi semantics: SAHI's float64 values
    assert r.keep.shape == (0,) and r.groups.indptr.tolist() == [0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_input(dtype):
    r = fpp.merge_tiles(np.zeros((0, 4), dtype), np.zeros(0, dtype), None, [0], [[0, 0]])
    assert r.boxes.shape == (0, 4) and r.boxes.dtype == np.float64
    r = fpp.merge_tiles(np.zeros((0, 4), dtype), np.zeros(0, dtype), None, [], np.zeros((0, 2)))
    assert r.keep.shape == (0,)


def test_float64_input_keeps_dtype():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float64)
    r = fpp.merge_tiles(boxes, np.array([0.9, 0.8]), None, [1, 1], [[0, 0], [0, 0]], metric="iou")
    assert r.boxes.dtype == np.float64 and r.keep.tolist() == [0]


def test_class_ids_follow_rows():
    boxes = f32([[0, 0, 10, 10], [0, 0, 10, 10], [200, 0, 210, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8, 0.7]), np.array([1, 2, 3]), [3], [[0, 0]], threshold=0.5)
    assert r.keep.tolist() == [0, 1, 2] and r.class_ids.tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "counts,offsets",
    [
        ([1, 2], [[0, 0], [0, 0]]),  # counts sum to 3, boxes has 2 rows
        ([1, 1], [[0, 0]]),  # offsets rows != T
        ([1, 1], [[0, 0, 0], [0, 0, 0]]),  # wrong offset width
        ([-1, 3], [[0, 0], [0, 0]]),  # negative count
        ([1.0, 1.0], [[0, 0], [0, 0]]),  # non-integer dtype counts
        ([[1, 1]], [[0, 0]]),  # counts not 1-D
    ],
)
def test_bad_tile_arguments(counts, offsets):
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]] * 2), f32([0.9, 0.8]), None, counts, offsets)


@pytest.mark.parametrize("bad", [0.5, float("nan"), float("inf"), 2.0**53 + 2, -(2.0**53) - 2])
def test_bad_offsets(bad):
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([0.9]), None, [1], np.array([[bad, 0]], dtype=np.float64))


def test_large_offsets_are_exact_in_the_result():
    """The shift is done in float64 (as SAHI's ObjectPrediction coordinates); only matching uses float32."""
    r = fpp.merge_tiles(f32([[0.25, 0, 10, 10]]), f32([0.9]), None, [1], [[2**24 + 2, 0]])
    assert r.boxes.dtype == np.float64 and r.boxes.tolist() == [[2**24 + 2.25, 0, 2**24 + 12, 10]]


def test_large_offsets_allowed_for_float64():
    r = fpp.merge_tiles(np.array([[0.0, 0, 10, 10]]), np.array([0.9]), None, [1], [[2**24 + 2, 0]])
    assert r.boxes.tolist() == [[2**24 + 2, 0, 2**24 + 12, 10]]


def test_offset_exactly_2_pow_24_is_allowed():
    r = fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([0.9]), None, [1], [[2**24, 0]])
    assert r.boxes[0, 0] == np.float32(2**24)


def test_nan_in_boxes_or_scores_rejected():
    boxes = f32([[0, 0, 10, np.nan]])
    with pytest.raises(ValueError):
        fpp.merge_tiles(boxes, f32([0.9]), None, [1], [[0, 0]])
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([np.nan]), None, [1], [[0, 0]])


def test_bad_full_shape():
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([0.9]), None, [1], [[0, 0]], full_shape=(0, 100))


def test_obb_not_implemented():
    with pytest.raises(NotImplementedError, match="v0.3"):
        fpp.merge_tiles(np.zeros((2, 4, 2), np.float32), np.zeros(2, np.float32), None, [2], [[0, 0]])


def test_method_and_semantics_errors():
    args = (f32([[0, 0, 10, 10]]), f32([0.9]), None, [1], [[0, 0]])
    with pytest.raises(ValueError, match="unknown method"):
        fpp.merge_tiles(*args, method="wbf")
    with pytest.raises(ValueError, match="greedy_nmm"):
        fpp.merge_tiles(*args, method="nmm", semantics="supervision")
