"""Native cases of `average_flipped_heatmaps` and `average_flipped_simcc` (no reference library)."""

import numpy as np
import pytest

import fastpipo as fpp


def test_heatmaps_hand_checked():
    maps = np.zeros((1, 2, 2, 3), np.float32)
    maps[0, 0, 0, 0] = 1.0  # joint 0 (left) at column 0
    flipped = np.zeros_like(maps)
    flipped[0, 1, 0, 2] = 0.5  # in the mirrored image it is the right joint, at column 2
    before = flipped.copy()
    got = fpp.average_flipped_heatmaps(maps, flipped, [1, 0])
    assert got[0, 0, 0].tolist() == [0.75, 0.0, 0.0] and not got[0, 1].any()
    shifted = fpp.average_flipped_heatmaps(maps, flipped, [1, 0], shift=True)
    assert shifted[0, 0, 0].tolist() == [0.75, 0.25, 0.0]  # one column to the right; column 0 stays
    np.testing.assert_array_equal(flipped, before)


def test_simcc_hand_checked():
    x, y = np.array([[[1.0, 0, 0], [0, 0, 0]]]), np.array([[[0.0, 1], [0, 0]]])
    flipped_x, flipped_y = np.array([[[0.0, 0, 0], [0, 0, 1]]]), np.array([[[0.0, 0], [0, 1]]])
    got_x, got_y = fpp.average_flipped_simcc(x, y, flipped_x, flipped_y, np.array([1, 0]))
    np.testing.assert_array_equal(got_x, x)
    np.testing.assert_array_equal(got_y, y)


def test_no_boxes():
    assert fpp.average_flipped_heatmaps([], [], [1, 0]).shape[0] == 0
    empty = np.zeros((0, 2, 8), np.float32)
    assert [a.shape for a in fpp.average_flipped_simcc(empty, empty, empty, empty, [1, 0])] == [(0, 2, 8)] * 2


@pytest.mark.parametrize("indices, error, match", [
    ([1, 0], ValueError, "one index per keypoint"),
    ([0, 1, 3], ValueError, "between 0 and 2"),
    ([-1, 1, 2], ValueError, "between 0 and 2"),
    ([1, 2, 0], ValueError, "pairs"),
    ([0.0, 1.0, 2.0], TypeError, "integers"),
    ([True, False, True], TypeError, "integers"),
])
def test_flip_indices_are_checked(indices, error, match):
    maps = np.zeros((1, 3, 4, 4), np.float32)
    with pytest.raises(error, match=match):
        fpp.average_flipped_heatmaps(maps, maps, indices)


def test_shapes_and_dtypes_must_match():
    maps = np.zeros((1, 2, 4, 4), np.float32)
    with pytest.raises(ValueError, match="same shape"):
        fpp.average_flipped_heatmaps(maps, maps[..., :3], [1, 0])
    with pytest.raises(TypeError):
        fpp.average_flipped_heatmaps(maps, maps, [1, 0], shift=1)
    x = np.zeros((1, 2, 8), np.float32)
    with pytest.raises(ValueError, match="same shape"):
        fpp.average_flipped_simcc(x, x, x[..., :4], x, [1, 0])
    with pytest.raises(ValueError, match="same dtype"):
        fpp.average_flipped_simcc(x, x, x.astype(np.float64), x, [1, 0])
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.average_flipped_simcc(x, np.full_like(x, np.nan), x, x, [1, 0])
