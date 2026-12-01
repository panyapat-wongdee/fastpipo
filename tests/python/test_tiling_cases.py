"""Hand-checked tile layouts, crops and Tiles behavior (no reference library needed)."""

import numpy as np
import pytest

import fastpipo as fpp


def test_sahi_basic():
    # Confirmed once against sahi.slicing.get_slice_bboxes(1000, 1000, 512, 512, True, 0.2, 0.2).
    tiles = fpp.tile_grid((1000, 1000), 512, overlap_ratio=0.2)
    assert tiles.xyxy.tolist() == [
        [0, 0, 512, 512],
        [410, 0, 922, 512],
        [488, 0, 1000, 512],
        [0, 410, 512, 922],
        [410, 410, 922, 922],
        [488, 410, 1000, 922],
        [0, 488, 512, 1000],
        [410, 488, 922, 1000],
        [488, 488, 1000, 1000],
    ]


def test_sahi_rectangular_tile():
    # Confirmed once against get_slice_bboxes(600, 900, 256, 512, True, 0.1, 0.3).
    tiles = fpp.tile_grid((600, 900), (256, 512), overlap_ratio=(0.1, 0.3))
    assert tiles.xyxy.tolist() == [
        [0, 0, 512, 256],
        [359, 0, 871, 256],
        [388, 0, 900, 256],
        [0, 231, 512, 487],
        [359, 231, 871, 487],
        [388, 231, 900, 487],
        [0, 344, 512, 600],
        [359, 344, 871, 600],
        [388, 344, 900, 600],
    ]


def test_one_axis_smaller_than_tile():
    tiles = fpp.tile_grid((300, 2000), 512)
    assert len(tiles) > 1
    assert np.all(tiles.xyxy[:, 1] == 0)
    assert np.all(tiles.xyxy[:, 3] == 300)


def test_tile_larger_than_image():
    assert fpp.tile_grid((100, 80), 512).xyxy.tolist() == [[0, 0, 80, 100]]


def test_offsets_and_len():
    tiles = fpp.tile_grid((1000, 1000), 512)
    assert np.array_equal(tiles.offsets, tiles.xyxy[:, :2])
    assert tiles.offsets.dtype == np.int64
    assert tiles.xyxy.dtype == np.int64
    assert len(tiles) == tiles.xyxy.shape[0]
    assert tiles.image_shape == (1000, 1000)
    assert tiles.semantics == "sahi"
    assert tiles.has_full_image is False


def test_tiles_read_only():
    tiles = fpp.tile_grid((1000, 1000), 512)
    with pytest.raises(ValueError):
        tiles.xyxy[0, 0] = 1
    with pytest.raises(ValueError):
        tiles.offsets[0, 0] = 1


def test_image_shape_integer_types():
    a = fpp.tile_grid((np.int64(1000), np.int32(1000)), 512)
    b = fpp.tile_grid((1000, 1000), 512)
    assert np.array_equal(a.xyxy, b.xyxy)
    assert a.image_shape == (1000, 1000)
    assert all(type(v) is int for v in a.image_shape)
