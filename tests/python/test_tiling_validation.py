"""Input validation for tile_grid, crop_tiles and Tiles."""

import numpy as np
import pytest

import fastpipo as fpp


@pytest.mark.parametrize("shape", [(3, 1000, 1000), (0, 100), (100, 0), (-1, 100), (1000.0, 1000), (True, 1000), (100,)])
def test_bad_image_shape(shape):
    with pytest.raises(ValueError):
        fpp.tile_grid(shape, 512)


@pytest.mark.parametrize("size", [0, -1, (512,), 512.0, (512, 0), True])
def test_bad_tile_size(size):
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), size)


@pytest.mark.parametrize("ratio", [1.0, 1.5, -0.1, float("nan"), float("inf"), (0.2, 1.0)])
def test_bad_overlap_ratio(ratio):
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), 512, overlap_ratio=ratio)


def test_overlap_px_with_sahi_names_overlap_ratio():
    with pytest.raises(ValueError, match="overlap_ratio"):
        fpp.tile_grid((1000, 1000), 512, overlap_px=10)


def test_unknown_semantics():
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), 512, semantics="yolo")


def test_auto_tile_size_ignores_overlap():
    a = fpp.tile_grid((3000, 4000), None, overlap_ratio=0.5)
    b = fpp.tile_grid((3000, 4000), None)
    assert np.array_equal(a.xyxy, b.xyxy)
