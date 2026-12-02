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


def test_supervision_requires_tile_size():
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), None, semantics="supervision")


def test_overlap_ratio_with_supervision_names_overlap_px():
    with pytest.raises(ValueError, match="overlap_px"):
        fpp.tile_grid((1000, 1000), 512, overlap_ratio=0.2, semantics="supervision")


@pytest.mark.parametrize("overlap", [-1, 10.5, 512, (10, 512), True])
def test_bad_overlap_px(overlap):
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), 512, overlap_px=overlap, semantics="supervision")


def test_supervision_default_overlap_larger_than_tile():
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), 64, semantics="supervision")


def test_crop_shape_mismatch():
    tiles = fpp.tile_grid((1000, 1000), 512)
    with pytest.raises(ValueError, match=r"\(500, 500\).*\(1000, 1000\)"):
        fpp.crop_tiles(np.zeros((500, 500, 3), dtype=np.uint8), tiles)
    with pytest.raises(ValueError, match=r"\(3, 1000\).*\(1000, 1000\)"):
        fpp.crop_tiles(np.zeros((3, 1000, 1000), dtype=np.uint8), tiles)


def test_crop_unknown_layout():
    tiles = fpp.tile_grid((1000, 1000), 512)
    with pytest.raises(ValueError):
        fpp.crop_tiles(np.zeros((1000, 1000, 3), dtype=np.uint8), tiles, layout="nhwc")


def test_with_full_image_twice():
    tiles = fpp.tile_grid((1000, 1000), 512).with_full_image()
    with pytest.raises(ValueError):
        tiles.with_full_image()


def test_auto_resolution_zero_slice_raises():
    # SAHI's automatic split gives slice_height = 1 // 2 = 0 here and its loop never ends.
    with pytest.raises(ValueError, match="automatic"):
        fpp.tile_grid((1, 2097153))
