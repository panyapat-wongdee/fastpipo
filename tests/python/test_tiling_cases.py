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
    tiles = fpp.tile_grid((600, 900), (256, 512), order="hw", overlap_ratio=(0.1, 0.3))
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


def _sv(shape, size, **kw):
    return fpp.tile_grid(shape, size, semantics="supervision", **kw)


def test_supervision_basic():
    # Confirmed once against InferenceSlicer._generate_offset((1000, 1000), (512, 512), (100, 100)).
    tiles = _sv((1000, 1000), 512, overlap_px=100)
    xs = [0, 412, 488]
    assert tiles.semantics == "supervision"
    assert tiles.xyxy.tolist() == [[x, y, min(x + 512, 1000), min(y + 512, 1000)] for y in xs for x in xs]


def test_supervision_zero_overlap_edges():
    tiles = _sv((1000, 1000), 512, overlap_px=0)
    assert tiles.xyxy.tolist() == [[0, 0, 512, 512], [512, 0, 1000, 512], [0, 512, 512, 1000], [512, 512, 1000, 1000]]


def test_supervision_default_overlap():
    assert np.array_equal(_sv((1000, 1000), 512).xyxy, _sv((1000, 1000), 512, overlap_px=100).xyxy)


def test_supervision_one_axis_smaller_than_tile():
    tiles = _sv((300, 2000), 512)
    assert len(tiles) > 1
    assert np.all(tiles.xyxy[:, 1] == 0)
    assert np.all(tiles.xyxy[:, 3] == 300)
    assert tiles.xyxy[:3].tolist() == [[0, 0, 512, 300], [412, 0, 924, 300], [824, 0, 1336, 300]]


def test_supervision_rectangular():
    # tile_size (h, w) = (256, 512) -> slice_wh (512, 256); overlap_px (h, w) = (10, 50) -> overlap_wh (50, 10).
    tiles = _sv((600, 900), (256, 512), overlap_px=(10, 50), order="hw")
    assert tiles.xyxy.tolist() == [
        [0, 0, 512, 256],
        [388, 0, 900, 256],
        [0, 246, 512, 502],
        [388, 246, 900, 502],
        [0, 344, 512, 600],
        [388, 344, 900, 600],
    ]


def test_crop_views():
    image = np.random.default_rng(0).integers(0, 255, (1000, 1000, 3), dtype=np.uint8)
    tiles = fpp.tile_grid(image.shape[:2], 512)
    crops = fpp.crop_tiles(image, tiles)
    assert len(crops) == len(tiles)
    for crop, (x1, y1, x2, y2) in zip(crops, tiles.xyxy.tolist()):
        assert np.array_equal(crop, image[y1:y2, x1:x2])
        assert np.shares_memory(crop, image)


def test_crop_hw():
    image = np.zeros((1000, 1000), dtype=np.uint8)
    crops = fpp.crop_tiles(image, fpp.tile_grid((1000, 1000), 512))
    assert all(c.ndim == 2 for c in crops)


def test_crop_chw():
    image = np.zeros((2, 3, 1000, 1000), dtype=np.float32)
    tiles = fpp.tile_grid((1000, 1000), 512)
    crops = fpp.crop_tiles(image, tiles, layout="chw")
    for crop, (x1, y1, x2, y2) in zip(crops, tiles.xyxy.tolist()):
        assert crop.shape == (2, 3, y2 - y1, x2 - x1)
        assert np.shares_memory(crop, image)


def test_with_full_image():
    tiles = fpp.tile_grid((1000, 1000), 512)
    full = tiles.with_full_image()
    assert len(full) == len(tiles) + 1
    assert full.xyxy[-1].tolist() == [0, 0, 1000, 1000]
    assert full.has_full_image is True
    assert full.semantics == tiles.semantics and full.image_shape == tiles.image_shape
    assert tiles.has_full_image is False and len(tiles) == 9
    assert not full.xyxy.flags.writeable
    image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    assert fpp.crop_tiles(image, full)[-1].shape == image.shape
