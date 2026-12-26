"""Input validation for tile_grid, crop_tiles and Tiles."""

import numpy as np
import pytest

import fastpipo as fpp


@pytest.mark.parametrize("shape", [(3, 1000, 1000), (0, 100), (100, 0), (-1, 100), (100,)])
def test_bad_image_shape(shape):
    with pytest.raises(ValueError):
        fpp.tile_grid(shape, 512)


@pytest.mark.parametrize("shape", [(1000.0, 1000), (True, 1000), 1000])
def test_wrong_type_image_shape(shape):
    with pytest.raises(TypeError):
        fpp.tile_grid(shape, 512)


@pytest.mark.parametrize("size", [0, -1, (512,), (512, 0)])
def test_bad_tile_size(size):
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), size, order="hw")


@pytest.mark.parametrize("size", [512.0, True])
def test_wrong_type_tile_size(size):
    with pytest.raises(TypeError):
        fpp.tile_grid((1000, 1000), size)


@pytest.mark.parametrize("ratio", [1.0, 1.5, -0.1, float("nan"), float("inf"), (0.2, 1.0)])
def test_bad_overlap_ratio(ratio):
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), 512, overlap_ratio=ratio, order="hw")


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


@pytest.mark.parametrize("overlap", [-1, 512, (10, 512)])
def test_bad_overlap_px(overlap):
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), 512, overlap_px=overlap, order="hw", semantics="supervision")


@pytest.mark.parametrize("overlap", [10.5, True])
def test_wrong_type_overlap_px(overlap):
    with pytest.raises(TypeError):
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


def test_zero_dim_arrays_are_scalars():
    a = fpp.tile_grid((1000, 1000), np.array(512), overlap_ratio=np.array(0.2))
    assert np.array_equal(a.xyxy, fpp.tile_grid((1000, 1000), 512, overlap_ratio=0.2).xyxy)
    with pytest.raises(TypeError):
        fpp.tile_grid((1000, 1000), np.array(512.0))
    with pytest.raises(ValueError):
        fpp.tile_grid((1000, 1000), 512, overlap_ratio=np.array(1.0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"xyxy": np.zeros((2, 3), dtype=np.int64)},
        {"xyxy": np.zeros((2, 4)), "image_shape": (10, 10)},  # float dtype
        {"xyxy": np.zeros((2, 4), dtype=np.int64), "image_shape": (3, 10, 10)},
        {"xyxy": np.zeros((2, 4), dtype=np.int64), "semantics": "yolo"},
    ],
)
def test_tiles_constructor_validates(kwargs):
    args = {"xyxy": np.zeros((1, 4), dtype=np.int64), "image_shape": (10, 10), "semantics": "sahi"}
    args.update(kwargs)
    with pytest.raises(ValueError):
        fpp.Tiles(**args)


def test_tiles_direct_construction_is_read_only():
    src = np.array([[0, 0, 5, 5]], dtype=np.int64)
    tiles = fpp.Tiles(src, [10, 10], "sahi")  # a list is normalized to a tuple
    assert tiles.image_shape == (10, 10)
    with pytest.raises(ValueError):
        tiles.xyxy.setflags(write=True)
    src[0, 0] = 9  # the caller's array is not shared
    assert tiles.xyxy[0, 0] == 0


def test_tiles_from_tile_grid_cannot_be_made_writable():
    tiles = fpp.tile_grid((1000, 1000), 512)
    with pytest.raises(ValueError):
        tiles.xyxy.setflags(write=True)


def test_tiles_equality_and_hash():
    a = fpp.tile_grid((1000, 1000), 512)
    b = fpp.tile_grid((1000, 1000), 512)
    c = fpp.tile_grid((1000, 1000), 256)
    assert a == b and hash(a) == hash(b)
    assert a != c
    assert a != fpp.tile_grid((1000, 1000), 512, overlap_px=100, semantics="supervision")
    assert {a, b, c} == {a, c}


@pytest.mark.parametrize("image, tiles, name", [
    (np.zeros((8, 8, 3)).tolist(), fpp.tile_grid((8, 8), 8), "image"),
    (None, fpp.tile_grid((8, 8), 8), "image"),
    (np.zeros((8, 8, 3)), [[0, 0, 8, 8]], "tiles"),
    (np.zeros((8, 8, 3)), None, "tiles"),
])
def test_crop_tiles_rejects_other_types(image, tiles, name):
    with pytest.raises(TypeError, match=name):
        fpp.crop_tiles(image, tiles)
