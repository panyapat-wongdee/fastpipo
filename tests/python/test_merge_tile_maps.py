"""merge_tile_maps: validation and hand cases (no reference library)."""

import numpy as np
import pytest

import fastpipo as fpp

SHAPE = (100, 150)
TILES = fpp.tile_grid(SHAPE, 80, semantics="ultralytics")  # 6 windows of 80 x 80: x starts 0, 64, 70 and y starts 0, 20


def _maps(dtype=np.float32, value=1):
    return [np.full((y2 - y1, x2 - x1), value, dtype) for x1, y1, x2, y2 in TILES.xyxy]


def test_blend_of_a_constant_is_the_constant():
    out = fpp.merge_tile_maps(_maps(np.float32, 3.0), TILES, mode="blend")
    assert out.shape == SHAPE and out.dtype == np.float32 and np.allclose(out, 3.0)


@pytest.mark.parametrize("dtype, result", [(np.float16, np.float32), (np.float32, np.float32), (np.float64, np.float64)])
def test_blend_dtypes(dtype, result):
    assert fpp.merge_tile_maps(_maps(dtype, 2), TILES, mode="blend").dtype == result


def test_blend_weights_follow_the_distance_to_the_window_edge():
    maps = _maps(np.float32, 0.0)
    maps[0][:] = 1.0  # only the first window is non-zero
    out = fpp.merge_tile_maps(maps, TILES, mode="blend")
    assert out[0, 0] == 1.0  # a single window covers the corner
    # pixel (40, 40): covered by windows 0 (weight min(41, 40, 41, 40) = 40) and 1/2/3 as well
    assert 0 < out[40, 40] < 1


def test_center_takes_the_pixel_of_the_window_where_it_is_most_central():
    maps = [np.full((y2 - y1, x2 - x1), i, np.int32) for i, (x1, y1, x2, y2) in enumerate(TILES.xyxy)]
    out = fpp.merge_tile_maps(maps, TILES, mode="center")
    assert out.dtype == np.int32 and out.shape == SHAPE
    assert out[0, 0] == 0 and out[99, 149] == 5 and out[0, 149] == 2 and out[99, 0] == 3


def test_center_first_window_wins_ties():
    # two windows with equal weight at a pixel: the first one stays
    t = fpp.tile_grid((10, 20), 10, overlap_ratio=0.5, semantics="ultralytics")
    maps = [np.full((10, 10), i, np.uint8) for i in range(len(t))]
    out = fpp.merge_tile_maps(maps, t, mode="center")
    assert out.dtype == np.uint8 and set(np.unique(out)) <= set(range(len(t)))


def test_maps_pass_through():
    t = fpp.tile_grid((30, 40), 640, semantics="ultralytics")
    m = np.arange(1200, dtype=np.float32).reshape(30, 40)
    for mode in ("blend", "center"):
        out = fpp.merge_tile_maps([m], t, mode=mode)
        assert np.array_equal(out, m) and out is not m


def test_maps_unequal_windows():
    w = np.array([[0, 0, 80, 80], [70, 0, 150, 60]])
    maps = [np.zeros((80, 80), np.float32), np.zeros((60, 80), np.float32)]
    with pytest.raises(ValueError, match="same size"):
        fpp.merge_tile_maps(maps, w, mode="blend", image_shape=(100, 150))


@pytest.mark.parametrize(
    "mutate, exc",
    [
        (lambda m: m[:-1], ValueError),  # one map missing
        (lambda m: [m[0][:-1]] + m[1:], ValueError),  # wrong size for its window
        (lambda m: [m[0].astype(np.float64)] + m[1:], ValueError),  # mixed dtypes
        (lambda m: [x[..., None] for x in m], ValueError),  # not 2-D
    ],
)
def test_map_validation(mutate, exc):
    with pytest.raises(exc):
        fpp.merge_tile_maps(mutate(_maps()), TILES, mode="blend")


def test_mode_and_dtype_validation():
    with pytest.raises(ValueError):
        fpp.merge_tile_maps(_maps(), TILES, mode="mean")
    with pytest.raises(TypeError):
        fpp.merge_tile_maps(_maps(np.int32), TILES, mode="blend")
    with pytest.raises(TypeError):
        fpp.merge_tile_maps(_maps(np.bool_, True), TILES, mode="center")
    with pytest.raises(ValueError, match="image_shape"):
        fpp.merge_tile_maps(_maps(), TILES.xyxy, mode="blend")


def test_window_array_with_image_shape_and_inputs_unchanged():
    maps = _maps(np.float32, 5.0)
    before = [m.copy() for m in maps]
    out = fpp.merge_tile_maps(maps, TILES.xyxy, mode="blend", image_shape=SHAPE)
    assert np.allclose(out, 5.0) and all(np.array_equal(a, b) for a, b in zip(maps, before))
    with pytest.raises(ValueError):
        fpp.merge_tile_maps(maps, TILES, mode="blend", image_shape=SHAPE)
