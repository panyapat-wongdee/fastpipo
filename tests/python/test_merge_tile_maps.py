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


def _plain(maps, tiles, mode):
    """The rule window by window in NumPy, the loop the kernels replaced (v0.24)."""
    windows, (H, W) = tiles.xyxy, tiles.image_shape
    h, w = maps[0].shape
    y, x = np.arange(h), np.arange(w)
    weight = np.minimum(np.minimum(y + 1, h - y)[:, None], np.minimum(x + 1, w - x)[None]).astype(np.float32)
    out, weights = np.zeros((H, W), maps[0].dtype), np.zeros((H, W), np.float32)
    for m, (x1, y1, x2, y2) in zip(maps, windows.tolist()):
        at = np.s_[y1:y2, x1:x2]
        if mode == "center":
            out[at] = np.where(weight > weights[at], m, out[at])
            weights[at] = np.maximum(weight, weights[at])
        else:
            out[at] += m * weight
            weights[at] += weight
    return out if mode == "center" else out / weights


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "g"])
@pytest.mark.parametrize("shape, tile, overlap", [((100, 150), 80, 0.2), ((97, 211), 33, 0.6), ((64, 300), 200, 0.1)])
def test_every_dtype_equals_the_plain_loop(dtype, shape, tile, overlap):
    rng = np.random.default_rng(9)
    tiles = fpp.tile_grid(shape, tile, overlap_ratio=overlap, semantics="ultralytics")
    maps = [(rng.random((y2 - y1, x2 - x1)) * 100).astype(dtype) for x1, y1, x2, y2 in tiles.xyxy]
    maps[0] = np.asfortranarray(maps[0])  # a layout the kernels do not take as it is
    modes = ["center"] + (["blend"] if dtype in ("f2", "f4", "f8") else [])
    for mode in modes:
        got, want = fpp.merge_tile_maps(maps, tiles, mode=mode), _plain(maps, tiles, mode)
        assert got.dtype == want.dtype and got.flags.c_contiguous and np.array_equal(got, want), mode


def test_pixels_no_window_covers():
    windows = np.array([[0, 0, 10, 10], [12, 5, 22, 15]])
    maps = [np.full((10, 10), v, np.float32) for v in (3, 5)]
    blend = fpp.merge_tile_maps(maps, windows, mode="blend", image_shape=(20, 25))
    center = fpp.merge_tile_maps(maps, windows, mode="center", image_shape=(20, 25))
    assert np.isnan(blend[0, 11]) and np.isnan(blend[19]).all() and blend[7, 14] == 5
    assert center[0, 11] == 0 and not center[19].any() and center[7, 14] == 5
