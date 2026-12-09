"""Golden: ``merge_tile_maps`` against ``ultralytics.utils.ops.merge_tiles`` (8.4.222) on semantic and depth maps."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tile_windows = pytest.importorskip("ultralytics.data.utils").tile_windows
from ultralytics.utils.ops import merge_tiles  # noqa: E402

import fastpipo as fpp  # noqa: E402

CASES = [((700, 1000), 320, 0.2), ((2160, 3840), 640, 0.2), ((700, 1000), 320, 0.5), ((300, 1000), 640, 0.2)]


def _tiles(shape, tile, overlap):
    windows = tile_windows(shape, tile, overlap)
    return windows, fpp.tile_grid(shape, tile, overlap_ratio=overlap, semantics="ultralytics")


@pytest.mark.parametrize("shape, tile, overlap", CASES)
@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.int64])
def test_semantic_mask(shape, tile, overlap, dtype):
    rng = np.random.default_rng(0)
    windows, tiles = _tiles(shape, tile, overlap)
    maps = [rng.integers(0, 20, (y2 - y1, x2 - x1)).astype(dtype) for x1, y1, x2, y2 in windows]
    ref = merge_tiles([{"semantic_mask": torch.from_numpy(m)} for m in maps], windows, shape, 0.7, False, 300)["semantic_mask"]
    got = fpp.merge_tile_maps(maps, tiles, mode="center")
    assert got.dtype == ref.numpy().dtype and np.array_equal(got, ref.numpy())


@pytest.mark.parametrize("shape, tile, overlap", CASES)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_depth(shape, tile, overlap, dtype):
    rng = np.random.default_rng(1)
    windows, tiles = _tiles(shape, tile, overlap)
    maps = [rng.uniform(0.1, 20.0, (y2 - y1, x2 - x1)).astype(dtype) for x1, y1, x2, y2 in windows]
    ref = merge_tiles([{"depth": torch.from_numpy(m)} for m in maps], windows, shape, 0.7, False, 300)["depth"].numpy()
    got = fpp.merge_tile_maps(maps, tiles, mode="blend")
    assert got.dtype == ref.dtype and np.array_equal(got, ref)


def test_pass_through_returns_the_map():
    windows, tiles = _tiles((100, 200), 640, 0.2)
    m = np.random.default_rng(2).random((100, 200), dtype=np.float32)
    ref = merge_tiles([{"depth": torch.from_numpy(m)}], windows, (100, 200), 0.7, False, 300)["depth"].numpy()
    assert np.array_equal(fpp.merge_tile_maps([m], tiles, mode="blend"), ref)
