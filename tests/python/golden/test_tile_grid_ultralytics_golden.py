"""Golden: ``tile_grid(semantics="ultralytics")`` against ``ultralytics.data.utils.tile_windows`` (8.4.222)."""

import numpy as np
import pytest

pytest.importorskip("torch")
tile_windows = pytest.importorskip("ultralytics.data.utils").tile_windows

import fastpipo as fpp  # noqa: E402

OVERLAPS = [0.0, 0.1, 0.2, 0.25, 0.5, 0.75, 0.95, 0.3125, 0.1875, 0.7]  # the last four put t * (1 - o) near .5
SIZES = sorted({1, 2, 7, 100, 319, 320, 321, 500, 639, 640, 641, 1000, 1280, 1281, 1500}
               | set(np.random.default_rng(0).integers(1, 1500, 12).tolist()))


@pytest.mark.parametrize("overlap", OVERLAPS)
@pytest.mark.parametrize("tile", [320, 640])
def test_square_tile(tile, overlap):
    for h in SIZES:
        for w in SIZES:
            ref = [tuple(v) for v in tile_windows((h, w), tile, overlap)]
            got = [tuple(v) for v in fpp.tile_grid((h, w), tile, overlap_ratio=overlap, semantics="ultralytics").xyxy.tolist()]
            assert got == ref, (h, w, tile, overlap)


@pytest.mark.parametrize("overlap", OVERLAPS)
def test_pair_tile(overlap):
    for h in SIZES[::2]:
        for w in SIZES[::2]:
            ref = [tuple(v) for v in tile_windows((h, w), (480, 640), overlap)]
            got = fpp.tile_grid((h, w), (480, 640), overlap_ratio=overlap, order="hw", semantics="ultralytics")
            assert [tuple(v) for v in got.xyxy.tolist()] == ref, (h, w, overlap)


def test_half_even_rounding_cases():
    # 10 * (1 - 0.25) = 7.5 -> round() gives 8 (half to even), 10 * (1 - 0.35) = 6.5 -> 6
    for tile, overlap in [(10, 0.25), (10, 0.35), (30, 0.25), (20, 0.125)]:
        ref = [tuple(v) for v in tile_windows((100, 100), tile, overlap)]
        got = fpp.tile_grid((100, 100), tile, overlap_ratio=overlap, semantics="ultralytics")
        assert [tuple(v) for v in got.xyxy.tolist()] == ref
