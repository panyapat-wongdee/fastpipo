"""tile_grid(semantics="ultralytics"): validation and small cases (no reference library)."""

import numpy as np
import pytest

import fastpipo as fpp


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"tile_size": None}, "tile_size"),
        ({"tile_size": 640, "overlap_ratio": (0.2, 0.3), "order": "hw"}, "overlap_ratio"),
        ({"tile_size": 640, "overlap_px": 100}, "overlap_ratio"),
        ({"tile_size": 640, "overlap_ratio": 1.0}, "overlap_ratio"),
        ({"tile_size": 640, "overlap_ratio": -0.1}, "overlap_ratio"),
    ],
)
def test_ultralytics_validation(kwargs, match):
    kwargs = dict(kwargs)
    kwargs.setdefault("tile_size", None)
    with pytest.raises((ValueError, TypeError), match=match):
        fpp.tile_grid((1000, 2000), semantics="ultralytics", **kwargs)


def test_ultralytics_pair_without_order_is_type_error():
    with pytest.raises(TypeError):
        fpp.tile_grid((1000, 2000), (480, 640), semantics="ultralytics")


def test_ultralytics_small_image():
    tiles = fpp.tile_grid((300, 500), 640, semantics="ultralytics")
    assert tiles.semantics == "ultralytics"
    assert tiles.xyxy.tolist() == [[0, 0, 500, 300]]


def test_ultralytics_default_overlap():
    # stride round(640 * 0.8) = 512; starts 0, 512 and the last start 1280 - 640 = 640
    tiles = fpp.tile_grid((640, 1280), 640, semantics="ultralytics")
    assert tiles.xyxy[:, 0].tolist() == [0, 512, 640]
    explicit = fpp.tile_grid((640, 1280), 640, overlap_ratio=0.2, semantics="ultralytics")
    assert tiles == explicit


def test_ultralytics_pair_order():
    tiles = fpp.tile_grid((1000, 1000), (480, 640), order="hw", semantics="ultralytics")
    assert (tiles.xyxy[0, 2] - tiles.xyxy[0, 0], tiles.xyxy[0, 3] - tiles.xyxy[0, 1]) == (640, 480)
    swapped = fpp.tile_grid((1000, 1000), (640, 480), order="wh", semantics="ultralytics")
    assert tiles == swapped
