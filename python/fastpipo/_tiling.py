"""Tile layouts that match SAHI 0.14.1 to 0.18.0 and supervision 0.32.3 to 0.34.2 exactly (see docs/semantics.md, "Tile layout").

Shapes and sizes are ``(height, width)`` everywhere in the public API. The module imports neither
SAHI nor supervision.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import numbers
from dataclasses import dataclass

import numpy as np

from . import _types
from ._checks import check_bool, check_option

_SEMANTICS = ("sahi", "supervision", "ultralytics")
_DEFAULT_RATIO = 0.2
_DEFAULT_PX = 100


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _check_image_shape(image_shape) -> tuple[int, int]:
    try:
        items = tuple(image_shape)
    except TypeError:
        raise TypeError(f"image_shape must be (height, width), got {image_shape!r}") from None
    if len(items) != 2:
        raise ValueError(f"image_shape must be exactly (height, width), got {image_shape!r}")
    if not all(_is_int(v) for v in items):
        raise TypeError(f"image_shape entries must be integers, got {image_shape!r}")
    height, width = int(items[0]), int(items[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape entries must be positive, got {image_shape!r}")
    return height, width


def _pair(value, name, check, order):
    """Return ``(height, width)`` from a scalar or a 2-sequence, applying ``check`` to each entry.

    A pair needs ``order``: ``"hw"`` reads it as (height, width), ``"wh"`` as (width, height).
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (tuple, list, np.ndarray)):
        if order is None:
            raise TypeError(f"{name} is a pair: pass order='hw' or order='wh'")
        if len(value) != 2:
            raise ValueError(f"{name} must be a number or a pair, got {value!r}")
        first, second = value
        if order == "wh":
            first, second = second, first
    else:
        first = second = value
    return check(first, name), check(second, name)


def _check_size(value, name):
    if not _is_int(value):
        raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_px(value, name):
    if not _is_int(value):
        raise TypeError(f"{name} must be a non-negative integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _check_ratio(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number in [0, 1), got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or value >= 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value!r}")
    return value


@dataclass(frozen=True, eq=False)
class Tiles:
    """A tile layout: ``xyxy`` ``(T, 4)`` int64 (x1, y1, x2, y2) in the reference's order.

    ``image_shape`` is ``(height, width)``; ``semantics`` names the layout rule that produced it.
    """

    xyxy: np.ndarray
    image_shape: tuple
    semantics: str
    has_full_image: bool = False

    def __post_init__(self):
        arr = np.asarray(self.xyxy)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"xyxy must have shape (T, 4), got {arr.shape}")
        if arr.dtype.kind not in "iu":
            raise ValueError(f"xyxy must be an integer array, got {arr.dtype}")
        check_option(self.semantics, "semantics", _SEMANTICS)
        base = np.array(arr, dtype=np.int64)  # a private copy
        base.flags.writeable = False
        # A view of a read-only base cannot be made writable again.
        object.__setattr__(self, "xyxy", base.view())
        object.__setattr__(self, "image_shape", _check_image_shape(self.image_shape))
        object.__setattr__(self, "has_full_image", check_bool(self.has_full_image, "has_full_image"))

    @classmethod
    def _trusted(cls, xyxy: np.ndarray, image_shape: tuple, semantics: str, has_full_image: bool = False) -> "Tiles":
        """A `Tiles` from values this module already validated: a read-only int64 ``(T, 4)`` array from `_freeze`, a
        checked ``(height, width)`` of Python ints and a known semantics. Skips `__post_init__` (its checks and
        copy are the fixed cost of `tile_grid`)."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "xyxy", xyxy.view())  # a view of a read-only base cannot be made writable
        object.__setattr__(obj, "image_shape", image_shape)
        object.__setattr__(obj, "semantics", semantics)
        object.__setattr__(obj, "has_full_image", has_full_image)
        return obj

    def __eq__(self, other):
        if not isinstance(other, Tiles):
            return NotImplemented
        return (
            self.image_shape == other.image_shape
            and self.semantics == other.semantics
            and self.has_full_image == other.has_full_image
            and np.array_equal(self.xyxy, other.xyxy)
        )

    def __hash__(self):
        return hash((self.image_shape, self.semantics, self.has_full_image, self.xyxy.tobytes()))

    @property
    def offsets(self) -> np.ndarray:
        """``(T, 2)`` int64 read-only view of the (x, y) starting pixels, the ``tile_offsets`` of ``merge_tiles``."""
        return self.xyxy[:, :2]

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def with_full_image(self) -> "Tiles":
        """Return a copy with the whole image ``(0, 0, width, height)`` appended as the last tile.

        Use it to merge a full-image prediction with the tile predictions. SAHI's
        ``get_sliced_prediction`` runs the full-image pass only when there is more than one slice,
        so to match SAHI do not call this on a single-tile layout.
        """
        if self.has_full_image:
            raise ValueError("this Tiles already has the full-image tile")
        height, width = self.image_shape
        rows = np.concatenate([self.xyxy, np.array([[0, 0, width, height]], dtype=np.int64)])
        return Tiles._trusted(_freeze(rows), self.image_shape, self.semantics, True)


def _freeze(rows) -> np.ndarray:
    arr = np.array(rows, dtype=np.int64)
    if arr.ndim != 2:  # no rows: shape (0,); the copy owns its data, so the read-only flag holds
        arr = arr.reshape(-1, 4).copy()
    arr.flags.writeable = False
    return arr


def _calc_resolution_factor(resolution: int) -> int:
    # sahi: smallest expo with 2**expo >= resolution, minus one
    return max(resolution - 1, 0).bit_length() - 1


def _sahi_auto_params(height: int, width: int):
    """``(x_overlap, y_overlap, slice_width, slice_height, resolution)`` as sahi's get_auto_slice_params."""
    factor = _calc_resolution_factor(height * width)
    if factor <= 18:
        resolution = "low"
    elif 18 <= factor < 21:
        resolution = "medium"
    elif 21 <= factor < 24:
        resolution = "high"
    else:
        resolution = "ultra-high"

    if width < height:
        orientation = "vertical"
    elif width > height:
        orientation = "horizontal"
    else:
        orientation = "square"

    if resolution == "low":
        split_row = split_col = 1
        ratio: float = 1
    else:
        slide, ratio = {"medium": (1, 0.8), "high": (2, 0.4), "ultra-high": (4, 0.4)}[resolution]
        if orientation == "vertical":
            split_row, split_col = slide, slide * 2
        elif orientation == "horizontal":
            split_row, split_col = slide * 2, slide
        else:
            split_row = split_col = slide

    slice_height = height // split_col
    slice_width = width // split_row
    x_overlap = int(slice_width * ratio)
    y_overlap = int(slice_height * ratio)
    return x_overlap, y_overlap, slice_width, slice_height, resolution


def _sahi_boxes(height, width, slice_height, slice_width, y_overlap, x_overlap):
    """Literal port of sahi.slicing.get_slice_bboxes (loop and in-loop mutation included)."""
    boxes = []
    y_max = y_min = 0
    while y_max < height:
        x_min = x_max = 0
        y_max = y_min + slice_height
        while x_max < width:
            x_max = x_min + slice_width
            if y_max > height or x_max > width:
                x_max = min(width, x_max)
                y_max = min(height, y_max)
                x_min = max(0, x_max - slice_width)
                y_min = max(0, y_max - slice_height)
            boxes.append([x_min, y_min, x_max, y_max])
            x_min = x_max - x_overlap
        y_min = y_max - y_overlap
    return boxes


def _sv_axis_starts(image_size, slice_size, stride):
    """supervision's _compute_axis_starts."""
    if image_size <= slice_size:
        return [0]
    if stride == slice_size:
        return list(range(0, image_size, stride))
    last_start = image_size - slice_size
    starts = list(range(0, last_start, stride))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def _ultralytics_axis(length: int, tile: int, stride: int) -> list[int]:
    """``(*range(0, max(n - t, 0), stride), max(n - t, 0))`` of ``ultralytics.data.utils.tile_windows``."""
    last = max(length - tile, 0)
    return [*range(0, last, stride), last]


def _ultralytics_tiles(height, width, tile_size, overlap_ratio, overlap_px, order) -> Tiles:
    if overlap_px is not None:
        raise ValueError("overlap_px does not exist with semantics='ultralytics'; use overlap_ratio (one fraction)")
    if tile_size is None:
        raise ValueError("tile_size is required with semantics='ultralytics'")
    th, tw = _pair(tile_size, "tile_size", _check_size, order)
    if isinstance(overlap_ratio, (tuple, list, np.ndarray)) and not (
        isinstance(overlap_ratio, np.ndarray) and overlap_ratio.ndim == 0
    ):
        raise ValueError("overlap_ratio is one fraction for both axes with semantics='ultralytics', not a pair")
    ratio = _check_ratio(_DEFAULT_RATIO if overlap_ratio is None else overlap_ratio, "overlap_ratio")
    # Python round(): half to even, as the reference
    xs = _ultralytics_axis(width, tw, max(1, round(tw * (1 - ratio))))
    ys = _ultralytics_axis(height, th, max(1, round(th * (1 - ratio))))
    rows = [[x, y, min(x + tw, width), min(y + th, height)] for y in ys for x in xs]
    return Tiles._trusted(_freeze(rows), (height, width), "ultralytics")


def tile_grid(
    image_shape: Sequence[int], tile_size: int | Sequence[int] | None = None, *, overlap_ratio: _types.Real | Sequence[_types.Real] | None = None, overlap_px: int | Sequence[int] | None = None, order: _types.Order | None = None, semantics: _types.TileSemantics = "sahi"
) -> Tiles:
    """Tile layout of an image as SAHI or supervision would cut it.

    ``image_shape`` is exactly ``(height, width)``. ``tile_size`` is an int or a pair; ``None`` is allowed only
    for ``semantics="sahi"`` and selects SAHI's automatic resolution (overlap is then ignored, as in SAHI).

    ``semantics="sahi"`` takes ``overlap_ratio`` (float or a pair, default 0.2).
    ``semantics="supervision"`` takes ``overlap_px`` (int or a pair, default 100).

    ``semantics="ultralytics"`` (Ultralytics 8.4.222 to 8.4.259 ``tile_windows``) needs ``tile_size`` and takes one
    ``overlap_ratio`` in ``[0, 1)`` (default 0.2) for both axes; a pair or ``overlap_px`` raises ``ValueError``.

    ``order`` says how every pair argument is read: ``"hw"`` is (height, width), ``"wh"`` is (width, height), as
    ``sv.InferenceSlicer(slice_wh=..., overlap_wh=...)`` takes them. A pair without ``order`` raises
    ``TypeError``; scalars need none (``order`` is ignored for them).
    """
    height, width = _check_image_shape(image_shape)
    if order is not None:
        order = check_option(order, "order", ("hw", "wh"))
    semantics = check_option(semantics, "semantics", _SEMANTICS)

    if semantics == "sahi":
        if overlap_px is not None:
            raise ValueError("overlap_px belongs to semantics='supervision'; use overlap_ratio with semantics='sahi'")
        if tile_size is None:
            x_ov, y_ov, sw, sh, _ = _sahi_auto_params(height, width)
            if sw <= 0 or sh <= 0:
                raise ValueError(
                    f"SAHI's automatic tile size is empty for image_shape {(height, width)} "
                    "(a very thin image); pass tile_size explicitly"
                )
        else:
            sh, sw = _pair(tile_size, "tile_size", _check_size, order)
            ratio = _DEFAULT_RATIO if overlap_ratio is None else overlap_ratio
            rh, rw = _pair(ratio, "overlap_ratio", _check_ratio, order)
            y_ov, x_ov = int(rh * sh), int(rw * sw)
        return Tiles._trusted(_freeze(_sahi_boxes(height, width, sh, sw, y_ov, x_ov)), (height, width), "sahi")

    if semantics == "ultralytics":
        return _ultralytics_tiles(height, width, tile_size, overlap_ratio, overlap_px, order)

    if overlap_ratio is not None:
        raise ValueError("overlap_ratio belongs to semantics='sahi'; use overlap_px with semantics='supervision'")
    if tile_size is None:
        raise ValueError("tile_size is required with semantics='supervision' (automatic resolution is SAHI only)")
    sh, sw = _pair(tile_size, "tile_size", _check_size, order)
    oh, ow = _pair(_DEFAULT_PX if overlap_px is None else overlap_px, "overlap_px", _check_px, order)
    if oh >= sh or ow >= sw:
        raise ValueError(f"overlap_px {(oh, ow)} must be smaller than tile_size {(sh, sw)} in both dimensions")
    xs = _sv_axis_starts(width, sw, sw - ow)
    ys = _sv_axis_starts(height, sh, sh - oh)
    rows = [[x, y, min(x + sw, width), min(y + sh, height)] for y in ys for x in xs]
    return Tiles._trusted(_freeze(rows), (height, width), "supervision")


def crop_tiles(image: np.ndarray, tiles: Tiles, *, layout: str = "hwc") -> list[np.ndarray]:
    """Views of ``image`` for every tile, in tile order.

    ``layout="hwc"`` (also for 2-D images) returns ``image[y1:y2, x1:x2]``; ``layout="chw"``
    returns ``image[..., y1:y2, x1:x2]``. Only basic slicing is used, so NumPy, torch and CuPy
    arrays work and no pixels are copied. No channel conversion is done (SAHI's ``slice_image``
    converts CHW, grayscale and RGBA input; FastPiPo does not).
    """
    if layout not in ("hwc", "chw"):
        raise ValueError(f"layout must be 'hwc' or 'chw', got {layout!r}")
    if not isinstance(tiles, Tiles):
        raise TypeError(f"tiles must be an fpp.Tiles, got {type(tiles).__name__}")
    if not hasattr(image, "shape"):
        raise TypeError(f"image must be an array, got {type(image).__name__}")
    shape = tuple(image.shape)
    spatial = shape[:2] if layout == "hwc" else shape[-2:]
    if len(shape) < 2 or tuple(int(v) for v in spatial) != tuple(tiles.image_shape):
        raise ValueError(
            f"image spatial shape {tuple(spatial)} (layout={layout!r}) does not match "
            f"tiles.image_shape {tuple(tiles.image_shape)}"
        )
    boxes = tiles.xyxy.tolist()
    if layout == "hwc":
        return [image[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
    return [image[..., y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
