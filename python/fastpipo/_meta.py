"""Metadata of a preprocessed batch: maps boxes between the model input and the original image."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Iterator, cast

import numpy as np
import numpy.typing as npt

from ._api import _as_numeric
from ._checks import check_bool

_log = logging.getLogger("fastpipo")


def _prepare(boxes: Any) -> np.ndarray:
    a = _as_numeric(boxes, "boxes")
    if a.shape == (0,):  # [] or np.array([]): N = 0
        a = a.reshape(0, 4)
    if a.dtype not in (np.float32, np.float64):
        _log.debug("meta: converting %s boxes to float32", a.dtype)
        a = a.astype(np.float32)
    if a.ndim == 2 and a.shape[1] == 4:
        pass
    elif a.ndim == 3 and a.shape[1:] == (4, 2):
        pass
    else:
        raise ValueError(f"boxes must have shape (N, 4) or (N, 4, 2), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("boxes contain NaN or inf")
    return a


def _col(v: Any, dtype: np.dtype) -> np.ndarray:
    """A scalar, or a per-box array (N,) as a column that broadcasts over the coordinates of a box."""
    p = np.asarray(v, dtype=dtype)
    return p[:, None] if p.ndim == 1 else p


def _map(boxes: np.ndarray, ox, oy, sx, sy, *, to_original: bool) -> np.ndarray:
    """``x_input = x_orig * sx + ox`` (same for y); `to_original` applies the inverse."""
    dt = boxes.dtype
    ox, oy, sx, sy = _col(ox, dt), _col(oy, dt), _col(sx, dt), _col(sy, dt)
    out = np.empty_like(boxes)
    if boxes.ndim == 2:
        xs, ys = [0, 2], [1, 3]
        if to_original:
            out[:, xs] = (boxes[:, xs] - ox) / sx
            out[:, ys] = (boxes[:, ys] - oy) / sy
        else:
            out[:, xs] = boxes[:, xs] * sx + ox
            out[:, ys] = boxes[:, ys] * sy + oy
    else:
        if to_original:
            out[..., 0] = (boxes[..., 0] - ox) / sx
            out[..., 1] = (boxes[..., 1] - oy) / sy
        else:
            out[..., 0] = boxes[..., 0] * sx + ox
            out[..., 1] = boxes[..., 1] * sy + oy
    return out


def _clip(out: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, h)
    return out


def _pair(name: str, v: Any, kind: type) -> tuple:
    if not isinstance(v, (tuple, list)) or len(v) != 2:
        raise ValueError(f"{name} must be a pair, got {v!r}")
    return tuple(kind(x) for x in v)


@dataclass(frozen=True)
class ImageMeta:
    """Where one image went. All values are in pixels.

    ``orig_shape``/``resized_shape``/``output_shape``: ``(h, w)``. ``scale``: ``(sx, sy)``, the actual
    ``new / orig`` ratio after rounding. ``crop``: ``(x, y)`` offset into the resized image.
    ``pad``: ``(left, top, right, bottom)`` in the output, including ``batch_pad`` ``(right, bottom)``.
    """

    orig_shape: tuple[int, int]
    resized_shape: tuple[int, int]
    scale: tuple[float, float]
    crop: tuple[int, int]
    pad: tuple[int, int, int, int]
    batch_pad: tuple[int, int]
    output_shape: tuple[int, int]

    def __post_init__(self):
        if not all(math.isfinite(s) and s > 0 for s in self.scale):
            raise ValueError(f"scale must be finite and greater than 0, got {self.scale}")

    def _offsets(self) -> tuple[float, float]:
        return self.pad[0] - self.crop[0], self.pad[1] - self.crop[1]

    def to_original(self, boxes: npt.ArrayLike, *, clip: bool = False) -> np.ndarray:
        """Map HBB ``(N, 4)`` or OBB ``(N, 4, 2)`` boxes from the model input to the original image."""
        clip = check_bool(clip, "clip")
        a = _prepare(boxes)
        if clip and a.ndim == 3:
            raise NotImplementedError("clip=True is not implemented for oriented boxes (N, 4, 2)")
        ox, oy = self._offsets()
        out = _map(a, ox, oy, self.scale[0], self.scale[1], to_original=True)
        return _clip(out, self.orig_shape) if clip else out

    def to_input(self, boxes: npt.ArrayLike) -> np.ndarray:
        """Inverse of :meth:`to_original`."""
        a = _prepare(boxes)
        ox, oy = self._offsets()
        return _map(a, ox, oy, self.scale[0], self.scale[1], to_original=False)

    def to_dict(self) -> dict:
        return {
            "orig_shape": list(self.orig_shape),
            "resized_shape": list(self.resized_shape),
            "scale": list(self.scale),
            "crop": list(self.crop),
            "pad": list(self.pad),
            "batch_pad": list(self.batch_pad),
            "output_shape": list(self.output_shape),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ImageMeta":
        pad = d["pad"]
        if len(pad) != 4:
            raise ValueError(f"pad must have 4 values, got {pad!r}")
        return cls(
            _pair("orig_shape", d["orig_shape"], int),
            _pair("resized_shape", d["resized_shape"], int),
            _pair("scale", d["scale"], float),
            _pair("crop", d["crop"], int),
            cast("tuple[int, int, int, int]", tuple(int(x) for x in pad)),
            _pair("batch_pad", d["batch_pad"], int),
            _pair("output_shape", d["output_shape"], int),
        )


class BatchMeta(Sequence):
    """One :class:`ImageMeta` per image of a batch."""

    def __init__(self, images: Sequence[ImageMeta]) -> None:
        items = list(images)
        for i, m in enumerate(items):
            if not isinstance(m, ImageMeta):
                raise TypeError(f"images[{i}] must be an ImageMeta, got {type(m).__name__}")
        self._images = items

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, i):
        return self._images[i]

    def __iter__(self) -> Iterator[ImageMeta]:
        return iter(self._images)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BatchMeta) and self._images == other._images

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"BatchMeta({self._images!r})"

    def _gather(self, boxes: np.ndarray, image_index) -> tuple:
        n = boxes.shape[0]
        if image_index is None:
            if len(self._images) != 1:
                raise ValueError(
                    f"image_index is required when the batch has {len(self._images)} images "
                    "(an int array with one entry per box)"
                )
            m = self._images[0]
            ox, oy = m._offsets()
            return m, ox, oy, m.scale[0], m.scale[1]
        idx = np.asarray(image_index)
        if idx.size == 0:  # [] is an empty int array
            idx = idx.astype(np.int64)
        if idx.dtype.kind not in "iu" or idx.shape != (n,):
            raise ValueError(f"image_index must be an integer array of shape ({n},)")
        if n and (idx.min() < 0 or idx.max() >= len(self._images)):
            raise ValueError(f"image_index out of range for a batch of {len(self._images)} images")
        offs = np.array([m._offsets() for m in self._images], dtype=np.float64).reshape(-1, 2)
        scl = np.array([m.scale for m in self._images], dtype=np.float64).reshape(-1, 2)
        return None, offs[idx, 0], offs[idx, 1], scl[idx, 0], scl[idx, 1]

    def to_original(self, boxes: npt.ArrayLike, *, image_index: int | None = None, clip: bool = False) -> np.ndarray:
        clip = check_bool(clip, "clip")
        a = _prepare(boxes)
        if clip and a.ndim == 3:
            raise NotImplementedError("clip=True is not implemented for oriented boxes (N, 4, 2)")
        m, ox, oy, sx, sy = self._gather(a, image_index)
        out = _map(a, ox, oy, sx, sy, to_original=True)
        if not clip:
            return out
        if m is not None:
            return _clip(out, m.orig_shape)
        shapes = np.array([im.orig_shape for im in self._images], dtype=np.float64).reshape(-1, 2)
        idx = np.asarray(image_index)
        if idx.size == 0:  # [] is an empty int array
            idx = idx.astype(np.int64)
        hh = shapes[idx, 0].astype(out.dtype)[:, None]
        ww = shapes[idx, 1].astype(out.dtype)[:, None]
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, ww)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, hh)
        return out

    def to_input(self, boxes: npt.ArrayLike, *, image_index: int | None = None) -> np.ndarray:
        a = _prepare(boxes)
        _, ox, oy, sx, sy = self._gather(a, image_index)
        return _map(a, ox, oy, sx, sy, to_original=False)

    def to_dict(self) -> dict:
        return {"images": [m.to_dict() for m in self._images]}

    @classmethod
    def from_dict(cls, d: dict) -> "BatchMeta":
        return cls([ImageMeta.from_dict(x) for x in d["images"]])
