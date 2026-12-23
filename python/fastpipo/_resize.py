"""Resize modes and the geometry they imply (sizes, crop, pads). Pure arithmetic: cv2 is imported only to resize."""

from __future__ import annotations

from collections.abc import Sequence

import logging
import math
import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _types
from ._checks import check_bool, check_option

_log = logging.getLogger("fastpipo")

_INTER_LINEAR = 1  # cv2.INTER_LINEAR; a constant of the OpenCV API, so cv2 need not be imported to name it


@dataclass(frozen=True)
class Geometry:
    resized_shape: tuple[int, int]  # (h, w) after cv2.resize
    crop: tuple[int, int]  # (x, y) offset into the resized image
    valid_shape: tuple[int, int]  # (h, w) copied into the output
    pad: tuple[int, int, int, int]  # (left, top, right, bottom) of this mode, before batch padding
    fixed_output: tuple[int, int] | None  # output (h, w) when it does not depend on the image, else None


# ---- argument validation ---------------------------------------------------------------------


def _is_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _positive_int(name: str, v: Any) -> int:
    if not _is_int(v) or int(v) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {v!r}")
    return int(v)


def _hw(name: str, v: Any) -> tuple[int, int]:
    """A positive int (square) or an (h, w) pair of positive ints."""
    if isinstance(v, (tuple, list)):
        if len(v) != 2:
            raise ValueError(f"{name} must be an int or an (h, w) pair, got {v!r}")
        return _positive_int(name, v[0]), _positive_int(name, v[1])
    n = _positive_int(name, v)
    return n, n


def _pad_value(v: Any) -> Any:
    if isinstance(v, str):
        if v != "mean":
            raise ValueError(f"pad_value must be a number, a tuple of numbers or 'mean', got {v!r}")
        return v
    items = v if isinstance(v, (tuple, list)) else (v,)
    if isinstance(v, (tuple, list)) and not (1 <= len(v) <= 4):
        raise ValueError(f"pad_value tuple must have 1 to 4 values, got {len(v)}")
    out = []
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real):
            raise ValueError(f"pad_value must be a number, a tuple of numbers or 'mean', got {item!r}")
        f = float(item)
        if not math.isfinite(f):
            raise ValueError(f"pad_value must be finite, got {f}")
        with np.errstate(over="ignore"):
            if not np.isfinite(np.float32(f)):
                raise ValueError(f"pad_value {f} does not fit float32")
        out.append(item if _is_int(item) else f)
    return tuple(out) if isinstance(v, (tuple, list)) else out[0]


def _interpolation(v: Any) -> int:
    if v is None:
        return _INTER_LINEAR
    if not _is_int(v):
        raise ValueError(f"interpolation must be a cv2 interpolation flag (an int), got {v!r}")
    return int(v)


def _check_image_size(h: int, w: int) -> None:
    if h < 1 or w < 1:
        raise ValueError(f"image must have at least one pixel per side, got {h}x{w}")


_MAX_SIDE = 32767  # cv2.resize limit; also keeps one extreme aspect ratio from allocating gigabytes


def _check_resized(shape: tuple[int, int], source: tuple[int, int]) -> None:
    if max(shape) > _MAX_SIDE:
        raise ValueError(
            f"resizing {source[0]}x{source[1]} would give {shape[0]}x{shape[1]}; a side may not exceed {_MAX_SIDE}"
            " (set max_size, or use Letterbox or Resize for images with an extreme aspect ratio)"
        )


def _py_round(v: float) -> int:
    return int(round(v))


# ---- base ------------------------------------------------------------------------------------


class _Mode:
    kind = ""
    stride = 1
    pad_value: Any = 0
    interpolation = _INTER_LINEAR

    def geometry(self, h: int, w: int) -> Geometry:  # pragma: no cover - interface
        raise NotImplementedError

    def fixed_output_shape(self) -> tuple[int, int] | None:
        """Output ``(h, w)`` when it does not depend on the image, else None."""
        return None

    def resize(self, img: np.ndarray, geom: Geometry) -> np.ndarray:
        """Resize `img` to ``geom.resized_shape`` with cv2 (imported here). Returns `img` itself when no resize is needed."""
        target = geom.resized_shape
        if tuple(img.shape[:2]) == target:
            return img
        try:
            import cv2
        except ImportError as e:  # also raised when sys.modules["cv2"] is None
            raise ImportError(
                "Resizing needs OpenCV. Install one of 'opencv-python' or 'opencv-python-headless' "
                "(not both)."
            ) from e
        src = img
        if not src.flags.c_contiguous:
            _log.debug("resize: copying non-contiguous %s input to a C-contiguous array", src.shape)
            src = np.ascontiguousarray(src)
        out = cv2.resize(src, (target[1], target[0]), interpolation=self.interpolation)
        if src.ndim == 3 and out.ndim == 2:  # cv2 drops a trailing axis of size 1
            out = out.reshape(out.shape[0], out.shape[1], 1)
        return out

    def _params(self) -> dict:  # pragma: no cover - interface
        raise NotImplementedError

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"kind": self.kind}
        for k, v in self._params().items():
            d[k] = list(v) if isinstance(v, tuple) else v
        d["pad_value"] = list(self.pad_value) if isinstance(self.pad_value, tuple) else self.pad_value
        d["interpolation"] = self.interpolation
        return d

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and other.to_dict() == self.to_dict()

    def __hash__(self) -> int:
        return hash(repr(sorted(self.to_dict().items(), key=lambda kv: kv[0])))

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.to_dict().items() if k != "kind")
        return f"{type(self).__name__}({args})"


# ---- modes -----------------------------------------------------------------------------------


class Resize(_Mode):
    """Stretch to `size` (an int, or ``(h, w)``)."""

    kind = "resize"

    def __init__(self, size: int | Sequence[int], *, interpolation: int | None = None) -> None:
        self.size = _hw("size", size)
        self.interpolation = _interpolation(interpolation)
        self.stride = 1
        self.pad_value = 0

    def geometry(self, h: int, w: int) -> Geometry:
        _check_image_size(h, w)
        return Geometry(self.size, (0, 0), self.size, (0, 0, 0, 0), self.size)

    def fixed_output_shape(self) -> tuple[int, int] | None:
        return self.size

    def _params(self) -> dict:
        return {"size": self.size}


class Letterbox(_Mode):
    """Scale to fit `size` keeping the aspect ratio, then pad.

    ``rounding="round"`` (the default) rounds the resized sides half to even as Ultralytics does; ``"floor"`` truncates
    with ``int()`` as rtmlib's YOLOX, RTMDet and RTMO preprocessing does (use it with ``center=False``, ``pad_value=114``).
    ``square=True`` pads to exactly `size`. ``square=False`` pads each axis by
    ``(size_axis - resized_axis) % stride`` (the smallest multiple of `stride` that holds the image
    when `size` is a multiple of `stride`).
    """

    kind = "letterbox"

    def __init__(self, size: int | Sequence[int], *, square: bool = True, stride: int = 32, pad_value: _types.Real | Sequence[_types.Real] | str = 114, center: bool = True, scaleup: bool = True,
                 interpolation: int | None = None, rounding: str = "round") -> None:
        self.size = _hw("size", size)
        self.rounding = check_option(rounding, "rounding", ("round", "floor"))
        self.square = check_bool(square, "square")
        self.stride = _positive_int("stride", stride)
        self.pad_value = _pad_value(pad_value)
        self.center = check_bool(center, "center")
        self.scaleup = check_bool(scaleup, "scaleup")
        self.interpolation = _interpolation(interpolation)

    def geometry(self, h: int, w: int) -> Geometry:
        _check_image_size(h, w)
        H, W = self.size
        r = min(H / h, W / w)
        if not self.scaleup:
            r = min(r, 1.0)
        cut = _py_round if self.rounding == "round" else int
        rh = min(max(1, cut(h * r)), H)
        rw = min(max(1, cut(w * r)), W)
        dh, dw = H - rh, W - rw
        if not self.square:
            dh %= self.stride
            dw %= self.stride
        if self.center:
            top, left = dh // 2, dw // 2
        else:
            top = left = 0
        pad = (left, top, dw - left, dh - top)
        return Geometry((rh, rw), (0, 0), (rh, rw), pad, self.fixed_output_shape())

    def fixed_output_shape(self) -> tuple[int, int] | None:
        return self.size if self.square else None

    def _params(self) -> dict:
        d = {"size": self.size, "square": self.square, "stride": self.stride, "center": self.center,
             "scaleup": self.scaleup}
        if self.rounding != "round":  # absent key: "round" (dicts written before v0.15 load unchanged)
            d["rounding"] = self.rounding
        return d


class ResizeShorter(_Mode):
    """Resize the shorter side to `short`, capping the longer side at `max_size` (Detectron2 ``ResizeShortestEdge``).

    No padding for one image; `stride` and `pad_value` apply to batch padding.
    """

    kind = "resize_shorter"

    def __init__(self, short: int, *, max_size: int | None = None, stride: int = 1, pad_value: _types.Real | Sequence[_types.Real] | str = 0, interpolation: int | None = None) -> None:
        self.short = _positive_int("short", short)
        self.max_size = None if max_size is None else _positive_int("max_size", max_size)
        if self.max_size is not None and self.max_size < self.short:
            raise ValueError(f"max_size ({self.max_size}) must not be smaller than short ({self.short})")
        self.stride = _positive_int("stride", stride)
        self.pad_value = _pad_value(pad_value)
        self.interpolation = _interpolation(interpolation)

    def geometry(self, h: int, w: int) -> Geometry:
        _check_image_size(h, w)
        size = self.short * 1.0
        scale = size / min(h, w)
        if h < w:
            newh, neww = size, scale * w
        else:
            newh, neww = scale * h, size
        if self.max_size is not None and max(newh, neww) > self.max_size:
            scale = self.max_size * 1.0 / max(newh, neww)
            newh, neww = newh * scale, neww * scale
        shape = (max(1, int(newh + 0.5)), max(1, int(neww + 0.5)))
        _check_resized(shape, (h, w))
        return Geometry(shape, (0, 0), shape, (0, 0, 0, 0), None)

    def _params(self) -> dict:
        return {"short": self.short, "max_size": self.max_size, "stride": self.stride}


class ResizeCrop(_Mode):
    """Resize the shorter side to `short`, then center-crop `crop` (torchvision ``Resize`` + ``CenterCrop``)."""

    kind = "resize_crop"

    def __init__(self, short: int, crop: int | Sequence[int], *, interpolation: int | None = None) -> None:
        self.short = _positive_int("short", short)
        self.crop = _hw("crop", crop)
        self.interpolation = _interpolation(interpolation)
        self.stride = 1
        self.pad_value = 0

    def geometry(self, h: int, w: int) -> Geometry:
        _check_image_size(h, w)
        short_side, long_side = (w, h) if w <= h else (h, w)
        new_long = max(1, int(self.short * long_side / short_side))
        rh, rw = (new_long, self.short) if w <= h else (self.short, new_long)
        _check_resized((rh, rw), (h, w))
        ch, cw = self.crop
        if ch > rh or cw > rw:
            raise ValueError(f"crop {self.crop} is larger than the resized image {(rh, rw)}")
        top = _py_round((rh - ch) / 2.0)
        left = _py_round((rw - cw) / 2.0)
        return Geometry((rh, rw), (left, top), (ch, cw), (0, 0, 0, 0), (ch, cw))

    def fixed_output_shape(self) -> tuple[int, int] | None:
        return self.crop

    def _params(self) -> dict:
        return {"short": self.short, "crop": self.crop}


class NoResize(_Mode):
    """Keep the size. Images of different sizes are padded when batched, using `stride` and `pad_value`."""

    kind = "no_resize"

    def __init__(self, *, stride: int = 1, pad_value: _types.Real | Sequence[_types.Real] | str = 0) -> None:
        self.stride = _positive_int("stride", stride)
        self.pad_value = _pad_value(pad_value)

    def geometry(self, h: int, w: int) -> Geometry:
        _check_image_size(h, w)
        return Geometry((h, w), (0, 0), (h, w), (0, 0, 0, 0), None)

    def resize(self, img: np.ndarray, geom: Geometry) -> np.ndarray:
        return img

    def to_dict(self) -> dict:
        return {"kind": self.kind, "stride": self.stride,
                "pad_value": list(self.pad_value) if isinstance(self.pad_value, tuple) else self.pad_value}

    def _params(self) -> dict:
        return {"stride": self.stride}


_KINDS = {c.kind: c for c in (Resize, Letterbox, ResizeShorter, ResizeCrop, NoResize)}


def resize_from_dict(d: dict) -> _Mode:
    kind = d.get("kind")
    if kind not in _KINDS:
        raise ValueError(f"unknown resize kind {kind!r}; valid kinds: {', '.join(_KINDS)}")
    args = {k: v for k, v in d.items() if k != "kind"}

    def back(v):
        return tuple(v) if isinstance(v, list) else v

    args = {k: back(v) for k, v in args.items()}
    if kind == "no_resize":
        return NoResize(stride=args["stride"], pad_value=args["pad_value"])
    interp = args.pop("interpolation", None)
    if kind == "resize":
        return Resize(args["size"], interpolation=interp)
    if kind == "letterbox":
        return Letterbox(args.pop("size"), interpolation=interp, **args)
    if kind == "resize_shorter":
        return ResizeShorter(args.pop("short"), interpolation=interp, **args)
    return ResizeCrop(args["short"], args["crop"], interpolation=interp)
