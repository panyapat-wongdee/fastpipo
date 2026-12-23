"""Normalization constants for preprocessing: presets, custom values, per-image statistics, quantization.

Every constant normalization is ``y = (x / divisor - mean) / std`` in float32, in that order.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np

from . import _types
from ._checks import check_bool, check_option

# name -> (divisor, mean (R, G, B), std (R, G, B)). Values only: presets never bind the channel order.
PRESETS: dict[str, tuple[float, dict[str, float], dict[str, float]]] = {
    "none": (1.0, {"r": 0.0, "g": 0.0, "b": 0.0}, {"r": 1.0, "g": 1.0, "b": 1.0}),
    "unit": (255.0, {"r": 0.0, "g": 0.0, "b": 0.0}, {"r": 1.0, "g": 1.0, "b": 1.0}),
    "signed": (255.0, {"r": 0.5, "g": 0.5, "b": 0.5}, {"r": 0.5, "g": 0.5, "b": 0.5}),
    "imagenet": (
        255.0,
        {"r": 0.485, "g": 0.456, "b": 0.406},
        {"r": 0.229, "g": 0.224, "b": 0.225},
    ),
    "imagenet_255": (
        1.0,
        {"r": 123.675, "g": 116.28, "b": 103.53},
        {"r": 58.395, "g": 57.12, "b": 57.375},
    ),
    "caffe": (
        1.0,
        {"r": 123.675, "g": 116.28, "b": 103.53},
        {"r": 1.0, "g": 1.0, "b": 1.0},
    ),
    "clip": (
        255.0,
        {"r": 0.48145466, "g": 0.4578275, "b": 0.40821073},
        {"r": 0.26862954, "g": 0.26130258, "b": 0.27577711},
    ),
}

_ARITHMETIC = ("float32", "float64")
_ORDERS = {"rgb": ("r", "g", "b"), "bgr": ("b", "g", "r"), "gray": None}


def _is_real(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _as_float32(name: str, f: float, *, positive: bool) -> None:
    """The kernel computes in float32: a value must stay finite there, and a divisor must not underflow to 0."""
    with np.errstate(over="ignore", under="ignore"):
        f32 = np.float32(f)
    if not np.isfinite(f32):
        raise ValueError(f"{name} {f} does not fit float32 (the arithmetic is float32)")
    if positive and f32 <= 0:
        raise ValueError(f"{name} {f} underflows to 0 in float32 (the arithmetic is float32)")


def _clean(name: str, v: Any, *, positive: bool) -> float | tuple[float, ...]:
    """A finite float (or a tuple of them); `positive` means strictly greater than 0."""
    items = v if isinstance(v, (tuple, list, np.ndarray)) else (v,)
    if isinstance(v, (tuple, list, np.ndarray)) and len(items) == 0:
        raise ValueError(f"{name} must not be empty")
    out = []
    for item in items:
        if not _is_real(item):
            raise ValueError(f"{name} must be a number or a tuple of numbers, got {item!r}")
        f = float(item)
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite, got {f}")
        if positive and f <= 0:
            raise ValueError(f"{name} must be greater than 0, got {f}")
        _as_float32(name, f, positive=positive)
        out.append(f)
    if isinstance(v, (tuple, list, np.ndarray)):
        if len(out) > 4:
            raise ValueError(f"{name} has {len(out)} values; at most 4 channels are supported")
        return tuple(out)
    return out[0]


class Normalize:
    """``y = (x / divisor - mean) / std``; `mean` and `std` are a scalar or a tuple in output order.

    Use :meth:`preset` for named value sets and :meth:`per_image` for statistics of each image.
    ``arithmetic="float32"`` (the default) computes in float32. ``arithmetic="float64"`` computes in float64 and rounds
    once to float32, which is what rtmlib does with its float64 constants; it needs uint8 input, float32 output and no
    quantization (the Preprocessor raises ``ValueError`` otherwise).
    """

    def __init__(self, divisor: _types.Real = 1.0, mean: Any = 0.0, std: Any = 1.0, *, arithmetic: str = "float32"):
        self._arithmetic: str = check_option(arithmetic, "arithmetic", _ARITHMETIC)
        d = _clean("divisor", divisor, positive=True)
        if isinstance(d, tuple):
            raise ValueError("divisor must be a single number")
        self._divisor: float = d
        self._mean = _clean("mean", mean, positive=False)
        self._std = _clean("std", std, positive=True)
        self._per_image = False
        self._per_channel = True
        self._eps = 0.0

    # ---- constructors -------------------------------------------------------------------

    @classmethod
    def preset(cls, name: str, output_order: str) -> "Normalize":
        name = check_option(name, "normalization preset", tuple(PRESETS))
        output_order = check_option(output_order, "output_order", tuple(_ORDERS))
        divisor, mean, std = PRESETS[name]
        colors = _ORDERS[output_order]
        if colors is None:
            if len({*mean.values()}) != 1 or len({*std.values()}) != 1:
                raise ValueError(
                    f"preset {name!r} has different values per color and cannot be used with "
                    "output_order='gray'; use fpp.Normalize(divisor, mean, std) with one value"
                )
            return cls(divisor, (mean["r"],), (std["r"],))
        return cls(divisor, tuple(mean[c] for c in colors), tuple(std[c] for c in colors))

    @classmethod
    def per_image(cls, *, per_channel: bool = True, eps: _types.Real = 1e-6) -> "Normalize":
        e = _clean("eps", eps, positive=True)
        if isinstance(e, tuple):
            raise ValueError("eps must be a single number")
        n = cls()
        n._per_image = True
        n._per_channel = check_bool(per_channel, "per_channel")
        n._eps = e
        return n

    @classmethod
    def transformers(cls, image_mean: Any, image_std: Any, rescale_factor: _types.Real = 1 / 255) -> "Normalize":
        """The constants transformers' image processors use: rescale and normalize fused into one float32 step.

        ``mean' = float32(float32(mean) * float32(1 / rescale_factor))`` and likewise for the std, applied to raw
        pixel values (divisor 1), which gives the bits of ``rescale_and_normalize`` (``VitPoseImageProcessor`` and the
        other torchvision-backend processors).
        """
        rf = _clean("rescale_factor", rescale_factor, positive=True)
        if isinstance(rf, tuple):
            raise ValueError("rescale_factor must be a single number")
        fused = np.float32(1.0 / rf)

        def fuse(name: str, v: Any) -> Any:
            c = _clean(name, v, positive=name == "image_std")
            items = c if isinstance(c, tuple) else (c,)
            out = tuple(float(np.float32(np.float32(x) * fused)) for x in items)
            return out if isinstance(c, tuple) else out[0]

        return cls(1.0, fuse("image_mean", image_mean), fuse("image_std", image_std))

    # ---- values -------------------------------------------------------------------------

    @property
    def arithmetic(self) -> str:
        return self._arithmetic

    @property
    def is_per_image(self) -> bool:
        return self._per_image

    @staticmethod
    def _expand(name: str, v: float | tuple[float, ...], channels: int) -> np.ndarray:
        if isinstance(v, tuple):
            if len(v) == 1:
                v = v * channels
            if len(v) != channels:
                raise ValueError(f"{name} has {len(v)} values but the output has {channels} channels")
            return np.asarray(v, dtype=np.float32)
        return np.full(channels, v, dtype=np.float32)

    def constants(self, out_channels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(divisor, mean, std) as float32 arrays of shape ``(out_channels,)``."""
        if self._per_image:
            raise ValueError("per-image normalization has no constants; use image_constants(valid)")
        return (
            np.full(out_channels, self._divisor, dtype=np.float32),
            self._expand("mean", self._mean, out_channels),
            self._expand("std", self._std, out_channels),
        )

    def constants64(self, out_channels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(divisor, mean, std) as float64 arrays of shape ``(out_channels,)``, for ``arithmetic="float64"``."""
        if self._per_image:
            raise ValueError("per-image normalization has no constants; use image_constants(valid)")
        return (
            np.full(out_channels, self._divisor, dtype=np.float64),
            np.asarray(self._expand64("mean", self._mean, out_channels)),
            np.asarray(self._expand64("std", self._std, out_channels)),
        )

    @staticmethod
    def _expand64(name: str, v: float | tuple[float, ...], channels: int) -> np.ndarray:
        if isinstance(v, tuple):
            if len(v) == 1:
                v = v * channels
            if len(v) != channels:
                raise ValueError(f"{name} has {len(v)} values but the output has {channels} channels")
            return np.asarray(v, dtype=np.float64)
        return np.full(channels, v, dtype=np.float64)

    def image_constants(self, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean, std) float32 ``(C,)`` of an ``(h, w, C)`` array of valid pixels (float64 statistics, ddof 0)."""
        if not self._per_image:
            raise ValueError("image_constants is only defined for Normalize.per_image()")
        v = np.asarray(valid, dtype=np.float64)
        channels = v.shape[-1]
        if self._per_channel:
            mean = v.mean(axis=(0, 1))
            std = v.std(axis=(0, 1))
        else:
            mean = np.full(channels, v.mean())
            std = np.full(channels, v.std())
        mean32 = mean.astype(np.float32)
        std32 = np.maximum(std.astype(np.float32), np.float32(self._eps))
        return mean32, std32

    # ---- plumbing -----------------------------------------------------------------------

    def to_dict(self) -> dict:
        if self._per_image:
            return {"kind": "per_image", "per_channel": self._per_channel, "eps": self._eps}

        def plain(v):
            return list(v) if isinstance(v, tuple) else v

        d = {"kind": "constant", "divisor": self._divisor, "mean": plain(self._mean), "std": plain(self._std)}
        if self._arithmetic != "float32":  # absent key: float32 (dicts written before v0.15 load unchanged)
            d["arithmetic"] = self._arithmetic
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Normalize":
        if d.get("kind") == "per_image":
            return cls.per_image(per_channel=d["per_channel"], eps=d["eps"])
        if d.get("kind") != "constant":
            raise ValueError(f"unknown normalize kind {d.get('kind')!r}")

        def back(v):
            return tuple(v) if isinstance(v, list) else v

        return cls(d["divisor"], back(d["mean"]), back(d["std"]), arithmetic=d.get("arithmetic", "float32"))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Normalize) and self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(json_key(self.to_dict()))

    def __repr__(self) -> str:
        if self._per_image:
            return f"Normalize.per_image(per_channel={self._per_channel}, eps={self._eps})"
        extra = "" if self._arithmetic == "float32" else f", arithmetic={self._arithmetic!r}"
        return f"Normalize(divisor={self._divisor}, mean={self._mean}, std={self._std}{extra})"


def json_key(d: dict) -> str:
    import json

    return json.dumps(d, sort_keys=True)


class Quantize:
    """Affine quantization of the normalized value: ``q = clip(round_half_even(y / scale) + zero_point)``."""

    def __init__(self, scale: _types.Real, zero_point: int):
        if not _is_real(scale) or not math.isfinite(float(scale)) or float(scale) <= 0:
            raise ValueError(f"scale must be a finite number greater than 0, got {scale!r}")
        _as_float32("scale", float(scale), positive=True)
        if isinstance(zero_point, (bool, np.bool_)) or not isinstance(zero_point, (int, np.integer)):
            raise ValueError(f"zero_point must be an integer, got {zero_point!r}")
        if not -(2**31) <= int(zero_point) < 2**31:
            raise ValueError(f"zero_point must fit a 32-bit integer, got {zero_point!r}")
        self.scale = float(scale)
        self.zero_point = int(zero_point)

    def to_dict(self) -> dict:
        return {"scale": self.scale, "zero_point": self.zero_point}

    @classmethod
    def from_dict(cls, d: dict) -> "Quantize":
        return cls(d["scale"], d["zero_point"])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Quantize) and self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash((self.scale, self.zero_point))

    def __repr__(self) -> str:
        return f"Quantize(scale={self.scale}, zero_point={self.zero_point})"


def resolve_normalize(normalize: "str | Normalize", output_order: str) -> Normalize:
    if isinstance(normalize, Normalize):
        return normalize
    if isinstance(normalize, str):
        return Normalize.preset(normalize, output_order)
    raise TypeError(f"normalize must be a preset name or fpp.Normalize, got {type(normalize).__name__}")
