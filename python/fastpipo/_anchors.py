"""Anchor and default box generators equal to torchvision's ``AnchorGenerator`` and ``DefaultBoxGenerator``.

ONNX exports of torchvision detectors usually do not contain the anchors, so the decoders need them. Both functions
reproduce the reference bit for bit: float32 operations in the reference's order (docs/semantics.md, "v0.13
decoding rules"), computed in NumPy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import _types
from ._checks import check_bool, check_int, check_real


def _pair(value, name: str) -> tuple[int, int]:
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{name} must be a pair of (height, width), got {value!r}")
    h, w = check_int(value[0], f"{name}[0]", 1), check_int(value[1], f"{name}[1]", 1)
    return h, w


def _feature_sizes(feature_sizes) -> list[tuple[int, int]]:
    if len(feature_sizes) == 0:
        raise ValueError("feature_sizes must list at least one (height, width)")
    return [_pair(f, "feature_sizes entry") for f in feature_sizes]


def _per_level(values, count: int, name: str, nested_default: bool):
    """`values` as a tuple of per-level tuples, as ``AnchorGenerator`` normalizes ``sizes`` and ``aspect_ratios``."""
    items = list(values)
    if len(items) == 0:
        raise ValueError(f"{name} must not be empty")
    if not isinstance(items[0], (list, tuple, np.ndarray)):
        items = [(v,) for v in items] if nested_default else [tuple(items)] * count
    if len(items) != count:
        raise ValueError(f"{name} has {len(items)} levels but feature_sizes has {count}")
    out = []
    for level in items:
        if len(level) == 0:
            raise ValueError(f"{name} has an empty level")
        out.append(tuple(level))
    return tuple(out)


def _cell_anchors(sizes: Sequence[float], ratios: Sequence[float]) -> np.ndarray:
    """Zero-centered anchors of one level, ratio-major then size, float32 ``(len(ratios) * len(sizes), 4)``."""
    scales = np.asarray(sizes, dtype=np.float32)
    ar = np.asarray(ratios, dtype=np.float32)
    h_ratios = np.sqrt(ar)
    w_ratios = np.float32(1) / h_ratios
    ws = (w_ratios[:, None] * scales[None, :]).reshape(-1)
    hs = (h_ratios[:, None] * scales[None, :]).reshape(-1)
    base = np.stack([-ws, -hs, ws, hs], axis=1) / np.float32(2)
    return np.round(base)


def grid_anchors(
    image_size: Sequence[int],
    feature_sizes: Sequence[Sequence[int]],
    sizes: Sequence[Any],
    aspect_ratios: Sequence[Any],
) -> np.ndarray:
    """Anchors of ``torchvision.models.detection.anchor_utils.AnchorGenerator`` as a float32 ``(M, 4)`` xyxy array.

    ``image_size`` is the ``(height, width)`` of the padded batch the model ran on (the strides are
    ``image_size // feature_size`` per level, with floor division, as in torchvision); ``feature_sizes`` is the
    ``(height, width)`` of every feature map. ``sizes`` and ``aspect_ratios`` are the generator's arguments:
    one tuple per level (a flat sequence is read as in ``AnchorGenerator``). ``aspect_ratio`` is height / width.
    Rows are level-major, then cell (row-major), then anchor (aspect ratio, then size): the order in which
    ``AnchorGenerator`` concatenates them, which is the order of a detection head's outputs. The result is the same for
    every image of the batch.
    """
    image_h, image_w = _pair(image_size, "image_size")
    feats = _feature_sizes(feature_sizes)
    level_sizes = _per_level(sizes, len(feats), "sizes", True)
    level_ratios = _per_level(aspect_ratios, len(feats), "aspect_ratios", False)
    if len(level_sizes) != len(level_ratios):
        raise ValueError("sizes and aspect_ratios must have the same number of levels")
    out = []
    for (gh, gw), s, r in zip(feats, level_sizes, level_ratios):
        base = _cell_anchors(s, r)
        stride_h, stride_w = image_h // gh, image_w // gw
        shift_x = (np.arange(gw, dtype=np.int64) * stride_w).astype(np.float32)
        shift_y = (np.arange(gh, dtype=np.int64) * stride_h).astype(np.float32)
        grid_y, grid_x = np.meshgrid(shift_y, shift_x, indexing="ij")
        sx, sy = grid_x.reshape(-1), grid_y.reshape(-1)
        shifts = np.stack([sx, sy, sx, sy], axis=1)
        out.append((shifts.reshape(-1, 1, 4) + base.reshape(1, -1, 4)).reshape(-1, 4))
    return np.ascontiguousarray(np.concatenate(out).astype(np.float32, copy=False))


def ssd_default_boxes(
    image_size: Sequence[int],
    feature_sizes: Sequence[Sequence[int]],
    aspect_ratios: Sequence[Sequence[float]],
    *,
    min_ratio: _types.Real = 0.15,
    max_ratio: _types.Real = 0.9,
    scales: Sequence[float] | None = None,
    steps: Sequence[int] | None = None,
    clip: bool = True,
) -> np.ndarray:
    """Default boxes of ``torchvision.models.detection.anchor_utils.DefaultBoxGenerator`` as float32 xyxy pixels.

    Arguments are the generator's: ``aspect_ratios`` one list per feature map, ``scales`` (``len(feature_sizes) +
    1`` values, else estimated from ``min_ratio`` and ``max_ratio``), ``steps`` (one per feature map, else the
    feature map size is used) and ``clip`` (clamp the normalized width and height to [0, 1]). ``image_size`` is the
    ``(height, width)`` the boxes are scaled to. Each cell gets two boxes of aspect ratio 1 and two per extra aspect
    ratio; rows are level-major, cell (row-major), box. SSD300 is
    ``ssd_default_boxes((300, 300), sizes, [[2], [2, 3], [2, 3], [2, 3], [2], [2]], scales=[0.07, 0.15, 0.33, 0.51,
    0.69, 0.87, 1.05], steps=[8, 16, 32, 64, 100, 300])``.
    """
    image_h, image_w = _pair(image_size, "image_size")
    feats = _feature_sizes(feature_sizes)
    levels = [list(r) for r in aspect_ratios]
    if len(levels) != len(feats):
        raise ValueError(f"aspect_ratios has {len(levels)} levels but feature_sizes has {len(feats)}")
    for r in levels:
        for v in r:
            if check_real(v, "aspect_ratios entry") <= 0:
                raise ValueError("aspect_ratios entries must be positive")
    clip = check_bool(clip, "clip")
    if steps is not None:
        steps = list(steps)
        if len(steps) != len(feats):
            raise ValueError("aspect_ratios and steps should have the same length")
    n = len(feats)
    if scales is None:
        lo, hi = check_real(min_ratio, "min_ratio"), check_real(max_ratio, "max_ratio")
        if n > 1:
            span = hi - lo
            scale_list = [lo + span * k / (n - 1.0) for k in range(n)]
            scale_list.append(1.0)
        else:
            scale_list = [lo, hi]
    else:
        scale_list = [check_real(v, "scales entry") for v in scales]
        if len(scale_list) != n + 1:
            raise ValueError(f"scales needs {n + 1} values (one per feature map plus one), got {len(scale_list)}")
    boxes = []
    for k, (fh, fw) in enumerate(feats):
        s_k = scale_list[k]
        s_prime = math.sqrt(scale_list[k] * scale_list[k + 1])
        pairs = [[s_k, s_k], [s_prime, s_prime]]
        for ar in levels[k]:
            root = math.sqrt(ar)
            w, h = s_k * root, s_k / root
            pairs.extend([[w, h], [h, w]])
        wh = np.asarray(pairs, dtype=np.float32)
        if clip:
            wh = np.clip(wh, np.float32(0), np.float32(1))
        if steps is not None:
            x_f, y_f = image_w / steps[k], image_h / steps[k]
        else:
            y_f, x_f = fh, fw
        half = np.float32(0.5)
        shifts_x = (np.arange(fw, dtype=np.float32) + half) / np.float32(x_f)
        shifts_y = (np.arange(fh, dtype=np.float32) + half) / np.float32(y_f)
        sy, sx = np.meshgrid(shifts_y, shifts_x, indexing="ij")
        centers = np.stack([sx.reshape(-1), sy.reshape(-1)], axis=1)  # (cells, 2)
        cx_cy = np.repeat(centers, len(pairs), axis=0)
        sizes = np.tile(wh, (fh * fw, 1))
        boxes.append(np.concatenate([cx_cy, sizes], axis=1))
    default = np.concatenate(boxes, axis=0)
    scale = np.asarray([image_w, image_h], dtype=np.float32)
    xy, size = default[:, :2], default[:, 2:]
    out = np.concatenate([(xy - np.float32(0.5) * size) * scale, (xy + np.float32(0.5) * size) * scale], axis=-1)
    return np.ascontiguousarray(out, dtype=np.float32)


_TV_ANCHORS = {
    "retinanet_resnet50_fpn": {
        "sizes": tuple((x, int(x * 2 ** (1.0 / 3)), int(x * 2 ** (2.0 / 3))) for x in (32, 64, 128, 256, 512)),
        "aspect_ratios": ((0.5, 1.0, 2.0),) * 5,
    },
    "fcos_resnet50_fpn": {
        "sizes": ((8,), (16,), (32,), (64,), (128,)),
        "aspect_ratios": ((1.0,),) * 5,
    },
    "ssd300_vgg16": {
        "aspect_ratios": [[2], [2, 3], [2, 3], [2, 3], [2], [2]],
        "scales": [0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05],
        "steps": [8, 16, 32, 64, 100, 300],
    },
    "ssdlite320_mobilenet_v3_large": {
        "aspect_ratios": [[2, 3] for _ in range(6)],
        "min_ratio": 0.2,
        "max_ratio": 0.95,
    },
}
