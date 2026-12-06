"""Decoders that turn model maps into masks in the original image."""

from __future__ import annotations

import logging

import numpy as np

from . import _core
from ._masks import CropMasks
from ._meta import BatchMeta, ImageMeta

_log = logging.getLogger("fastpipo")
_CHAINS = ("two_step", "direct")
# Instances per call when a crop output is built, to bound the dense working set.
_CHUNK_PIXELS = 1 << 26


def _check_chain(chain: str) -> None:
    if chain not in _CHAINS:
        raise ValueError(f"chain must be one of {_CHAINS}, got {chain!r}")


def _image_meta(meta) -> ImageMeta:
    """One `ImageMeta`, from an `ImageMeta` or a one-image `BatchMeta`."""
    if isinstance(meta, BatchMeta):
        if len(meta) != 1:
            raise ValueError(f"expected the meta of one image, got a batch of {len(meta)}")
        meta = meta[0]
    if not isinstance(meta, ImageMeta):
        raise TypeError(f"meta must be an ImageMeta or BatchMeta, got {type(meta).__name__}")
    if tuple(meta.crop) != (0, 0):
        raise ValueError(
            "mask decoding does not support ResizeCrop: the pixels cut off by the crop are unknown, "
            "so the mask outside the visible part cannot be filled (meta.crop is not (0, 0))"
        )
    return meta


def _valid_region(meta: ImageMeta) -> tuple[int, int, int, int]:
    """`(top, left, h, w)` of the resized image inside the model input, in model-input pixels."""
    top, left = int(meta.pad[1]), int(meta.pad[0])
    h, w = (int(v) for v in meta.resized_shape)
    oh, ow = (int(v) for v in meta.output_shape)
    if top < 0 or left < 0 or top + h > oh or left + w > ow or h < 1 or w < 1:
        raise ValueError("meta describes a resized image that does not fit the model input")
    return top, left, h, w


def _float_maps(a, name: str) -> np.ndarray:
    x = np.asarray(a)
    if x.dtype != np.float32:
        _log.debug("%s: converting dtype %s to float32", name, x.dtype)
        x = x.astype(np.float32)
    if not x.flags.c_contiguous:
        _log.debug("%s: copying non-contiguous input to a contiguous array", name)
        x = np.ascontiguousarray(x)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contain NaN or inf")
    return x


def _geometry(meta: ImageMeta, chain: str, map_hw: tuple[int, int]) -> tuple:
    """`(mid_h, mid_w, top, left, win_h, win_w, out_h, out_w)` for one image."""
    out_h, out_w = (int(v) for v in meta.orig_shape)
    if out_h < 1 or out_w < 1:
        raise ValueError("meta.orig_shape must be positive")
    if chain == "direct":
        if any(meta.pad) or any(meta.batch_pad):
            raise ValueError(
                "chain='direct' has no padding rule (Hugging Face post-processing does not remove "
                "padding); use chain='two_step' for letterboxed or padded input"
            )
        return map_hw[0], map_hw[1], 0, 0, map_hw[0], map_hw[1], out_h, out_w
    top, left, h, w = _valid_region(meta)
    oh, ow = (int(v) for v in meta.output_shape)
    return oh, ow, top, left, h, w, out_h, out_w


def _semantic_one(maps: np.ndarray, meta, threshold, chain: str) -> np.ndarray:
    m = _image_meta(meta)
    c, h, w = maps.shape
    if c == 1:
        if threshold is None:
            raise ValueError("a single-channel map needs `threshold` (class labels need C >= 2)")
        thr = float(threshold)
        if not np.isfinite(thr):
            raise ValueError("threshold must be finite")
        g = _geometry(m, chain, (h, w))
        return _core.decode_threshold(maps, *g, thr, 0, 1)[0].view(np.bool_)
    if threshold is not None:
        raise ValueError("`threshold` is only for single-channel maps; C >= 2 returns class labels")
    return _core.decode_argmax(maps, *_geometry(m, chain, (h, w)))


def semantic_masks(logits, meta, *, threshold=None, chain: str = "two_step"):
    """Class labels (or a boolean mask for one channel) in the original image.

    `logits` is `(C, h, w)` for one image or `(B, C, h, w)` with one meta per image. `C >= 2` gives
    an int32 label map, `C == 1` needs `threshold` and gives `value > threshold`.
    """
    _check_chain(chain)
    x = np.asarray(logits)
    if x.ndim not in (3, 4):
        raise ValueError(f"logits must have shape (C, h, w) or (B, C, h, w), got {x.shape}")
    if x.shape[-3] < 1 or x.shape[-1] < 1 or x.shape[-2] < 1:
        raise ValueError("logits must not be empty")
    x = _float_maps(x, "logits")
    if x.ndim == 3:
        return _semantic_one(x, meta, threshold, chain)
    metas = list(meta) if isinstance(meta, BatchMeta) else [meta]
    if len(metas) != x.shape[0]:
        raise ValueError(f"{x.shape[0]} images but {len(metas)} metas")
    return [_semantic_one(x[i], metas[i], threshold, chain) for i in range(x.shape[0])]


def resize_masks(masks, meta, *, threshold, chain: str = "two_step", output: str = "dense"):
    """Resize `(N, h, w)` instance maps to the original image and keep `value > threshold`."""
    _check_chain(chain)
    if output not in ("dense", "crop"):
        raise ValueError(f"output must be 'dense' or 'crop', got {output!r}")
    x = np.asarray(masks)
    if x.ndim != 3:
        raise ValueError(f"masks must have shape (N, h, w), got {x.shape}")
    thr = float(threshold)
    if not np.isfinite(thr):
        raise ValueError("threshold must be finite")
    m = _image_meta(meta)
    n, h, w = x.shape
    out_h, out_w = (int(v) for v in m.orig_shape)
    if n == 0:
        _geometry(m, chain, (max(h, 1), max(w, 1)))  # validates chain / padding
        if output == "dense":
            return np.zeros((0, out_h, out_w), np.bool_)
        return CropMasks.from_dense(np.zeros((0, out_h, out_w), np.bool_))
    if h < 1 or w < 1:
        raise ValueError("masks must not be empty")
    x = _float_maps(x, "masks")
    g = _geometry(m, chain, (h, w))
    if output == "dense":
        return _core.decode_threshold(x, *g, thr, 0, n).view(np.bool_)
    step = max(1, _CHUNK_PIXELS // (out_h * out_w))
    parts = []
    for i0 in range(0, n, step):
        d = _core.decode_threshold(x, *g, thr, i0, min(n, i0 + step)).view(np.bool_)
        parts.append(CropMasks.from_dense(d))
    return _concat_crops(parts, (out_h, out_w))


def _concat_crops(parts: list[CropMasks], image_shape: tuple[int, int]) -> CropMasks:
    if len(parts) == 1:
        return parts[0]
    data = np.concatenate([p.data for p in parts])
    lens = np.concatenate([np.diff(p.indptr) for p in parts])
    indptr = np.zeros(lens.shape[0] + 1, np.int64)
    np.cumsum(lens, out=indptr[1:])
    return CropMasks(
        data,
        indptr,
        np.concatenate([p.offsets for p in parts]),
        np.concatenate([p.shapes for p in parts]),
        image_shape,
    )
