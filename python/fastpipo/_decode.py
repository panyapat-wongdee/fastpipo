"""Decoders that turn model maps into masks in the original image."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math

import numpy as np
import numpy.typing as npt

from . import _types
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import _as_numeric
from ._checks import check_bool, check_int, check_option, check_real
from ._masks import CropMasks
from ._meta import BatchMeta, ImageMeta

_log = logging.getLogger("fastpipo")
_CHAINS = ("two_step", "direct")
_MODES = {"bilinear": 0, "nearest": 1, "nearest_cv2": 2}
# Instances per call when a crop output is built, to bound the dense working set.
_CHUNK_PIXELS = 1 << 26


def _finite(threshold) -> float:
    """A finite real `threshold` (a probability or logit cut, so it is not limited to [0, 1])."""
    thr = check_real(threshold, "threshold")
    if not np.isfinite(thr):
        raise ValueError("threshold must be finite")
    return thr


def _check_chain(chain: str) -> None:
    check_option(chain, "chain", _CHAINS)


def _check_mode(mode: str) -> int:
    """The core code of a resize `mode`."""
    return _MODES[check_option(mode, "mode", tuple(_MODES))]


def _cropped(meta: ImageMeta) -> bool:
    """Whether the model input shows only a part of the resized image (`ResizeCrop`).

    The offset alone does not tell: a crop that cuts off one pixel has the offset `round(0.5) == 0`.
    """
    return tuple(meta.crop) != (0, 0) or any(r > o for r, o in zip(meta.resized_shape, meta.output_shape))


def _image_meta(meta, outside=None, chain: str = "two_step") -> ImageMeta:
    """One `ImageMeta`, from an `ImageMeta` or a one-image `BatchMeta`.

    A `ResizeCrop` meta that cut something off is accepted only with `outside=`, which fills the part of the
    image the crop cut off.
    """
    if isinstance(meta, BatchMeta):
        if len(meta) != 1:
            raise ValueError(f"expected the meta of one image, got a batch of {len(meta)}")
        meta = meta[0]
    if not isinstance(meta, ImageMeta):
        raise TypeError(f"meta must be an ImageMeta or BatchMeta, got {type(meta).__name__}")
    if _cropped(meta) and chain == "direct":
        raise ValueError(_DIRECT_CROP)
    if _cropped(meta) and outside is None:
        raise ValueError(
            "mask decoding of a ResizeCrop meta needs outside=: the pixels the crop "
            "cut off are unknown, so pass outside=True or outside=False (a label for multi-class "
            "semantic_masks) to fill the part of the image that is not visible"
        )
    return meta


def _valid_region(meta: ImageMeta) -> tuple[int, int, int, int]:
    """`(top, left, h, w)` of the visible image inside the model input, in model-input pixels.

    Without a crop this is the resized image. With a crop it is the model input without its padding, which
    must lie inside the resized image at the crop offset.
    """
    top, left = int(meta.pad[1]), int(meta.pad[0])
    oh, ow = (int(v) for v in meta.output_shape)
    if _cropped(meta):
        h, w = oh - top - int(meta.pad[3]), ow - left - int(meta.pad[2])
        rh, rw = (int(v) for v in meta.resized_shape)
        cx, cy = (int(v) for v in meta.crop)
        if top < 0 or left < 0 or h < 1 or w < 1 or cx < 0 or cy < 0 or cx + w > rw or cy + h > rh:
            raise ValueError("meta describes a crop that does not fit the resized image and the model input")
        return top, left, h, w
    h, w = (int(v) for v in meta.resized_shape)
    if top < 0 or left < 0 or top + h > oh or left + w > ow or h < 1 or w < 1:
        raise ValueError("meta describes a resized image that does not fit the model input")
    return top, left, h, w


def _visible_rect(meta: ImageMeta) -> tuple[int, int, int, int]:
    """`(y0, x0, h, w)` of the visible part of the original image, for a meta with a crop.

    The visible model-input window goes through `meta.to_original(clip=True)` and each edge is rounded
    with `np.rint` (ties to even). The size can be 0.
    """
    top, left, h, w = _valid_region(meta)
    box = np.array([[left, top, left + w, top + h]], np.float64)
    x0, y0, x1, y1 = (int(v) for v in np.rint(meta.to_original(box, clip=True)[0]))
    return y0, x0, y1 - y0, x1 - x0


def _float_maps(a, name: str, *, binary: bool = False) -> np.ndarray:
    """`a` as finite C-contiguous float32. Non-numeric arrays raise ``TypeError``; `binary` also takes bool masks."""
    x = np.asarray(a)
    if not (binary and x.dtype == np.bool_):
        x = _as_numeric(x, name)
    if x.dtype != np.float32:
        _log.debug("%s: converting dtype %s to float32", name, x.dtype)
        x = x.astype(np.float32)
    if not x.flags.c_contiguous:
        _log.debug("%s: copying non-contiguous input to a contiguous array", name)
        x = np.ascontiguousarray(x)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contain NaN or inf")
    return x


_NO_PLACEMENT = (0, 0, -1, -1)
# The two tuples `_geometry` returns are unpacked into `_core` calls before more positional arguments, so their
# lengths are part of the type (a bare `tuple` fails mypy against the built `_core.pyi`).
_Window = tuple[int, int, int, int, int, int, int, int]
_Placement = tuple[int, int, int, int]
_DIRECT_CROP = (
    "chain='direct' has no crop rule (Hugging Face post-processing does not know the crop); "
    "use chain='two_step' for a ResizeCrop meta"
)


def _geometry(meta: ImageMeta, chain: str, map_hw: tuple[int, int]) -> tuple[_Window, _Placement]:
    """`((mid_h, mid_w, top, left, win_h, win_w, out_h, out_w), (place_top, place_left, canvas_h, canvas_w))`.

    Without a crop the result is the original image (no placement). With a crop the window is decoded to the
    visible rectangle and placed in the original image.
    """
    out_h, out_w = (int(v) for v in meta.orig_shape)
    if out_h < 1 or out_w < 1:
        raise ValueError("meta.orig_shape must be positive")
    cropped = _cropped(meta)
    if chain == "direct":
        if cropped:
            raise ValueError(_DIRECT_CROP)
        if any(meta.pad) or any(meta.batch_pad):
            raise ValueError(
                "chain='direct' has no padding rule (Hugging Face post-processing does not remove "
                "padding); use chain='two_step' for letterboxed or padded input"
            )
        return (map_hw[0], map_hw[1], 0, 0, map_hw[0], map_hw[1], out_h, out_w), _NO_PLACEMENT
    top, left, h, w = _valid_region(meta)
    oh, ow = (int(v) for v in meta.output_shape)
    if not cropped:
        return (oh, ow, top, left, h, w, out_h, out_w), _NO_PLACEMENT
    y0, x0, rect_h, rect_w = _visible_rect(meta)
    return (oh, ow, top, left, h, w, rect_h, rect_w), (y0, x0, out_h, out_w)


def _check_outside_bool(outside) -> bool | None:
    return None if outside is None else check_bool(outside, "outside")


def _check_outside_label(outside) -> int | None:
    """A class label for the fill of a multi-class `semantic_masks` (an int32; not a bool)."""
    if outside is None:
        return None
    label = check_int(outside, "outside")
    if not -(2**31) <= label < 2**31:
        raise ValueError(f"outside must fit in int32, got {outside!r}")
    return label


def _semantic_one(maps: np.ndarray, meta, threshold, chain: str, mode: int, outside) -> np.ndarray:
    c, h, w = maps.shape
    if c == 1:
        fill = _check_outside_bool(outside)
        m = _image_meta(meta, fill, chain)
        if threshold is None:
            raise ValueError("a single-channel map needs `threshold` (class labels need C >= 2)")
        thr = _finite(threshold)
        g, place = _geometry(m, chain, (h, w))
        return _core.decode_threshold(maps, *g, thr, 0, 1, None, mode, *place, bool(fill))[0].view(np.bool_)
    label = _check_outside_label(outside)
    m = _image_meta(meta, label, chain)
    if threshold is not None:
        raise ValueError("`threshold` is only for single-channel maps; C >= 2 returns class labels")
    g, place = _geometry(m, chain, (h, w))
    return _core.decode_argmax(maps, *g, mode, *place, label or 0)


def semantic_masks(logits: npt.ArrayLike, meta: ImageMeta | BatchMeta, *, threshold: _types.Real | None = None, chain: _types.Chain = "two_step", mode: _types.ResizeMode = "bilinear", outside: bool | int | None = None) -> np.ndarray | list[np.ndarray]:
    """Class labels (or a boolean mask for one channel) in the original image.

    `logits` is `(C, h, w)` for one image or `(B, C, h, w)` with one meta per image. `C >= 2` gives
    an int32 label map, `C == 1` needs `threshold` and gives `value > threshold`. `mode` is the resize rule
    of every resize in the chain: `"bilinear"` (torch, default), `"nearest"` (torch `interpolate(mode="nearest")`)
    or `"nearest_cv2"` (`cv2.resize` with `INTER_NEAREST`).

    `outside` is for a `ResizeCrop` meta that cut something off: the value of every pixel of the original image
    that the crop cut off (a `bool` for one channel, an int32 label for `C >= 2`). `None` raises for such a meta.
    The visible part is the crop window mapped through the meta (see `docs/semantics.md`); a meta without a crop
    ignores `outside`. `chain="direct"` has no crop rule and raises.

    Batch rule: the mask decoders work on one image and its meta (an `ImageMeta`, or a `BatchMeta` of one
    image). `semantic_masks` alone also takes a batch `(B, C, h, w)` with a `BatchMeta` and returns one result per
    image; for the others, call once per image.
    """
    _check_chain(chain)
    code = _check_mode(mode)
    x = np.asarray(logits)
    if x.ndim not in (3, 4):
        raise ValueError(f"logits must have shape (C, h, w) or (B, C, h, w), got {x.shape}")
    if x.shape[-3] < 1 or x.shape[-1] < 1 or x.shape[-2] < 1:
        raise ValueError("logits must not be empty")
    x = _float_maps(x, "logits")
    if x.ndim == 3:
        return _semantic_one(x, meta, threshold, chain, code, outside)
    metas = list(meta) if isinstance(meta, BatchMeta) else [meta]
    if len(metas) != x.shape[0]:
        raise ValueError(f"{x.shape[0]} images but {len(metas)} metas")
    return [_semantic_one(x[i], metas[i], threshold, chain, code, outside) for i in range(x.shape[0])]


def resize_masks(masks: npt.ArrayLike, meta: ImageMeta | BatchMeta, *, threshold: _types.Real, chain: _types.Chain = "two_step", output: _types.MaskOutput = "dense", mode: _types.ResizeMode = "bilinear", outside: bool | None = None) -> np.ndarray | CropMasks:
    """Resize `(N, h, w)` instance maps to the original image and keep `value > threshold`.

    `mode` is the resize rule of every resize in the chain and `outside` the value of the part of the image a
    `ResizeCrop` meta cut off (see `semantic_masks`).

    Batch rule: the mask decoders work on one image and its meta (an `ImageMeta`, or a `BatchMeta` of one
    image). `semantic_masks` alone also takes a batch `(B, C, h, w)` with a `BatchMeta` and returns one result per
    image; for the others, call once per image.
    """
    _check_chain(chain)
    code = _check_mode(mode)
    check_option(output, "output", ("dense", "crop"))
    x = np.asarray(masks)
    if x.ndim != 3:
        raise ValueError(f"masks must have shape (N, h, w), got {x.shape}")
    thr = _finite(threshold)
    fill = _check_outside_bool(outside)
    m = _image_meta(meta, fill, chain)
    n, h, w = x.shape
    out_h, out_w = (int(v) for v in m.orig_shape)
    if n == 0:
        _geometry(m, chain, (max(h, 1), max(w, 1)))  # validates chain / padding
        if output == "dense":
            return np.zeros((0, out_h, out_w), np.bool_)
        return CropMasks.from_dense(np.zeros((0, out_h, out_w), np.bool_))
    if h < 1 or w < 1:
        raise ValueError("masks must not be empty")
    x = _float_maps(x, "masks", binary=True)
    g, place = _geometry(m, chain, (h, w))
    if output == "dense":
        return _core.decode_threshold(x, *g, thr, 0, n, None, code, *place, bool(fill)).view(np.bool_)
    data, indptr, offsets, shapes = _core.decode_threshold_crops(x, *g, thr, code, *place, bool(fill))
    return CropMasks(data.view(np.bool_), indptr, offsets, shapes, (out_h, out_w))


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


def _proto_plan(meta: ImageMeta, mh: int, mw: int) -> tuple[int, int, int]:
    """`(s, f, g)`: prototype stride, upsample factor and the stride that remains after it (`s // f`)."""
    oh, ow = (int(v) for v in meta.output_shape)
    if oh % mh or ow % mw or oh // mh != ow // mw:
        raise ValueError(
            f"prototypes {mh}x{mw} must divide the model input {oh}x{ow} by the same integer stride"
        )
    s = oh // mh
    pad_h = int(meta.pad[1]) + int(meta.pad[3])
    pad_w = int(meta.pad[0]) + int(meta.pad[2])
    if pad_h < 0 or pad_w < 0:
        raise ValueError("meta.pad must be non-negative")
    pad = pad_h | pad_w
    g = math.gcd(s, pad | pad // 2)
    return s, s // g, g


def masks_from_prototypes(protos: npt.ArrayLike, coefficients: npt.ArrayLike, boxes: npt.ArrayLike, meta: ImageMeta | BatchMeta, *, output: _types.MaskOutput = "dense", outside: bool | None = None) -> np.ndarray | CropMasks:
    """YOLO-seg masks in the original image (Ultralytics `process_mask_native` rule).

    `protos` `(P, mh, mw)`, `coefficients` `(N, P)`, `boxes` `(N, 4)` xyxy in the original image.

    `outside` is for a `ResizeCrop` meta: the value, inside each box, of the pixels the crop cut off (pixels
    outside the box stay `False`). `None` raises for a meta with a crop.

    Batch rule: the mask decoders work on one image and its meta (an `ImageMeta`, or a `BatchMeta` of one
    image). `semantic_masks` alone also takes a batch `(B, C, h, w)` with a `BatchMeta` and returns one result per
    image; for the others, call once per image.
    """
    check_option(output, "output", ("dense", "crop"))
    fill = _check_outside_bool(outside)
    m = _image_meta(meta, fill)
    pr = np.asarray(protos)
    co = np.asarray(coefficients)
    bx = _as_numeric(boxes, "boxes")
    if pr.ndim != 3 or min(pr.shape) < 1:
        raise ValueError(f"protos must have shape (P, mh, mw), got {pr.shape}")
    if co.ndim != 2 or co.shape[1] != pr.shape[0]:
        raise ValueError(f"coefficients must have shape (N, {pr.shape[0]}), got {co.shape}")
    if bx.ndim != 2 or bx.shape != (co.shape[0], 4):
        raise ValueError(f"boxes must have shape ({co.shape[0]}, 4), got {bx.shape}")
    if bx.dtype not in (np.float32, np.float64):
        _log.debug("boxes: converting dtype %s to float32", bx.dtype)
        bx = bx.astype(np.float32)
    if not np.isfinite(bx).all():
        raise ValueError("boxes contain NaN or inf")
    pr = _float_maps(pr, "protos")
    co = _float_maps(co, "coefficients")
    _, mh, mw = pr.shape
    _, f, g = _proto_plan(m, mh, mw)
    top, left, rh, rw = _valid_region(m)
    if any(v % g for v in (top, left, rh, rw)):
        raise ValueError(
            f"the padding cut ({top}, {left}, {rh}, {rw}) is not a whole number of prototype pixels "
            f"at upsample factor {f}; the meta is not a letterbox of this model"
        )
    H, W = (int(v) for v in m.orig_shape)
    n = co.shape[0]
    if n == 0:
        if output == "dense":
            return np.zeros((0, H, W), np.bool_)
        return CropMasks.from_dense(np.zeros((0, H, W), np.bool_))
    logits = (co @ pr.reshape(pr.shape[0], -1)).reshape(n, mh, mw)
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    b = bx.astype(np.float64)
    bounds = np.empty((n, 4), np.int32)
    bounds[:, 0] = np.clip(np.ceil(b[:, 0]), 0, W)
    bounds[:, 1] = np.clip(np.ceil(b[:, 1]), 0, H)
    bounds[:, 2] = np.clip(np.ceil(b[:, 2]), 0, W)
    bounds[:, 3] = np.clip(np.ceil(b[:, 3]), 0, H)
    if _cropped(m):
        y0, x0, rect_h, rect_w = _visible_rect(m)
        geo = (mh * f, mw * f, top // g, left // g, rh // g, rw // g, rect_h, rect_w)
        place = (y0, x0, H, W)
    else:
        geo = (mh * f, mw * f, top // g, left // g, rh // g, rw // g, H, W)
        place = _NO_PLACEMENT
    fill_px = bool(fill)
    if output == "dense":
        return _core.decode_threshold(logits, *geo, 0.0, 0, n, bounds, 0, *place, fill_px).view(np.bool_)
    step = max(1, _CHUNK_PIXELS // (H * W))
    parts = [
        CropMasks.from_dense(
            _core.decode_threshold(logits, *geo, 0.0, i0, min(n, i0 + step), bounds, 0, *place, fill_px).view(np.bool_)
        )
        for i0 in range(0, n, step)
    ]
    return _concat_crops(parts, (H, W))


def _image_shape(image_shape) -> tuple[int, int]:
    """`(height, width)` from a length-2 sequence or 1-D integer array of positive integers, or the meta of one image."""
    if isinstance(image_shape, BatchMeta):
        if len(image_shape) != 1:
            raise ValueError(f"expected the meta of one image, got a batch of {len(image_shape)}")
        image_shape = image_shape[0].orig_shape
    elif isinstance(image_shape, ImageMeta):
        image_shape = image_shape.orig_shape
    elif isinstance(image_shape, np.ndarray) and image_shape.ndim == 1:
        image_shape = image_shape.tolist()
    ok = isinstance(image_shape, (tuple, list)) and len(image_shape) == 2
    if ok:
        ok = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v > 0 for v in image_shape)
    if not ok:
        raise ValueError(f"image_shape must be two positive integers (height, width), got {image_shape!r}")
    return int(image_shape[0]), int(image_shape[1])


def _expand_boxes(boxes: np.ndarray, scale: float) -> np.ndarray:
    """torchvision `expand_boxes`, in the dtype of `boxes`, truncated to int64."""
    t = boxes.dtype.type
    w_half = (boxes[:, 2] - boxes[:, 0]) * t(0.5)
    h_half = (boxes[:, 3] - boxes[:, 1]) * t(0.5)
    x_c = (boxes[:, 2] + boxes[:, 0]) * t(0.5)
    y_c = (boxes[:, 3] + boxes[:, 1]) * t(0.5)
    w_half = w_half * t(scale)
    h_half = h_half * t(scale)
    out = np.stack([x_c - w_half, y_c - h_half, x_c + w_half, y_c + h_half], axis=1)
    if not np.isfinite(out).all() or np.abs(out).max(initial=0) > 2**29:
        raise ValueError("boxes are too large to paste (expanded coordinates beyond 2**29)")
    return out.astype(np.int64)


def paste_masks(masks: npt.ArrayLike, boxes: npt.ArrayLike, image_shape: Sequence[int] | npt.NDArray | ImageMeta | BatchMeta, *, threshold: _types.Real, output: _types.MaskOutput = "dense") -> np.ndarray | CropMasks:
    """Mask R-CNN masks pasted into the image (torchvision `paste_masks_in_image`, padding 1).

    `masks` is `(N, M, M)` or `(N, 1, M, M)`, `boxes` `(N, 4)` xyxy in the original image. `image_shape` is
    `(height, width)` as a length-2 sequence or 1-D array of positive integers, or the meta of the image (its
    `orig_shape` is used).

    Batch rule: the mask decoders work on one image and its meta (an `ImageMeta`, or a `BatchMeta` of one
    image). `semantic_masks` alone also takes a batch `(B, C, h, w)` with a `BatchMeta` and returns one result per
    image; for the others, call once per image.
    """
    check_option(output, "output", ("dense", "crop"))
    H, W = _image_shape(image_shape)
    thr = _finite(threshold)
    mk = np.asarray(masks)
    if mk.ndim == 4:
        if mk.shape[1] != 1:
            raise ValueError(f"masks must have shape (N, M, M) or (N, 1, M, M), got {mk.shape}")
        mk = mk[:, 0]
    if mk.ndim != 3 or mk.shape[1] != mk.shape[2] or mk.shape[1] < 1:
        raise ValueError(f"masks must be square, shape (N, M, M) or (N, 1, M, M), got {np.shape(masks)}")
    bx = _as_numeric(boxes, "boxes")
    if bx.ndim != 2 or bx.shape != (mk.shape[0], 4):
        raise ValueError(f"boxes must have shape ({mk.shape[0]}, 4), got {bx.shape}")
    if bx.dtype not in (np.float32, np.float64):
        _log.debug("boxes: converting dtype %s to float32", bx.dtype)
        bx = bx.astype(np.float32)
    if not np.isfinite(bx).all():
        raise ValueError("boxes contain NaN or inf")
    mk = _float_maps(mk, "masks", binary=True)
    n, m_size = mk.shape[0], mk.shape[1]
    if n == 0:
        if output == "dense":
            return np.zeros((0, H, W), np.bool_)
        return CropMasks.from_dense(np.zeros((0, H, W), np.bool_))
    ib = np.ascontiguousarray(_expand_boxes(bx, float(m_size + 2) / m_size))
    padded = np.zeros((n, m_size + 2, m_size + 2), np.float32)
    padded[:, 1:-1, 1:-1] = mk
    if output == "dense":
        return _core.paste_threshold(padded, ib, H, W, thr, 0, n).view(np.bool_)
    step = max(1, _CHUNK_PIXELS // (H * W))
    parts = [
        CropMasks.from_dense(_core.paste_threshold(padded, ib, H, W, thr, i0, min(n, i0 + step)).view(np.bool_))
        for i0 in range(0, n, step)
    ]
    return _concat_crops(parts, (H, W))
