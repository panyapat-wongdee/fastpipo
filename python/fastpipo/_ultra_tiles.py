"""The tile merge of Ultralytics 8.4.222 (docs/semantics.md, "v0.16 Ultralytics tiling rules").

Written from the observable behavior of ``ultralytics.utils.ops.merge_tiles`` (AGPL-3.0, never copied): shift to the
full image, drop boxes cut by an interior window edge, NMS with a class offset, restore the cut boxes no kept box
covers by half, NMS again. The fragment tests are one C++ kernel (``tile_fragments``); NMS reuses the v0.13 kernels
(``tv_nms`` for xyxy, the probiou fast NMS for xywhr). Everything else is NumPy in the reference's dtypes.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import _as_numeric, _prepare_class_ids, _reject_nd
from ._checks import check_bool, check_int, check_threshold, native_order
from ._types import MapMode, Real
from ._decode_detect import _fast_nms
from ._keypoints import _carried
from ._result import MergeResult, with_keeper
from ._checks import check_option
from ._tiling import Tiles, _check_image_shape

_log = logging.getLogger("fastpipo")

DEFAULT_IOU = 0.7
DEFAULT_MAX_DET = 1000  # Ultralytics >= 8.4.231 `PREDICT_MAX_DET`: `predict(tile=...)` passes it to `ops.merge_tiles` (8.4.222: 300)


def resolve_windows(tiles, image_shape, tile_counts) -> tuple[np.ndarray, tuple[int, int]]:
    """``(T, 4)`` int64 windows and the ``(H, W)`` image of a ``Tiles`` or of a window array with ``image_shape``."""
    if isinstance(tiles, Tiles):
        if image_shape is not None:
            raise ValueError("image_shape is taken from the Tiles (tiles.image_shape); do not pass it")
        windows, shape = np.asarray(tiles.xyxy, dtype=np.int64), tuple(tiles.image_shape)
    else:
        arr = np.asarray(tiles)
        if arr.ndim == 2 and arr.shape[1] == 2:
            raise ValueError(
                "semantics='ultralytics' needs the window ends: pass a Tiles or a (T, 4) array of "
                "(x1, y1, x2, y2) windows, not (T, 2) offsets"
            )
        if arr.ndim != 2 or arr.shape[1] != 4:
            if arr.size == 0 and arr.ndim == 1:
                arr = arr.reshape(0, 4)
            else:
                raise ValueError(f"tiles must have shape (T, 4), got {arr.shape}")
        if arr.dtype.kind not in "iu":
            raise ValueError(f"windows must be an integer array, got {arr.dtype}")
        if image_shape is None:
            raise ValueError("image_shape=(height, width) is required with an array of windows")
        windows, shape = arr.astype(np.int64), _check_image_shape(image_shape)
    height, width = shape
    if windows.size and (
        windows.min() < 0
        or (windows[:, 2] > width).any()
        or (windows[:, 3] > height).any()
        or (windows[:, 2] <= windows[:, 0]).any()
        or (windows[:, 3] <= windows[:, 1]).any()
    ):
        raise ValueError(f"every window must be a non-empty rectangle inside the image {shape}")
    return windows, shape


def _counts(tile_counts, n, t) -> np.ndarray:
    from ._tiles import _prepare_counts

    counts = _prepare_counts(tile_counts, n)
    if counts.shape[0] != t:
        raise ValueError(f"tile_counts has {counts.shape[0]} entries, there are {t} windows")
    return counts


def _prepare_xyxy_or_xywhr(boxes) -> np.ndarray:
    _reject_nd(boxes, "merge_tiles")
    arr = _as_numeric(boxes, "boxes")
    if arr.shape == (0,):
        arr = arr.reshape(0, 4)
    if arr.ndim == 3 and arr.shape[1:] == (4, 2):
        raise ValueError(
            "semantics='ultralytics' merges xyxy (N, 4) or xywhr (N, 5) boxes, not (N, 4, 2) corners "
            "(Ultralytics keeps oriented boxes as xywhr; fpp.decode_yolo returns that layout)"
        )
    if arr.ndim != 2 or arr.shape[1] not in (4, 5):
        hint = " (reshape SAHI-style (N, 6) arrays: boxes and scores are separate arguments)" if arr.ndim == 2 and arr.shape[1] == 6 else ""
        raise ValueError(f"boxes must have shape (N, 4) xyxy or (N, 5) xywhr, got {arr.shape}{hint}")
    if arr.dtype != np.float32:
        _log.debug("boxes: converting dtype %s to float32", arr.dtype)
        arr = arr.astype(np.float32)
    return np.ascontiguousarray(arr)


def _xywhr_extent(boxes: np.ndarray) -> np.ndarray:
    """``(N, 4)`` min/max of the corners of xywhr boxes, in the float32 operation order of ``xywhr2xyxyxyxy``."""
    ctr = boxes[:, :2]
    w, h, angle = boxes[:, 2:3], boxes[:, 3:4], boxes[:, 4:5]
    cos, sin = np.cos(angle), np.sin(angle)
    half = np.float32(2)
    vec1 = np.concatenate([w / half * cos, w / half * sin], -1)
    vec2 = np.concatenate([-h / half * sin, h / half * cos], -1)
    corners = np.stack([ctr + vec1 + vec2, ctr + vec1 - vec2, ctr - vec1 - vec2, ctr - vec1 + vec2], 1)
    return np.concatenate([corners.min(1), corners.max(1)], 1)


def _nms(candidates: np.ndarray, scores: np.ndarray, threshold: float, rotated: bool, limit: int, kernel=None) -> np.ndarray:
    """Positions into ``candidates`` of the rows NMS keeps, score descending, at most ``limit``.

    ``kernel`` (private, the goldens' Ultralytics shim's) replaces the xyxy NMS: ``kernel(candidates, scores, threshold)`` returns the kept
    positions in kernel order. The shim uses torchvision's own kernel for tensors that are not on the CPU, because
    its CUDA kernel decides pairs within float32 rounding of the threshold differently from the CPU kernel."""
    if candidates.shape[0] == 0:
        return np.zeros(0, np.int64)
    if kernel is not None and not rotated:
        return np.asarray(kernel(candidates, scores, threshold), dtype=np.int64)[:limit]
    if rotated:
        return np.asarray(_fast_nms(candidates, scores, threshold, limit), dtype=np.int64)
    return _core.tv_nms_f32(np.ascontiguousarray(candidates), np.ascontiguousarray(scores), threshold)[0][:limit]


def _empty(rotated, scores_dtype, has_classes, keypoints, masks_result) -> MergeResult:
    zero = np.zeros(0, np.int64)
    return MergeResult(
        boxes=np.zeros((0, 5 if rotated else 4), np.float32),
        scores=np.zeros(0, scores_dtype),
        class_ids=zero.copy() if has_classes else None,
        keep=zero.copy(),
        groups=with_keeper(zero, np.zeros(1, np.int64), zero.copy(), np.zeros(0, np.bool_)),
        keypoints=None if keypoints is None else np.zeros((0, keypoints.shape[1], keypoints.shape[2]), keypoints.dtype),
        masks=masks_result,
    )


def _move_masks(masks, counts, windows, shape):
    """One ``CropMasks`` of every row moved from its window to the full image and clipped at its border."""
    from ._masks import CropMasks
    from ._tiles import _tile_crops

    tile_sizes = [(int(y2 - y1), int(x2 - x1)) for x1, y1, x2, y2 in windows]
    try:
        crops, _ = _tile_crops(masks, counts, tile_sizes)
    except ValueError as err:
        if "has size" in str(err):
            raise ValueError(
                f"{err}. merge_tiles(masks=) takes masks at window resolution, not Ultralytics' "
                "lower-resolution masks (stride > 1): decode or resize them to the window first (fpp.resize_masks)"
            ) from None
        raise
    height, width = shape
    if crops is None:
        return CropMasks.from_dense(np.zeros((0, height, width), np.bool_))
    d = np.repeat(windows[:, :2], counts, axis=0).astype(np.int32)
    data, indptr, offsets, shapes = _core.shift_crops(
        np.ascontiguousarray(crops.data.view(np.uint8)), crops.indptr, np.ascontiguousarray(crops.offsets),
        np.ascontiguousarray(crops.shapes), int(crops.image_shape[0]), int(crops.image_shape[1]),
        np.ascontiguousarray(d[:, 0]), np.ascontiguousarray(d[:, 1]), height, width,
    )
    return CropMasks(data.view(np.bool_), indptr, offsets, shapes, (height, width))


def merge(
    boxes,
    scores,
    class_ids,
    *,
    tile_counts,
    tiles,
    image_shape=None,
    threshold: Real | None = None,
    class_agnostic: bool = False,
    max_det: int | None = None,
    keypoints=None,
    masks: Sequence | None = None,
    _offsets: np.ndarray | None = None,
    _nms_kernel=None,
) -> MergeResult:
    """Ultralytics' tile merge on arrays (see ``merge_tiles(semantics="ultralytics")``).

    ``_offsets`` is private (used by the goldens' Ultralytics shim): the ``(N,)`` float32 class offsets (``cls * (2 * max(H, W) + 1)`` computed
    in the payload's own dtype, which is float16 for half-precision models), used instead of the default float32.
    ``_nms_kernel`` is private too: see ``_nms``.
    """
    threshold = DEFAULT_IOU if threshold is None else check_threshold(threshold)
    max_det = DEFAULT_MAX_DET if max_det is None else check_int(max_det, "max_det", 1)
    class_agnostic = check_bool(class_agnostic, "class_agnostic")
    windows, shape = resolve_windows(tiles, image_shape, tile_counts)
    height, width = shape
    b = _prepare_xyxy_or_xywhr(boxes)
    n = b.shape[0]
    rotated = b.shape[1] == 5
    s_in = _as_numeric(scores, "scores")
    if s_in.ndim != 1 or s_in.shape[0] != n:
        raise ValueError(f"scores must have shape ({n},), got {s_in.shape}")
    if s_in.dtype.kind != "f":
        s_in = s_in.astype(np.float32)
    conf = np.ascontiguousarray(s_in, dtype=np.float32)  # the reference's `.float()`
    c = _prepare_class_ids(class_ids, n)
    if not np.all(np.isfinite(b)):
        raise ValueError("boxes contain NaN or inf")
    if not np.all(np.isfinite(conf)):
        raise ValueError("scores contain NaN or inf")
    counts = _counts(tile_counts, n, windows.shape[0])
    kp = None if keypoints is None else _carried(keypoints, boxes)
    if _offsets is not None and _offsets.shape != (n,):
        raise ValueError("_offsets must have one entry per row")

    if windows.shape[0] == 1 and tuple(windows[0]) == (0, 0, width, height):
        # the reference returns the only payload unchanged: no shift, no NMS, no max_det
        keep = np.arange(n, dtype=np.int64)
        crops = None if masks is None else _move_masks(masks, counts, windows, shape).select(keep)
        return MergeResult(
            boxes=b.copy(),
            scores=np.array(s_in, order="C"),
            class_ids=None if c is None else c.copy(),
            keep=keep,
            groups=with_keeper(keep, np.zeros(n + 1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.bool_)),
            keypoints=None if kp is None else kp.copy(),
            masks=crops,
        )
    if n == 0:
        crops = None if masks is None else _move_masks(masks, counts, windows, shape)
        return _empty(rotated, s_in.dtype, c is not None, kp, crops)

    win32 = windows.astype(np.float32)
    row_window = np.repeat(np.arange(windows.shape[0], dtype=np.int64), counts)
    row_off = np.ascontiguousarray(win32[row_window, :2])
    b = b.copy()  # the input is never modified
    b[:, :2] += row_off
    if not rotated:
        b[:, 2:4] += row_off
    extent = np.ascontiguousarray(_xywhr_extent(b) if rotated else b)
    fragment = _core.tile_fragments(extent, row_window, win32, float(width), float(height))
    valid = np.flatnonzero(~fragment)

    if _offsets is not None:
        classes = np.ascontiguousarray(_offsets, dtype=np.float32)
    else:
        cls = np.zeros(n, np.float32) if c is None else c.astype(np.float32)
        classes = cls * np.float32(0 if class_agnostic else 2 * max(height, width) + 1)
    if rotated:
        candidates = np.concatenate([b[:, :2] + classes[:, None], b[:, 2:]], 1)
    else:
        candidates = b + classes[:, None]
    candidates = np.ascontiguousarray(candidates)

    keep = valid[_nms(candidates[valid], conf[valid], threshold, rotated, max_det, _nms_kernel)][:max_det]
    if fragment.any():
        lone = np.flatnonzero(fragment).astype(np.int64)
        restore = _core.lone_fragments(extent, classes, lone, np.ascontiguousarray(keep, dtype=np.int64))
        keep = np.concatenate([keep, lone[restore]])
        keep = keep[_nms(candidates[keep], conf[keep], threshold, rotated, max_det, _nms_kernel)][:max_det]
    keep = np.ascontiguousarray(keep, dtype=np.int64)

    out_kp = None
    if kp is not None:
        out_kp = kp[keep].copy()
        xy = out_kp[..., :2]
        np.add(xy, row_off[keep][:, None, :], out=xy, casting="same_kind")
    crops = None
    if masks is not None:
        crops = _move_masks(masks, counts, windows, shape).select(keep)
    return MergeResult(
        boxes=np.ascontiguousarray(b[keep]),
        scores=np.ascontiguousarray(s_in[keep]),
        class_ids=None if c is None else np.ascontiguousarray(c[keep]),
        keep=keep,
        groups=with_keeper(keep, np.zeros(keep.shape[0] + 1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.bool_)),
        keypoints=out_kp,
        masks=crops,
    )


def merge_tile_maps(
    maps: Sequence[npt.ArrayLike],
    tiles: Tiles | npt.ArrayLike,
    *,
    mode: MapMode,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Merge per-window dense maps (semantic class maps, depth maps) as Ultralytics' tiled predict does.

    ``maps`` holds one ``(h, w)`` array per window, each the size of its window, all of one dtype, and all windows
    of one size (every Ultralytics layout cuts equal windows). ``tiles`` is a :class:`fastpipo.Tiles` or a ``(T, 4)``
    integer array of ``(x1, y1, x2, y2)`` windows with ``image_shape=(height, width)``. The weight of a pixel
    in its window is ``min(y + 1, h - y, x + 1, w - x)`` in float32, computed from the window size.

    ``mode="center"`` (class maps): a pixel takes the value of the window where its weight is strictly greater than
    the best so far, so the first window wins ties; the output has the maps' dtype (any integer or float dtype) and
    zeros where no window covers. ``mode="blend"`` (depth): ``sum(map * weight) / sum(weight)`` in window order, the
    sum accumulated in the maps' dtype (float16, float32 or float64; other dtypes raise ``TypeError``) and the
    division promoted with the float32 weights, so float16 maps give float32 and float64 stays float64. Both are bit
    for bit what Ultralytics 8.4.222 to 8.4.254 return. A single window equal to the image returns a copy of its map.

    Classification probabilities are not merged here: Ultralytics averages the per-window vectors, and
    ``np.mean(probs, axis=0)`` gives the same values up to the last bits (torch's float32 sum order matches no NumPy
    order, so the bits can differ).
    """
    mode = check_option(mode, "mode", ("blend", "center"))
    windows, shape = resolve_windows(tiles, image_shape, None)
    if len(maps) != windows.shape[0]:
        raise ValueError(f"maps has {len(maps)} entries, there are {windows.shape[0]} windows")
    arrays = [native_order(np.asarray(m)) for m in maps]
    if not arrays:
        raise ValueError("maps is empty: at least one window is required")
    dtype = arrays[0].dtype
    allowed = "iuf" if mode == "center" else "f"
    if dtype.kind not in allowed or (mode == "blend" and dtype not in (np.float16, np.float32, np.float64)):
        want = "an integer or float" if mode == "center" else "float16, float32 or float64"
        raise TypeError(f"maps must be {want} arrays for mode={mode!r}, got dtype {dtype}")
    sizes = {(int(y2 - y1), int(x2 - x1)) for x1, y1, x2, y2 in windows}
    if len(sizes) != 1:
        raise ValueError(f"all windows must have the same size, got {sorted(sizes)}")
    (h, w) = next(iter(sizes))
    for i, m in enumerate(arrays):
        if m.dtype != dtype:
            raise ValueError(f"maps must share one dtype, maps[0] is {dtype} and maps[{i}] is {m.dtype}")
        if m.shape != (h, w):
            raise ValueError(f"maps[{i}] has shape {m.shape}, its window is {(h, w)} (height, width)")
    if windows.shape[0] == 1 and tuple(windows[0]) == (0, 0, shape[1], shape[0]):
        return arrays[0].copy()
    output = np.zeros(shape, dtype)
    if mode == "center" and dtype.itemsize <= 8:  # a longdouble map takes the loop below
        _core.tile_maps_center([np.ascontiguousarray(m) for m in arrays], np.ascontiguousarray(windows), output)
        return output
    if mode == "blend" and dtype != np.float16:  # float16 rounds after every window: the loop below
        blend = _core.tile_maps_blend_f32 if dtype == np.float32 else _core.tile_maps_blend_f64
        blend([np.ascontiguousarray(m) for m in arrays], np.ascontiguousarray(windows), output)
        return output
    y, x = np.arange(h), np.arange(w)
    weight = np.minimum(np.minimum(y + 1, h - y)[:, None], np.minimum(x + 1, w - x)[None]).astype(np.float32)
    weights = np.zeros(shape, np.float32)
    for m, (x1, y1, x2, y2) in zip(arrays, windows.tolist()):
        if mode == "center":
            current = weights[y1:y2, x1:x2]
            output[y1:y2, x1:x2] = np.where(weight > current, m, output[y1:y2, x1:x2])
            weights[y1:y2, x1:x2] = np.maximum(weight, current)
        else:
            output[y1:y2, x1:x2] += m * weight
            weights[y1:y2, x1:x2] += weight
    if mode == "center":
        return output
    with np.errstate(divide="ignore", invalid="ignore"):
        return output / weights
