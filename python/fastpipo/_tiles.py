"""Array-native merging of tiled detections: per-tile arrays plus tile offsets in, merged arrays out."""

from __future__ import annotations

import logging

import numpy as np

from ._api import (
    _check_finite,
    _check_options,
    _empty_result,
    _is_oriented,
    _prepare_boxes,
    _prepare_class_ids,
    _prepare_scores,
    _reject_nd,
    _resolve_semantics,
    _run_core,
    _run_core_obb,
)
from ._fusion import _check_num_models, _empty_fusion, _sv_fusion_rows
from ._result import Groups, MergeResult, SoftNmsResult
from ._soft_nms import soft_nms as _soft_nms
from ._tiling import Tiles

_log = logging.getLogger("fastpipo")

_METRIC_CODES = {"iou": 0, "ios": 1}


def _prepare_counts(tile_counts, n):
    counts = np.asarray(tile_counts)
    if counts.ndim != 1:
        raise ValueError(f"tile_counts must have shape (T,), got {counts.shape}")
    if counts.size == 0:  # `[]` becomes float64 in NumPy
        return np.zeros(0, dtype=np.int64)
    if counts.dtype.kind not in "iu":
        raise ValueError(f"tile_counts must be an integer array, got {counts.dtype}")
    if counts.min() < 0:
        raise ValueError("tile_counts must be non-negative")
    counts = counts.astype(np.int64, copy=False)
    if int(counts.sum()) != n:
        raise ValueError(f"tile_counts sums to {int(counts.sum())}, but boxes has {n} rows")
    return counts


def _prepare_offsets(tile_offsets, t, dtype):
    """Validated offsets as an array of the shift dtype (``dtype``)."""
    off = _validate_offsets(tile_offsets, t)
    limit = 2**53  # integer offsets stay exact in float64, where the shift is computed
    if off.size and np.abs(off.astype(np.float64)).max() > limit:
        raise ValueError(f"tile_offsets magnitude must be at most {limit}")
    return off.astype(dtype)


def _validate_offsets(tile_offsets, t):
    off = np.asarray(tile_offsets)
    if off.ndim != 2 or off.shape[1] != 2:
        raise ValueError(f"tile_offsets must have shape (T, 2), got {off.shape}")
    if off.shape[0] != t:
        raise ValueError(f"tile_offsets has {off.shape[0]} rows, tile_counts has {t} entries")
    if off.dtype.kind not in "iuf":
        raise ValueError(f"tile_offsets must be numeric, got {off.dtype}")
    if off.dtype.kind == "f":
        if not np.all(np.isfinite(off)) or not np.all(off == np.round(off)):
            raise ValueError("tile_offsets must be finite and integer-valued")
    return off


def merge_tiles(
    boxes,
    scores,
    class_ids,
    tile_counts,
    tile_offsets,
    *,
    full_shape=None,
    threshold=0.5,
    method="greedy_nmm",
    metric=None,
    class_agnostic=False,
    semantics=None,
    recheck_match=True,
    sigma=0.5,
    num_models=None,
):
    """Shift per-tile detections to full-image coordinates and merge them.

    ``method`` is ``"greedy_nmm"`` (default), ``"nmm"`` or ``"nms"``. ``metric`` defaults to
    ``"ios"`` for merging and ``"iou"`` for NMS.

    ``boxes`` is ``(N, 4)`` xyxy in tile coordinates, or ``(N, 4, 2)`` oriented corners (supervision
    semantics only, the default for that shape; ``method`` ``"greedy_nmm"``, ``"nms"`` or ``"soft_nms"``; the corners are
    shifted like ``move_oriented_boxes`` and the result has ``boxes`` ``(K, 4, 2)`` and ``xyxy``). The rows of all tiles are concatenated in
    tile order. ``tile_counts`` ``(T,)`` gives the rows per tile and ``tile_offsets`` ``(T, 2)``
    the ``(x, y)`` starting pixel of each tile. Include a full-image prediction as one more
    tile with offset ``(0, 0)``, listed last, to match SAHI's ``perform_standard_pred``.

    With ``semantics="sahi"`` rows are processed as SAHI does: clamp to ``>= 0``, clamp to
    ``full_shape`` (height, width) while still in tile coordinates (SAHI's behavior), drop boxes
    that are not ``x1 < x2`` and ``y1 < y2``, then add the tile offset. Dropped rows never appear in
    the result. Matching uses the shifted boxes rounded to the boxes dtype (SAHI's float32
    postprocess array); merging and the returned boxes and scores use float64, as SAHI's
    ``ObjectPrediction`` values do, so the result is float64 and equals SAHI's bit for bit.

    With ``semantics="supervision"`` rows are processed as ``sv.InferenceSlicer`` does: no clamp
    and no filter, and the offset is added with NumPy's type promotion (float32 boxes with integer
    offsets are shifted and merged in float64, as supervision's ``move_boxes`` does).
    ``full_shape`` must then be None. Scores are returned in the shift dtype (for oriented boxes: as ``Detections.merge`` gives them, see
    ``docs/semantics.md``), and integer boxes are
    converted to float32 first (FastPiPo's dtype policy), where supervision would keep integers.

    ``tile_offsets`` may also be a :class:`fastpipo.Tiles` from :func:`fastpipo.tile_grid`. Its
    ``offsets`` are used, ``semantics`` defaults to ``tiles.semantics``, and ``full_shape`` is taken
    from ``tiles.image_shape`` for ``"sahi"``. Passing ``full_shape`` together with a ``Tiles``
    raises ``ValueError``; an explicit ``semantics`` is still honored. Without a ``Tiles``,
    ``semantics=None`` means ``"sahi"``::

        tiles = fpp.tile_grid(image.shape[:2], 512).with_full_image()
        # ... run the model on fpp.crop_tiles(image, tiles), concatenate the results ...
        result = fpp.merge_tiles(boxes, scores, class_ids, counts, tiles)

    ``keep`` and ``groups.indices`` refer to rows of the input. Row order is the tie-break order.
    ``recheck_match`` applies to ``method="nmm"`` only (see :func:`fastpipo.nmm`).

    ``method="soft_nms"`` and ``method="wbf"`` (supervision semantics only, the default for them) shift the
    rows as ``InferenceSlicer`` does and then apply ``sv.box_soft_non_max_suppression`` (``sigma``; for oriented
    corners ``sv.oriented_box_soft_non_max_suppression``, whose scores are float64) or
    ``sv.box_weighted_box_fusion`` (``threshold`` is its ``iou_threshold``, plus ``num_models``). They
    return a :class:`fastpipo.SoftNmsResult` (decayed ``scores`` in input order, ``keep`` all rows) or a
    :class:`fastpipo.FusionResult`; ``metric`` defaults to ``"iou"`` for them. ``wbf`` rejects boxes with
    ``x2 < x1`` or ``y2 < y1`` and negative scores, as supervision does.
    """
    _reject_nd(boxes, "merge_tiles")
    semantics_from_tiles = False
    sahi_layout = isinstance(tile_offsets, Tiles) and tile_offsets.semantics == "sahi"
    if isinstance(tile_offsets, Tiles):
        tiles = tile_offsets
        if full_shape is not None:
            raise ValueError("full_shape is taken from the Tiles (tiles.image_shape); do not pass it")
        semantics_from_tiles = semantics is None
        if semantics is None:
            semantics = tiles.semantics
        np_counts = np.asarray(tile_counts)
        if np_counts.ndim == 1 and np_counts.shape[0] != len(tiles):
            raise ValueError(f"tile_counts has {np_counts.shape[0]} entries, tiles has {len(tiles)} tiles")
        if semantics == "sahi":
            full_shape = tiles.image_shape
        tile_offsets = tiles.offsets
    oriented = _is_oriented(boxes)
    if method in ("soft_nms", "wbf"):
        if oriented and method == "wbf":
            raise NotImplementedError(
                "oriented boxes (N, 4, 2) are not supported by method='wbf': neither reference defines oriented WBF "
                "on corners"
            )
        if semantics is None and not semantics_from_tiles:
            semantics = "supervision"
        if semantics != "supervision":
            hint = (
                " These Tiles use the SAHI layout: build them with fpp.tile_grid(..., semantics='supervision') "
                "or pass tiles.offsets."
                if sahi_layout and semantics_from_tiles
                else ""
            )
            raise ValueError(f"method={method!r} supports semantics='supervision' only (SAHI has no such method).{hint}")
        return _merge_soft_wbf(
            boxes, scores, class_ids, tile_counts, tile_offsets, full_shape, threshold, method, metric,
            class_agnostic, sigma, num_models,
        )
    if semantics is None and not oriented:
        semantics = "sahi"
    try:
        semantics = _resolve_semantics(semantics, oriented)
    except ValueError as err:
        if sahi_layout and semantics_from_tiles:
            raise ValueError(
                f"{err} These Tiles use the SAHI layout: build them with "
                "fpp.tile_grid(..., semantics='supervision') or pass tiles.offsets."
            ) from None
        raise
    if metric is None:
        metric = "iou" if method == "nms" else "ios"
    metric_code, threshold, pair_code = _check_options(
        semantics, metric, threshold, "auto", method, recheck_match
    )
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    s = _prepare_scores(scores, n, b.dtype)
    c = _prepare_class_ids(class_ids, n)
    counts = _prepare_counts(tile_counts, n)
    _check_finite(b, s)
    if semantics == "supervision":
        if full_shape is not None:
            raise ValueError("full_shape is not used with semantics='supervision' (InferenceSlicer does not clamp)")
        raw = _validate_offsets(tile_offsets, counts.shape[0])
        dtype = np.result_type(b.dtype, raw.dtype)
        if dtype not in (np.float32, np.float64):
            dtype = np.dtype(np.float64)
        if n == 0:
            return _empty_result(dtype, oriented=b.ndim == 3)
        row_off = np.repeat(raw.astype(dtype), counts, axis=0)
        if b.ndim == 3:
            # move_oriented_boxes: corners + [dx, dy] under NumPy promotion. The score weights are the
            # envelopes of the moved corners, which equal the moved envelopes (exact in float64).
            w = np.ascontiguousarray(b.astype(dtype) + row_off[:, np.newaxis, :])
            score_dtype = s.dtype
            s = s.astype(dtype)
            return _run_core_obb(
                w, s, c, metric_code, threshold, class_agnostic, pair_code, method, score_dtype=score_dtype
            )
        w = b.astype(dtype) + np.concatenate([row_off, row_off], axis=1)
        s = s.astype(dtype)
        r = _run_core(w, s, c, metric_code, threshold, class_agnostic, pair_code, method, semantics)
        return r

    off = _prepare_offsets(tile_offsets, counts.shape[0], np.float64)
    if full_shape is not None:
        height, width = full_shape
        if not (height > 0 and width > 0):
            raise ValueError(f"full_shape must be positive (height, width), got {full_shape}")
    if n == 0:
        return _empty_result(np.float64)

    # SAHI's ObjectPrediction coordinates, in float64 (exact for float32 input): clamp in tile
    # coordinates, then add the integer offset. Phase 1 uses their rounding to the boxes dtype, which is
    # what SAHI's postprocess array holds for float32; phase 2 and the output use the float64 values.
    w64 = np.maximum(b.astype(np.float64), 0.0)
    if full_shape is not None:
        w64[:, 0::2] = np.minimum(w64[:, 0::2], float(width))
        w64[:, 1::2] = np.minimum(w64[:, 1::2], float(height))
    valid = (w64[:, 0] < w64[:, 2]) & (w64[:, 1] < w64[:, 3])
    row_off = np.repeat(off, counts, axis=0)
    w64 += np.concatenate([row_off, row_off], axis=1)
    s64 = np.asarray(scores, dtype=np.float64).reshape(-1)  # SAHI keeps float(score)

    idx = None
    if not valid.all():
        idx = np.flatnonzero(valid)
        _log.debug("merge_tiles: dropped %d of %d boxes that are empty after clamping", n - idx.size, n)
        w64, s, s64 = w64[idx], s[idx], s64[idx]
        c = None if c is None else c[idx]
    w64 = np.ascontiguousarray(w64)
    s64 = np.ascontiguousarray(s64)
    w = w64.astype(b.dtype) if b.dtype != np.float64 else w64

    r = _run_core(
        w, s, c, metric_code, threshold, class_agnostic, pair_code, method, semantics, recheck_match, (w64, s64)
    )
    if idx is None:
        return r
    return MergeResult(
        boxes=r.boxes,
        scores=r.scores,
        class_ids=r.class_ids,
        keep=idx[r.keep],
        groups=Groups(indptr=r.groups.indptr, indices=idx[r.groups.indices], merged=r.groups.merged),
    )


def _merge_soft_wbf(
    boxes, scores, class_ids, tile_counts, tile_offsets, full_shape, threshold, method, metric, class_agnostic,
    sigma, num_models,
):
    """merge_tiles for soft-NMS and WBF: supervision's shift, then the array functions of supervision."""
    if full_shape is not None:
        raise ValueError("full_shape is not used with semantics='supervision' (InferenceSlicer does not clamp)")
    metric = "iou" if metric is None else metric
    metric_code = _METRIC_CODES.get(str(metric).lower())
    if metric_code is None:
        raise ValueError(f"unknown metric {metric!r}; expected 'iou' or 'ios'")
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    counts = _prepare_counts(tile_counts, n)
    raw = _validate_offsets(tile_offsets, counts.shape[0])
    dtype = np.result_type(b.dtype, raw.dtype)
    if dtype not in (np.float32, np.float64):
        dtype = np.dtype(np.float64)
    use_classes = class_ids is not None and not class_agnostic
    if method == "wbf":
        thr = float(threshold)
        if not 0.0 <= thr <= 1.0:
            raise ValueError(f"threshold must be in [0, 1] for method='wbf', got {threshold}")
        _check_num_models(num_models)
    s_raw = np.asarray(scores)
    if s_raw.ndim != 1 or s_raw.shape[0] != n:
        raise ValueError(f"scores must have shape ({n},), got {s_raw.shape}")
    c = _prepare_class_ids(class_ids, n) if use_classes else None
    _check_finite(b, s_raw.astype(np.float64))
    if n == 0:
        if method == "soft_nms":
            return SoftNmsResult(scores=np.zeros(0, dtype=np.float64), keep=np.zeros(0, dtype=np.int64))
        return _empty_fusion(np.result_type(dtype, s_raw.dtype, np.float32), use_classes)
    row_off = np.repeat(raw.astype(dtype), counts, axis=0)
    if b.ndim == 3:  # move_oriented_boxes: corners + [dx, dy] under NumPy promotion
        w = np.ascontiguousarray(b.astype(dtype) + row_off[:, np.newaxis, :])
    else:
        w = b.astype(dtype) + np.concatenate([row_off, row_off], axis=1)
    if method == "soft_nms":
        return _soft_nms(
            w, s_raw, class_ids if use_classes else None, sigma=sigma, metric=metric, class_agnostic=class_agnostic,
            semantics="supervision",
        )
    parts = [dtype, s_raw.dtype] + ([np.asarray(class_ids).dtype] if use_classes else []) + [np.float32]
    out_dtype = np.result_type(*parts)
    return _sv_fusion_rows(
        np.ascontiguousarray(w, dtype=np.float64), np.ascontiguousarray(s_raw, dtype=np.float64), c, metric_code,
        thr, num_models, out_dtype,
    )
