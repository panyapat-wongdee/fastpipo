"""Array-native merging of tiled detections: per-tile arrays plus tile offsets in, merged arrays out."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from typing import Literal, overload

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike

from . import _types
from ._api import (
    without_classes,
    _as_numeric,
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
from ._checks import check_bool, check_option, check_threshold
from ._keypoints import _carried, _prepare_real, oks_nms, soft_oks_nms
from ._fusion import _check_num_models, _empty_fusion, _sv_fusion_rows
from ._result import FusionResult, Groups, MergeResult, SoftNmsResult
from ._soft_nms import soft_nms as _soft_nms
from ._tiling import Tiles, _check_image_shape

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
        raise ValueError(f"tiles magnitude must be at most {limit}")
    return off.astype(dtype)


def _validate_offsets(tile_offsets, t):
    off = np.asarray(tile_offsets)
    if off.ndim != 2 or off.shape[1] != 2:
        raise ValueError(f"tiles must have shape (T, 2), got {off.shape}")
    if off.shape[0] != t:
        raise ValueError(f"tiles has {off.shape[0]} rows, tile_counts has {t} entries")
    if off.dtype.kind not in "iuf":
        raise ValueError(f"tiles must be numeric, got {off.dtype}")
    if off.dtype.kind == "f":
        if not np.all(np.isfinite(off)) or not np.all(off == np.round(off)):
            raise ValueError("tiles must be finite and integer-valued")
    return off


def _merge_tiles_raw(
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
    masks=None,
    image_shape=None,
):
    """merge_tiles with the validated, defaulted parameters (see `merge_tiles`)."""
    class_agnostic = check_bool(class_agnostic, "class_agnostic")
    _reject_nd(boxes, "merge_tiles")
    tile_sizes = None
    if masks is not None:
        if isinstance(tile_offsets, Tiles):
            if image_shape is not None:
                raise ValueError("image_shape is taken from the Tiles (tiles.image_shape); do not pass it")
            image_shape = tile_offsets.image_shape
            # Masks follow supervision whatever layout the tiles came from (only the offsets are used); an
            # explicit semantics="sahi" still raises.
            tile_sizes = [
                (int(y2 - y1), int(x2 - x1)) for x1, y1, x2, y2 in np.asarray(tile_offsets.xyxy)
            ]
            tile_offsets = tile_offsets.offsets
        return _merge_tiles_masks(
            boxes, scores, class_ids, tile_counts, tile_offsets, tile_sizes, masks, image_shape, full_shape,
            threshold, method, metric, class_agnostic, semantics, sigma, num_models,
        )
    if image_shape is not None:
        raise ValueError("internal: image_shape reaches the mask path only")
    semantics_from_tiles = False
    sahi_layout = isinstance(tile_offsets, Tiles) and tile_offsets.semantics == "sahi"
    if isinstance(tile_offsets, Tiles):
        tiles = tile_offsets
        if full_shape is not None:
            raise ValueError("image_shape is taken from the Tiles (tiles.image_shape); do not pass it")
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
        if semantics != "supervision" and not (method == "soft_nms" and semantics == "supervision_0_32"):
            hint = (
                " These Tiles use the SAHI layout: build them with fpp.tile_grid(..., semantics='supervision') "
                "or pass tiles.offsets."
                if sahi_layout and semantics_from_tiles
                else ""
            )
            raise ValueError(f"method={method!r} supports semantics='supervision' only (SAHI has no such method).{hint}")
        return _merge_soft_wbf(
            boxes, scores, class_ids, tile_counts, tile_offsets, full_shape, threshold, method, metric,
            class_agnostic, sigma, num_models, rule=semantics,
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
            raise ValueError("image_shape is not used with semantics='supervision' (InferenceSlicer does not clamp)")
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
            raise ValueError(f"image_shape must be positive (height, width), got {full_shape}")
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


_TILE_METHODS = ("greedy_nmm", "nmm", "nms", "soft_nms", "wbf")
# parameter -> the only method that uses it (threshold: every method except soft_nms)
_METHOD_ONLY = {"recheck_match": "nmm", "sigma": "soft_nms", "num_models": "wbf"}


@overload
def merge_tiles(
    boxes: ArrayLike, scores: ArrayLike, class_ids: ArrayLike | None = None, *, tile_counts: ArrayLike,
    tiles: Tiles | ArrayLike, method: Literal["nms"] | None = None, image_shape: tuple[int, int] | None = None,
    threshold: float | None = None, metric: Literal["iou"] | None = None, class_agnostic: bool = False,
    semantics: Literal["ultralytics"], recheck_match: None = None, sigma: None = None, num_models: None = None,
    masks: Sequence | None = None, keypoints: ArrayLike | None = None, sigmas: None = None,
    visibility_threshold: None = None, max_det: int | None = None,
) -> MergeResult: ...


@overload
def merge_tiles(
    boxes: ArrayLike, scores: ArrayLike, class_ids: ArrayLike | None = None, *, tile_counts: ArrayLike,
    tiles: Tiles | ArrayLike, method: Literal["greedy_nmm", "nmm", "nms"] | None = None,
    image_shape: tuple[int, int] | None = None, threshold: float | None = None, metric: _types.TileMetric | None = None,
    class_agnostic: bool = False, semantics: _types.Semantics | None = None, recheck_match: bool | None = None,
    sigma: None = None, num_models: None = None, masks: Sequence | None = None,
    keypoints: ArrayLike | None = None, sigmas: ArrayLike | None = None, visibility_threshold: float | None = None, max_det: None = None,
) -> MergeResult: ...


@overload
def merge_tiles(
    boxes: ArrayLike, scores: ArrayLike, class_ids: ArrayLike | None = None, *, tile_counts: ArrayLike,
    tiles: Tiles | ArrayLike, method: Literal["soft_nms"], image_shape: tuple[int, int] | None = None,
    threshold: None = None, metric: _types.TileMetric | None = None, class_agnostic: bool = False,
    semantics: _types.SoftSemantics | None = None, recheck_match: None = None, sigma: float | None = None,
    num_models: None = None, masks: Sequence | None = None,
    keypoints: ArrayLike | None = None, sigmas: ArrayLike | None = None, visibility_threshold: float | None = None, max_det: None = None,
) -> SoftNmsResult: ...


@overload
def merge_tiles(
    boxes: ArrayLike, scores: ArrayLike, class_ids: ArrayLike | None = None, *, tile_counts: ArrayLike,
    tiles: Tiles | ArrayLike, method: Literal["wbf"], image_shape: tuple[int, int] | None = None,
    threshold: float | None = None, metric: _types.Metric | None = None, class_agnostic: bool = False,
    semantics: _types.FusionSemantics | None = None, recheck_match: None = None, sigma: None = None,
    num_models: int | None = None, masks: Sequence | None = None,
    keypoints: ArrayLike | None = None, sigmas: ArrayLike | None = None, visibility_threshold: float | None = None, max_det: None = None,
) -> FusionResult: ...


@overload
def merge_tiles(
    boxes: ArrayLike, scores: ArrayLike, class_ids: ArrayLike | None = None, *, tile_counts: ArrayLike,
    tiles: Tiles | ArrayLike, method: str, image_shape: tuple[int, int] | None = None,
    threshold: float | None = None, metric: str | None = None, class_agnostic: bool = False,
    semantics: str | None = None, recheck_match: bool | None = None, sigma: float | None = None,
    num_models: int | None = None, masks: Sequence | None = None,
    keypoints: ArrayLike | None = None, sigmas: ArrayLike | None = None, visibility_threshold: float | None = None, max_det: None = None,
) -> MergeResult | SoftNmsResult | FusionResult: ...


def merge_tiles(
    boxes: npt.ArrayLike, scores: npt.ArrayLike, class_ids: npt.ArrayLike | None = None, *,
    tile_counts: npt.ArrayLike, tiles: Tiles | npt.ArrayLike, method: str | None = None,
    image_shape: tuple[int, int] | None = None, threshold: float | None = None, metric: str | None = None,
    class_agnostic: bool = False, semantics: str | None = None, recheck_match: bool | None = None,
    sigma: float | None = None, num_models: int | None = None, masks: Sequence | None = None,
    keypoints: npt.ArrayLike | None = None, sigmas: npt.ArrayLike | None = None,
    visibility_threshold: float | None = None, max_det: int | None = None,
) -> MergeResult | SoftNmsResult | FusionResult:
    """Shift per-tile detections to full-image coordinates and merge them.

    ``boxes`` is ``(N, 4)`` xyxy in tile coordinates, or ``(N, 4, 2)`` oriented corners (supervision semantics
    only, the default for that shape; the corners are shifted like ``move_oriented_boxes``). The rows of all tiles
    are concatenated in tile order. ``tile_counts`` ``(T,)`` gives the rows per tile. ``tiles`` is a
    :class:`fastpipo.Tiles` from :func:`fastpipo.tile_grid` or an array ``(T, 2)`` of the ``(x, y)`` starting pixel
    of each tile. Include a full-image prediction as one more tile with offset ``(0, 0)``, listed last, to match
    SAHI's ``perform_standard_pred``. ``class_ids`` is optional (``None`` gives ``class_ids=None`` in the result).

    ``method`` is ``"greedy_nmm"``, ``"nmm"``, ``"nms"``, ``"soft_nms"`` or ``"wbf"``; ``None`` (default) resolves to
    ``"greedy_nmm"``, and to ``"nms"`` with ``semantics="ultralytics"``. A parameter that
    the method does not use raises ``TypeError``: ``recheck_match`` is for ``"nmm"`` (default False, SAHI 0.14.2; True is SAHI 0.14.1), ``sigma``
    for ``"soft_nms"`` (default 0.5), ``num_models`` for ``"wbf"``, and ``threshold`` (default 0.5) for every
    method except ``"soft_nms"``. ``metric=None`` is ``"ios"`` for ``greedy_nmm`` and ``nmm`` with SAHI
    semantics and ``"iou"`` otherwise.

    With ``semantics="sahi"`` rows are processed as SAHI does: clamp to ``>= 0``, clamp to ``image_shape``
    (height, width) while still in tile coordinates (SAHI's behavior), drop boxes that are not ``x1 < x2`` and
    ``y1 < y2``, then add the tile offset. Dropped rows never appear in the result. Matching uses the shifted
    boxes rounded to the boxes dtype (SAHI's float32 postprocess array); merging and the returned boxes and scores
    use float64, as SAHI's ``ObjectPrediction`` values do, so the result is float64 and equals SAHI's bit for bit.
    Without ``image_shape`` nothing is clamped to the image.

    With ``semantics="supervision"`` rows are processed as ``sv.InferenceSlicer`` does: no clamp and no filter, and
    the offset is added with NumPy's type promotion (float32 boxes with integer offsets are shifted and merged in
    float64, as supervision's ``move_boxes`` does). ``image_shape`` must then be None (except with ``masks=``).
    Scores are returned in the shift dtype (for oriented boxes: as ``Detections.merge`` gives them, see
    ``docs/semantics.md``), and integer boxes are converted to float32 first (FastPiPo's dtype policy).

    ``semantics="ultralytics"`` (also the default for a ``Tiles`` from ``tile_grid(semantics="ultralytics")``)
    reproduces the tile merge of Ultralytics 8.4.231 and 8.4.222 (``model.predict(tile=...)``): ``boxes`` are
    ``(N, 4)`` xyxy or ``(N, 5)`` xywhr (radians) in window coordinates, converted to float32; ``tiles`` is a ``Tiles`` or a ``(T, 4)``
    integer array of ``(x1, y1, x2, y2)`` windows with ``image_shape`` (``(T, 2)`` offsets and ``(N, 4, 2)``
    corners raise ``ValueError``: the rule needs the window ends). Boxes cut by an interior window edge that another
    window sees whole are held back, NMS runs with a class offset (``threshold`` default 0.7, ``max_det`` default
    1000, the Ultralytics 8.4.231 default, and 300 gives 8.4.222; ``max_det`` is valid with this semantics only), held-back boxes that no kept box covers by half are
    restored, and NMS runs again. Only ``method="nms"`` exists. ``keypoints=`` are shifted by the window origin.
    ``masks=`` is one dense ``(n_t, h_t, w_t)`` or :class:`fastpipo.CropMasks` entry per window at window
    resolution; ``result.masks`` is a ``CropMasks`` of the result rows moved to the image and clipped (the
    reference does not merge mask pixels). A single window equal to the image passes every row through unchanged.
    xyxy results equal Ultralytics' bit for bit; xywhr results use NumPy's ``cos``, ``sin`` and ``exp``, so a
    probiou pair within 1e-5 of the threshold or a fragment decision within 1e-4 px can differ. ``result.groups``
    are singletons (NMS) and scores keep their dtype. See ``docs/semantics.md``, "v0.16 Ultralytics tiling rules".

    With a :class:`fastpipo.Tiles`, ``semantics`` defaults to ``tiles.semantics`` and ``image_shape`` is taken from
    ``tiles.image_shape``; passing ``image_shape`` as well raises ``ValueError``; an explicit ``semantics`` is
    still honored. Without a ``Tiles``, ``semantics=None`` means ``"sahi"``::

        tiles = fpp.tile_grid(image.shape[:2], 512).with_full_image()
        # ... run the model on fpp.crop_tiles(image, tiles), concatenate the results ...
        result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles)

    ``keep`` and ``groups.indices`` refer to rows of the input. Row order follows the result class
    (`MergeResult`, `SoftNmsResult`, `FusionResult`).

    ``method="soft_nms"`` and ``method="wbf"`` (supervision semantics only, the default for them) shift the rows
    as ``InferenceSlicer`` does and then apply ``sv.box_soft_non_max_suppression`` (for oriented corners
    ``sv.oriented_box_soft_non_max_suppression``, whose scores are float64) or ``sv.box_weighted_box_fusion``.
    They return a :class:`fastpipo.SoftNmsResult` or a :class:`fastpipo.FusionResult`. ``wbf`` rejects boxes with
    ``x2 < x1`` or ``y2 < y1`` and negative scores, as supervision does.

    ``masks=`` (methods ``"nms"``, ``"greedy_nmm"`` and ``"soft_nms"``, supervision semantics, also for a
    ``Tiles`` built with the SAHI layout: only its offsets are used) is a list with one entry per tile:
    ``(n_t, h_t, w_t)`` bool or :class:`fastpipo.CropMasks` of that tile, ``n_t = tile_counts[t]``. The masks are
    moved to the full image ``image_shape=(H, W)`` (taken from a ``Tiles``, required otherwise), clipped at its
    border as ``InferenceSlicer`` does, and decided on pixels as in :func:`fastpipo.nms`. ``result.masks`` holds
    the moved masks of the result rows, dense when every tile entry was dense and a ``CropMasks`` otherwise.

    ``keypoints=`` (``(N, K, D)``, row-aligned with ``boxes``, in tile coordinates) is shifted by the tile offset of
    its row (the add is done in float64 and cast back to the keypoint dtype; a keypoint at ``(0, 0)``, which
    supervision uses for a missing one, is shifted like the others) and returned in ``result.keypoints`` for the
    result rows. It is carried, never merged: a ``"greedy_nmm"`` group keeps its keeper's keypoints, and
    ``method="wbf"`` with ``keypoints=`` raises ``ValueError`` (a fused box has no single source row).

    ``metric="oks"`` (methods ``"nms"`` and ``"soft_nms"`` only, needs ``keypoints=``) decides overlap by object
    keypoint similarity on the full-image keypoints, as :func:`fastpipo.oks_nms` and :func:`fastpipo.soft_oks_nms`
    do (``threshold`` for ``"nms"``, ``sigma`` for ``"soft_nms"``, both default 0.9; soft-NMS keeps every row), with
    each row's box area ``(x2 - x1) * (y2 - y1)`` in float64 (an inverted side counts as 0) as the OKS scale. ``sigmas`` and
    ``visibility_threshold`` are the arguments of those functions and apply to ``metric="oks"`` only. OKS has no
    class rule: ``class_ids`` need ``class_agnostic=True`` (they are passed through to the result). ``semantics``,
    ``image_shape``, ``masks`` and oriented boxes raise ``ValueError``. ``result.boxes`` holds the shifted boxes of
    the result rows. A person cut by a tile border has a partial skeleton whose OKS against the full one can stay
    under the threshold, so both can survive.
    """
    resolved = semantics if semantics is not None or not isinstance(tiles, Tiles) else tiles.semantics
    if isinstance(resolved, str) and resolved == "ultralytics":
        return _merge_tiles_ultralytics(
            boxes, scores, class_ids, tile_counts, tiles, method, image_shape, threshold, metric, class_agnostic,
            recheck_match, sigma, num_models, masks, keypoints, sigmas, visibility_threshold, max_det,
        )
    if max_det is not None:
        raise TypeError("max_det applies to semantics='ultralytics' only")
    method = check_option("greedy_nmm" if method is None else method, "method", _TILE_METHODS)
    given = {"recheck_match": recheck_match, "sigma": sigma, "num_models": num_models}
    for name, only in _METHOD_ONLY.items():
        if given[name] is not None and method != only:
            raise TypeError(f"{name} applies to method={only!r} only, not method={method!r}")
    if threshold is not None and method == "soft_nms":
        raise TypeError("threshold does not apply to method='soft_nms' (use sigma)")
    oks = isinstance(metric, str) and metric.lower() == "oks"
    if not oks and (sigmas is not None or visibility_threshold is not None):
        raise TypeError("sigmas and visibility_threshold apply to metric='oks' only")
    if keypoints is not None and method == "wbf":
        raise ValueError("method='wbf' does not take keypoints=: a fused box has no single source row")
    if oks:
        if method not in ("nms", "soft_nms"):
            raise ValueError(f"metric='oks' applies to method='nms' and 'soft_nms' only, not {method!r}")
        return _merge_tiles_oks(
            boxes, scores, class_ids, tile_counts, tiles, method, image_shape, class_agnostic, semantics, masks,
            threshold, sigma, keypoints, sigmas, visibility_threshold,
        )
    kp = None if keypoints is None else _carried(keypoints, boxes)
    threshold = 0.5 if threshold is None else threshold
    recheck_match = method != "nmm" if recheck_match is None else recheck_match  # nmm: SAHI 0.14.2 rule; others ignore it
    sigma = 0.5 if sigma is None else sigma
    sahi_clamp = masks is None and image_shape is not None
    if sahi_clamp:
        image_shape = _check_image_shape(image_shape)
    r = _merge_tiles_raw(
        boxes, scores, class_ids, tile_counts, tiles,
        full_shape=image_shape if sahi_clamp else None,
        image_shape=image_shape if masks is not None else None,
        threshold=threshold, method=method, metric=metric, class_agnostic=class_agnostic, semantics=semantics,
        recheck_match=recheck_match, sigma=sigma, num_models=num_models, masks=masks,
    )
    r = without_classes(r, class_ids) if isinstance(r, MergeResult) else r
    if kp is not None and not isinstance(r, FusionResult):
        r = dataclasses.replace(r, keypoints=_shift_keypoints(kp, r.keep, tile_counts, tiles))
    return r


def _merge_tiles_ultralytics(
    boxes, scores, class_ids, tile_counts, tiles, method, image_shape, threshold, metric, class_agnostic,
    recheck_match, sigma, num_models, masks, keypoints, sigmas, visibility_threshold, max_det,
):
    """merge_tiles with semantics="ultralytics": validation of the keywords, then the Ultralytics merge."""
    from . import _ultra_tiles

    if method is not None:
        method = check_option(method, "method", _TILE_METHODS)
        if method != "nms":
            raise ValueError(f"semantics='ultralytics' has only method='nms' (Ultralytics' merge), got {method!r}")
    for name, value in (("recheck_match", recheck_match), ("sigma", sigma), ("num_models", num_models)):
        if value is not None:
            raise TypeError(f"{name} applies to method={_METHOD_ONLY[name]!r}, not to semantics='ultralytics'")
    if sigmas is not None or visibility_threshold is not None:
        raise TypeError("sigmas and visibility_threshold apply to metric='oks' only")
    if metric is not None and check_option(metric, "metric", ("iou", "ios", "oks"), lower=True) != "iou":
        raise ValueError(f"semantics='ultralytics' decides on IoU (xyxy) or probiou (xywhr), not metric={metric!r}")
    return _ultra_tiles.merge(
        boxes, scores, class_ids, tile_counts=tile_counts, tiles=tiles, image_shape=image_shape,
        threshold=threshold, class_agnostic=class_agnostic, max_det=max_det, keypoints=keypoints, masks=masks,
    )


def _tile_offset_array(tiles):
    return tiles.offsets if isinstance(tiles, Tiles) else tiles


def _row_offsets(tile_counts, tiles, n):
    """`(n, 2)` float64 tile offset of every input row."""
    counts = _prepare_counts(tile_counts, n)
    off = _prepare_offsets(_tile_offset_array(tiles), counts.shape[0], np.float64)
    return np.repeat(off, counts, axis=0)


def _shift_keypoints(kpts, rows, tile_counts, tiles):
    """Keypoints of input `rows` moved to the full image: float64 add of the row's tile offset, cast back."""
    row_off = _row_offsets(tile_counts, tiles, kpts.shape[0])[rows]
    out = kpts[rows].astype(np.float64)
    out[..., 0] += row_off[:, 0][:, None]
    out[..., 1] += row_off[:, 1][:, None]
    return np.ascontiguousarray(out.astype(kpts.dtype))


def _merge_tiles_oks(
    boxes, scores, class_ids, tile_counts, tiles, method, image_shape, class_agnostic, semantics, masks, threshold,
    sigma, keypoints, sigmas, visibility_threshold,
):
    """merge_tiles with metric="oks": shift the keypoints, then OKS NMS or soft OKS NMS (box areas as the scale)."""
    if keypoints is None:
        raise ValueError("metric='oks' needs keypoints=")
    if masks is not None:
        raise ValueError("metric='oks' does not take masks=")
    if semantics is not None:
        raise ValueError("metric='oks' takes no semantics (the keypoints are shifted by the tile offsets only)")
    if image_shape is not None:
        raise ValueError("image_shape is not used with metric='oks' (nothing is clamped)")
    _reject_nd(boxes, "merge_tiles")
    if _is_oriented(boxes):
        raise ValueError("metric='oks' does not support oriented boxes (N, 4, 2)")
    class_agnostic = check_bool(class_agnostic, "class_agnostic")
    if class_ids is not None and not class_agnostic:
        raise ValueError("metric='oks' has no class rule: pass class_agnostic=True to merge_tiles with class_ids")
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    k = _carried(keypoints, boxes)
    c = _prepare_class_ids(class_ids, n)
    s = _prepare_real(scores, n, "scores")
    row_off = _row_offsets(tile_counts, tiles, n)
    b64 = b.astype(np.float64)
    # an inverted side counts as zero, as everywhere else in FastPiPo (a doubly inverted box has a positive signed area)
    areas = np.maximum(b64[:, 2] - b64[:, 0], 0.0) * np.maximum(b64[:, 3] - b64[:, 1], 0.0)
    moved = _shift_keypoints(k, np.arange(n), tile_counts, tiles)
    if method == "nms":
        r = oks_nms(
            moved, s, threshold=0.9 if threshold is None else threshold, areas=areas, sigmas=sigmas,
            visibility_threshold=visibility_threshold,
        )
        both = np.concatenate([row_off, row_off], axis=1)[r.keep]
        shifted_boxes = np.ascontiguousarray((b64[r.keep] + both).astype(b.dtype))
        return dataclasses.replace(r, boxes=shifted_boxes, class_ids=None if c is None else c[r.keep])
    return soft_oks_nms(
        moved, s, sigma=0.9 if sigma is None else sigma, max_det=None, areas=areas, sigmas=sigmas,
        visibility_threshold=visibility_threshold,
    )


def _merge_soft_wbf(
    boxes, scores, class_ids, tile_counts, tile_offsets, full_shape, threshold, method, metric, class_agnostic,
    sigma, num_models, rule="supervision",
):
    """merge_tiles for soft-NMS and WBF: supervision's shift, then the array functions of supervision."""
    if full_shape is not None:
        raise ValueError("image_shape is not used with semantics='supervision' (InferenceSlicer does not clamp)")
    metric = "iou" if metric is None else metric
    metric_code = _METRIC_CODES[check_option(metric, "metric", tuple(_METRIC_CODES), lower=True)]
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    counts = _prepare_counts(tile_counts, n)
    raw = _validate_offsets(tile_offsets, counts.shape[0])
    dtype = np.result_type(b.dtype, raw.dtype)
    if dtype not in (np.float32, np.float64):
        dtype = np.dtype(np.float64)
    use_classes = class_ids is not None and not class_agnostic
    if method == "wbf":
        thr = check_threshold(threshold)
        _check_num_models(num_models)
    s_raw = _as_numeric(scores, "scores")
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
            semantics=rule,
        )
    parts = [dtype, s_raw.dtype] + ([np.asarray(class_ids).dtype] if use_classes else []) + [np.float32]
    out_dtype = np.result_type(*parts)
    return _sv_fusion_rows(
        np.ascontiguousarray(w, dtype=np.float64), np.ascontiguousarray(s_raw, dtype=np.float64), c, metric_code,
        thr, num_models, out_dtype,
    )


def _tile_crops(masks, counts, tile_sizes):
    """One `CropMasks` for the rows of all tiles (tile coordinates) and whether every entry was dense."""
    from ._masks import CropMasks, _as_crops

    if not isinstance(masks, (list, tuple)) or len(masks) != counts.shape[0]:
        got = len(masks) if isinstance(masks, (list, tuple)) else type(masks).__name__
        raise ValueError(f"masks must be a list with one entry per tile ({counts.shape[0]}), got {got}")
    parts, all_dense = [], True
    for t, m in enumerate(masks):
        crops, dense = _as_crops(m, int(counts[t]), name=f"masks[{t}]")
        if tile_sizes is not None and tuple(crops.image_shape) != tile_sizes[t]:
            raise ValueError(
                f"masks[{t}] has size {tuple(crops.image_shape)}, but tile {t} is {tile_sizes[t]} (height, width)"
            )
        parts.append(crops)
        all_dense = all_dense and dense
    if not parts:
        return None, True
    lens = np.concatenate([np.diff(p.indptr) for p in parts])
    indptr = np.zeros(lens.shape[0] + 1, dtype=np.int64)
    np.cumsum(lens, out=indptr[1:])
    h = max(p.image_shape[0] for p in parts)
    w = max(p.image_shape[1] for p in parts)
    merged = CropMasks(
        np.concatenate([p.data for p in parts]),
        indptr,
        np.concatenate([p.offsets for p in parts]),
        np.concatenate([p.shapes for p in parts]),
        (h, w),
    )
    return merged, all_dense


def _merge_tiles_masks(
    boxes, scores, class_ids, tile_counts, tile_offsets, tile_sizes, masks, image_shape, full_shape, threshold,
    method, metric, class_agnostic, semantics, sigma, num_models,
):
    """merge_tiles with masks: supervision's shift of boxes and masks, then the mask functions."""
    import dataclasses

    from . import _core, _mask_merge
    from ._decode import _image_shape
    from ._masks import CropMasks

    if method not in ("nms", "greedy_nmm", "soft_nms"):
        raise ValueError(f"masks= supports method 'nms', 'greedy_nmm' and 'soft_nms', got {method!r}")
    rule = _mask_merge.resolve_semantics(semantics, soft=method == "soft_nms")
    if full_shape is not None:
        raise ValueError("image_shape is required with masks= (it is not a SAHI clamp there)")
    if image_shape is None:
        raise ValueError("masks= needs image_shape=(height, width) of the full image")
    H, W = _image_shape(image_shape)
    if _is_oriented(boxes):
        raise ValueError("masks= is defined for (N, 4) boxes; oriented boxes (N, 4, 2) have no mask rule")
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    counts = _prepare_counts(tile_counts, n)
    raw = _validate_offsets(tile_offsets, counts.shape[0])
    if raw.size and np.abs(raw.astype(np.float64)).max() > 2**30:
        raise ValueError("tiles magnitude must be at most 2**30 with masks=")
    dtype = np.result_type(b.dtype, raw.dtype)
    if dtype not in (np.float32, np.float64):
        dtype = np.dtype(np.float64)
    crops, all_dense = _tile_crops(masks, counts, tile_sizes)
    row_off = np.repeat(raw.astype(dtype), counts, axis=0)
    w = b.astype(dtype) + np.concatenate([row_off, row_off], axis=1)
    if crops is None:  # no tiles at all
        crops = CropMasks.from_dense(np.zeros((0, H, W), np.bool_))
    else:
        d = np.repeat(raw.astype(np.int64), counts, axis=0).astype(np.int32)
        data, indptr, offsets, shapes = _core.shift_crops(
            np.ascontiguousarray(crops.data.view(np.uint8)), crops.indptr, np.ascontiguousarray(crops.offsets),
            np.ascontiguousarray(crops.shapes), int(crops.image_shape[0]), int(crops.image_shape[1]),
            np.ascontiguousarray(d[:, 0]), np.ascontiguousarray(d[:, 1]), H, W,
        )
        crops = CropMasks(data.view(np.bool_), indptr, offsets, shapes, (H, W))
    if method == "soft_nms":
        r = _soft_nms(
            w, scores, class_ids, sigma=sigma, metric="iou" if metric is None else metric,
            class_agnostic=class_agnostic, semantics=rule, masks=crops,
        )
    else:
        s = _prepare_scores(scores, n, b.dtype).astype(dtype)
        run = _mask_merge.run_nms if method == "nms" else _mask_merge.run_greedy_nmm
        r = run(
            w, s, class_ids, crops, threshold=threshold,
            metric=metric,
            class_agnostic=class_agnostic, semantics="supervision",
        )
    return dataclasses.replace(r, masks=r.masks.to_dense() if all_dense else r.masks)
