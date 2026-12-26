"""supervision adapter: ``with_nms``, ``with_nmm``, ``with_soft_nms`` and ``with_fusion`` for ``_sv.Detections`` backed by
FastPiPo, plus the array functions ``box_soft_non_max_suppression``, ``oriented_box_soft_non_max_suppression``
and ``box_weighted_box_fusion``.

Both functions take the same arguments as ``Detections.with_nms`` / ``with_nmm`` and return the
same result (boxes, confidences, class ids, tracker ids, ``data`` columns and metadata of the
winners). Masks (dense ``bool`` arrays and ``CompactMask``) are decided on pixels by FastPiPo. Detections that
FastPiPo does not handle (uint8 masks, masks with oriented boxes, integer boxes or corners, odd dtypes,
missing confidence or class ids, and for ``with_nmm`` native Inference oriented boxes) are passed to supervision's
own method, so behavior and error messages stay those of supervision. ``supervision`` is imported only when needed.

Typical use with ``InferenceSlicer``::

    slicer = sv.InferenceSlicer(callback, overlap_filter=sv.OverlapFilter.NONE)
    detections = fpp.supervision.with_nmm(slicer(image), threshold=0.5, overlap_metric="IOS")
"""

from __future__ import annotations

import dataclasses
import types
import typing

import numpy as np
import numpy.typing as npt

from . import _api, _mask_merge, _masks, _obb, _sv_compat, _types
from ._keypoints import oks_nms as _oks_nms, soft_oks_nms as _soft_oks_nms
from ._fusion import _sv_fusion_rows
from ._soft_nms import soft_nms as _soft_nms, _sv_decayed, _sv_decayed_obb, _sv_reselect, _sv_reselect_obb

if typing.TYPE_CHECKING:
    import supervision as _sv
else:  # the annotations resolve at runtime without importing supervision
    _sv = types.SimpleNamespace(
        Detections=typing.Any, OverlapMetric=typing.Any, CompactMask=typing.Any, KeyPoints=typing.Any
    )

__all__ = [
    "box_soft_non_max_suppression",
    "box_weighted_box_fusion",
    "from_compact_mask",
    "key_points_with_nms",
    "key_points_with_oks_nms",
    "oriented_box_soft_non_max_suppression",
    "to_compact_mask",
    "with_fusion",
    "with_nmm",
    "with_nms",
    "with_soft_nms",
]

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))


def _confidence(detections) -> np.ndarray:
    """The confidence column (the fast paths need it; supervision types it as optional)."""
    return typing.cast(np.ndarray, detections.confidence)


def _metric_name(overlap_metric) -> typing.Any:
    return str(getattr(overlap_metric, "value", overlap_metric)).lower()


def _corners(detections):
    """The oriented-box corners of ``detections`` as (N, 4, 2) float32/float64, else None."""
    from supervision.config import ORIENTED_BOX_COORDINATES

    if ORIENTED_BOX_COORDINATES not in detections.data:
        return None
    corners = detections.data[ORIENTED_BOX_COORDINATES]
    if not isinstance(corners, np.ndarray) or corners.dtype not in _FLOATS:
        return None
    if corners.shape != (len(detections), 4, 2):
        return None
    return corners


def _has_obb(detections) -> bool:
    from supervision.config import ORIENTED_BOX_COORDINATES

    return ORIENTED_BOX_COORDINATES in detections.data


def _has_native_obb(detections) -> bool:
    """True when a row is a native Inference oriented box (``data["native_obb"]``, supervision 0.33 and later):
    supervision's NMM keeps the best row of such a group unchanged, or raises, instead of merging it."""
    flags = detections.data.get("native_obb")
    return flags is not None and bool(np.any(flags))


def _crop_masks(detections):
    """The masks of ``detections`` as `fpp.CropMasks`, or None when FastPiPo does not take them
    (no masks, uint8 or other non-bool dense masks, a mask count that differs from the boxes)."""
    from . import _masks

    mask = detections.mask
    if mask is None:
        return None
    if isinstance(mask, np.ndarray):
        if mask.dtype != np.bool_ or mask.ndim != 3 or mask.shape[0] != len(detections):
            return None
        return _masks.CropMasks.from_dense(mask)
    from supervision import CompactMask

    if isinstance(mask, CompactMask) and len(mask) == len(detections):
        return from_compact_mask(mask)
    return None


def _masks_ok(detections) -> bool:
    """True when the masks (if any) can be decided by FastPiPo: bool dense or CompactMask, no oriented boxes."""
    if detections.mask is None:
        return True
    if _has_obb(detections):
        return False  # supervision's mask path ignores the corners; keep its exact behavior
    mask = detections.mask
    if isinstance(mask, np.ndarray):
        # supervision counts the pixels that a masked array hides as background; `CropMasks` would not see them
        return (
            mask.dtype == np.bool_ and mask.ndim == 3 and mask.shape[0] == len(detections)
            and not isinstance(mask, np.ma.MaskedArray)
        )
    try:
        from supervision import CompactMask
    except ImportError:  # pragma: no cover
        return False
    if not (isinstance(mask, CompactMask) and len(mask) == len(detections)):
        return False
    # crops CropMasks would reject (outside the image, negative offsets) go to supervision, as it defines them
    h, w = mask.image_shape
    off, shp = np.asarray(mask.offsets, np.int64), np.asarray(mask._crop_shapes, np.int64)
    return bool(
        (off >= 0).all() and (shp >= 0).all() and (off[:, 0] + shp[:, 1] <= w).all() and (off[:, 1] + shp[:, 0] <= h).all()
    )


def _fast_path(detections, class_agnostic) -> bool:
    """True when FastPiPo can reproduce supervision's result for these detections."""
    if not _masks_ok(detections):
        return False
    xyxy, conf = detections.xyxy, detections.confidence
    if _has_obb(detections):
        corners = _corners(detections)
        # supervision concatenates merged corners (the corners dtype) with unchanged rows (the xyxy
        # dtype), so both must agree for the output dtypes to match.
        if corners is None or xyxy.dtype != corners.dtype:
            return False
        ref_dtype = corners.dtype
    else:
        ref_dtype = xyxy.dtype
    if xyxy.dtype not in _FLOATS or conf is None or conf.dtype not in _FLOATS:
        return False
    if conf.dtype != ref_dtype and conf.dtype != np.float32:
        return False  # float64 confidences with float32 boxes would be rounded
    if not class_agnostic:
        cid = detections.class_id
        if cid is None or cid.dtype.kind not in "iu":
            return False
    return True


def _delegate(detections, name, threshold, class_agnostic, overlap_metric, overlap_on=None):
    """Call supervision's own method. Its mask paths need an ``OverlapMetric``, not a string. ``overlap_on`` is
    forwarded only when given, so supervision 0.32.3 (which has no such argument) raises its own ``TypeError``."""
    from supervision import OverlapMetric

    extra = {} if overlap_on is None else {"overlap_on": overlap_on}
    return getattr(detections, name)(
        threshold=threshold,
        class_agnostic=class_agnostic,
        overlap_metric=OverlapMetric.from_value(overlap_metric),
        **extra,
    )


def _overlap_on_to_supervision(detections, overlap_on) -> bool:
    """True when a given ``overlap_on`` must be handled by supervision itself: always on 0.32.3 (its methods have no
    such argument and raise the ``TypeError``), on 0.33 and later when it asks for another geometry than the one
    FastPiPo decides on by default (masks when present, else the boxes), for an empty input (the reference validates
    the value first) and for a value it does not know."""
    if overlap_on is None:
        return False
    if not _sv_compat.is_modern() or len(detections) == 0:
        return True
    value = str(getattr(overlap_on, "value", overlap_on)).lower()
    return value != ("mask" if detections.mask is not None else "box")


def _number(threshold):
    """supervision treats a boolean threshold as 0 or 1; the native validator takes real numbers only."""
    return float(threshold) if isinstance(threshold, (bool, np.bool_)) else threshold


def _class_ids(detections, class_agnostic):
    if class_agnostic or detections.class_id is None:
        return None
    return detections.class_id


def with_nms(detections: _sv.Detections, threshold: float = 0.5, class_agnostic: bool = False, overlap_metric: str | _sv.OverlapMetric = "IOU", overlap_on: typing.Any = None) -> _sv.Detections:
    """``detections.with_nms(...)`` computed by FastPiPo (supervision semantics).

    ``overlap_on`` (supervision 0.33 and later) names the geometry that decides: ``"mask"`` or ``"box"``. The default
    one is computed by FastPiPo; another one is passed to supervision."""
    if _overlap_on_to_supervision(detections, overlap_on):
        return _delegate(detections, "with_nms", _number(threshold), class_agnostic, overlap_metric, overlap_on)
    if len(detections) == 0:
        return detections
    threshold = _number(threshold)
    if not _fast_path(detections, class_agnostic):
        return _delegate(detections, "with_nms", threshold, class_agnostic, overlap_metric)
    r = _api._merge_impl(
        "nms",
        _corners(detections) if _has_obb(detections) else detections.xyxy,
        _confidence(detections),
        _class_ids(detections, class_agnostic),
        threshold=threshold,
        metric=_metric_name(overlap_metric),
        class_agnostic=bool(class_agnostic),
        semantics="supervision",
        masks=_turned_crops(detections.mask) if _is_compact(detections.mask) else _crop_masks(detections),
        mask_output=False,
        reorder=False,  # the adapter returns supervision's input order
    )
    return _select(detections, np.sort(r.keep))  # supervision keeps the input order


def with_nmm(detections: _sv.Detections, threshold: float = 0.5, class_agnostic: bool = False, overlap_metric: str | _sv.OverlapMetric = "IOU", overlap_on: typing.Any = None) -> _sv.Detections:
    """``detections.with_nmm(...)`` computed by FastPiPo (supervision semantics).

    Each group becomes one detection: the union box, the area-weighted confidence, and the class
    id, tracker id and ``data`` of the highest-scoring member. Native Inference oriented boxes
    (``data["native_obb"]``) are passed to supervision, which keeps the best member of a group unchanged.
    ``overlap_on``: see :func:`with_nms`.
    """
    if _overlap_on_to_supervision(detections, overlap_on):
        return _delegate(detections, "with_nmm", _number(threshold), class_agnostic, overlap_metric, overlap_on)
    if len(detections) == 0:
        return detections
    threshold = _number(threshold)
    if _has_native_obb(detections) or not _fast_path(detections, class_agnostic):
        return _delegate(detections, "with_nmm", threshold, class_agnostic, overlap_metric)
    corners = _corners(detections) if _has_obb(detections) else None
    if compact := _is_compact(detections.mask):
        r = _mask_merge.run_greedy_nmm(
            detections.xyxy,
            _confidence(detections),
            _class_ids(detections, class_agnostic),
            _turned_crops(detections.mask),
            threshold=threshold,
            metric=_metric_name(overlap_metric),
            class_agnostic=bool(class_agnostic),
            semantics="supervision",
            copy_singletons=False,
        )
    else:
        r = _api.greedy_nmm(
            detections.xyxy if corners is None else corners,
            _confidence(detections),
            _class_ids(detections, class_agnostic),
            threshold=threshold,
            metric=_metric_name(overlap_metric),
            class_agnostic=bool(class_agnostic),
            semantics="supervision",
            weight_boxes=None if corners is None else detections.xyxy,
            masks=_crop_masks(detections),
        )
    merged = np.diff(r.groups.indptr) > 1  # the keeper is the first member
    # copies, so the winners' columns are safe to edit
    out = _select(detections, r.keep, with_mask=compact or r.masks is None)
    if r.masks is not None:
        crops = typing.cast(_masks.CropMasks, r.masks)  # the input masks were crops, so the merged ones are
        out.mask = _with_turned_unions(out.mask, crops, np.flatnonzero(merged)) if compact else crops.to_dense()
    if corners is None:
        out.xyxy = r.boxes  # singletons are unchanged; merged groups get promote_types(input, float32)
    else:
        # Oriented boxes: merged rows carry the merged corners and their envelope, singletons are
        # unchanged (the result already holds both, in the corners dtype).
        out.xyxy = r.xyxy
        out.data["xyxyxyxy"] = r.boxes
    # Masks and corners decide the groups there, so the boxes of a group can have no area; box groups always have some.
    weighted = merged if corners is None and r.masks is None else _obb.weighted_groups(detections.xyxy, r.groups)
    if merged.any():
        # supervision gives weighted groups float32 confidences and leaves the winner's of the others as it is, then
        # concatenates: float32 when every group is weighted, else the promotion with the input dtype.
        conf_dtype = np.float32 if weighted.all() else np.result_type(np.float32, _confidence(detections).dtype)
        conf = out.confidence.astype(conf_dtype)
        conf[weighted] = r.scores[weighted]
        out.confidence = conf
    return out


# ---------------------------------------------------------------------------------------------------------------------
# soft-NMS and weighted box fusion


def _select(detections, indices, with_mask=True):
    """``detections[indices]``. supervision's ``select`` copies a dense mask array twice (about 85 ms per 100 masks
    at 1080p each); this copies it once, or not at all with ``with_mask=False`` (the caller sets ``mask`` itself)."""
    mask = detections.mask
    if not isinstance(mask, np.ndarray):
        return detections[indices]
    import copy

    shell = copy.copy(detections)
    shell.mask = None
    out = shell[indices]
    out.mask = mask[indices] if with_mask else None
    return out


def _is_compact(mask) -> bool:
    if mask is None or isinstance(mask, np.ndarray):
        return False
    from supervision import CompactMask

    return isinstance(mask, CompactMask)


def _soft_fast_path(detections, class_agnostic) -> bool:
    """True when FastPiPo reproduces ``Detections.with_soft_nms`` for these detections."""
    if not _masks_ok(detections):
        return False
    xyxy, conf = detections.xyxy, detections.confidence
    if conf is None or xyxy.dtype not in _FLOATS or conf.dtype not in _FLOATS:
        return False
    oriented = _has_obb(detections)
    if oriented and _corners(detections) is None:
        return False  # integer, float16 or flat corners: supervision's own arithmetic
    if not class_agnostic:
        cid = detections.class_id
        if cid is None or cid.dtype.kind not in "iu":
            return False
        # supervision groups oriented boxes by the float64 class column: ids above 2**53 would collide there
        if oriented and cid.size and (cid.max() > 2**53 or cid.min() < -(2**53)):
            return False
    return True


def _sigma_is_nan(sigma) -> bool:
    try:
        return bool(np.isnan(float(sigma)))
    except (TypeError, ValueError):
        return False


def _delegate_soft(detections, sigma, class_agnostic, score_threshold, overlap_metric, overlap_on):
    """supervision's own ``with_soft_nms``; the two newer arguments are forwarded only when given."""
    extra = {}
    if overlap_metric is not None:
        extra["overlap_metric"] = overlap_metric
    if overlap_on is not None:
        extra["overlap_on"] = overlap_on
    return detections.with_soft_nms(sigma=sigma, class_agnostic=class_agnostic, score_threshold=score_threshold, **extra)


def with_soft_nms(detections: _sv.Detections, sigma: float = 0.5, class_agnostic: bool = False, score_threshold: float | None = None, overlap_metric: str | _sv.OverlapMetric | None = None, overlap_on: typing.Any = None) -> _sv.Detections:
    """``detections.with_soft_nms(...)`` computed by FastPiPo (supervision semantics).

    Returns a copy with the decayed confidence; with ``score_threshold`` the detections whose decayed
    confidence is at or below it are dropped. The rule follows the installed supervision: from 0.33.0 the highest
    current score is selected again after every decay, in 0.32.3 one pass in the order of the initial scores.
    ``overlap_metric`` (default IoU) and ``overlap_on`` exist from supervision 0.33.0; on 0.32.3 they raise the
    ``TypeError`` of supervision. Detections with equal confidences are ordered by FastPiPo's tie rule, where supervision's
    ``argsort`` is unstable, so the result can differ from supervision's on tied scores. Masks (dense bool or ``CompactMask``) are decided on pixels. Oriented-box
    detections, masks with oriented boxes, other mask types, and detections with an infinite box coordinate or
    confidence, are passed to supervision. NaN in the boxes, the confidence or
    ``sigma`` raises ``ValueError``.
    """
    if (overlap_metric is not None and not _sv_compat.is_modern()) or _overlap_on_to_supervision(detections, overlap_on):
        return _delegate_soft(detections, sigma, class_agnostic, score_threshold, overlap_metric, overlap_on)
    if len(detections) == 0:
        return detections
    if not _soft_fast_path(detections, class_agnostic):
        return _delegate_soft(detections, sigma, class_agnostic, score_threshold, overlap_metric, overlap_on)
    # Oriented boxes are decided by their corners; the envelope in `xyxy` is not read.
    boxes = _corners(detections) if _has_obb(detections) else detections.xyxy
    conf = _confidence(detections)
    if np.isnan(boxes).any() or np.isnan(conf).any():
        raise ValueError("Soft-NMS needs boxes and confidences without NaN")
    if _sigma_is_nan(sigma):
        raise ValueError(f"Value of `sigma` must be greater than 0, {sigma} given.")
    if np.isinf(boxes).any() or np.isinf(conf).any():
        return _delegate_soft(detections, sigma, class_agnostic, score_threshold, overlap_metric, overlap_on)
    if score_threshold is not None and _sigma_is_nan(score_threshold):
        raise ValueError("score_threshold must not be NaN")
    metric = typing.cast(_types.Metric, "iou" if overlap_metric is None else _metric_name(_metric_from(overlap_metric)))
    rule = typing.cast(_types.SoftSemantics, _sv_compat.soft_rule())
    crops = _crop_masks(detections)
    if crops is not None:
        from ._mask_merge import run_soft_nms

        if not sigma > 0:
            raise ValueError(f"Value of `sigma` must be greater than 0, {sigma} given.")

        # the masks of the result are not needed: `detections` keeps its own
        result = run_soft_nms(
            boxes, conf, _class_ids(detections, class_agnostic), crops, sigma=sigma, score_threshold=None,
            metric_code=_api._METRICS[metric], class_agnostic=bool(class_agnostic), build_masks=False, rule=rule,
        )
    else:
        result = _soft_nms(
            boxes, conf, _class_ids(detections, class_agnostic), sigma=sigma, metric=metric,
            class_agnostic=bool(class_agnostic), semantics=rule,
        )
    out = _select(detections, np.arange(len(detections), dtype=np.int64))
    out.confidence = result.scores
    if score_threshold is None:
        return out
    return out[result.scores > score_threshold]


def _metric_from(overlap_metric):
    from supervision import OverlapMetric

    return OverlapMetric.from_value(overlap_metric)


def _category_codes(categories):
    """int64 codes that order and group like the category values (exact value equality)."""
    if np.all(np.isfinite(categories)) and np.all(categories == np.round(categories)):
        if categories.size == 0 or (categories.min() > -(2.0**62) and categories.max() < 2.0**62):
            return categories.astype(np.int64)
    return np.unique(categories, return_inverse=True)[1].reshape(-1).astype(np.int64)


def box_soft_non_max_suppression(predictions: np.ndarray, sigma: float = 0.5, overlap_metric: str | _sv.OverlapMetric = "IOU") -> np.ndarray:
    """``sv.box_soft_non_max_suppression`` computed by FastPiPo: decayed scores in input order.

    ``predictions`` is ``(N, 5)`` or ``(N, 6)`` ``(x1, y1, x2, y2, score[, class])``. Infinite values
    and unusual input are passed to supervision; NaN in the boxes or scores raises ``ValueError``.
    """
    sv_function = _sv_compat.kernel("box_soft")

    metric = _metric_from(overlap_metric)
    ok = (
        isinstance(predictions, np.ndarray)
        and predictions.ndim == 2
        and predictions.shape[1] in (5, 6)
        and predictions.dtype in _FLOATS
        and len(predictions) > 0
    )
    if not ok:
        return sv_function(predictions, sigma=sigma, overlap_metric=metric)
    boxes, scores = predictions[:, :4], predictions[:, 4]
    categories = predictions[:, 5] if predictions.shape[1] > 5 else None
    if np.isnan(boxes).any() or np.isnan(scores).any():
        raise ValueError("Soft-NMS needs boxes and scores without NaN")
    if _sigma_is_nan(sigma):
        raise ValueError(f"Value of `sigma` must be greater than 0, {sigma} given.")
    non_finite = bool(np.isinf(boxes).any() or np.isinf(scores).any())
    if categories is not None:
        non_finite = non_finite or not np.all(np.isfinite(categories))
    if non_finite:
        return sv_function(predictions, sigma=sigma, overlap_metric=metric)
    if not sigma > 0:
        raise ValueError(f"Value of `sigma` must be greater than 0, {sigma} given.")
    dtype = predictions.dtype
    score_dtype = np.result_type(dtype, dtype, dtype if categories is not None else np.float64)
    decayed = _sv_reselect if _sv_compat.is_modern() else _sv_decayed
    return decayed(
        np.ascontiguousarray(boxes), np.ascontiguousarray(scores),
        None if categories is None else _category_codes(categories), _api._METRICS[metric.value.lower()], sigma,
        score_dtype,
    )


def oriented_box_soft_non_max_suppression(predictions: np.ndarray, oriented_boxes: np.ndarray, sigma: float = 0.5, overlap_metric: str | _sv.OverlapMetric = "IOU") -> np.ndarray:
    """``sv.oriented_box_soft_non_max_suppression`` computed by FastPiPo: float64 decayed scores in input order.

    ``predictions`` is ``(N, 5)`` or ``(N, 6)`` ``(x1, y1, x2, y2, score[, class])`` and ``oriented_boxes`` is
    ``(N, 4, 2)`` corners (float32 or float64). The envelope columns of ``predictions`` are not read. Input
    supervision handles differently (empty, flat ``(N, 8)`` or integer corners, infinite values) is passed to
    supervision; NaN in the scores or corners raises ``ValueError``. Validation errors are supervision's.
    """
    sv_function = _sv_compat.kernel("obb_soft")
    metric = _metric_from(overlap_metric)
    helpers = _sv_compat.private("_validate_sigma", "_validate_oriented_nms_inputs")
    if helpers is None:
        return sv_function(predictions, oriented_boxes, sigma=sigma, overlap_metric=metric)
    validate_sigma, validate_inputs = helpers
    validate_sigma(sigma)
    validate_inputs(predictions, oriented_boxes)
    ok = (
        isinstance(predictions, np.ndarray)
        and isinstance(oriented_boxes, np.ndarray)
        and predictions.dtype in _FLOATS
        and oriented_boxes.dtype in _FLOATS
        and oriented_boxes.ndim == 3
        and len(predictions) > 0
    )
    if not ok:
        return sv_function(predictions, oriented_boxes, sigma=sigma, overlap_metric=metric)
    scores = predictions[:, 4]
    categories = predictions[:, 5] if predictions.shape[1] > 5 else None
    if np.isnan(scores).any() or np.isnan(oriented_boxes).any():
        raise ValueError("Soft-NMS needs oriented boxes and scores without NaN")
    non_finite = bool(np.isinf(scores).any() or np.isinf(oriented_boxes).any())
    if categories is not None:
        non_finite = non_finite or not np.all(np.isfinite(categories))
    if non_finite:
        return sv_function(predictions, oriented_boxes, sigma=sigma, overlap_metric=metric)
    decayed = _sv_reselect_obb if _sv_compat.is_modern() else _sv_decayed_obb
    return decayed(
        np.ascontiguousarray(oriented_boxes), np.ascontiguousarray(scores),
        None if categories is None else _category_codes(categories), _api._METRICS[metric.value.lower()], sigma,
    )


def box_weighted_box_fusion(predictions: np.ndarray, iou_threshold: float = 0.5, overlap_metric: str | _sv.OverlapMetric = "IOU", num_models: int | None = None) -> np.ndarray:
    """``sv.box_weighted_box_fusion`` computed by FastPiPo (same validation, same output).

    ``predictions`` is ``(N, 5)`` or ``(N, 6)`` ``(x1, y1, x2, y2, score[, class])``. Returns the fused
    predictions ordered by descending score, with the dtype supervision gives.
    """
    sv_function = _sv_compat.kernel("box_wbf")
    helpers = _sv_compat.private(
        "_validate_iou_threshold", "_validate_num_models", "_validate_fusion_predictions_shape",
        "_validate_fusion_confidences", "_validate_fusion_boxes", "_validate_fusion_class_ids",
    )
    if helpers is None:
        return sv_function(predictions, iou_threshold, _metric_from(overlap_metric), num_models)
    validate_threshold, validate_models, validate_shape, validate_confidences, validate_boxes, validate_classes = helpers
    validate_threshold(iou_threshold)
    validate_models(num_models)
    metric = _metric_from(overlap_metric)
    validate_shape(predictions)
    output_dtype = np.result_type(predictions.dtype, np.float32)
    if len(predictions) == 0:
        return predictions.astype(output_dtype)
    if predictions.dtype not in _FLOATS:
        return sv_function(predictions, iou_threshold, metric, num_models)
    validate_confidences(predictions[:, 4])
    validate_boxes(predictions[:, :4])
    with_class = predictions.shape[1] > 5
    classes = predictions[:, 5] if with_class else None
    if with_class:
        validate_classes(classes)
    if with_class:
        unique, codes = np.unique(typing.cast(np.ndarray, classes), return_inverse=True)
        codes = codes.reshape(-1).astype(np.int64)
    else:
        unique, codes = None, None
    result = _sv_fusion_rows(
        np.ascontiguousarray(predictions[:, :4], dtype=np.float64),
        np.ascontiguousarray(predictions[:, 4], dtype=np.float64),
        codes, _api._METRICS[metric.value.lower()], float(iou_threshold), num_models, output_dtype, validate=False,
    )
    columns = [result.boxes, result.scores[:, None]]
    if with_class:
        columns.append(typing.cast(np.ndarray, unique)[result.class_ids].astype(output_dtype)[:, None])
    return np.hstack(columns)


def _fusion_fast_path(detections, class_agnostic) -> bool:
    """True when FastPiPo reproduces ``Detections.with_fusion`` for the rows of these detections."""
    from supervision import Detections

    if type(detections) is not Detections or detections.mask is not None or _has_obb(detections):
        return False
    xyxy, conf = detections.xyxy, detections.confidence
    if conf is None or xyxy.dtype not in _FLOATS or conf.dtype not in _FLOATS:
        return False
    if not class_agnostic:
        cid = detections.class_id
        if cid is None or cid.dtype.kind not in "iu" or cid.dtype == np.uint64:
            return False
    # supervision names the bad rows in its error, so rows it rejects go to it
    return bool(np.isfinite(xyxy).all() and np.isfinite(conf).all() and (conf >= 0).all() and (xyxy[:, 2:] >= xyxy[:, :2]).all())


def with_fusion(detections: _sv.Detections, threshold: float = 0.5, class_agnostic: bool = False, overlap_metric: str | _sv.OverlapMetric = "IOU", overlap_on: typing.Any = None, num_models: int | None = None, sources: npt.ArrayLike | None = None, box_weights: typing.Any = "confidence", source_weights: npt.ArrayLike | None = None, can_seed: npt.ArrayLike | None = None, *, return_groups: bool = False) -> typing.Any:
    """``detections.with_fusion(...)`` (weighted box fusion, supervision 0.34 and later) computed by FastPiPo.

    Each cluster becomes one detection: the confidence-weighted mean box, the mean confidence (times
    ``min(size, num_models) / num_models`` with ``num_models``), and the class id, tracker id and ``data`` of its
    highest-scoring member. With ``return_groups=True`` the result is ``(detections, groups)``, where ``groups[i]`` lists
    the input rows of row ``i``. FastPiPo fuses plain boxes; masks, oriented boxes, ``sources``, ``box_weights="uniform"``,
    ``source_weights`` and ``can_seed`` are passed to supervision, whose result is the same but not faster.
    """
    if not hasattr(detections, "with_fusion"):
        raise AttributeError("with_fusion needs a supervision release that has Detections.with_fusion (0.34 or later)")
    options = {"threshold": threshold, "class_agnostic": class_agnostic, "overlap_metric": overlap_metric,
               "overlap_on": overlap_on, "num_models": num_models, "sources": sources, "box_weights": box_weights,
               "source_weights": source_weights, "can_seed": can_seed}
    plain = sources is None and source_weights is None and can_seed is None and _option(box_weights) == "confidence"
    if not plain or len(detections) == 0 or _option(overlap_on) not in (None, "box") or not _fusion_fast_path(detections, class_agnostic):
        return detections.with_fusion(**options, return_groups=return_groups)
    # One row through supervision's own method: it checks the arguments, and it says the dtype of the result, which
    # depends on its release (0.37 stops counting the class ids) and may come with a deprecation warning.
    first = type(detections)(
        xyxy=detections.xyxy[:1], confidence=_confidence(detections)[:1],
        class_id=None if detections.class_id is None else detections.class_id[:1],
    ).with_fusion(**options)
    fused = _sv_fusion_rows(
        np.ascontiguousarray(detections.xyxy, dtype=np.float64),
        np.ascontiguousarray(_confidence(detections), dtype=np.float64),
        None if class_agnostic else np.ascontiguousarray(detections.class_id, dtype=np.int64),
        _api._METRICS[_metric_name(overlap_metric)], float(threshold), num_models, first.xyxy.dtype, validate=False,
    )
    indptr, indices = fused.groups.indptr, fused.groups.indices
    out = _select(detections, indices[indptr[:-1]])  # the first member of a cluster is its winner
    out.xyxy, out.confidence = fused.boxes, fused.scores
    if not return_groups:
        return out
    members, ends = indices.tolist(), indptr.tolist()
    return out, [members[a:b] for a, b in zip(ends, ends[1:])]


def _option(value) -> typing.Any:
    """The text of a supervision option given as a string or as its enum member, ``None`` as it is."""
    return None if value is None else str(getattr(value, "value", value)).lower()


def from_compact_mask(cm: _sv.CompactMask) -> _masks.CropMasks:
    """Convert a `supervision.CompactMask` to `fpp.CropMasks`, keeping each crop and offset."""
    from . import _masks

    n = len(cm)
    crops = [np.ascontiguousarray(cm.crop(i), dtype=np.bool_) for i in range(n)]
    shapes = np.array([c.shape for c in crops], dtype=np.int32).reshape(n, 2)
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum([c.size for c in crops], out=indptr[1:])
    data = np.concatenate([c.ravel() for c in crops]) if n else np.zeros(0, np.bool_)
    offsets = np.ascontiguousarray(cm.offsets, dtype=np.int32).reshape(n, 2)
    h, w = (int(v) for v in cm.image_shape)
    return _masks.CropMasks(data, indptr, offsets, shapes, (h, w))


def _turned_crops(cm: _sv.CompactMask) -> _masks.CropMasks:
    """The masks of ``cm`` with x and y exchanged. ``CompactMask`` stores run lengths column by column, so these crops
    are its runs written out in a row. NMS and greedy NMM on masks count pixels and do not depend on the orientation."""
    rles, shapes = cm._rles, np.asarray(cm._crop_shapes, np.int32).reshape(-1, 2)
    n = len(rles)
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1], out=indptr[1:])
    runs = np.concatenate(rles) if n else np.zeros(0, np.int32)
    first = np.zeros(n + 1, np.int64)  # of the runs of each mask
    np.cumsum([len(r) for r in rles], out=first[1:])
    covered = np.concatenate(([0], np.cumsum(runs, dtype=np.int64)))[first]
    if np.array_equal(covered, indptr) and (runs >= 0).all():
        is_set = (np.arange(len(runs)) - np.repeat(first[:-1], np.diff(first))) % 2 == 1  # a mask starts with background
        data = np.repeat(is_set, runs)
    else:  # counts that do not add up to the crop: as supervision decodes them
        data = np.concatenate([np.asarray(cm.crop(i), dtype=np.bool_).ravel(order="F") for i in range(n)])
    offsets = np.asarray(cm.offsets, np.int32).reshape(n, 2)
    h, w = (int(v) for v in cm.image_shape)
    return _masks.CropMasks(
        data, indptr, np.ascontiguousarray(offsets[:, ::-1]), np.ascontiguousarray(shapes[:, ::-1]), (w, h)
    )


def _with_turned_unions(cm: _sv.CompactMask, unions: _masks.CropMasks, rows: np.ndarray) -> _sv.CompactMask:
    """``cm`` with the masks ``rows`` replaced by those of ``unions``, whose x and y are exchanged. The other masks keep
    their run lengths."""
    from supervision import CompactMask

    rles = list(cm._rles)
    shapes = np.array(cm._crop_shapes, dtype=np.int32).reshape(-1, 2)
    offsets = np.array(cm.offsets, dtype=np.int32).reshape(-1, 2)
    for i in rows:
        rles[i] = _run_lengths(unions.data[unions.indptr[i] : unions.indptr[i + 1]])
    shapes[rows], offsets[rows] = unions.shapes[rows, ::-1], unions.offsets[rows, ::-1]
    return CompactMask(rles, shapes, offsets, (int(cm.image_shape[0]), int(cm.image_shape[1])))


def _rle_counts(mask_2d: np.ndarray) -> np.ndarray:
    """The run lengths of a 2-D bool mask as ``CompactMask`` stores them: column by column (Fortran order), the first
    count is the number of leading ``False`` pixels (0 when the mask starts with ``True``), int32. supervision's own
    encoder moved between releases (``utils.converters`` to ``shapes.converters``), so it is written out here."""
    return _run_lengths(np.asarray(mask_2d, dtype=np.bool_).ravel(order="F"))


def _run_lengths(flat: np.ndarray) -> np.ndarray:
    if flat.size == 0:
        return np.array([0], dtype=np.int32)
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], boundaries, [flat.size]))).astype(np.int32)
    return np.concatenate(([np.int32(0)], runs)) if flat[0] else runs


def to_compact_mask(crops: _masks.CropMasks) -> _sv.CompactMask:
    """Convert `fpp.CropMasks` to a `supervision.CompactMask` with the same crops and offsets."""
    from supervision import CompactMask

    rles = [_rle_counts(crops.crop(i)) for i in range(len(crops))]
    return CompactMask(
        rles,
        np.array(crops.shapes, dtype=np.int32).reshape(-1, 2),
        np.array(crops.offsets, dtype=np.int32).reshape(-1, 2),
        (int(crops.image_shape[0]), int(crops.image_shape[1])),
    )


# ---- keypoints (v0.14) ----


def _keypoint_boxes(key_points) -> np.ndarray:
    """The box of each skeleton as ``KeyPoints.with_nms`` builds it: float32 extent of the valid keypoints (x and y
    finite and not both zero, and ``visible`` when set); a skeleton without a valid keypoint gets the zero box."""
    xy = key_points.xy[..., :2]
    valid = ~np.all(xy == 0, axis=-1) & np.isfinite(xy).all(axis=-1)
    if key_points.visible is not None:
        valid = valid & key_points.visible
    has_valid = valid.any(axis=1)
    x_min = np.min(np.where(valid, xy[..., 0], np.inf), axis=1, initial=np.inf)
    y_min = np.min(np.where(valid, xy[..., 1], np.inf), axis=1, initial=np.inf)
    x_max = np.max(np.where(valid, xy[..., 0], -np.inf), axis=1, initial=-np.inf)
    y_max = np.max(np.where(valid, xy[..., 1], -np.inf), axis=1, initial=-np.inf)
    boxes = np.stack([x_min, y_min, x_max, y_max], axis=1).astype(np.float32)
    boxes[~has_valid] = 0.0
    return boxes


def _box_areas(key_points) -> np.ndarray:
    """Area of each skeleton's box in float64, the OKS scale (as ``CocoMetric`` uses a box area)."""
    b = _keypoint_boxes(key_points).astype(np.float64)
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def key_points_with_nms(
    key_points: _sv.KeyPoints,
    threshold: float = 0.5,
    class_agnostic: bool = False,
    overlap_metric: str | _sv.OverlapMetric = "IOU",
) -> _sv.KeyPoints:
    """``key_points.with_nms(...)`` computed by FastPiPo (supervision 0.32.3 semantics).

    Box NMS on the box of each skeleton's valid keypoints (see ``KeyPoints.with_nms``); the survivors keep the
    input order and come from ``key_points.select``. Inputs FastPiPo does not take (a missing
    ``detection_confidence`` or ``class_id``, non-float confidences, a threshold outside [0, 1]) go to
    supervision's own method, so errors are supervision's.
    """
    if len(key_points) == 0:
        return key_points
    conf, cid = key_points.detection_confidence, key_points.class_id
    delegate = (
        conf is None
        or conf.dtype not in _FLOATS
        or (not class_agnostic and (cid is None or cid.dtype.kind not in "iu"))
        or isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.integer, np.floating))
        or not 0.0 <= threshold <= 1.0
    )
    if delegate:
        from supervision import OverlapMetric

        return key_points.with_nms(
            threshold=threshold, class_agnostic=class_agnostic, overlap_metric=OverlapMetric.from_value(overlap_metric)
        )
    r = _api._merge_impl(
        "nms",
        _keypoint_boxes(key_points),
        conf,
        None if class_agnostic else cid,
        threshold=threshold,
        metric=_metric_name(overlap_metric),
        class_agnostic=bool(class_agnostic),
        semantics="supervision",
        reorder=False,
    )
    return key_points.select(np.sort(r.keep))  # supervision keeps the input order


def key_points_with_oks_nms(
    key_points: _sv.KeyPoints,
    threshold: float = 0.9,
    *,
    sigmas: typing.Any = None,
    visibility_threshold: float | None = None,
    soft: bool = False,
    max_det: int | None = 20,
) -> _sv.KeyPoints:
    """OKS NMS of a ``sv.KeyPoints`` (class-agnostic), the mmpose rule of :func:`fastpipo.oks_nms`.

    The scores are ``detection_confidence`` (required), the keypoints ``xy[..., :2]`` and the OKS scale the area of
    each skeleton's box (the valid keypoints, as ``KeyPoints.with_nms``). Missing joints are left out of the OKS the
    way the box leaves them out: a joint at ``(0, 0)``, with a non-finite coordinate, or with ``visible`` False does not
    count (a NaN joint does not raise here). ``visibility_threshold`` additionally counts only keypoint pairs whose
    ``keypoint_confidence`` (required then) is above it. The survivors keep the input order, as ``with_nms``. ``soft=True``
    runs :func:`fastpipo.soft_oks_nms` with ``threshold`` as its ``sigma`` and ``max_det`` (default 20, ``None`` keeps
    every row) and puts the rescored scores, as at keep time, into ``detection_confidence``, as
    ``Detections.with_soft_nms`` does. No supervision reference exists; the tests compare with the array functions.
    """
    if not soft and max_det != 20:
        raise TypeError("max_det applies to soft=True only")
    if len(key_points) == 0:
        return key_points
    conf = key_points.detection_confidence
    if conf is None:
        raise ValueError("KeyPoints detection_confidence must be given for OKS NMS to be executed.")
    xy = np.asarray(key_points.xy[..., :2])
    valid = ~np.all(xy == 0, axis=-1) & np.isfinite(xy).all(axis=-1)
    if key_points.visible is not None:
        valid = valid & np.asarray(key_points.visible, dtype=bool)
    counted = valid
    if visibility_threshold is not None:
        if key_points.keypoint_confidence is None:
            raise ValueError("KeyPoints keypoint_confidence must be given when visibility_threshold is set.")
        counted = valid & (np.asarray(key_points.keypoint_confidence) > visibility_threshold)
    use_mask = visibility_threshold is not None or not valid.all()
    if use_mask:
        # the third column is 1 where the pair may count: a visibility threshold of 0.5 keeps exactly those joints
        xy = np.concatenate([np.where(valid[..., None], xy, 0), counted[..., None].astype(xy.dtype, copy=False)], axis=2)
        gate = 0.5
    else:
        gate = None
    areas = _box_areas(key_points)
    if soft:
        r = _soft_oks_nms(xy, conf, sigma=threshold, max_det=max_det, areas=areas, sigmas=sigmas, visibility_threshold=gate)
        return dataclasses.replace(key_points.select(r.keep), detection_confidence=r.scores[r.keep].astype(conf.dtype, copy=False))
    nr = _oks_nms(xy, conf, threshold=threshold, areas=areas, sigmas=sigmas, visibility_threshold=gate)
    return key_points.select(np.sort(nr.keep))
