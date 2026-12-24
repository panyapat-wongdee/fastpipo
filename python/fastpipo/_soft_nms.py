"""soft-NMS for HBB (supervision or ensemble-boxes semantics) and oriented boxes (supervision semantics) (docs/semantics.md, "v0.4 reference rules").

The C++ core finds the overlapping pairs and runs the sequential selection. Every `exp` runs here, in
NumPy, on arrays of the dtype the reference uses, so the bits match the reference on any NumPy build.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
import numpy.typing as npt

from ._masks import CropMasks
from . import _types
from . import _core, _obb  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import (
    _METRICS,
    _as_numeric,
    _check_finite,
    _is_oriented,
    _prepare_boxes,
    _prepare_class_ids,
    _reject_nd,
    resolve_metric,
)
from ._order import by_score
from ._checks import check_bool, check_option, check_real, check_real_type, check_threshold
from ._result import SoftNmsResult

_log = logging.getLogger("fastpipo")

_SOFT_SEMANTICS = ("supervision", "supervision_0_32", "ensemble_boxes")


def _prepare_soft_scores(scores, n):
    arr = _as_numeric(scores, "scores")
    if arr.ndim != 1:
        raise ValueError(f"scores must have shape (N,), got {arr.shape}")
    if arr.shape[0] != n:
        raise ValueError(f"scores has length {arr.shape[0]}, boxes has length {n}")
    # soft-NMS multiplies scores in their own dtype, so scores are not converted to the box dtype.
    if arr.dtype not in (np.float32, np.float64):
        _log.debug("scores: converting dtype %s to float64", arr.dtype)
        arr = arr.astype(np.float64)
    return np.ascontiguousarray(arr)


def soft_nms(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    class_ids: npt.ArrayLike | None = None,
    *,
    sigma: _types.Real = 0.5,
    decay: _types.Decay = "gaussian",
    threshold: _types.Real | None = None,
    score_threshold: _types.Real | None = None,
    metric: _types.Metric | None = None,
    class_agnostic: bool = False,
    semantics: _types.SoftSemantics | None = None,
    masks: npt.ArrayLike | CropMasks | None = None,
    keypoints: npt.ArrayLike | None = None,
) -> SoftNmsResult:
    """Soft-NMS on ``(N, 4)`` boxes or ``(N, 4, 2)`` oriented corners. Nothing is dropped: scores are decayed.

    ``semantics="supervision"`` reproduces supervision 0.33's soft-NMS (``Detections.with_soft_nms``; Gaussian only,
    IoU or IoS): the not yet selected row with the highest current score is selected next, and every partner with an
    overlap above 0 is multiplied by ``exp(-overlap ** 2 / sigma)``. ``semantics="supervision_0_32"`` reproduces
    ``sv.box_soft_non_max_suppression`` of supervision 0.32.3: a single pass in the order of the initial scores,
    each row decayed by the squared overlaps with the rows before it. ``semantics="ensemble_boxes"`` reproduces ensemble-boxes' ``soft_nms`` loop (Gaussian or
    linear, IoU only, re-selects the highest score at every step; ``threshold`` is its ``Nt`` for the
    linear rule, default 0.5, and is accepted only there: any other combination raises ``TypeError``).
    ``semantics=None`` selects ``"supervision"`` (0.33 and later); ``metric=None`` selects ``"iou"``. The core does not clamp boxes to [0, 1] (``fastpipo.ensemble_boxes`` does). Oriented corners
    support the two supervision rules and reproduce ``sv.oriented_box_soft_non_max_suppression``: the
    overlap is the float64 oriented IoU or IoS of v0.3 and the decayed scores are float64.

    ``masks=`` (``(N, H, W)`` bool or ``fpp.CropMasks``) decides the overlap on pixels, as supervision's
    ``mask_soft_non_max_suppression`` does (supervision semantics, Gaussian); ``result.masks`` holds the ``keep``
    rows of the masks.

    ``keypoints=`` (``(N, K, D)``, one row per box) is carried: ``result.keypoints`` holds the ``keep`` rows. The boxes
    alone decide the overlap; for OKS overlap use :func:`fastpipo.soft_oks_nms`.

    Returns a `SoftNmsResult` with the decayed ``scores`` (input order) and ``keep`` (see its docs).
    """
    from ._keypoints import _carried

    kp = None if keypoints is None else _carried(keypoints, boxes)
    r = _soft_nms_impl(
        boxes, scores, class_ids, sigma=sigma, decay=decay, threshold=threshold, score_threshold=score_threshold,
        metric=metric, class_agnostic=class_agnostic, semantics=semantics, masks=masks,
    )
    return r if kp is None else dataclasses.replace(r, keypoints=np.ascontiguousarray(kp[r.keep]))


def _soft_nms_impl(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    class_ids: npt.ArrayLike | None = None,
    *,
    sigma: _types.Real = 0.5,
    decay: _types.Decay = "gaussian",
    threshold: _types.Real | None = None,
    score_threshold: _types.Real | None = None,
    metric: _types.Metric | None = None,
    class_agnostic: bool = False,
    semantics: _types.SoftSemantics | None = None,
    masks: npt.ArrayLike | CropMasks | None = None,
) -> SoftNmsResult:
    """`soft_nms` without `keypoints=`."""
    class_agnostic = check_bool(class_agnostic, "class_agnostic")
    if masks is not None:
        from . import _mask_merge

        rule = _mask_merge.resolve_semantics(semantics, soft=True)
        decay = check_option(decay, "decay", ("gaussian", "linear"))
        if decay != "gaussian":
            raise ValueError("masks= supports decay='gaussian' only (supervision)")
        if threshold is not None:
            raise TypeError("threshold applies only to semantics='ensemble_boxes' with decay='linear'")
        metric_code = resolve_metric(metric, "soft_nms", "supervision")
        if not check_real_type(sigma, "sigma") > 0:
            raise ValueError(f"Value of `sigma` must be greater than 0, {sigma} given.")
        if score_threshold is not None:
            check_real(score_threshold, "score_threshold")
        return _mask_merge.run_soft_nms(
            boxes, scores, class_ids, masks, sigma=sigma, score_threshold=score_threshold,
            metric_code=metric_code, class_agnostic=class_agnostic, rule=rule,
        )
    _reject_nd(boxes, "soft_nms")
    semantics = "supervision" if semantics is None else check_option(semantics, "semantics", _SOFT_SEMANTICS)
    rule = semantics  # "supervision" (0.33 and later), "supervision_0_32" or "ensemble_boxes"
    if semantics == "supervision_0_32":
        semantics = "supervision"  # the same validation; only the decay loop below differs
    if semantics == "ensemble_boxes" and _is_oriented(boxes):
        raise ValueError("oriented boxes (N, 4, 2) need semantics='supervision': ensemble-boxes has no oriented soft-NMS")
    decay = check_option(decay, "decay", ("gaussian", "linear"))
    if semantics == "supervision" and decay != "gaussian":
        raise ValueError("semantics='supervision' supports decay='gaussian' only")
    if threshold is not None and not (semantics == "ensemble_boxes" and decay == "linear"):
        raise TypeError("threshold applies only to semantics='ensemble_boxes' with decay='linear'")
    metric_code = resolve_metric(metric, "soft_nms", semantics)
    if semantics == "ensemble_boxes" and metric_code != 0:
        raise ValueError("semantics='ensemble_boxes' supports metric='iou' only (got 'ios')")
    if semantics == "supervision":
        if not check_real_type(sigma, "sigma") > 0:  # NaN fails too, as in supervision
            raise ValueError(f"Value of `sigma` must be greater than 0, {sigma} given.")
    else:
        sigma = check_real(sigma, "sigma")
        if decay == "gaussian" and sigma == 0.0:
            raise ValueError("sigma must not be 0 with method='gaussian' (the reference returns NaN scores)")
    threshold = 0.5 if threshold is None else check_threshold(threshold)
    if score_threshold is not None:
        check_real(score_threshold, "score_threshold")

    b = _prepare_boxes(boxes)
    n = b.shape[0]
    s = _prepare_soft_scores(scores, n)
    category_dtype = None if class_ids is None or class_agnostic else np.asarray(class_ids).dtype
    c = None if class_agnostic else _prepare_class_ids(class_ids, n)
    _check_finite(b, s)

    if semantics == "supervision" and b.ndim == 3:
        # supervision's oriented IoU matrix is float64, so the decayed scores are float64 whatever the inputs are
        if n == 0:
            return SoftNmsResult(scores=np.zeros(0, dtype=np.float64), keep=np.zeros(0, dtype=np.int64))
        decayed = (_sv_decayed_obb if rule == "supervision_0_32" else _sv_reselect_obb)(b, s, c, metric_code, sigma)
        keep = np.arange(n, dtype=np.int64) if score_threshold is None else np.flatnonzero(decayed > score_threshold)
        return SoftNmsResult(scores=decayed, keep=np.ascontiguousarray(keep, dtype=np.int64))
    if semantics == "supervision":
        score_dtype = (
            np.result_type(b.dtype, s.dtype, np.float64)
            if category_dtype is None
            else np.result_type(b.dtype, s.dtype, category_dtype)
        )
        if n == 0:
            return SoftNmsResult(scores=np.zeros(0, dtype=score_dtype), keep=np.zeros(0, dtype=np.int64))
        decayed = (_sv_decayed if rule == "supervision_0_32" else _sv_reselect)(b, s, c, metric_code, sigma, score_dtype)
        if score_threshold is None:
            keep = np.arange(n, dtype=np.int64)
        else:
            keep = np.flatnonzero(decayed > score_threshold).astype(np.int64)
        return SoftNmsResult(scores=decayed, keep=keep)

    # ensemble-boxes
    if n == 0:
        return SoftNmsResult(scores=np.zeros(0, dtype=s.dtype), keep=np.zeros(0, dtype=np.int64))
    out_scores, keep = _eb_soft_arrays(b, s, c, decay, threshold, sigma, score_threshold)
    return SoftNmsResult(scores=out_scores, keep=np.sort(keep))


def _sv_decayed(b, s, c, metric_code, sigma, score_dtype):
    """supervision's decayed scores (input order) for prepared arrays: float32/float64 boxes `(n, 4)` and
    scores, int64 classes or None, `n >= 1`. `sigma` is used as given (its type matters to NumPy)."""
    n = len(b)
    # The FastPiPo tie rule stands in for supervision's unstable argsort.
    order = by_score(s, (b[:, 3], b[:, 2], b[:, 1], b[:, 0]))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    pairs = (_core.sv_pairs_f32 if b.dtype == np.float32 else _core.sv_pairs_f64)(b, c, metric_code)
    decay_sum = _core.sv_decay_sum(*pairs, rank)
    return s.astype(score_dtype, copy=False) * np.exp(-decay_sum / sigma)


def _sv_rank(b, s):
    """Position of every row in supervision's score-sorted order (FastPiPo's tie rule stands in for its unstable argsort)."""
    order = by_score(s, (b[:, 3], b[:, 2], b[:, 1], b[:, 0]))
    rank = np.empty(len(b), dtype=np.int64)
    rank[order] = np.arange(len(b), dtype=np.int64)
    return rank


def _sv_reselect(b, s, c, metric_code, sigma, score_dtype):
    """supervision >= 0.33.0 soft-NMS scores (input order) for prepared arrays, as `_sv_decayed`: after every decay the
    highest current score is selected next. The overlap matrix is float32, so `exp(-(overlap ** 2) / sigma)` is computed
    here in NumPy on the float32 pair values, as supervision does, and C++ only selects and multiplies."""
    rank = _sv_rank(b, s)
    i, j, value = (_core.sv_pairs_f32 if b.dtype == np.float32 else _core.sv_pairs_f64)(b, c, metric_code)
    factor = np.exp(-(value**2) / sigma)
    scores = np.ascontiguousarray(s.astype(score_dtype, copy=False))
    select = _core.sv_reselect_f32 if score_dtype == np.float32 else _core.sv_reselect_f64
    return select(scores, rank, i, j, np.ascontiguousarray(factor, dtype=np.float64))


def _sv_reselect_obb(b, s, c, metric_code, sigma):
    """Oriented twin of `_sv_reselect` (float64 overlap and scores)."""
    env = _obb.corner_envelope(b)
    rank = _sv_rank(env, s)
    pairs = (_core.sv_obb_pairs_f32 if b.dtype == np.float32 else _core.sv_obb_pairs_f64)(b, c, metric_code, rank)
    factor = np.exp(-(pairs[2] ** 2) / sigma)
    scores = np.ascontiguousarray(s.astype(np.float64, copy=False))
    return _core.sv_reselect_f64(scores, rank, pairs[0], pairs[1], np.ascontiguousarray(factor, dtype=np.float64))


def _sv_decayed_obb(b, s, c, metric_code, sigma):
    """supervision's oriented soft-NMS scores (input order, float64) for prepared arrays: float32/float64 corners
    `(n, 4, 2)`, scores, int64 classes or None, `n >= 1`."""
    n = len(b)
    env = _obb.corner_envelope(b)
    # The FastPiPo tie rule (envelope x1, y1, x2, y2, then input index) stands in for supervision's unstable argsort.
    order = by_score(s, (env[:, 3], env[:, 2], env[:, 1], env[:, 0]))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    pairs = (_core.sv_obb_pairs_f32 if b.dtype == np.float32 else _core.sv_obb_pairs_f64)(b, c, metric_code, rank)
    decay_sum = _core.sv_decay_sum_f64(*pairs[:3], rank)
    return s.astype(np.float64, copy=False) * np.exp(-decay_sum / sigma)


def _eb_soft_arrays(b, s, c, rule, iou_threshold, sigma, score_threshold):
    """ensemble-boxes `cpu_soft_nms_float` on prepared arrays (float32/float64 boxes and scores, int64
    classes or None). `rule` is "gaussian", "linear" or "hard" (the reference's branch for any method
    other than 1 and 2: weight 0 where the IoU exceeds `iou_threshold`). Returns (scores, keep)."""
    i, j, value = (_core.eb_pairs_f32 if b.dtype == np.float32 else _core.eb_pairs_f64)(b, c)
    if rule == "linear":
        weight = np.ones(value.shape[0])
        mask = value > iou_threshold
        weight[mask] = 1.0 - value[mask]
    elif rule == "hard":
        weight = np.ones(value.shape[0])
        weight[value > iou_threshold] = 0
    else:
        ovr = value.copy()
        np.multiply(ovr, ovr, out=ovr)
        np.negative(ovr, out=ovr)
        weight = ovr / sigma
        np.exp(weight, out=weight)
    weight = np.ascontiguousarray(weight, dtype=np.float64)
    select = _core.soft_select_f32 if s.dtype == np.float32 else _core.soft_select_f64
    out_scores, layout = select(s, c, i, j, weight)
    if score_threshold is None:
        keep = layout
    else:
        keep = layout[out_scores[layout] > score_threshold]
    return out_scores, np.ascontiguousarray(keep, dtype=np.int64)
