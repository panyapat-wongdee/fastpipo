"""Weighted box fusion for HBB (docs/semantics.md, "v0.4 reference rules")."""

from __future__ import annotations

import math
import warnings

import numpy as np
import numpy.typing as npt

from . import _types
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import (
    _METRICS,
    _as_numeric,
    _check_finite,
    _is_oriented,
    _prepare_boxes,
    _prepare_class_ids,
    _reject_nd,
)
from ._checks import check_bool, check_int, check_option, check_threshold
from ._fusion_exact import fuse_class_exact, needs_exact
from ._order import by_score
from ._result import FusionResult, Groups

_FUSION_SEMANTICS = ("supervision", "ensemble_boxes")


def _check_num_models(num_models):
    if num_models is None:
        return
    check_int(num_models, "num_models", minimum=1)


def _original_dtype(values, name):
    return _as_numeric(values, name).dtype


def _sv_clusters(b, s, c, metric_code, thr):
    """Cluster all buckets with supervision's rule. Returns the C++ field tuple for every class in
    ascending class id order: (boxes, weight_sums, sizes, exponents, class_ids, indptr, indices)."""
    classes = np.zeros(len(b), dtype=np.int64) if c is None else c
    # supervision's exact path is chosen per class, from the class's own box count and extremes.
    limits = np.finfo(np.float64)
    maybe_exact = bool(
        np.max(np.abs(b)) > limits.max / (2 * len(b))
        or np.min(s, where=s > 0, initial=np.inf) <= (2 * limits.tiny) * s.max()
    )
    if not maybe_exact:
        return _core.sv_wbf(b, s, c, metric_code, thr)
    parts = []
    for cls in np.unique(classes):
        idx = np.flatnonzero(classes == cls)
        bb, ss = np.ascontiguousarray(b[idx]), np.ascontiguousarray(s[idx])
        if needs_exact(bb, ss):
            fused, wsum, exps, sizes, members = fuse_class_exact(bb, ss, thr, metric_code)
            indptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
            flat = np.fromiter((idx[m] for group in members for m in group), dtype=np.int64, count=int(indptr[-1]))
            parts.append((fused, wsum, sizes, exps, np.full(len(sizes), cls, dtype=np.int64), indptr, flat))
        else:
            cc = np.full(len(idx), cls, dtype=np.int64)
            fields = _core.sv_wbf(bb, ss, cc, metric_code, thr)
            parts.append(fields[:6] + (idx[fields[6]],))
    boxes = np.concatenate([p[0] for p in parts])
    wsum = np.concatenate([p[1] for p in parts])
    sizes = np.concatenate([p[2] for p in parts])
    exps = np.concatenate([p[3] for p in parts])
    cls_ids = np.concatenate([p[4] for p in parts])
    indices = np.concatenate([p[6] for p in parts])
    indptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return boxes, wsum, sizes, exps, cls_ids, indptr, indices


def _nd_dim(boxes):
    """1 for ``(N, 2)`` line segments, 3 for ``(N, 2, 3)`` boxes, None for every other shape."""
    arr = np.asarray(boxes)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return 1
    if arr.ndim == 3 and arr.shape[1:] == (2, 3):
        return 3
    return None


def weighted_boxes_fusion(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    class_ids: npt.ArrayLike | None = None,
    *,
    threshold: _types.Real = 0.5,
    metric: _types.Metric | None = None,
    semantics: _types.FusionSemantics | None = None,
    num_models: int | None = None,
    conf_type: str = "avg",
    model_ids: npt.ArrayLike | None = None,
    model_weights: npt.ArrayLike | None = None,
    allows_overflow: bool = False,
    clustering: _types.Clustering = "sequential",
) -> FusionResult:
    """Weighted box fusion of ``(N, 4)`` boxes (also ``(N, 2)`` line segments and ``(N, 2, 3)`` boxes).

    ``semantics=None`` resolves to ``"supervision"`` for ``(N, 4)`` and to ``"ensemble_boxes"`` for ``(N, 2)``
    (the rule of ``weighted_boxes_fusion_1d``) and ``(N, 2, 3)`` (``weighted_boxes_fusion_3d``: a min corner and
    a max corner, each ``x, y, z``). Those shapes are used as given: no clamp to [0, 1], no swap, no zero-size skip.

    ``semantics="supervision"`` reproduces ``sv.box_weighted_box_fusion``: boxes are visited by descending
    score and matched against the moving fused box of each cluster; the fused score is the mean score
    (times ``min(size, num_models) / num_models`` when ``num_models`` is given). Boxes must have
    ``x1 <= x2``, ``y1 <= y2`` and finite non-negative scores. Results are sorted by descending score.

    **Equal scores.** This function orders them with FastPiPo's tie rule (visit order by weighted score, then the
    coordinates in row order, then the input index; final order by score, then the fused coordinates), so the result
    does not depend on the order of the input. ``ensemble-boxes`` orders them with NumPy's ``argsort``, which depends
    on the input order, the NumPy build and the CPU. With tied scores the result can therefore differ from
    ``fastpipo.ensemble_boxes.weighted_boxes_fusion`` (which follows ``ensemble-boxes`` exactly), for example in the
    number of clusters. Both are valid fusions. Use the drop-in when you need ``ensemble-boxes``' own result.

    **All-zero scores** (``semantics="ensemble_boxes"``): a cluster whose scores sum to zero divides by zero, so its
    fused box is NaN and a ``RuntimeWarning`` is raised. ``ensemble-boxes`` does the same; FastPiPo keeps that
    result instead of hiding it.

    Inputs: boxes and scores are numeric arrays or lists of numbers (``TypeError`` for complex, bool, string and
    object arrays); an empty list is N = 0; ``allows_overflow`` must be a bool.
    """
    allows_overflow = check_bool(allows_overflow, "allows_overflow")
    metric = "iou" if metric is None else metric
    if _is_oriented(boxes):
        raise NotImplementedError(
            "oriented boxes (N, 4, 2) are not supported by weighted_boxes_fusion: neither reference defines "
            "oriented WBF on corners (use fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated or "
            "weighted_boxes_fusion_quadrangle)"
        )
    nd = _nd_dim(boxes)
    shape6 = np.asarray(boxes).shape
    if len(shape6) == 2 and shape6[1] == 6:
        raise ValueError(
            f"boxes must have shape (N, 4) or (N, 4, 2), got {shape6}; "
            "reshape 3D boxes (x1, y1, z1, x2, y2, z2) to (N, 2, 3)"
        )
    if semantics is None:
        semantics = "supervision" if nd is None else "ensemble_boxes"
    semantics = check_option(semantics, "semantics", _FUSION_SEMANTICS)
    if nd is not None:
        if semantics != "ensemble_boxes":
            raise ValueError(
                "semantics='supervision' supports (N, 4) boxes only; (N, 2) and (N, 2, 3) boxes use "
                "the ensemble_boxes rule"
            )
        from ._fusion_nd import weighted_boxes_fusion_nd

        return weighted_boxes_fusion_nd(
            boxes, scores, class_ids, threshold=threshold, metric=metric, num_models=num_models,
            conf_type=conf_type, model_ids=model_ids, model_weights=model_weights,
            allows_overflow=allows_overflow, clustering=clustering,
        )
    if semantics == "ensemble_boxes":
        return _eb_fusion(
            boxes, scores, class_ids, threshold, metric, num_models, conf_type, model_ids,
            model_weights, allows_overflow, clustering,
        )
    if conf_type != "avg":
        raise ValueError("conf_type applies to semantics='ensemble_boxes' only")
    if model_ids is not None or model_weights is not None:
        raise ValueError("model_ids and model_weights apply to semantics='ensemble_boxes' only")
    if allows_overflow:
        raise ValueError("allows_overflow applies to semantics='ensemble_boxes' only")
    if clustering != "sequential":
        raise ValueError("clustering applies to semantics='ensemble_boxes' only")
    thr = check_threshold(threshold, "threshold")
    _check_num_models(num_models)
    metric_code = _METRICS[check_option(metric, "metric", tuple(_METRICS), lower=True)]

    box_dtype = _original_dtype(boxes, "boxes")
    if box_dtype not in (np.float32, np.float64):  # dtype policy: other dtypes are converted to float32 first
        box_dtype = np.dtype(np.float32)
    score_dtype = _original_dtype(scores, "scores")
    b32 = _prepare_boxes(boxes)
    n = b32.shape[0]
    out_dtype = np.result_type(box_dtype, score_dtype, np.float32)
    s_raw = _as_numeric(scores, "scores")
    if s_raw.ndim != 1 or s_raw.shape[0] != n:
        raise ValueError(f"scores must have shape ({n},), got {s_raw.shape}")
    c = _prepare_class_ids(class_ids, n)
    if n == 0:
        i64 = np.zeros(0, dtype=np.int64)
        return FusionResult(
            boxes=np.zeros((0, 4), dtype=out_dtype),
            scores=np.zeros(0, dtype=out_dtype),
            class_ids=None if c is None else i64,
            groups=Groups(indptr=np.zeros(1, dtype=np.int64), indices=i64.copy(), merged=np.zeros(0, dtype=np.bool_)),
        )
    b = np.ascontiguousarray(b32, dtype=np.float64)
    s = np.ascontiguousarray(s_raw, dtype=np.float64)
    _check_finite(b, s)
    return _sv_fusion_rows(b, s, c, metric_code, thr, num_models, out_dtype)


def _sv_fusion_rows(b, s, c, metric_code, thr, num_models, out_dtype, validate=True):
    """supervision WBF on float64 boxes `(n, 4)` and scores, int64 classes or None, `n >= 1`."""
    if validate:
        if np.any(s < 0):
            raise ValueError("scores must be non-negative")
        if not np.all((b[:, 2] >= b[:, 0]) & (b[:, 3] >= b[:, 1])):
            raise ValueError("boxes must satisfy x1 <= x2 and y1 <= y2")

    fused, wsum, sizes, exps, cls_ids, indptr, indices = _sv_clusters(b, s, c, metric_code, thr)
    mean_scores = np.ldexp(wsum / sizes, exps)
    if num_models is not None:
        mean_scores = mean_scores * (np.minimum(sizes, num_models) / num_models)
    out_boxes = fused.astype(out_dtype, copy=False)
    out_scores = mean_scores.astype(out_dtype, copy=False)
    order = np.argsort(-out_scores, kind="stable")

    new_sizes = sizes[order]
    new_indptr = np.concatenate([[0], np.cumsum(new_sizes)]).astype(np.int64)
    total = int(new_indptr[-1])
    gather = np.repeat(indptr[:-1][order] - new_indptr[:-1], new_sizes) + np.arange(total, dtype=np.int64)
    return FusionResult(
        boxes=np.ascontiguousarray(out_boxes[order]),
        scores=np.ascontiguousarray(out_scores[order]),
        class_ids=None if c is None else np.ascontiguousarray(cls_ids[order]),
        groups=Groups(indptr=new_indptr, indices=indices[gather], merged=np.ones(total, dtype=np.bool_)),
    )


# ---------------------------------------------------------------------------------------------------------------------
# ensemble-boxes rule

_CONF_TYPES = ("avg", "max", "box_and_model_avg", "absent_model_aware_avg")
_SCALAR_PRODUCT = (np.float32(1) * 3).dtype  # of a float32 scalar and a Python int: float64 on NumPy 1.x
_F32_DIVISION = np.lib.NumpyVersion(np.__version__) < "2.0.0"  # `float32_array /= np.float64`, see semantics.md


def _warn_non_finite(fused):
    """The reference's NumPy division warns when a cluster's total score is 0 (NaN or inf coordinates)."""
    if np.isnan(fused).any():
        warnings.warn("invalid value encountered in divide", RuntimeWarning, stacklevel=3)
    if np.isinf(fused).any():
        warnings.warn("divide by zero encountered in divide", RuntimeWarning, stacklevel=3)


def _eb_check_conf_type(conf_type):
    if conf_type not in _CONF_TYPES:
        raise ValueError(
            f'Unknown conf_type: {conf_type}. Must be "avg", "max" or "box_and_model_avg", or "absent_model_aware_avg"'
        )


def _eb_threshold(threshold):
    return check_threshold(threshold, "threshold")


_MAX_IMPLICIT_MODELS = 2**20


def _default_model_weights(ids, n):
    """All-ones weights for the models `0 .. max(ids)` when `model_weights` is not given."""
    models = int(ids.max()) + 1 if n else 1
    if models > _MAX_IMPLICIT_MODELS:
        raise ValueError(
            f"model_ids go up to {models - 1}: pass model_weights (one weight per model) instead of letting "
            f"{models} default weights be allocated"
        )
    return np.ones(models)


def _eb_prepare(boxes, scores, class_ids, model_ids, model_weights):
    """Validated float64 rows: boxes, raw scores, classes, model ids, model weights."""
    if _is_oriented(boxes):
        raise NotImplementedError(
            "oriented boxes (N, 4, 2) are not supported by non_maximum_weighted or semantics='ensemble_boxes': "
            "neither reference defines oriented WBF on corners"
        )
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    s_raw = _as_numeric(scores, "scores")
    if s_raw.ndim != 1 or s_raw.shape[0] != n:
        raise ValueError(f"scores must have shape ({n},), got {s_raw.shape}")
    c = _prepare_class_ids(class_ids, n)
    c = np.zeros(n, dtype=np.int64) if c is None else c
    if model_ids is None:
        ids = np.zeros(n, dtype=np.int64)
    else:
        ids = np.asarray(model_ids)
        if ids.shape != (n,) or ids.dtype.kind not in "iu":
            raise ValueError(f"model_ids must be an integer array of shape ({n},)")
        ids = ids.astype(np.int64)
        if n and ids.min() < 0:
            raise ValueError("model_ids must be non-negative")
    if model_weights is None:
        weights = _default_model_weights(ids, n)
    else:
        weights = np.asarray(model_weights, dtype=np.float64)
        if weights.ndim != 1 or weights.size == 0:
            raise ValueError("model_weights must be a non-empty 1-D array")
        if not np.all(np.isfinite(weights)):
            raise ValueError("model_weights contain NaN or inf")
    if n and ids.max() >= len(weights):
        raise ValueError("model_ids refers to a model without a weight")
    bf = np.ascontiguousarray(b, dtype=np.float64)
    sf = np.ascontiguousarray(s_raw, dtype=np.float64)
    _check_finite(bf, sf)
    return bf, sf, c, ids, weights


def _first_seen_codes(c):
    """Class codes in first-seen order, and the class id of each code."""
    if c.dtype == np.int64:
        return _core.first_seen_codes(np.ascontiguousarray(c))
    uniq, first, inverse = np.unique(c, return_index=True, return_inverse=True)
    by_first = np.argsort(first, kind="stable")
    rank = np.empty(len(uniq), dtype=np.int64)
    rank[by_first] = np.arange(len(uniq), dtype=np.int64)
    return rank[inverse.reshape(-1)], uniq[by_first]


def _tie_order(b, score, *leading):
    """Indices sorted by `leading` keys, then descending score (a NaN score first, as `argsort()[::-1]` puts it),
    then the FastPiPo tie rule."""
    keys = (b[:, 3], b[:, 2], b[:, 1], b[:, 0])
    missing = np.isnan(score)
    if missing.any():
        return np.lexsort((*keys, -score, ~missing, *reversed(leading)))
    order = by_score(score, keys)
    for codes in reversed(leading):
        order = order[np.argsort(codes[order], kind="stable")]
    return order


def _reference_visit_order(codes, s_eff, columns):
    """The visit order of ensemble-boxes: labels in first-seen order, and per label the rows sorted by
    `current_boxes[:, 1].argsort()[::-1]` on the reference's own table layout (`columns` float64 columns, the score in
    column 1). The call is the reference's, so equal scores come out in the order the installed NumPy gives them.
    ``codes`` are those of `_first_seen_codes`."""
    grouped = np.argsort(codes, kind="stable")  # rows of a label in input order, labels in first-seen order
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes))])
    parts = []
    for k in range(len(bounds) - 1):
        rows = grouped[bounds[k] : bounds[k + 1]]
        table = np.empty((len(rows), columns))
        table[:, 1] = s_eff[rows]
        parts.append(rows[table[:, 1].argsort()[::-1]])
    return np.concatenate(parts)


def _reference_final_order(scores, columns, float32_table):
    """`overall_boxes[overall_boxes[:, 1].argsort()[::-1]]` on the reference's concatenated table."""
    table = np.empty((len(scores), columns), dtype=np.float32 if float32_table else np.float64)
    table[:, 1] = scores
    return table[:, 1].argsort()[::-1]


def _empty_fusion(dtype, with_class=True):
    i64 = np.zeros(0, dtype=np.int64)
    return FusionResult(
        boxes=np.zeros((0, 4), dtype=dtype),
        scores=np.zeros(0, dtype=dtype),
        class_ids=i64 if with_class else None,
        groups=Groups(indptr=np.zeros(1, dtype=np.int64), indices=i64.copy(), merged=np.zeros(0, dtype=np.bool_)),
    )


def _permute_groups(indptr, indices, order):
    new_indptr, members = _core.take_groups(indptr, indices, np.ascontiguousarray(order, np.int64))
    return Groups(indptr=new_indptr, indices=members, merged=np.ones(len(members), dtype=np.bool_))


def _model_aware_rescale(conf_type, row_scores, row_weights, sizes, indices, ids, w_eff, weights):
    """The two rules of `_eb_rescale` that look at the models of each cluster, for all clusters at once, or None when
    the loop over the clusters has to run: a division by zero (its warnings are part of the reference's behavior), or 8
    models and more, where `np.sum` no longer adds from left to right."""
    models = len(weights)
    if models >= 8 or any(a.dtype != np.float64 for a in (row_scores, row_weights, w_eff, weights)):
        return None
    clusters = len(sizes)
    member_cluster = np.repeat(np.arange(clusters), sizes)[::-1]
    member_model = ids[indices][::-1].astype(np.int64)
    present = np.zeros((clusters, models), dtype=np.bool_)
    present[member_cluster, member_model] = True
    total = np.zeros(clusters)
    with np.errstate(all="ignore"):
        if conf_type == "box_and_model_avg":
            first = np.zeros((clusters, models))  # w_eff of the first member of each model (the last write)
            first[member_cluster, member_model] = w_eff[indices][::-1]
            for m in range(models):
                total = np.where(present[:, m], total + first[:, m], total)
            out = row_scores * sizes / row_weights * total / weights.sum()
        else:
            for m in range(models):
                total = np.where(present[:, m], total, total + weights[m])
            out = row_scores * sizes / (row_weights + total)
    return out if np.isfinite(out).all() else None


def _eb_rescale(conf_type, allows_overflow, row_scores, row_weights, indptr, indices, ids, w_eff, weights):
    """Per-cluster confidence rescale of ensemble-boxes WBF, with the reference's expressions."""
    sizes = np.diff(indptr)
    total = weights.sum()
    if conf_type in ("box_and_model_avg", "absent_model_aware_avg"):
        out = _model_aware_rescale(conf_type, row_scores, row_weights, sizes, indices, ids, w_eff, weights)
        if out is not None:
            return out
    if conf_type == "box_and_model_avg":
        out = row_scores.copy()
        for k in range(len(sizes)):
            members = indices[indptr[k] : indptr[k + 1]]
            score = row_scores[k] * len(members) / row_weights[k]
            _, idx = np.unique(ids[members], return_index=True)
            out[k] = score * w_eff[members][idx].sum() / total
        return out
    if conf_type == "absent_model_aware_avg":
        out = row_scores.copy()
        for k in range(len(sizes)):
            members = indices[indptr[k] : indptr[k + 1]]
            models = np.unique(ids[members]).astype(np.int64)
            mask = np.ones(len(weights), dtype=bool)
            mask[models] = False
            out[k] = row_scores[k] * len(members) / (row_weights[k] + weights[mask].sum())
        return out
    if conf_type == "max":
        return row_scores / weights.max()
    if not allows_overflow:
        return row_scores * np.minimum(len(weights), sizes) / total
    return row_scores * sizes / total


def _eb_fusion(boxes, scores, class_ids, threshold, metric, num_models, conf_type, model_ids,
               model_weights, allows_overflow, clustering):
    if check_option(metric, "metric", tuple(_METRICS), lower=True) != "iou":
        raise ValueError("semantics='ensemble_boxes' supports metric='iou' only")
    if num_models is not None:
        raise ValueError("num_models applies to semantics='supervision' only (use model_weights)")
    clustering = check_option(clustering, "clustering", ("sequential", "seed"))
    if not isinstance(conf_type, str):
        raise TypeError(f"conf_type must be a str, got {type(conf_type).__name__}")
    _eb_check_conf_type(conf_type)
    thr = _eb_threshold(threshold)
    b, s, c, ids, weights = _eb_prepare(boxes, scores, class_ids, model_ids, model_weights)
    with_class = class_ids is not None
    w_eff = weights[ids]
    s_eff = s * w_eff
    if clustering == "seed":
        return _eb_seed(b, s_eff, w_eff, c, ids, weights, thr, conf_type, allows_overflow, with_class)
    return _eb_wbf_rows(b, s_eff, w_eff, c, ids, weights, thr, conf_type, allows_overflow, with_class)


def _eb_wbf_rows(b, s_eff, w_eff, c, ids, weights, thr, conf_type, allows_overflow, with_class,
                 reference_order=False, float32_labels=False):
    """Sequential ensemble-boxes WBF on prepared float64 rows (`s_eff` is `score * weight`).

    The drop-in sets `reference_order` (equal scores are ordered by the reference's own `argsort` calls) and
    `float32_labels` (a joined cluster holds its label in float32, so labels above 2**24 stop matching)."""
    if len(b) == 0:
        return _empty_fusion(np.float64, with_class)
    codes, class_of_code = _first_seen_codes(c)
    if reference_order:
        order = _reference_visit_order(codes, s_eff, 8)
    else:
        order = _tie_order(b, s_eff, codes)
    fused, row_scores, row_weights, code_k, indptr, indices = _core.eb_fuse(
        b, s_eff, w_eff, c if float32_labels else codes, order.astype(np.int64), thr, 0, conf_type == "max",
        _F32_DIVISION, 0, float32_labels,
    )
    _warn_non_finite(fused)
    row_scores = _eb_rescale(conf_type, allows_overflow, row_scores, row_weights, indptr, indices, ids, w_eff, weights)
    final = _reference_final_order(row_scores, 8, False) if reference_order else _tie_order(fused, row_scores)
    class_k = code_k if float32_labels else class_of_code[code_k]
    return FusionResult(
        boxes=np.ascontiguousarray(fused[final]),
        scores=np.ascontiguousarray(row_scores[final]),
        class_ids=np.ascontiguousarray(class_k[final]) if with_class else None,
        groups=_permute_groups(indptr, indices, final),
    )


def non_maximum_weighted(
    boxes: npt.ArrayLike, scores: npt.ArrayLike, class_ids: npt.ArrayLike | None = None, *, threshold: _types.Real = 0.55, model_ids: npt.ArrayLike | None = None, model_weights: npt.ArrayLike | None = None
) -> FusionResult:
    """Non-maximum weighted fusion (ensemble-boxes 1.0.11 rule) of ``(N, 4)`` boxes.

    Boxes join the cluster whose first box they overlap most (IoU strictly above ``threshold``); each
    cluster is fused with weights ``score * IoU(box, first box)``. The result has float32 boxes and
    scores, as in ensemble-boxes. Weights are divided by their maximum first. Boxes are not clamped.

    A box without area overlaps nothing, not even itself, and is returned as given (the drop-in skips such boxes, as
    ensemble-boxes does). All-zero weights divide by zero: the fused boxes are NaN and a ``RuntimeWarning`` is raised,
    as in ensemble-boxes.
    """
    _reject_nd(boxes, "non_maximum_weighted")
    thr = _eb_threshold(threshold)
    b, s, c, ids, weights = _eb_prepare(boxes, scores, class_ids, model_ids, model_weights)
    weights = np.array(weights) / max(weights)
    return _eb_nmw_rows(b, s * weights[ids], c, thr, class_ids is not None)


def _eb_nmw_rows(b, s_eff, c, thr, with_class, reference_order=False):
    """NMW on prepared rows. The drop-in sets `reference_order`: equal scores are ordered by the reference's own
    `argsort` calls on its float64 (visit) and float32 (final) tables of 6 columns."""
    n = len(b)
    if n == 0:
        return _empty_fusion(np.float32, with_class)
    codes, class_of_code = _first_seen_codes(c)
    order = _reference_visit_order(codes, s_eff, 6) if reference_order else _tie_order(b, s_eff, codes)
    fused, row_scores, _, code_k, indptr, indices = _core.eb_fuse(
        b, s_eff, np.zeros(n), codes, order.astype(np.int64), thr, 1, False, _F32_DIVISION
    )
    if not reference_order:
        # A box without area has IoU 0 with itself, so its weight is 0 and its cluster holds nothing else: 0 / 0.
        first = indices[indptr[:-1]]
        no_area = (b[first, 2] <= b[first, 0]) | (b[first, 3] <= b[first, 1])
        lone = no_area & (np.diff(indptr) == 1) & (s_eff[first] != 0)
        fused[lone] = b[first[lone]]
    _warn_non_finite(fused)
    fused = fused.astype(np.float32)
    row_scores = row_scores.astype(np.float32)
    final = _reference_final_order(row_scores, 6, True) if reference_order else _tie_order(fused, row_scores)
    return FusionResult(
        boxes=np.ascontiguousarray(fused[final]),
        scores=np.ascontiguousarray(row_scores[final]),
        class_ids=np.ascontiguousarray(class_of_code[code_k][final]) if with_class else None,
        groups=_permute_groups(indptr, indices, final),
    )


# Experimental WBF: clusters are seeded by the best remaining box. The member order is CPython's set
# order and decides the rounding of the fused box, so the sets and the fused-box arithmetic are the
# reference's own Python and NumPy code; only the IoU matrix is replaced by the C++ neighbor search.


def _experimental_weighted_box(boxes, conf_type):
    """`get_weighted_box` of ensemble_boxes_wbf_experimental (rows: label, score, weight, model, x1..y2)."""
    box = np.zeros(8, dtype=np.float32)
    conf = boxes[:, 1].sum()
    w = boxes[:, 2].sum()
    box[4:] = (boxes[:, 1:2] * boxes[:, 4:]).sum(axis=0)
    box[0] = boxes[0, 0]
    if conf_type == "max":
        box[1] = np.array(boxes[:, 1]).max()
    else:
        box[1] = conf / len(boxes)
    box[2] = w
    box[3] = -1
    box[4:] /= conf
    return box


def _seed_rescale(table, rows, members, starts, weights, conf_type, allows_overflow):
    """Rescales the scores (column 1 of the float32 ``table``) by the number of models and boxes, with the reference's
    expressions on NumPy scalars; the two rules without a look at the models run on the column when nothing divides by 0."""
    total = weights.sum()
    if conf_type in ("avg", "max") and total != 0 and weights.max() != 0:
        if conf_type == "max":
            table[:, 1] = table[:, 1].astype(np.float64) / weights.max()
            return
        counts = np.diff(starts)
        if not allows_overflow:
            counts = np.minimum(len(weights), counts)
        table[:, 1] = table[:, 1].astype(_SCALAR_PRODUCT) * counts.astype(_SCALAR_PRODUCT) / total
        return
    for i in range(len(table)):
        clustered = rows[members[starts[i] : starts[i + 1]]]
        if conf_type == "box_and_model_avg":
            table[i, 1] = table[i, 1] * len(clustered) / table[i, 2]
            _, idx = np.unique(clustered[:, 3], return_index=True)
            table[i, 1] = table[i, 1] * clustered[idx, 2].sum() / total
        elif conf_type == "absent_model_aware_avg":
            models = np.unique(clustered[:, 3]).astype(np.int64)
            mask = np.ones(len(weights), dtype=bool)
            mask[models] = False
            table[i, 1] = table[i, 1] * len(clustered) / (table[i, 2] + weights[mask].sum())
        elif conf_type == "max":
            table[i, 1] = table[i, 1] / weights.max()
        elif not allows_overflow:
            table[i, 1] = table[i, 1] * min(len(weights), len(clustered)) / total
        else:
            table[i, 1] = table[i, 1] * len(clustered) / total


def _eb_seed(b, s_eff, w_eff, c, ids, weights, thr, conf_type, allows_overflow, with_class, reference_order=False):
    n = len(b)
    if n == 0:
        return _empty_fusion(np.float32, with_class)
    # global order by descending score (the reference sorts all rows, then splits by label)
    if reference_order:
        table = np.empty((n, 8), dtype=s_eff.dtype)
        table[:, 1] = s_eff
        global_order = table[:, 1].argsort()[::-1]
    else:
        global_order = _tie_order(b, s_eff)
    data = np.column_stack([c.astype(np.float64), s_eff, w_eff, ids.astype(np.float64), b])[global_order]
    origin = global_order
    overall = []
    members_all: list = []
    sizes_all: list = []
    labels_all: list = []
    for label in np.unique(data[:, 0]):
        cond = data[:, 0] == label
        rows = data[cond]
        indptr, indices = _core.seed_neighbors(np.ascontiguousarray(rows[:, 4:]), None, thr)
        bounds, neighbors = indptr.tolist(), indices.tolist()
        members: list = []  # of every cluster, one after the other
        starts = [0]
        used: set = set()
        for j in range(len(rows)):
            if j in used:
                continue
            set_loc = set(neighbors[bounds[j] : bounds[j + 1]])
            if not reference_order:
                # The best box belongs to its cluster also when its IoU with itself is not above the threshold (no area, or
                # a threshold of 1). The reference fails there, and so does the drop-in.
                set_loc.add(j)
            members.extend(set_loc - used)
            used |= set_loc
            starts.append(len(members))
            if starts[-1] == starts[-2]:
                break  # a cluster without a member: the reference's code below raises
        ptr, flat = np.array(starts, dtype=np.int64), np.array(members, dtype=np.int64)
        table = None
        if starts[-1] > starts[-2]:
            table = _core.seed_fuse(rows, ptr, flat, conf_type == "max", _F32_DIVISION)
        if table is None:  # values that make NumPy warn, or an empty cluster
            table = np.stack([_experimental_weighted_box(rows[members[a:b]], conf_type) for a, b in zip(starts, starts[1:])])
        if conf_type == "max" and reference_order:
            raise IndexError("list index out of range")  # the reference reads an empty list here
        _seed_rescale(table, rows, members, starts, weights, conf_type, allows_overflow)
        overall.append(table)
        members_all.append(origin[cond][flat])
        sizes_all.append(np.diff(ptr))
        labels_all.extend([int(label)] * len(table))
    overall = np.concatenate(overall, axis=0)
    fused, row_scores = overall[:, 4:], overall[:, 1]
    final = _reference_final_order(row_scores, 8, True) if reference_order else _tie_order(fused, row_scores)
    indptr = np.concatenate([[0], np.cumsum(np.concatenate(sizes_all))]).astype(np.int64)
    indices = np.concatenate(members_all).astype(np.int64)
    return FusionResult(
        boxes=np.ascontiguousarray(fused[final]),
        scores=np.ascontiguousarray(row_scores[final]),
        class_ids=np.array(labels_all, dtype=np.int64)[final] if with_class else None,
        groups=_permute_groups(indptr, indices, final),
    )
