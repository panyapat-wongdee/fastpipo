"""Weighted box fusion of line segments ``(N, 2)`` and 3D boxes ``(N, 2, 3)``.

The rules are those of ensemble-boxes 1.0.11 ``weighted_boxes_fusion_1d`` and ``_3d`` (docs/semantics.md,
"v0.6 reference rules"). C++ clusters every label and computes the fused rows in the reference's storage dtype;
this module does the visit order, the confidence rescale with the reference's own NumPy expressions, the replay
of the reference's divide warnings and the final sort.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import _as_numeric, _check_finite, _prepare_class_ids
from ._checks import check_option, check_threshold
from ._fusion import (
    _F32_DIVISION,
    _default_model_weights,
    _eb_rescale,
    _first_seen_codes,
    _permute_groups,
    _reference_final_order,
    _reference_visit_order,
)
from ._order import by_score
from ._result import FusionResult, Groups

_CONF_TYPES_1D = ("avg", "max", "box_and_model_avg", "absent_model_aware_avg")
_CONF_TYPES_3D = ("avg", "max")


def _tie_order_nd(coords, score, *leading):
    """Indices sorted by `leading` keys, then descending score (a NaN score first, as `argsort()[::-1]` puts it),
    then the FastPiPo tie rule: the coordinates in row order, then the input index. `coords` is `(n, k)` or
    `(n, 2, d)`."""
    flat = np.asarray(coords).reshape(len(score), -1)
    if not np.isnan(score).any():
        order = by_score(score, [flat[:, k] for k in reversed(range(flat.shape[1]))])
        for codes in reversed(leading):
            order = order[np.argsort(codes[order], kind="stable")]
        return order
    keys = [np.arange(len(score), dtype=np.int64)]
    keys.extend(flat[:, k] for k in reversed(range(flat.shape[1])))
    keys.extend([-score, ~np.isnan(score)])
    keys.extend(reversed(leading))
    return np.lexsort(tuple(keys))


# ---------------------------------------------------------------------------------------------------------------------
# confidence rescale


def _rescale_1d_cluster(k, conf_type, allows_overflow, row_scores, row_weights, indptr, indices, ids, w_eff, weights):
    """The reference's scalar rescale expression of one cluster (same NumPy scalar types, so the same warnings)."""
    if conf_type in ("box_and_model_avg", "absent_model_aware_avg"):
        members = indices[indptr[k] : indptr[k + 1]]
        one = np.array([0, len(members)], dtype=np.int64)
        return _eb_rescale(
            conf_type, allows_overflow, row_scores[k : k + 1], row_weights[k : k + 1], one, members, ids, w_eff,
            weights,
        )[0]
    size = int(indptr[k + 1] - indptr[k])
    value = row_scores[k]
    if conf_type == "max":
        return value / weights.max()
    if not allows_overflow:
        return value * min(len(weights), size) / weights.sum()
    return value * size / weights.sum()


def _rescale_3d_cluster(k, joined, allows_overflow, row_scores, indptr, weights):
    """The 3D rescale: scalar expression on the stored row score (float32 for a joined row), stored back in the
    row's dtype. `conf_type='max'` uses the same formula."""
    size = int(indptr[k + 1] - indptr[k])
    value = np.float32(row_scores[k]) if joined[k] else np.float64(row_scores[k])
    total = weights.sum()
    if not allows_overflow:
        result = value * min(total, size) / total
    else:
        result = value * size / total
    return float(np.float32(result)) if joined[k] else float(np.float64(result))


def _rescale_3d(joined, allows_overflow, row_scores, sizes, weights):
    """`_rescale_3d_cluster` of every cluster at once, for float64 weights, without its warnings."""
    total = weights.sum()
    rows32 = row_scores.astype(np.float32)
    # the count is a Python int in the reference: float32 * int stays float32 from NumPy 2 on and is float64 before
    by_size = rows32.astype(np.float64) * sizes if _F32_DIVISION else rows32 * sizes.astype(np.float32)
    capped = np.zeros(len(sizes), np.bool_) if allows_overflow else total <= sizes  # min(total, size) is the total
    joined_scores = np.where(capped, rows32.astype(np.float64) * total, by_size.astype(np.float64)) / total
    exact_scores = row_scores * np.where(capped, total, sizes) / total
    return np.where(joined, joined_scores.astype(np.float32), exact_scores)


def _replay_weighted_box(dim, members, coords, s_eff, w_eff, labels, conf_type):
    """The reference's `get_weighted_box` on `members` (a join the core flagged as not plain finite arithmetic),
    for the `RuntimeWarning`s it raises; the result is discarded. The operations and their order are the reference's
    (ensemble-boxes 1.0.11, MIT License, Copyright (c) 2020 ZFTurbo: `ensemble_boxes_wbf_3d.get_weighted_box` and
    `ensemble_boxes_wbf_1d.get_weighted_box`), so NumPy raises the same warnings."""
    if dim == 1:
        rows = np.column_stack([labels[members], s_eff[members], w_eff[members], np.zeros(len(members)), coords[members]])
        box = np.zeros(6, dtype=np.float32)
        first = 4
    else:
        rows = np.column_stack([labels[members], s_eff[members], coords[members]])
        box = np.zeros(8, dtype=np.float32)
        first = 2
    conf = 0
    conf_list = []
    w = 0
    for b in rows:
        box[first:] += b[1] * b[first:]
        conf += b[1]
        conf_list.append(b[1])
        if dim == 1:
            w += b[2]
    box[0] = rows[0][0]
    if conf_type == "max":
        box[1] = np.array(conf_list).max()
    else:
        box[1] = conf / len(rows)
    if dim == 1:
        box[2] = w
        box[3] = -1
    box[first:] /= conf


# ---------------------------------------------------------------------------------------------------------------------
# core


def _fuse_rows(
    dim, coords, s_eff, w_eff, labels, ids, weights, thr, conf_type, allows_overflow, pair_search=0,
    float32_labels=True, reference_order=False,
):
    """Fuse prepared float64 rows, `coords` of shape `(n, 2 * dim)` and `n >= 1`.

    `s_eff` is the reference's `score * weight`, `w_eff` the weight of each row, `labels` the int64 label, `ids` the
    model index of each row and `weights` the model weights. Returns `(fused, scores, labels_out, joined, groups)`:
    `fused` is `(K, 2 * dim)` float64 holding the storage values of the reference's rows (float32-rounded for a
    joined cluster), `joined` flags the float32 rows, and the clusters are in output order (after the rescale and
    the final sort). The reference's divide warnings are replayed. `float32_labels` (the drop-in) reproduces the
    reference's float32 label of a joined cluster; the native call groups by the exact label. `reference_order` (the
    drop-in) sorts with the reference's own `argsort` calls, so equal scores are ordered as ensemble-boxes orders
    them; without it FastPiPo's tie rule applies.
    """
    codes, _ = _first_seen_codes(labels)
    if reference_order:
        order = _reference_visit_order(labels, s_eff, 6 if dim == 1 else 8)
    else:
        order = _tie_order_nd(coords, s_eff, codes)
    # the core gets the labels themselves: a joined cluster stores its label in float32 (large labels stop matching)
    fused, row_scores, row_weights, joined, replay_sizes, replay_cluster, label_k, indptr, indices = _core.eb_fuse_nd(
        dim, np.ascontiguousarray(coords), s_eff, w_eff, labels, order.astype(np.int64), thr,
        conf_type == "max", _F32_DIVISION, pair_search, float32_labels,
    )
    joined = joined.astype(bool)

    # silent vectorized rescale; the scalar path (with the reference's warnings) runs when anything is not finite
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if dim == 1:
            final_scores = _eb_rescale(
                conf_type, allows_overflow, row_scores, row_weights, indptr, indices, ids, w_eff, weights
            )
        else:
            final_scores = _rescale_3d(joined, allows_overflow, row_scores, np.diff(indptr), weights)
    scalar = (
        len(replay_cluster) > 0 or not np.all(np.isfinite(final_scores)) or (dim == 3 and weights.dtype != np.float64)
    )
    if scalar:
        final_scores = np.array(final_scores)
        bounds = np.concatenate([[0], np.flatnonzero(label_k[1:] != label_k[:-1]) + 1, [len(label_k)]])
        join_at = 0
        for segment in range(len(bounds) - 1):
            lo, hi = int(bounds[segment]), int(bounds[segment + 1])
            while join_at < len(replay_cluster) and replay_cluster[join_at] < hi:
                k = int(replay_cluster[join_at])
                members = indices[indptr[k] : indptr[k] + int(replay_sizes[join_at])]
                _replay_weighted_box(dim, members, coords, s_eff, w_eff, labels, conf_type)
                join_at += 1
            for k in range(lo, hi):
                if dim == 1:
                    final_scores[k] = _rescale_1d_cluster(
                        k, conf_type, allows_overflow, row_scores, row_weights, indptr, indices, ids, w_eff, weights
                    )
                else:
                    final_scores[k] = _rescale_3d_cluster(k, joined, allows_overflow, row_scores, indptr, weights)

    if reference_order:
        final = _reference_final_order(final_scores, 6 if dim == 1 else 8, dim == 3 and bool(joined.all()))
    else:
        final = _tie_order_nd(fused, final_scores)
    groups = _permute_groups(indptr, indices, final)
    return (
        np.ascontiguousarray(fused[final]),
        np.ascontiguousarray(final_scores[final]),
        np.ascontiguousarray(label_k[final]),
        joined[final],
        groups,
    )


# ---------------------------------------------------------------------------------------------------------------------
# native entry point (fpp.weighted_boxes_fusion on (N, 2) and (N, 2, 3))


def _prepare_models(n, model_ids, model_weights):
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
    return ids, weights


def weighted_boxes_fusion_nd(
    boxes, scores, class_ids, *, threshold, metric, num_models, conf_type, model_ids, model_weights,
    allows_overflow, clustering,
) -> FusionResult:
    """Native fusion of ``(N, 2)`` line segments or ``(N, 2, 3)`` boxes with the ensemble-boxes rule.

    Input is used as given: no clamp to [0, 1], no swap and no zero-size skip (those belong to the drop-in's
    prefilter). Computed in float64; NaN or inf raise ``ValueError``.
    """
    arr = _as_numeric(boxes, "boxes")
    dim = 1 if arr.ndim == 2 else 3
    if check_option(metric, "metric", ("iou", "ios"), lower=True) != "iou":
        raise ValueError("fusion of (N, 2) and (N, 2, 3) boxes supports metric='iou' only")
    if num_models is not None:
        raise ValueError("num_models applies to semantics='supervision' on (N, 4) boxes only (use model_weights)")
    if check_option(clustering, "clustering", ("sequential", "seed")) != "sequential":
        raise ValueError("clustering='seed' applies to (N, 4) boxes only")
    if not isinstance(conf_type, str):
        raise TypeError(f"conf_type must be a str, got {type(conf_type).__name__}")
    allowed = _CONF_TYPES_1D if dim == 1 else _CONF_TYPES_3D
    if conf_type not in allowed:
        raise ValueError(f"conf_type must be one of {list(allowed)} for {'(N, 2)' if dim == 1 else '(N, 2, 3)'} boxes, got {conf_type!r}")
    thr = check_threshold(threshold, "threshold")
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"boxes must be a float or integer array, got {arr.dtype}")
    n = arr.shape[0]
    s_raw = _as_numeric(scores, "scores")
    if s_raw.ndim != 1 or s_raw.shape[0] != n:
        raise ValueError(f"scores must have shape ({n},), got {s_raw.shape}")
    c = _prepare_class_ids(class_ids, n)
    with_class = class_ids is not None
    ids, weights = _prepare_models(n, model_ids, model_weights)
    shape = (0, 2) if dim == 1 else (0, 2, 3)
    if n == 0:
        i64 = np.zeros(0, dtype=np.int64)
        return FusionResult(
            boxes=np.zeros(shape), scores=np.zeros(0), class_ids=i64 if with_class else None,
            groups=Groups(indptr=np.zeros(1, dtype=np.int64), indices=i64.copy(), merged=np.zeros(0, dtype=np.bool_)),
        )
    coords = np.ascontiguousarray(arr.reshape(n, -1), dtype=np.float64)
    s = np.ascontiguousarray(s_raw, dtype=np.float64)
    _check_finite(coords, s)
    labels = np.zeros(n, dtype=np.int64) if c is None else c
    w_eff = weights[ids]
    fused, out_scores, out_labels, _, groups = _fuse_rows(
        dim, coords, s * w_eff, w_eff, labels, ids, weights, thr, conf_type, allows_overflow, float32_labels=False
    )
    return FusionResult(
        boxes=fused.reshape((len(fused),) + shape[1:]),
        scores=out_scores,
        class_ids=out_labels if with_class else None,
        groups=groups,
    )
