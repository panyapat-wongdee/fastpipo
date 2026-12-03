"""Weighted box fusion for HBB (docs/semantics.md, "v0.4 reference rules")."""

from __future__ import annotations

import math

import numpy as np

from . import _core
from ._api import _METRICS, _check_finite, _is_oriented, _prepare_boxes, _prepare_class_ids
from ._fusion_exact import fuse_class_exact, needs_exact
from ._result import FusionResult, Groups

_FUSION_SEMANTICS = ("supervision", "ensemble_boxes")


def _check_num_models(num_models):
    if num_models is None:
        return
    is_integer = isinstance(num_models, (int, np.integer)) and not isinstance(num_models, (bool, np.bool_))
    if not is_integer or num_models < 1:
        raise ValueError(f"num_models must be a positive integer or None, got {num_models!r}")


def _original_dtype(values):
    return np.asarray(values).dtype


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


def weighted_boxes_fusion(
    boxes,
    scores,
    class_ids=None,
    *,
    iou_threshold=0.5,
    metric="iou",
    semantics="supervision",
    num_models=None,
    conf_type="avg",
    model_ids=None,
    model_weights=None,
    allows_overflow=False,
    clustering="sequential",
) -> FusionResult:
    """Weighted box fusion of ``(N, 4)`` boxes.

    ``semantics="supervision"`` reproduces ``sv.box_weighted_box_fusion``: boxes are visited by descending
    score and matched against the moving fused box of each cluster; the fused score is the mean score
    (times ``min(size, num_models) / num_models`` when ``num_models`` is given). Boxes must have
    ``x1 <= x2``, ``y1 <= y2`` and finite non-negative scores. Results are sorted by descending score.
    """
    if _is_oriented(boxes):
        raise NotImplementedError("oriented boxes (N, 4, 2) are not supported by weighted_boxes_fusion before v0.5")
    if semantics not in _FUSION_SEMANTICS:
        raise ValueError(f"unknown semantics {semantics!r}; expected one of {list(_FUSION_SEMANTICS)}")
    if semantics == "ensemble_boxes":
        raise NotImplementedError("semantics='ensemble_boxes' arrives with the ensemble-boxes rule (v0.4, task 4)")
    if conf_type != "avg":
        raise ValueError("conf_type applies to semantics='ensemble_boxes' only")
    if model_ids is not None or model_weights is not None:
        raise ValueError("model_ids and model_weights (model_weights) apply to semantics='ensemble_boxes' only")
    if allows_overflow:
        raise ValueError("allows_overflow applies to semantics='ensemble_boxes' only")
    if clustering != "sequential":
        raise ValueError("clustering applies to semantics='ensemble_boxes' only")
    thr = float(iou_threshold)
    if not 0.0 <= thr <= 1.0:  # NaN fails too
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")
    _check_num_models(num_models)
    metric_code = _METRICS.get(str(metric).lower())
    if metric_code is None:
        raise ValueError(f"unknown metric {metric!r}; expected 'iou' or 'ios'")

    box_dtype = _original_dtype(boxes)
    score_dtype = _original_dtype(scores)
    b32 = _prepare_boxes(boxes)
    n = b32.shape[0]
    out_dtype = np.result_type(box_dtype, score_dtype, np.float32)
    s_raw = np.asarray(scores)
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
