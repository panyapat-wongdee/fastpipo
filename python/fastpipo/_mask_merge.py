"""NMS, greedy NMM and soft-NMS decided on masks (supervision 0.32.3 semantics).

The overlap of two masks is counted on pixels, as supervision's `mask_iou_batch` does; boxes only
supply the tie rule, the merged boxes and the score weights. Candidate pairs come from the tight
rectangles of the mask crops, never from the boxes, so a mask that spills past its box still
suppresses and merges as it does in supervision.
"""

from __future__ import annotations

import numpy as np

from . import _core, _obb
from ._api import (
    _METRICS,
    _check_finite,
    _check_options,
    _empty_result,
    _prepare_boxes,
    _prepare_class_ids,
    _prepare_scores,
)
from ._masks import CropMasks, _as_crops, _like_input
from ._result import Groups, MergeResult, SoftNmsResult

_DROP_IN = "fpp.sahi.FastNMSPostprocess / FastNMMPostprocess / FastGreedyNMMPostprocess"


def resolve_semantics(semantics) -> str:
    """`masks=` means supervision semantics; SAHI merges masks as polygons, which the drop-in classes do."""
    if semantics is None or semantics == "supervision":
        return "supervision"
    if semantics in ("sahi", "ensemble_boxes"):
        raise ValueError(
            f"masks= follows supervision (pixel overlap); semantics={semantics!r} has no mask rule. "
            f"For SAHI's polygon merge use {_DROP_IN} (FastGreedyNMMPostprocess for greedy NMM)."
        )
    raise ValueError(f"unknown semantics {semantics!r}; expected 'supervision' with masks=")


def _tie_rank(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    n = len(b)
    order = np.lexsort((b[:, 3], b[:, 2], b[:, 1], b[:, 0], -s))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    return rank


def _crop_args(crops: CropMasks):
    h, w = crops.image_shape
    return (
        np.ascontiguousarray(crops.data.view(np.uint8)),
        crops.indptr,
        np.ascontiguousarray(crops.offsets),
        np.ascontiguousarray(crops.shapes),
        int(h),
        int(w),
    )


def _overlapping_pairs(crops: CropMasks, bucket_ids, metric_code: int):
    """`(i, j, overlap)` of same-bucket mask pairs whose crop rectangles intersect (overlap may be 0)."""
    i, j, _ = _core.sv_pairs_f64(crops.tight_boxes(), bucket_ids, metric_code)
    i = np.ascontiguousarray(i, dtype=np.int64)
    j = np.ascontiguousarray(j, dtype=np.int64)
    return i, j, _core.mask_pair_overlaps(*_crop_args(crops), i, j, metric_code)


def prepare(boxes, scores, class_ids, masks, *, soft=False):
    """Validate `(N, 4)` boxes, scores, classes and masks; returns `(b, s, c, crops, was_dense)`."""
    arr = np.asarray(boxes)
    if arr.ndim == 3 and arr.shape[1:] == (4, 2):
        raise ValueError("masks= is defined for (N, 4) boxes; oriented boxes (N, 4, 2) have no mask rule")
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    if soft:
        from ._soft_nms import _prepare_soft_scores

        s = _prepare_soft_scores(scores, n)
    else:
        s = _prepare_scores(scores, n, b.dtype)
    c = _prepare_class_ids(class_ids, n)
    _check_finite(b, s)
    crops, was_dense = _as_crops(masks, n)
    return b, s, c, crops, was_dense


def _empty_masks(crops: CropMasks, was_dense: bool):
    return _like_input(crops.select([]), was_dense)


def run_nms(boxes, scores, class_ids, masks, *, threshold, metric, class_agnostic, semantics, build_masks=True) -> MergeResult:
    resolve_semantics(semantics)
    metric_code, threshold, _ = _check_options("supervision", metric, threshold, method="nms")
    b, s, c, crops, was_dense = prepare(boxes, scores, class_ids, masks)
    n = b.shape[0]
    if n == 0:
        r = _empty_result(b.dtype)
        return MergeResult(**{**r.__dict__, "masks": _empty_masks(crops, was_dense)})
    bucket = None if class_agnostic else c
    i, j, ov = _overlapping_pairs(crops, bucket, metric_code)
    rank = _tie_rank(b, s)
    edge = ov > threshold  # strict, as supervision's NMS
    i, j = i[edge], j[edge]
    lo = np.where(rank[i] < rank[j], i, j)
    hi = np.where(rank[i] < rank[j], j, i)
    by = np.argsort(rank[lo], kind="stable")
    lo, hi = lo[by], hi[by]
    starts = np.searchsorted(rank[lo], np.arange(n + 1))
    order = np.argsort(rank, kind="stable")
    suppressed = np.zeros(n, dtype=bool)
    claimed = {}
    for u in order:
        if suppressed[u]:
            continue
        # `starts` is indexed by rank, so look up the slice of u's later neighbours by its rank
        a, z = starts[rank[u]], starts[rank[u] + 1]
        nb = hi[a:z]
        nb = nb[~suppressed[nb]]
        if nb.size:
            nb = nb[np.argsort(rank[nb], kind="stable")]
            suppressed[nb] = True
            claimed[int(u)] = nb
    keep = np.flatnonzero(~suppressed).astype(np.int64)
    sizes = np.array([claimed[int(k)].size if int(k) in claimed else 0 for k in keep], dtype=np.int64)
    indptr = np.zeros(len(keep) + 1, dtype=np.int64)
    np.cumsum(sizes, out=indptr[1:])
    members = [claimed[int(k)] for k in keep if int(k) in claimed]
    indices = np.concatenate(members) if members else np.zeros(0, dtype=np.int64)
    out_masks = _like_input(crops.select(keep), was_dense) if build_masks else None
    return MergeResult(
        boxes=np.ascontiguousarray(b[keep]),
        scores=np.ascontiguousarray(s[keep]),
        class_ids=np.zeros(len(keep), dtype=np.int64) if c is None else np.ascontiguousarray(c[keep]),
        keep=keep,
        groups=Groups(indptr=indptr, indices=indices.astype(np.int64), merged=np.zeros(indices.shape[0], dtype=np.bool_)),
        masks=out_masks,
    )


def run_greedy_nmm(boxes, scores, class_ids, masks, *, threshold, metric, class_agnostic, semantics) -> MergeResult:
    resolve_semantics(semantics)
    metric_code, threshold, _ = _check_options("supervision", metric, threshold, method="greedy_nmm")
    b, s, c, crops, was_dense = prepare(boxes, scores, class_ids, masks)
    n = b.shape[0]
    if n == 0:
        r = _empty_result(b.dtype)
        return MergeResult(**{**r.__dict__, "masks": _empty_masks(crops, was_dense)})
    bucket = None if class_agnostic else c
    rank = _tie_rank(b, s)
    indptr_all, members_all, u_data, u_indptr, u_offsets, u_shapes = _core.mask_nmm(
        *_crop_args(crops), rank, bucket, metric_code, threshold
    )
    k = len(indptr_all) - 1
    sizes = np.diff(indptr_all)
    leaders = members_all[indptr_all[:-1]]
    weight = b
    out_boxes = np.ascontiguousarray(b[leaders])
    out_scores = np.ascontiguousarray(s[leaders])
    out_classes = np.zeros(k, dtype=np.int64) if c is None else np.ascontiguousarray(c[leaders])
    keep = np.ascontiguousarray(leaders, dtype=np.int64)
    for g in np.flatnonzero(sizes > 1):
        mem = members_all[indptr_all[g] : indptr_all[g + 1]]
        conf = s[mem].astype(np.float64)
        winner = int(np.argmax(conf))
        out_scores[g] = _obb._merged_score(weight[mem], conf, s[mem[winner]])
        bm = b[mem]
        out_boxes[g] = (bm[:, 0].min(), bm[:, 1].min(), bm[:, 2].max(), bm[:, 3].max())
        keep[g] = mem[winner]
        if c is not None:
            out_classes[g] = c[mem[winner]]
    score_dtype = np.float32 if np.all(sizes > 1) else np.result_type(np.float32, s.dtype)
    out_scores = out_scores.astype(score_dtype, copy=False)
    rest = np.ones(len(members_all), dtype=bool)
    rest[indptr_all[:-1]] = False
    g_indptr = np.zeros(k + 1, dtype=np.int64)
    np.cumsum(sizes - 1, out=g_indptr[1:])
    union = CropMasks(u_data.view(np.bool_), u_indptr, u_offsets, u_shapes, crops.image_shape)
    return MergeResult(
        boxes=out_boxes,
        scores=out_scores,
        class_ids=out_classes,
        keep=keep,
        groups=Groups(indptr=g_indptr, indices=np.ascontiguousarray(members_all[rest]), merged=np.ones(int(rest.sum()), dtype=np.bool_)),
        masks=_like_input(union, was_dense),
    )


def run_soft_nms(
    boxes, scores, class_ids, masks, *, sigma, score_threshold, metric_code, class_agnostic, build_masks=True
) -> SoftNmsResult:
    b, s, c, crops, was_dense = prepare(boxes, scores, class_ids, masks, soft=True)
    n = b.shape[0]
    if n == 0:
        return SoftNmsResult(scores=np.zeros(0, dtype=np.float64), keep=np.zeros(0, dtype=np.int64), masks=_empty_masks(crops, was_dense))
    bucket = None if class_agnostic else c
    i, j, ov = _overlapping_pairs(crops, bucket, metric_code)
    pos = ov > 0
    rank = _tie_rank(b, s)
    decay = _core.sv_decay_sum_f64(i[pos], j[pos], ov[pos], rank)
    decayed = s.astype(np.float64, copy=False) * np.exp(-decay / sigma)
    keep = np.arange(n, dtype=np.int64) if score_threshold is None else np.flatnonzero(decayed > score_threshold).astype(np.int64)
    out = _like_input(crops.select(keep), was_dense) if build_masks else None
    return SoftNmsResult(scores=decayed, keep=keep, masks=out)
