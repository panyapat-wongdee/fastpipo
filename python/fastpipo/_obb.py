"""Merged corners, envelopes and scores for oriented-box groups.

The C++ core finds the groups (keeper and members). The merge itself runs here with NumPy, using
the same functions and shapes as supervision 0.32.3 and 0.33 (`_merge_detection_group`,
`_merge_obb_corners`): `np.arctan2` and small matmuls differ from libm and from hand-written
multiply-adds in the last bits, so reproducing them in C++ would not be bit-exact across NumPy
builds and CPUs. Groups of equal size are merged together: a stacked matmul runs the same small
product once per group, so the bits are those of one group at a time.
"""

from __future__ import annotations

import numpy as np

from ._result import Groups, MergeResult


def corner_envelope(corners: np.ndarray) -> np.ndarray:
    """(N, 4) ``(min x, min y, max x, max y)`` of (N, 4, 2) corners, in the corners' dtype."""
    # column by column: a reduction over an axis of length 4 runs one short loop per box
    first, *others = (corners[..., k, :] for k in range(4))
    low, high = first, first
    for corner in others:
        low, high = np.minimum(low, corner), np.maximum(high, corner)
    return np.concatenate([low, high], axis=-1)


def _merge_corners(corners: np.ndarray) -> np.ndarray:
    """supervision's `_merge_obb_corners` for G groups of M boxes, `(G, M, 4, 2)` to `(G, 4, 2)`; the first box of a
    group is its winner."""
    groups = len(corners)
    origin = corners[:, 0, 0]
    local = corners.reshape(groups, -1, 2).astype(np.float64) - origin[:, None].astype(np.float64)
    edge = local[:, 1] - local[:, 0]
    angle = np.arctan2(edge[:, 1], edge[:, 0])
    cos, sin = np.cos(angle), np.sin(angle)
    to_local, to_world, box = np.empty((groups, 2, 2)), np.empty((groups, 2, 2)), np.empty((groups, 4, 2))
    to_local[:, 0, 0] = to_local[:, 1, 1] = to_world[:, 0, 0] = to_world[:, 1, 1] = cos
    to_local[:, 1, 0] = to_world[:, 0, 1] = sin
    to_local[:, 0, 1] = to_world[:, 1, 0] = -sin
    turned = local @ to_local
    box[:, 0] = turned.min(axis=1)
    box[:, 2] = turned.max(axis=1)
    box[:, 1, 0], box[:, 1, 1] = box[:, 2, 0], box[:, 0, 1]
    box[:, 3, 0], box[:, 3, 1] = box[:, 0, 0], box[:, 2, 1]
    return (box @ to_world + origin[:, None]).astype(corners.dtype)


def _group_rows(values: np.ndarray, members: np.ndarray) -> np.ndarray:
    """``values[members]`` as float64 ``(G, M)`` rows that all start on 16 bytes, as an array of their own would.

    OpenBLAS's generic x86 kernel (CPUs it does not know) adds the products of a dot in another order when a vector
    starts 8 bytes off, so rows of an odd length would lose the reference's last bit."""
    groups, size = members.shape
    padded = np.empty((groups, size + size % 2), dtype=np.float64)
    rows = padded[:, :size]
    rows[...] = values[members]
    return rows


def _merged_score(weight_xyxy: np.ndarray, confidences: np.ndarray, fallback):
    """Area-weighted mean of the confidences in float64, cast to float32 (supervision)."""
    coords = weight_xyxy.astype(np.float64, copy=False)
    widths = np.asarray(coords[:, 2] - coords[:, 0], dtype=np.float64)
    heights = np.asarray(coords[:, 3] - coords[:, 1], dtype=np.float64)
    areas = widths * heights
    total = float(areas.sum())
    if total > 0:
        return np.float32(float(np.dot(areas, confidences) / total))
    return fallback


def weighted_groups(weight_xyxy: np.ndarray, groups: Groups) -> np.ndarray:
    """Which groups get an area-weighted float32 score: more than one member and a positive total area.

    The other groups keep the keeper's score, which supervision leaves in the input dtype.
    """
    coords = weight_xyxy.astype(np.float64, copy=False)
    areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
    totals = np.add.reduceat(areas[groups.indices], groups.indptr[:-1])
    return (np.diff(groups.indptr) > 1) & (totals > 0)


def merge_groups(corners, weight_xyxy, scores, result: MergeResult) -> MergeResult:
    """Fill the merged rows of an OBB greedy-NMM core result.

    ``corners`` (N, 4, 2), ``weight_xyxy`` (N, 4) and ``scores`` (N,) are the validated inputs.
    ``result`` holds each keeper's own corners and score. Groups with more than one member become the merged
    corners, envelope and weighted score; singletons are returned unchanged. The winner is the
    keeper: it has the highest score of its group and comes first, as in supervision.
    """
    indptr, indices = result.groups.indptr, result.groups.indices
    keep = result.keep
    boxes = result.boxes.copy()
    out_scores = result.scores.copy()
    xyxy_dtype = np.result_type(weight_xyxy.dtype, corners.dtype)
    xyxy = np.ascontiguousarray(weight_xyxy[keep], dtype=xyxy_dtype)
    sizes = np.diff(indptr)
    joined = sizes > 1
    if joined.any():
        coords = weight_xyxy.astype(np.float64, copy=False)
        areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
        confidences = scores.astype(np.float64, copy=False)
    for size in sorted(set(sizes[joined].tolist())):
        rows = np.flatnonzero(sizes == size)
        members = indices[indptr[rows][:, None] + np.arange(size)]  # (G, size)
        weights, group_confidences = _group_rows(areas, members), _group_rows(confidences, members)
        totals = weights.sum(axis=1)
        weighted = totals > 0  # `_merged_score`: the others keep the keeper's score
        dots = np.matmul(weights[:, None, :], group_confidences[:, :, None])[:, 0, 0]
        out_scores[rows[weighted]] = (dots[weighted] / totals[weighted]).astype(np.float32)
        boxes[rows] = _merge_corners(corners[members])
    if joined.any():
        xyxy[joined] = corner_envelope(boxes[joined])
    return MergeResult(
        boxes=boxes,
        scores=out_scores,
        class_ids=result.class_ids,
        keep=keep,
        groups=Groups(indptr=indptr, indices=indices, merged=result.groups.merged),
        xyxy=xyxy,
    )
