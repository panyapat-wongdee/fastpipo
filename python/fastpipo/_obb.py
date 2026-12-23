"""Merged corners, envelopes and scores for oriented-box groups.

The C++ core finds the groups (keeper and members). The merge itself runs here with NumPy, using
the same functions and shapes as supervision 0.32.3 and 0.33 (`_merge_detection_group`,
`_merge_obb_corners`): `np.arctan2` and small matmuls differ from libm and from hand-written
multiply-adds in the last bits, so reproducing them in C++ would not be bit-exact across NumPy
builds and CPUs.
"""

from __future__ import annotations

import numpy as np

from ._result import Groups, MergeResult


def corner_envelope(corners: np.ndarray) -> np.ndarray:
    """(N, 4) ``(min x, min y, max x, max y)`` of (N, 4, 2) corners, in the corners' dtype."""
    x_min = corners[..., 0].min(axis=-1)
    y_min = corners[..., 1].min(axis=-1)
    x_max = corners[..., 0].max(axis=-1)
    y_max = corners[..., 1].max(axis=-1)
    return np.stack([x_min, y_min, x_max, y_max], axis=-1)


def _merge_corners(corner_rows: np.ndarray) -> np.ndarray:
    """supervision's `_merge_obb_corners`; the first row is the winner."""
    dtype = corner_rows.dtype
    origin = corner_rows[0][0]
    all_corners = corner_rows.reshape(-1, 2).astype(np.float64, copy=False) - origin.astype(
        np.float64, copy=False
    )
    winner_edge = all_corners[1] - all_corners[0]
    angle = float(np.arctan2(float(winner_edge[1]), float(winner_edge[0])))
    cos, sin = float(np.cos(angle)), float(np.sin(angle))

    to_local = np.array([[cos, -sin], [sin, cos]], dtype=np.float64)
    local_corners = all_corners @ to_local
    x_min = float(local_corners[:, 0].min())
    x_max = float(local_corners[:, 0].max())
    y_min = float(local_corners[:, 1].min())
    y_max = float(local_corners[:, 1].max())

    to_world = np.array([[cos, sin], [-sin, cos]], dtype=np.float64)
    merged = (
        np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.float64)
        @ to_world
    )
    return (merged + origin).astype(dtype)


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
    for k in np.nonzero(sizes > 1)[0]:
        members = indices[indptr[k] : indptr[k + 1]]
        confidences = scores[members].astype(np.float64)
        out_scores[k] = _merged_score(weight_xyxy[members], confidences, out_scores[k])
        merged = _merge_corners(corners[members])
        boxes[k] = merged
        xyxy[k] = corner_envelope(merged[np.newaxis])[0]
    return MergeResult(
        boxes=boxes,
        scores=out_scores,
        class_ids=result.class_ids,
        keep=keep,
        groups=Groups(indptr=indptr, indices=indices, merged=result.groups.merged),
        xyxy=xyxy,
    )
