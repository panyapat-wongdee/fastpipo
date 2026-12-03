"""Exact-arithmetic weighted box fusion of one class, supervision's `Fraction` path.

supervision 0.32.3 switches to exact rational arithmetic for a class when coordinate sums can
overflow or scaling can underflow a positive score. This module reproduces that branch without
importing supervision, so `fpp.weighted_boxes_fusion(semantics="supervision")` stands alone.

The loop follows `_fuse_single_class_boxes` and `_box_overlap_float64` of supervision 0.32.3
(https://github.com/roboflow/supervision, detection/utils/iou_and_nms.py).

MIT License. Copyright (c) 2022 Roboflow. The full license text is at
https://github.com/roboflow/supervision/blob/develop/LICENSE.md.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np


def needs_exact(boxes: np.ndarray, scores: np.ndarray) -> bool:
    """supervision's condition for the exact path, for the boxes and scores of one class (float64)."""
    limits = np.finfo(np.float64)
    count = len(boxes)
    if count == 0:
        return False
    smallest = np.min(scores, where=scores > 0, initial=np.inf)
    return bool(np.max(np.abs(boxes)) > limits.max / (2 * count) or smallest <= (2 * limits.tiny) * scores.max())


def _overlap(fused: np.ndarray, box: np.ndarray, metric: int) -> np.ndarray:
    """Overlap of every fused box (k, 4) with one box (4,), float64, as `_box_overlap_float64`."""
    x_min = np.maximum(fused[:, 0], box[0])
    x_max = np.minimum(fused[:, 2], box[2])
    y_min = np.maximum(fused[:, 1], box[1])
    y_max = np.minimum(fused[:, 3], box[3])
    inter_w = np.clip(x_max - x_min, 0.0, None)
    inter_h = np.clip(y_max - y_min, 0.0, None)
    area_inter = inter_w * inter_h
    area_fused = (fused[:, 2] - fused[:, 0]) * (fused[:, 3] - fused[:, 1])
    area_box = (box[2] - box[0]) * (box[3] - box[1])
    if metric == 0:
        area_norm = area_fused + area_box - area_inter
    else:
        area_norm = np.minimum(area_fused, area_box)
    out = np.zeros_like(area_inter)
    np.divide(area_inter, area_norm, out=out, where=area_norm > 0)
    return out


def fuse_class_exact(boxes: np.ndarray, scores: np.ndarray, thr: float, metric: int):
    """Fuse the boxes of one class. `boxes` (n, 4) and `scores` (n,) are float64, n >= 1.

    Returns `(fused (k, 4), weight_sums (k,), exponents (k,) int32, sizes (k,) int64, members)`, where
    `members[c]` lists the input positions (0..n-1) of cluster c in visit order.
    """
    count = len(boxes)
    fused_boxes = np.empty((count, 4), dtype=np.float64)
    exponents = np.zeros(count, dtype=np.int32)
    weight_sums = np.zeros(count, dtype=np.float64)
    sizes = np.zeros(count, dtype=np.int64)
    members: list[list[int]] = []
    exact_totals: dict[int, tuple[Fraction, list[Fraction]]] = {}
    cluster_count = 0
    for box_index in np.argsort(-scores, kind="stable"):
        box = boxes[box_index]
        score = scores[box_index]
        cluster = -1
        if cluster_count:
            overlaps = _overlap(fused_boxes[:cluster_count], box, metric)
            best = int(overlaps.argmax())
            if overlaps[best] > thr:
                cluster = best
        if cluster < 0:
            cluster = cluster_count
            cluster_count += 1
            fused_boxes[cluster] = box
            exponents[cluster] = np.frexp(score)[1]
            members.append([])
        weight = np.ldexp(score, -exponents[cluster])
        weight_sums[cluster] += weight
        sizes[cluster] += 1
        members[cluster].append(int(box_index))
        # Divide the exact weighted coordinates before converting to float64. A cluster that starts
        # with zero weight can only receive other zero-score boxes (scores are visited in descending
        # order), so its exact weight is 1 for every member.
        exact_weight = Fraction(float(score)) if weight_sums[cluster] else Fraction(1)
        total, sums = exact_totals.get(cluster, (Fraction(), [Fraction()] * 4))
        total += exact_weight
        sums = [value + exact_weight * Fraction(float(coordinate)) for value, coordinate in zip(sums, box)]
        exact_totals[cluster] = (total, sums)
        if sizes[cluster] > 1:
            fused_boxes[cluster] = [float(value / total) for value in sums]
    return (
        fused_boxes[:cluster_count],
        weight_sums[:cluster_count],
        exponents[:cluster_count],
        sizes[:cluster_count],
        members,
    )
