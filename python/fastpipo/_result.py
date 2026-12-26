"""Result containers for merging functions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _types
from ._masks import CropMasks


@dataclass(frozen=True, eq=False)
class Groups:
    """CSR description of the members of each output box.

    Row `k` lists the input indices `indices[indptr[k]:indptr[k + 1]]`. The first member of a row is
    the keeper (`indices[indptr[k]] == keep[k]`); the others follow in rank order (NMS, greedy NMM) or
    claim order (NMM). Results compare by identity, not by value.

    Attributes:
        indptr: `(K + 1,)` int64 row pointers.
        indices: `(M,)` int64 input indices.
        merged: `(M,)` bool. True where the member's box was merged into the output box (always True for
            the keeper); False for members NMS suppressed.
    """

    indptr: np.ndarray
    indices: np.ndarray
    merged: np.ndarray


def with_keeper(keep: np.ndarray, indptr: np.ndarray, indices: np.ndarray, merged: np.ndarray) -> Groups:
    """Public `Groups` from the core layout, which lists only the members other than the keeper.

    Each row gets its keeper (`keep[k]`) first, flagged as merged.
    """
    k = keep.shape[0]
    new_indptr = indptr + np.arange(k + 1, dtype=np.int64)
    first = new_indptr[:-1]
    out_idx = np.empty(indices.shape[0] + k, dtype=np.int64)
    out_merged = np.empty(indices.shape[0] + k, dtype=np.bool_)
    rest = np.ones(out_idx.shape[0], dtype=np.bool_)
    rest[first] = False
    out_idx[first] = keep
    out_idx[rest] = indices
    out_merged[first] = True
    out_merged[rest] = merged
    return Groups(indptr=new_indptr, indices=out_idx, merged=out_merged)


@dataclass(frozen=True, eq=False)
class MergeResult:
    """Result of `nms`, `greedy_nmm`, `nmm` and `merge_tiles` (box methods other than soft NMS and WBF).

    Row order: `greedy_nmm` and `nmm` list class buckets by ascending class id (one bucket when
    `class_agnostic`), each in score-descending order with ties broken by x1, y1, x2, y2 and input index.
    `nms` lists rows in the order of SAHI's ``batched_nms``: score descending across classes, ties by
    class id, x1, y1, x2, y2 and input index. Results compare by identity, not by value.

    Attributes:
        boxes: `(K, 4)` xyxy, or `(K, 4, 2)` corners for oriented boxes; input dtype.
        scores: `(K,)`, input dtype.
        class_ids: `(K,)` int64, or None when the call had no class ids.
        keep: `(K,)` int64, input index of each keeper.
        groups: the members of each output row, keeper first.
        xyxy: oriented boxes only, `(K, 4)` axis-aligned xyxy of each output row. A merged group gets the
            envelope of its merged corners, a singleton keeps its input `xyxy` (the corner envelope by
            default). None for axis-aligned results.
        masks: `(K, H, W)` bool or `CropMasks`, as the `masks=` input: the kept masks (NMS) or the union
            of each group (greedy NMM). None when no masks were given.
        keypoints: `(K, N_kpt, D)` keypoints of the output rows, the `keypoints=` input rows at `keep` (a
            greedy NMM group keeps its keeper's keypoints, they are never merged); `fpp.oks_nms` always sets
            it. None when no keypoints were given.
    """

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray | None
    keep: np.ndarray
    groups: Groups
    xyxy: np.ndarray | None = None
    masks: np.ndarray | CropMasks | None = None
    keypoints: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class DetectionResult:
    """Detections of one image decoded from raw detector outputs (`decode_*`).

    Rows are in the order of the reference post-processing. Results compare by identity, not by value.

    Attributes:
        boxes: `(K, 4)` float32 xyxy; YOLO-OBB: `(K, 5)` float32 xywhr as Ultralytics returns it.
        scores: `(K,)` float32.
        class_ids: `(K,)` int64.
        index: `(K,)` int64, the source row within the image (anchor, query, or the row of `proposals[i]`
            for Faster R-CNN) of each detection, to gather anything else exported per row.
        extra: `(K, E)` float32 or None: the extra channels of the YOLO layout (mask coefficients, or keypoint
            values when `keypoint_shape=` was not given), row-aligned. `meta=` does not map them.
        keypoints: `(K, N_kpt, D)` float32 or None: with `keypoint_shape=` the keypoints of each detection (YOLO-pose,
            end-to-end pose) or, from `decode_keypoint_rcnn`, the heatmap keypoints with visibility 1 as the third
            column. `meta=` and `original_sizes=` map their x and y.
        keypoint_scores: `(K, N_kpt)` float32 or None: `decode_keypoint_rcnn` only, the upsampled heatmap value at
            each keypoint.
    """

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    index: np.ndarray
    extra: np.ndarray | None = None
    keypoints: np.ndarray | None = None
    keypoint_scores: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class PoseResult:
    """Keypoints of N instances decoded from the output of a pose model (`decode_simcc`, `decode_vitpose`).

    Rows follow the boxes of the :class:`TopDownMeta` that was decoded with. Results compare by identity, not by value.

    Attributes:
        keypoints: `(N, K, 2)` ``(x, y)`` in the original image, in the dtype of the reference's own result.
        scores: `(N, K)` keypoint scores (the map or SimCC maximum).
    """

    keypoints: np.ndarray
    scores: np.ndarray

    def keypoints_with_scores(self) -> np.ndarray:
        """`(N, K, 3)` ``(x, y, score)`` in the dtype of `keypoints`, the layout of ``fpp.oks_nms(visibility_threshold=)``."""
        n, k = self.scores.shape
        out = np.empty((n, k, 3), dtype=self.keypoints.dtype)
        out[..., :2] = self.keypoints
        out[..., 2] = self.scores
        return out


@dataclass(frozen=True, eq=False)
class Pose3DResult(PoseResult):
    """Keypoints of N instances decoded by `decode_simcc_3d`: a :class:`PoseResult` with the depth of each keypoint.

    Attributes:
        keypoints: `(N, K, 2)` ``(x, y)`` in the original image, float64.
        scores: `(N, K)` keypoint scores.
        keypoints_3d: `(N, K, 3)` float32 ``(x, y, z)``: x and y in pixels of the model input, z in the unit of ``z_range``,
            0 in the middle of the depth axis.
        keypoints_simcc: `(N, K, 3)` float32, the same x and y with z in the pixels of the depth axis.
    """

    keypoints_3d: np.ndarray
    keypoints_simcc: np.ndarray


@dataclass(frozen=True, eq=False)
class SoftNmsResult:
    """Result of `soft_nms` and `soft_oks_nms`.

    Attributes:
        scores: `(N,)` decayed scores in input order. For `soft_oks_nms` a row that was kept holds the score it had
            when it was kept, and a row the `max_det` cut left in the queue holds its last rescored value.
        keep: `(K,)` int64 input indices of the boxes with a decayed score above `score_threshold` (all
            when None), in input order. For `soft_oks_nms`: the kept instances, in input order.
        masks: the `keep` rows of the `masks=` input in `keep` order (dense or `CropMasks`); None
            without masks.
        keypoints: the `keep` rows of the `keypoints=` input in `keep` order; None without keypoints.
            `fpp.soft_oks_nms` always sets it.
        order: `soft_oks_nms` only: the same instances as `keep` in the order they were kept, which is what mmpose's
            `soft_oks_nms` returns (each step keeps the best rescored instance). None for the other functions.
    """

    scores: np.ndarray
    keep: np.ndarray
    masks: np.ndarray | CropMasks | None = None
    keypoints: np.ndarray | None = None
    order: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class FusionResult:
    """Result of `weighted_boxes_fusion` and `non_maximum_weighted`.

    Rows are sorted by score descending, ties by x1, y1, x2, y2.

    Attributes:
        boxes: `(K, 4)` fused boxes.
        scores: `(K,)`.
        class_ids: `(K,)` int64, None when the input had no class ids.
        groups: members of each fused box (input indices); `merged` is all True.
    """

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray | None
    groups: Groups


@dataclass(frozen=True, eq=False)
class MultiLabel:
    """Per-row labels above a threshold, in CSR form (`ClassifyResult.above`).

    Attributes:
        indptr: `(B + 1,)` int64; B = 1 for 1-D input.
        indices: `(M,)` int64 class indices, per row by score descending, ties by ascending class index.
        scores: `(M,)`.
    """

    indptr: np.ndarray
    indices: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True, eq=False)
class ClassifyResult:
    """Result of `classify`.

    Attributes:
        probs: input shape, float32 or float64.
        indices: `(k,)` or `(B, k)` int64, top-k classes by score descending.
        scores: `(k,)` or `(B, k)`.
    """

    probs: np.ndarray
    indices: np.ndarray
    scores: np.ndarray

    _order: np.ndarray | None = field(init=False, repr=False, default=None)  # full ranking like probs, if known

    @classmethod
    def _build(cls, probs, indices, scores, order) -> "ClassifyResult":
        r = cls(probs, indices, scores)
        object.__setattr__(r, "_order", order)
        return r

    def above(self, threshold: _types.Real) -> MultiLabel:
        """Every class with `prob >= threshold`, per row, ranked by score."""
        t = float(threshold)
        if not np.isfinite(t):
            raise ValueError(f"threshold must be finite, got {threshold!r}")
        p2 = self.probs.reshape(-1, self.probs.shape[-1])
        above = p2 >= t
        counts = above.sum(axis=1)
        indptr = np.zeros(p2.shape[0] + 1, np.int64)
        np.cumsum(counts, out=indptr[1:])
        # both sorts are stable: ties by ascending class index
        order = self._order
        if order is None and 20 * indptr[-1] > p2.size:
            order = np.argsort(-p2, axis=1, kind="stable")
        if order is not None:
            order = order.reshape(p2.shape)
            first = np.arange(p2.shape[1]) < counts[:, None]  # the classes above rank first
            classes = order[first].astype(np.int64)
            return MultiLabel(indptr, classes, p2[np.repeat(np.arange(p2.shape[0]), counts), classes])
        rows, classes = np.nonzero(above)
        values = p2[rows, classes]
        by_score = np.lexsort((-values, rows))
        return MultiLabel(indptr, classes[by_score].astype(np.int64), values[by_score])


def permute_rows(r: MergeResult, order: np.ndarray) -> MergeResult:
    """`r` with output row `order[i]` moved to position `i` (boxes, scores, classes, keep, xyxy, groups, masks, keypoints)."""
    sizes = np.diff(r.groups.indptr)[order]
    indptr = np.zeros(order.shape[0] + 1, dtype=np.int64)
    np.cumsum(sizes, out=indptr[1:])
    gather = np.repeat(r.groups.indptr[:-1][order] - indptr[:-1], sizes) + np.arange(indptr[-1], dtype=np.int64)
    groups = Groups(indptr=indptr, indices=r.groups.indices[gather], merged=r.groups.merged[gather])
    masks: Any = r.masks
    if masks is not None:
        masks = masks.select(order) if hasattr(masks, "select") else masks[order]
    return MergeResult(
        boxes=np.ascontiguousarray(r.boxes[order]),
        scores=np.ascontiguousarray(r.scores[order]),
        class_ids=None if r.class_ids is None else np.ascontiguousarray(r.class_ids[order]),
        keep=np.ascontiguousarray(r.keep[order]),
        groups=groups,
        xyxy=None if r.xyxy is None else np.ascontiguousarray(r.xyxy[order]),
        masks=masks,
        keypoints=None if r.keypoints is None else np.ascontiguousarray(r.keypoints[order]),
    )
