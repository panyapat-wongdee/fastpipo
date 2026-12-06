"""Result containers for merging functions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Groups:
    """CSR description of the phase 1 members of each output box."""

    indptr: np.ndarray  # (K + 1,) int64
    indices: np.ndarray  # (M,) int64, input indices: rank order (NMS, greedy NMM), claim order (NMM)
    merged: np.ndarray  # (M,) bool, True where phase 2 merged the member


@dataclass(frozen=True)
class MergeResult:
    boxes: np.ndarray  # (K, 4) xyxy, or (K, 4, 2) corners for oriented boxes; input dtype
    scores: np.ndarray  # (K,), input dtype
    class_ids: np.ndarray  # (K,) int64
    keep: np.ndarray  # (K,) int64, input index of each keeper
    groups: Groups
    # Oriented boxes only: (K, 4) axis-aligned xyxy of each output row. A merged group gets the
    # envelope of its merged corners, a singleton keeps its input `xyxy` (the corner envelope by
    # default). None for axis-aligned results.
    xyxy: np.ndarray | None = None
    # (K, H, W) bool or `CropMasks`, as the `masks=` input: the kept masks (NMS) or the union of each
    # group (greedy NMM). None when no masks were given.
    masks: object | None = None


# Name used by the spike releases.
GreedyNmmResult = MergeResult


@dataclass(frozen=True)
class SoftNmsResult:
    """Result of `soft_nms`."""

    scores: np.ndarray  # (N,) decayed scores in input order
    # (K,) int64 input indices. supervision: the boxes with a decayed score above `score_threshold`
    # (all when None), in input order. ensemble_boxes: the final layout of the reference loop
    # (buckets by ascending class id), filtered the same way.
    keep: np.ndarray
    # The `keep` rows of the `masks=` input in `keep` order (dense or `CropMasks`); None without masks.
    masks: object | None = None


@dataclass(frozen=True)
class FusionResult:
    """Result of `weighted_boxes_fusion` and `non_maximum_weighted`."""

    boxes: np.ndarray  # (K, 4), fused boxes
    scores: np.ndarray  # (K,)
    class_ids: np.ndarray | None  # (K,) int64, None when the input had no class ids
    groups: Groups  # members of each fused box (input indices); `merged` is all True


@dataclass(frozen=True)
class MultiLabel:
    """Per-row labels above a threshold, in CSR form (`ClassifyResult.above`)."""

    indptr: np.ndarray  # (B + 1,) int64; B = 1 for 1-D input
    indices: np.ndarray  # (M,) int64, per row by score descending, ties by ascending class index
    scores: np.ndarray  # (M,)


@dataclass(frozen=True)
class ClassifyResult:
    """Result of `classify`."""

    probs: np.ndarray  # input shape, float32 or float64
    indices: np.ndarray  # (k,) or (B, k) int64, top-k classes by score descending
    scores: np.ndarray  # (k,) or (B, k)
    _order: np.ndarray  # full ranking, same leading shape as probs (private)

    def above(self, threshold: float) -> MultiLabel:
        """Every class with `prob >= threshold`, per row, ranked by score."""
        t = float(threshold)
        if not np.isfinite(t):
            raise ValueError(f"threshold must be finite, got {threshold!r}")
        p2 = self.probs.reshape(-1, self.probs.shape[-1])
        o2 = self._order.reshape(-1, self._order.shape[-1])
        ranked = np.take_along_axis(p2, o2, axis=1)
        mask = ranked >= t
        counts = mask.sum(axis=1)
        indptr = np.zeros(p2.shape[0] + 1, np.int64)
        np.cumsum(counts, out=indptr[1:])
        return MultiLabel(indptr, o2[mask].astype(np.int64), ranked[mask])
