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


@dataclass(frozen=True)
class FusionResult:
    """Result of `weighted_boxes_fusion` and `non_maximum_weighted`."""

    boxes: np.ndarray  # (K, 4), fused boxes
    scores: np.ndarray  # (K,)
    class_ids: np.ndarray | None  # (K,) int64, None when the input had no class ids
    groups: Groups  # members of each fused box (input indices); `merged` is all True
