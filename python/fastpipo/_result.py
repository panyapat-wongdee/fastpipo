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
    boxes: np.ndarray  # (K, 4), input dtype
    scores: np.ndarray  # (K,), input dtype
    class_ids: np.ndarray  # (K,) int64
    keep: np.ndarray  # (K,) int64, input index of each keeper
    groups: Groups


# Name used by the spike releases.
GreedyNmmResult = MergeResult
