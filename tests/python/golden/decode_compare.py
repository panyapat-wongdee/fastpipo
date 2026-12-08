"""Comparison of decoded detections with a reference post-processing result (design E2, docs/semantics.md).

Rows are keyed by ``(index, class)``. A key present on one side only, or two common keys in a different relative
order, is allowed only when ``near(index)`` says the reference's own choice there is ambiguous (a score within a
threshold's tolerance, an IoU at the NMS threshold, scores that tie at a top-k, ``max_nms`` or ``max_det`` cut).
Such rows are counted and returned, not failures; a result in which more than half of the rows are ambiguous
fails, so generators must keep scores spread out. Values of the common rows must agree within the ulp bounds.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance in float32 units in the last place (float32 arrays of one shape)."""
    ia = np.ascontiguousarray(a, dtype=np.float32).view(np.int32).astype(np.int64)
    ib = np.ascontiguousarray(b, dtype=np.float32).view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, np.int64(-(2**31)) - ia, ia)
    ib = np.where(ib < 0, np.int64(-(2**31)) - ib, ib)
    return np.abs(ia - ib)


def _to_numpy(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def compare(
    ours,
    ref_boxes,
    ref_scores,
    ref_labels,
    ref_index,
    *,
    score_ulp: int = 0,
    box_ulp: int = 0,
    near: Callable[[int], bool] = lambda _i: False,
    ref_extra=None,
) -> int:
    """Assert `ours` (a DetectionResult) equals the reference rows; return the number of ambiguous rows."""
    rb, rs = _to_numpy(ref_boxes).astype(np.float32), _to_numpy(ref_scores).astype(np.float32)
    rl, ri = _to_numpy(ref_labels).astype(np.int64), _to_numpy(ref_index).astype(np.int64)
    ok = [(int(i), int(c)) for i, c in zip(ours.index, ours.class_ids)]
    rk = [(int(i), int(c)) for i, c in zip(ri, rl)]
    assert len(set(ok)) == len(ok), "duplicate (index, class) rows in the result"
    pos_o = {k: p for p, k in enumerate(ok)}
    pos_r = {k: p for p, k in enumerate(rk)}
    ambiguous: set[tuple[int, int]] = set()
    for k in set(ok) ^ set(rk):
        assert near(k[0]), f"row {k} is present on one side only and is not near a tie or threshold"
        ambiguous.add(k)
    common_o = [k for k in ok if k in pos_r]
    common_r = [k for k in rk if k in pos_o]
    for a, b in zip(common_o, common_r):
        if a != b:
            for k in (a, b):
                assert near(k[0]), f"row {k} is out of order and is not near a tie"
                ambiguous.add(k)
    for k in common_o:
        po, pr = pos_o[k], pos_r[k]
        assert ulp_distance(ours.scores[po : po + 1], rs[pr : pr + 1])[0] <= score_ulp, f"score of row {k}"
        assert np.all(ulp_distance(ours.boxes[po], rb[pr]) <= box_ulp), f"box of row {k}"
        if ref_extra is not None:
            assert np.array_equal(ours.extra[po], _to_numpy(ref_extra)[pr]), f"extra of row {k}"
    total = max(len(ok), len(rk), 1)
    assert len(ambiguous) * 2 <= total, f"{len(ambiguous)} of {total} rows are ambiguous; spread the scores out"
    return len(ambiguous)
