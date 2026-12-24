"""Rows by descending score with FastPiPo's tie keys."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Below this many rows one `np.lexsort` over every key is as fast (measured on the benchmark machine).
_SMALL = 256


def by_score(s: np.ndarray, keys: Sequence[np.ndarray]) -> np.ndarray:
    """``np.lexsort((*keys, -s))`` for scores without NaN: score descending, then ``keys`` (the last one first), then
    the input index, as int64.

    Scores are mostly distinct, so the rows are sorted by score alone and only those that share their score go
    through the other keys.
    """
    neg = -s
    if len(neg) < _SMALL:
        return np.lexsort((*keys, neg)).astype(np.int64, copy=False)
    order = np.argsort(neg)  # not stable: tied rows are ordered below
    ranked = neg[order]
    same = ranked[1:] == ranked[:-1]
    ties = np.count_nonzero(same)
    if ties == 0:
        return order.astype(np.int64, copy=False)
    if 4 * ties > len(neg):
        return np.lexsort((*keys, neg)).astype(np.int64, copy=False)
    tied = np.zeros(len(neg), np.bool_)
    tied[1:] = same
    tied[:-1] |= same
    rows = np.sort(order[tied])  # by input index, which lexsort keeps for rows equal in every key
    order[tied] = rows[np.lexsort((*(k[rows] for k in keys), neg[rows]))]
    return order.astype(np.int64, copy=False)
