"""`_order.by_score` replaces `np.lexsort` over the FastPiPo tie keys: the same permutation, ties included."""

import numpy as np
import pytest

from fastpipo import _fusion, _order


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [0, 1, 2, 50, 700, 3000])
@pytest.mark.parametrize("levels", [1, 3, 200, 10**9])
def test_equals_lexsort(n, levels, dtype):
    rng = np.random.default_rng(n + levels % 1000)
    s = (rng.integers(-levels, levels + 1, n) / levels).astype(dtype)
    s[s == 0] *= rng.choice([-1.0, 1.0], int((s == 0).sum())).astype(dtype)  # -0.0 and 0.0 tie
    boxes = rng.integers(0, 3, (n, 4)).astype(dtype)
    codes = rng.integers(0, 2, n)
    for keys in ((), tuple(boxes.T), (codes, *boxes.T)):
        got = _order.by_score(s, keys)
        want = np.lexsort(keys + (-s,))
        assert got.dtype == np.int64 and np.array_equal(got, want)


def test_most_scores_distinct_sorts_only_the_tied_rows(monkeypatch):
    rng = np.random.default_rng(3)
    s = rng.permutation(5000).astype(np.float32)
    s[rng.choice(5000, 40, replace=False)] = 7.0
    keys = tuple(rng.random((4, 5000)))
    want = np.lexsort(keys + (-s,))
    sizes = []
    lexsort = np.lexsort

    def spy(k):
        sizes.append(len(k[-1]))
        return lexsort(k)

    monkeypatch.setattr(np, "lexsort", spy)
    assert np.array_equal(_order.by_score(s, keys), want)
    assert sizes and max(sizes) <= 41


@pytest.mark.parametrize("nan", [False, True])
def test_the_fusion_order_equals_lexsort(nan):
    rng = np.random.default_rng(1)
    n = 2500
    score = np.round(rng.random(n), 3)
    if nan:
        score[rng.integers(0, n, 9)] = np.nan
    b = rng.integers(0, 4, (n, 4)).astype(float)
    codes, group = rng.integers(0, 3, n), rng.integers(0, 2, n)
    want = np.lexsort((np.arange(n), b[:, 3], b[:, 2], b[:, 1], b[:, 0], -score, ~np.isnan(score), group, codes))
    assert np.array_equal(_fusion._tie_order(b, score, codes, group), want)
