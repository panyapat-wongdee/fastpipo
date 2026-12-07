"""Invariants of OBB nms and greedy_nmm (no reference library needed)."""

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, strategies as st  # noqa: E402

import fastpipo as fpp  # noqa: E402
from fastpipo import _api  # noqa: E402
from benchmarks.datasets import synthetic  # noqa: E402


@st.composite
def obb_sets(draw):
    n = draw(st.integers(1, 120))
    seed = draw(st.integers(0, 10_000))
    dtype = draw(st.sampled_from([np.float32, np.float64]))
    corners, _, classes = synthetic.obb_clustered(n, num_classes=3, image_wh=(300, 200), seed=seed)
    scores = (np.random.default_rng(seed).permutation(n) + 1.0) / (n + 1.0)
    thr = draw(st.sampled_from([0.0, 0.2, 0.5, 0.9]))
    metric = draw(st.sampled_from(["iou", "ios"]))
    return corners.astype(dtype), scores.astype(dtype), classes, thr, metric


@given(obb_sets())
def test_nms_is_a_subset_of_the_input(case):
    corners, scores, classes, thr, metric = case
    keep = np.sort(fpp.nms(corners, scores, classes, threshold=thr, metric=metric).keep)
    assert len(set(keep.tolist())) == len(keep) and keep.min() >= 0 and keep.max() < len(scores)
    assert keep.tolist() == sorted(keep.tolist())


@given(obb_sets())
def test_greedy_nmm_groups_are_disjoint_and_complete(case):
    corners, scores, classes, thr, metric = case
    r = fpp.greedy_nmm(corners, scores, classes, threshold=thr, metric=metric)
    seen = r.groups.indices  # keepers included
    assert sorted(seen.tolist()) == list(range(len(scores)))


@given(obb_sets())
def test_grid_equals_brute_force(case):
    corners, scores, classes, thr, metric = case
    for method in ("nms", "greedy_nmm"):
        kw = dict(threshold=thr, metric=metric)
        a = _api._merge_impl(method, corners, scores, classes, pair_search="grid", **kw)
        b = _api._merge_impl(method, corners, scores, classes, pair_search="brute_force", **kw)
        assert np.array_equal(a.keep, b.keep) and np.array_equal(a.groups.indices, b.groups.indices)
        assert np.array_equal(a.boxes, b.boxes)


@given(obb_sets(), st.integers(0, 10_000))
def test_result_is_independent_of_input_order(case, seed):
    corners, scores, classes, thr, metric = case
    perm = np.random.default_rng(seed).permutation(len(scores))
    a = fpp.greedy_nmm(corners, scores, classes, threshold=thr, metric=metric)
    b = fpp.greedy_nmm(corners[perm], scores[perm], classes[perm], threshold=thr, metric=metric)
    # Scores are distinct, so the groups are fixed; compare them as sets of original indices.
    def groups(res, idx):
        return sorted(
            (int(idx[k]), tuple(int(idx[i]) for i in res.groups.indices[res.groups.indptr[j] : res.groups.indptr[j + 1]]))
            for j, k in enumerate(res.keep)
        )

    assert groups(a, np.arange(len(scores))) == groups(b, perm)
