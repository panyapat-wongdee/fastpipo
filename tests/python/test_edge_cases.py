"""Edge cases found in the v0.1 review (no reference library needed)."""

import subprocess
import sys

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _api

CASES = [("nms", "sahi"), ("greedy_nmm", "sahi"), ("nmm", "sahi"), ("nms", "supervision"), ("greedy_nmm", "supervision")]


def same(a, b):
    for f in ("boxes", "scores", "class_ids", "keep"):
        if getattr(a, f) is None:
            assert getattr(b, f) is None, f
            continue
        assert np.array_equal(getattr(a, f), getattr(b, f), equal_nan=True), f
    for f in ("indptr", "indices", "merged"):
        assert np.array_equal(getattr(a.groups, f), getattr(b.groups, f)), f


def test_extents_beyond_the_double_range_do_not_hang():
    """Finite float64 boxes whose extent overflows to inf used to loop forever in the grid."""
    code = """
import numpy as np, fastpipo as fpp
from fastpipo import _api
n = 64
x = np.concatenate([np.full(32, -1e308), np.full(32, 9e307)])
b = np.stack([x, np.arange(n) * 2.0, x + 1e306, np.arange(n) * 2.0 + 1], 1)
s = np.linspace(0.9, 0.1, n)
for method in ("nms", "greedy_nmm", "nmm"):
    g = _api._merge_impl(method, b, s, threshold=0.5, metric="iou", pair_search="grid")
    f = _api._merge_impl(method, b, s, threshold=0.5, metric="iou", pair_search="brute_force")
    assert np.array_equal(g.keep, f.keep) and np.array_equal(g.groups.indices, f.groups.indices)
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


@pytest.mark.parametrize("method,semantics", CASES)
@pytest.mark.parametrize("threshold", [1e-50, 1e-45, 2e-45, 1e-40, 1e-7])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tiny_thresholds_grid_equals_brute_force(method, semantics, threshold, dtype):
    """A threshold that rounds to 0 (or to a subnormal) in float32 must not change results."""
    rng = np.random.default_rng(3)
    n = 120
    xy = rng.uniform(0, 400, (n, 2))
    wh = np.exp(rng.uniform(np.log(1), np.log(200), (n, 2)))
    boxes = np.round(np.concatenate([xy, xy + wh], 1) * 8) / 8
    boxes[::7] += 2000  # some disjoint boxes far away
    boxes = boxes.astype(dtype)
    scores = rng.permutation(n).astype(dtype) / n + dtype(0.01)
    for metric in ("iou", "ios"):
        kw = dict(threshold=threshold, metric=metric, semantics=semantics)
        g = _api._merge_impl(method, boxes, scores, pair_search="grid", **kw)
        b = _api._merge_impl(method, boxes, scores, pair_search="brute_force", **kw)
        same(g, b)


def test_float32_threshold_that_rounds_to_zero_matches_every_pair():
    """SAHI's numpy backend compares float32 metrics with float32(threshold); 1e-50 becomes 0."""
    n = 64
    x = np.arange(n, dtype=np.float32) * 20
    b = np.stack([x, np.zeros(n, np.float32), x + 10, np.full(n, 10, np.float32)], 1)
    s = np.linspace(0.9, 0.1, n).astype(np.float32)
    assert fpp.greedy_nmm(b, s, threshold=1e-50, metric="iou").keep.tolist() == [0]
    assert fpp.greedy_nmm(b.astype(np.float64), s.astype(np.float64), threshold=1e-50, metric="iou").keep.size == n


def test_nmm_threshold_zero_follows_sahi_match_all():
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [50, 50, 60, 60], [1, 1, 9, 9]], np.float32)
    scores = np.array([0.9, 0.9, 0.9, 0.5], np.float32)
    arr = np.column_stack([boxes, scores, np.zeros(4, np.float32)])
    for thr in (0.0, -1.0):  # SAHI accepts any threshold; the native function takes [0, 1]
        r = fpp.sahi.nmm(arr, threshold=thr, metric="iou")  # SAHI 0.16.0: the top box absorbs all others
        assert r.keep.tolist() == [0] and r.groups.indices.tolist() == [0, 1, 2, 3]
        r = fpp.sahi.nmm(arr, threshold=thr, metric="iou", semantics="sahi_0_15")
        assert r.keep.tolist() == [0, 1, 2]  # tied duplicates 1 and 2 stay separate keepers
        assert r.groups.indptr.tolist() == [0, 2, 3, 4] and r.groups.indices.tolist() == [0, 3, 1, 2]
    r = fpp.nmm(boxes, scores, threshold=1e-3, metric="iou")  # general loop: 1 claims its duplicate 2
    assert r.keep.tolist() == [0, 1]
    assert r.groups.indptr.tolist() == [0, 2, 4] and r.groups.indices.tolist() == [0, 3, 1, 2]


@pytest.mark.parametrize("bad", [[1e19, 0.0], [-1e19, 0.0], [2.0**63, 0.0]])
def test_float_class_ids_outside_int64_are_rejected(bad):
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], np.float32)
    s = np.array([0.9, 0.8], np.float32)
    with pytest.raises(ValueError, match="int64"):
        fpp.greedy_nmm(b, s, np.array(bad))


def test_uint64_class_ids_outside_int64_are_rejected():
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], np.float32)
    s = np.array([0.9, 0.8], np.float32)
    with pytest.raises(ValueError, match="int64"):
        fpp.nms(b, s, np.array([2**64 - 1, 0], dtype=np.uint64)).keep
    assert fpp.nms(b, s, np.array([2**62, 0], dtype=np.uint64)).keep.tolist() == [0, 1]
