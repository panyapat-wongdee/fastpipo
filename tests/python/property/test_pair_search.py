"""The grid must give exactly the same results as brute-force pair enumeration."""

import numpy as np
import pytest

from fastpipo import _api

IMAGE = 2000.0


def _adversarial(seed):
    rng = np.random.default_rng(seed)
    parts = []

    def rand_boxes(n, size_lo, size_hi, region=IMAGE):
        size = np.exp(rng.uniform(np.log(size_lo), np.log(size_hi), (n, 2)))
        xy = rng.uniform(0, region, (n, 2))
        return np.concatenate([xy, xy + size], axis=1)

    # mixed scales: many small boxes plus large ones that go to the overflow list
    parts.append(rand_boxes(int(rng.integers(100, 400)), 2, 40))
    parts.append(rand_boxes(int(rng.integers(5, 40)), 200, 1500))
    # edge-touching boxes on a regular lattice
    gx, gy = np.meshgrid(np.arange(8) * 10.0, np.arange(8) * 10.0)
    lattice = np.stack([gx.ravel(), gy.ravel(), gx.ravel() + 10, gy.ravel() + 10], axis=1)
    parts.append(lattice)
    # zero-area and inverted boxes
    zero = rand_boxes(8, 2, 40)
    zero[:, 2] = zero[:, 0]
    inverted = rand_boxes(8, 2, 40)
    inverted[:, [0, 2]] = inverted[:, [2, 0]]
    parts += [zero, inverted]
    # exact duplicates and a single dense cluster
    base = rand_boxes(10, 10, 60)
    parts.append(np.repeat(base, 3, axis=0))
    parts.append(rand_boxes(80, 20, 60, region=80.0))
    boxes = np.concatenate(parts)
    boxes = np.round(boxes * 64) / 64

    n = boxes.shape[0]
    scores = rng.choice(np.round(rng.uniform(0.05, 0.99, 25), 3), n)  # many ties
    num_classes = int(rng.integers(1, 4))
    classes = rng.integers(0, num_classes, n)
    perm = rng.permutation(n)
    return boxes[perm].astype(np.float32), scores[perm].astype(np.float32), classes[perm]


def _same(a, b):
    assert np.array_equal(a.boxes, b.boxes)
    assert np.array_equal(a.scores, b.scores)
    assert np.array_equal(a.class_ids, b.class_ids)
    assert np.array_equal(a.keep, b.keep)
    assert np.array_equal(a.groups.indptr, b.groups.indptr)
    assert np.array_equal(a.groups.indices, b.groups.indices)
    assert np.array_equal(a.groups.merged, b.groups.merged)


@pytest.mark.parametrize("seed", range(50))
def test_grid_equals_brute_force(seed):
    boxes, scores, classes = _adversarial(seed)
    rng = np.random.default_rng(1000 + seed)
    metric = ("iou", "ios")[seed % 2]
    threshold = float(rng.choice([0.05, 0.3, 0.5, 0.9]))
    agnostic = bool(seed % 3 == 0)
    cls = classes if seed % 5 else None
    if seed % 7 == 0:
        boxes = boxes.astype(np.float64)
        scores = scores.astype(np.float64)
    kw = dict(threshold=threshold, metric=metric, class_agnostic=agnostic)
    grid = _api._greedy_nmm_impl(boxes, scores, cls, pair_search="grid", **kw)
    brute = _api._greedy_nmm_impl(boxes, scores, cls, pair_search="brute_force", **kw)
    assert grid.keep.size > 0
    _same(grid, brute)


def _check_equal(boxes, scores, cls, **kw):
    grid = _api._greedy_nmm_impl(boxes, scores, cls, pair_search="grid", **kw)
    brute = _api._greedy_nmm_impl(boxes, scores, cls, pair_search="brute_force", **kw)
    auto = _api._greedy_nmm_impl(boxes, scores, cls, pair_search="auto", **kw)
    _same(grid, brute)
    _same(auto, brute)


@pytest.mark.parametrize("seed", range(40))
def test_small_buckets_equal_brute_force(seed):
    """Buckets of 1-63 boxes: Auto uses brute force, Grid must still agree."""
    rng = np.random.default_rng(5000 + seed)
    n = 1 + seed + int(rng.integers(0, 24))  # 1..63
    n = min(n, 63)
    size = np.exp(rng.uniform(np.log(3), np.log(120), (n, 2)))
    xy = rng.uniform(0, 150, (n, 2))
    boxes = (np.round(np.concatenate([xy, xy + size], axis=1) * 8) / 8).astype(np.float32)
    scores = rng.choice(np.round(rng.uniform(0.05, 0.99, 12), 3), n).astype(np.float32)
    kw = dict(
        threshold=float(rng.choice([0.05, 0.3, 0.5, 0.9])),
        metric=("iou", "ios")[seed % 2],
        class_agnostic=True,
    )
    _check_equal(boxes, scores, None, **kw)


@pytest.mark.parametrize("seed", range(20))
def test_large_box_heavy_equals_brute_force(seed):
    """Half of the boxes are large (levels above 0); the rest are small."""
    rng = np.random.default_rng(9000 + seed)
    n_small, n_large = 300, int(rng.integers(100, 400))
    small = rng.uniform(0, 3000, (n_small, 2))
    small = np.concatenate([small, small + rng.uniform(4, 30, (n_small, 2))], axis=1)
    large = rng.uniform(0, 2000, (n_large, 2))
    large = np.concatenate([large, large + np.exp(rng.uniform(np.log(100), np.log(3000), (n_large, 2)))], axis=1)
    boxes = np.round(np.concatenate([small, large]) * 4) / 4
    boxes = boxes[rng.permutation(len(boxes))].astype(np.float32)
    scores = rng.uniform(0.05, 0.99, len(boxes)).astype(np.float32)
    kw = dict(
        threshold=float(rng.choice([0.05, 0.3, 0.5])),
        metric=("iou", "ios")[seed % 2],
        class_agnostic=True,
    )
    _check_equal(boxes, scores, None, **kw)
