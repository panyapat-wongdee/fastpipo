"""Batched NumPy paths against the loops they replaced: the same bits, element by element.

The loops below are the reference's arithmetic one group, one cluster, one crop or one block at a time; the library runs
them on whole arrays."""

import dataclasses
import warnings

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _decode_detect, _fusion_nd, _obb


def same_bits(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# ---- oriented greedy NMM ----


def merge_one_group(corner_rows, weight_xyxy, scores, fallback):
    """supervision's `_merge_obb_corners` and merged confidence for one group; the first row is the winner."""
    origin = corner_rows[0][0]
    points = corner_rows.reshape(-1, 2).astype(np.float64) - origin.astype(np.float64)
    edge = points[1] - points[0]
    angle = float(np.arctan2(float(edge[1]), float(edge[0])))
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    local = points @ np.array([[cos, -sin], [sin, cos]], dtype=np.float64)
    x0, y0, x1, y1 = (float(v) for v in (local[:, 0].min(), local[:, 1].min(), local[:, 0].max(), local[:, 1].max()))
    merged = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64) @ np.array(
        [[cos, sin], [-sin, cos]], dtype=np.float64
    )
    coords = weight_xyxy.astype(np.float64)
    areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
    total = float(areas.sum())
    score = np.float32(float(np.dot(areas, scores.astype(np.float64)) / total)) if total > 0 else fallback
    return (merged + origin).astype(corner_rows.dtype), score


def oriented_scene(rng, n, dtype, per_group):
    centers = np.repeat(rng.uniform(0, 3000, (n // per_group + 1, 1, 2)), per_group, axis=0)[:n]
    centers = centers + rng.uniform(-2, 2, (n, 1, 2))
    angle = rng.uniform(-3.2, 3.2, n)
    if per_group > 1:
        angle = np.repeat(angle[: n // per_group + 1], per_group)[:n] + rng.uniform(-0.1, 0.1, n)
    half = rng.uniform(4, 40, (n // per_group + 1, 2)).repeat(per_group, axis=0)[:n]
    local = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])[None] * half[:, None]
    c, s = np.cos(angle), np.sin(angle)
    return (local @ np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], 1) + centers).astype(dtype)


@pytest.mark.parametrize("score_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_oriented_groups_merge_as_one_at_a_time(dtype, score_dtype):
    rng = np.random.default_rng(3)
    merged = 0
    for per_group, n in ((1, 40), (2, 300), (3, 900), (7, 350), (40, 400), (300, 600)):
        corners = oriented_scene(rng, n, dtype, per_group)
        scores = rng.random(n).astype(score_dtype)
        weights = _obb.corner_envelope(corners).astype(score_dtype)
        weights[rng.random(n) < 0.05, 2:] = 0  # weights without area, some groups with none at all
        if per_group == 2:
            weights[: n // 2, 2:] = weights[: n // 2, :2]
        core = fpp.greedy_nmm(corners, scores, threshold=0.3)
        keep, groups = core.keep, core.groups
        start = dataclasses.replace(core, boxes=corners[keep], scores=scores[keep])
        before = start.boxes.copy(), start.scores.copy()
        got = _obb.merge_groups(corners, weights, scores, start)
        assert same_bits(start.boxes, before[0]) and same_bits(start.scores, before[1])  # the input is not modified
        boxes, out, xyxy = before[0].copy(), before[1].copy(), weights[keep].astype(np.result_type(weights, corners))
        for k in np.flatnonzero(np.diff(groups.indptr) > 1):
            members = groups.indices[groups.indptr[k] : groups.indptr[k + 1]]
            boxes[k], out[k] = merge_one_group(corners[members], weights[members], scores[members], out[k])
            xyxy[k] = _obb.corner_envelope(boxes[k][None])[0]
            merged += 1
        assert same_bits(got.boxes, boxes)
        assert same_bits(got.scores, out)
        assert same_bits(got.xyxy, xyxy)
        assert got.keep is keep and got.groups.indices is groups.indices
    assert merged > 400


# ---- 3D fusion: the confidence rescale ----


def test_3d_rescale_equals_the_scalar_expression():
    rng = np.random.default_rng(5)
    for trial in range(120):
        n = int(rng.integers(1, 400))
        joined = rng.random(n) < 0.6
        rows = np.where(joined, rng.random(n).astype(np.float32).astype(np.float64), rng.random(n))
        indptr = np.concatenate([[0], np.cumsum(rng.integers(1, 9, n))]).astype(np.int64)
        weights = [np.ones(3), np.array([2.0, 1.0, 0.7]), np.array([0.3, 0.31, 0.33]), np.array([1e-3])][trial % 4]
        for overflow in (False, True):
            want = [_fusion_nd._rescale_3d_cluster(k, joined, overflow, rows, indptr, weights) for k in range(n)]
            got = _fusion_nd._rescale_3d(joined, overflow, rows, np.diff(indptr), weights)
            assert same_bits(got, np.array(want, dtype=np.float64))


@pytest.mark.parametrize("weights", [[0.0, 0.0], [1.0, -1.0]])
def test_3d_fusion_warns_as_the_scalar_expression_does(weights):
    boxes = np.array([[[0, 0, 0], [1, 1, 1]], [[0, 0, 0], [1, 1, 0.9]], [[5, 5, 5], [6, 6, 6]]], dtype=np.float64)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fpp.weighted_boxes_fusion(boxes, [0.9, 0.8, 0.7], None, model_ids=[0, 1, 0], model_weights=weights, threshold=0.5,
                                  semantics="ensemble_boxes")
    assert any("divide" in str(w.message) for w in seen)
    assert not any("cast" in str(w.message) for w in seen)


# ---- top-down crops, transformers rule ----


def test_transformers_crop_clears_the_pixels_from_outside_the_image():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    image = rng.integers(1, 256, (120, 160, 3), dtype=np.uint8)
    xy = rng.uniform(-60, 150, (60, 2))
    boxes = np.hstack([xy, xy + rng.uniform(2, 200, (60, 2))]).astype(np.float32)
    boxes[0] = [0, 0, 160, 120]
    boxes[1] = [30, 30, 60, 80]  # inside
    for img in (image, image[..., 0]):
        for size in ((64, 48), (48, 64), (37, 90)):
            crops, meta = fpp.top_down_crop(img, boxes, input_size=size, rule="transformers")
            xs, ys = np.meshgrid(np.arange(size[1]), np.arange(size[0]))
            cleared = 0
            for crop, matrix in zip(crops, meta.matrices):
                want = cv2.warpAffine(img, matrix, (size[1], size[0]), flags=cv2.INTER_LINEAR)
                inv = cv2.invertAffineTransform(matrix)
                sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
                sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
                outside = (sx < 0) | (sx > 160 - 1) | (sy < 0) | (sy > 120 - 1)
                want[outside] = 0
                cleared += int(outside.sum())
                assert np.array_equal(crop, want)
            assert cleared > 0


# ---- rotated fast NMS ----


def every_pair_fast_nms(boxes, scores, threshold, limit=None):
    order = np.argsort(-scores, kind="stable")
    b = np.ascontiguousarray(boxes[order])
    over = np.triu(_decode_detect._probiou(b, b) > np.float32(threshold), 1).any(0)
    kept = order[~over]
    return kept if limit is None else kept[:limit]


def rotated_boxes(rng, n, kind):
    extent, side = {"dense": (60, 40), "spread": (900, 60), "thin": (300, 60), "odd": (200, 50)}[kind]
    b = np.hstack([rng.uniform(0, extent, (n, 2)), rng.uniform(1, side, (n, 2)), rng.uniform(-1.6, 3.2, (n, 1))])
    if kind == "thin":
        b[::2, 3] = rng.uniform(0.01, 1.5, len(b[::2]))
    if kind == "odd":  # raw model outputs: no size, a negative one, a huge one, tiny boxes far away, copies
        b[0, 2:4] = 0
        b[1 % n, 2] *= -1
        b[2 % n, 2:4] = 3e5
        b[3 % n] = [1e6, 1e6, 1e-3, 1e-3, 0]
        b[4 % n] = [1e18, -1e18, 5, 5, 0]
        b[n // 2 :] = b[: n - n // 2]
    else:
        b[:, :2] += 7680 * rng.integers(0, 3, (n, 1))
    return b.astype(np.float32)


@pytest.mark.parametrize("kind", ["dense", "spread", "thin", "odd"])
def test_rotated_nms_that_skips_distant_boxes_equals_every_pair(kind):
    rng = np.random.default_rng(7)
    with np.errstate(all="ignore"):
        for n in (1, 2, 90, 500):
            for threshold in (0.0, 0.005, 0.05, 0.3, 0.45, 0.7, 0.9, 0.99, 1.0):
                boxes, scores = rotated_boxes(rng, n, kind), rng.random(n, np.float32)
                for limit in (None, 20):
                    got = _decode_detect._fast_nms(boxes, scores, threshold, limit)
                    assert np.array_equal(got, every_pair_fast_nms(boxes, scores, threshold, limit))


# ---- classify: only the returned classes are ranked ----


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("activation", ["softmax", "sigmoid", "none"])
def test_classify_ranks_like_a_stable_sort_of_every_class(activation, dtype):
    rng = np.random.default_rng(6)
    for classes in (1, 2, 5, 6, 80, 1000):
        x = rng.normal(0, 6, (24, classes)).astype(dtype)
        x[4:12] = np.round(x[4:12] / 3)  # many ties, also at the cut
        x[12:16] = 0
        x[16:20] = np.where(rng.random((4, classes)) < 0.5, 0.0, -0.0)
        x[20:22] *= 40  # a sigmoid of exactly 1 for many classes
        for top_k in (1, 3, 5, classes):
            r = fpp.classify(x, activation=activation, top_k=top_k)
            order = np.argsort(-r.probs, axis=-1, kind="stable")
            k = min(top_k, classes)
            assert same_bits(r.indices, order[:, :k].astype(np.int64))
            assert same_bits(r.scores, np.take_along_axis(r.probs, order[:, :k], axis=-1))
            row = fpp.classify(x[5], activation=activation, top_k=top_k)
            assert same_bits(row.indices, np.argsort(-row.probs, kind="stable")[:k].astype(np.int64))
        for threshold in (-1.0, 0.0, float(np.median(r.probs)), 0.5, 1.0, 2.0):
            above = r.above(threshold)
            want = [[c for c in o if p[c] >= threshold] for p, o in zip(r.probs, order)]
            assert above.indptr.tolist() == np.cumsum([0] + [len(w) for w in want]).tolist()
            assert same_bits(above.indices, np.array(sum(want, []), dtype=np.int64))
            assert same_bits(above.scores, np.array([r.probs[i, c] for i, w in enumerate(want) for c in w], dtype=dtype))
