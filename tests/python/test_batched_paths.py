"""Batched NumPy paths against the loops they replaced: the same bits, element by element.

The loops below are the reference's arithmetic one group, one cluster, one crop or one block at a time; the library runs
them on whole arrays."""

import dataclasses
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _api, _decode_detect, _fusion, _fusion_nd, _obb, ensemble_boxes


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


# ---- v0.24, third round: fusion preparation, crop matrices, softmax rows and envelopes ----


def test_first_seen_codes_equal_numpy_unique():
    rng = np.random.default_rng(0)
    big = 2**62
    for n in (1, 2, 50, 3000):
        for palette in ([0], [5, 3, 9], range(80), [-4, 100_000, 7], [-big, big, 0], [2**24 + 1, 2**24]):
            c = rng.choice(np.array(palette, np.int64), n)
            uniq, first = np.unique(c, return_index=True)
            order = uniq[np.argsort(first)]
            codes, classes = _fusion._first_seen_codes(c)
            assert same_bits(classes, order)
            assert codes.dtype == np.int64 and np.array_equal(order[codes], c)


def rescale_one_at_a_time(conf_type, row_scores, row_weights, indptr, indices, ids, w_eff, weights):
    """ensemble-boxes' two rescale rules that look at the models of a cluster, one cluster at a time."""
    out = row_scores.copy()
    for k in range(len(row_scores)):
        members = indices[indptr[k] : indptr[k + 1]]
        if conf_type == "box_and_model_avg":
            score = row_scores[k] * len(members) / row_weights[k]
            _, idx = np.unique(ids[members], return_index=True)
            out[k] = score * w_eff[members][idx].sum() / weights.sum()
        else:
            mask = np.ones(len(weights), dtype=bool)
            mask[np.unique(ids[members])] = False
            out[k] = row_scores[k] * len(members) / (row_weights[k] + weights[mask].sum())
    return out


@pytest.mark.parametrize("models", [1, 2, 3, 7, 8, 20])
@pytest.mark.parametrize("conf_type", ["box_and_model_avg", "absent_model_aware_avg"])
def test_model_aware_rescale_equals_one_cluster_at_a_time(conf_type, models):
    rng = np.random.default_rng(models)
    for clusters in (1, 40, 700):
        sizes = rng.integers(1, 12, clusters)
        indptr = np.concatenate([[0], np.cumsum(sizes)])
        indices = rng.permutation(indptr[-1])
        ids = rng.integers(0, models, indptr[-1])
        weights = rng.random(models) + 0.1
        w_eff = weights[ids]
        row_scores, row_weights = rng.random(clusters), rng.random(clusters) + 0.1
        got = _fusion._eb_rescale(conf_type, False, row_scores, row_weights, indptr, indices, ids, w_eff, weights)
        want = rescale_one_at_a_time(conf_type, row_scores, row_weights, indptr, indices, ids, w_eff, weights)
        assert same_bits(got, want)


@pytest.mark.parametrize("conf_type", ["box_and_model_avg", "absent_model_aware_avg"])
def test_model_aware_rescale_of_zero_weights_warns_per_cluster(conf_type):
    """A zero weight sum divides by zero; the scalar expression raises one warning per cluster."""
    args = (np.array([0.0, 0.5]), np.zeros(2), np.array([0, 1, 2]), np.array([0, 1]), np.zeros(2, np.int64), np.zeros(2),
            np.zeros(1))
    with warnings.catch_warnings(record=True) as want:
        warnings.simplefilter("always")
        expected = rescale_one_at_a_time(conf_type, *args)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        result = _fusion._eb_rescale(conf_type, False, *args)
    np.testing.assert_array_equal(result, expected)
    assert [str(w.message) for w in got] == [str(w.message) for w in want] and got


def _model_lists(rng, kind):
    boxes, scores, labels = [], [], []
    for t in range(3):
        n = int(rng.integers(0, 60))
        xy = rng.random((n, 2)) * 0.8
        b = np.hstack([xy, xy + rng.random((n, 2)) * 0.2 + 1e-3])
        if n and kind == "dirty" and t != 1:
            b[rng.integers(0, n)] = b[rng.integers(0, n)][[2, 1, 0, 3]]
            b[rng.integers(0, n), 0] = -0.1
            b[rng.integers(0, n), 3] = 1.2
            b[rng.integers(0, n), 2:] = b[0, :2]
        if kind == "extra column":
            b = np.hstack([b, np.ones((n, 1))])
        boxes.append(b.astype(np.float32) if kind == "float32" else b.tolist() if kind == "lists" else b)
        scores.append(rng.random(n))
        labels.append(rng.integers(0, 4, n) + (0.7 if kind == "float labels" else 0))
    return boxes, scores, labels


@pytest.mark.parametrize("kind", ["clean", "dirty", "float32", "lists", "float labels", "extra column"])
@pytest.mark.parametrize("threshold", [0.0, 0.4, 2.0])
def test_prefilter_of_clean_boxes_equals_the_general_path(kind, threshold, monkeypatch):
    rng = np.random.default_rng(5)
    for _ in range(15):
        lists = _model_lists(rng, kind)

        def run():
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                return ensemble_boxes._prefilter(*lists, threshold), [str(w.message) for w in seen]

        got, got_warnings = run()
        with monkeypatch.context() as m:
            m.setattr(ensemble_boxes, "_needs_no_repair", lambda *_: False)
            want, want_warnings = run()
        assert got_warnings == want_warnings
        assert (got is None) == (want is None)
        if got is not None:
            assert all(same_bits(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim", [1, 3])
def test_nd_tie_order_equals_lexsort_over_every_key(dim, dtype):
    rng = np.random.default_rng(dim)
    for n in (1, 40, 2000):
        for levels in (3, 10**9):
            coords = rng.integers(0, 3, (n, 2 * dim)).astype(dtype)
            score = (rng.integers(0, levels, n) / levels).astype(dtype)
            codes = rng.integers(0, 3, n)
            for missing in (False, True):
                if missing:
                    score[rng.integers(0, n, 3)] = np.nan
                keys = [np.arange(n), *coords.T[::-1], -score, ~np.isnan(score)]
                assert np.array_equal(_fusion_nd._tie_order_nd(coords, score), np.lexsort(keys))
                assert np.array_equal(_fusion_nd._tie_order_nd(coords, score, codes), np.lexsort([*keys, codes]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_corner_envelope_equals_the_axis_reductions(dtype):
    rng = np.random.default_rng(1)
    for n in (0, 1, 7, 500):
        c = np.round(rng.normal(0, 30, (n, 4, 2))).astype(dtype)
        x, y = c[..., 0], c[..., 1]
        want = np.stack([x.min(-1), y.min(-1), x.max(-1), y.max(-1)], -1)
        got = _obb.corner_envelope(c)
        assert got.dtype == dtype and got.shape == (n, 4)
        np.testing.assert_array_equal(got, want)


def rtmlib_matrix(row, in_h, in_w, padding, cv2):
    """rtmlib 0.0.16's `bbox_xyxy2cs`, aspect fix and `get_warp_matrix(rot=0)` for one box."""

    def third(a, b):
        direction = a - b
        return b + np.r_[-direction[1], direction[0]]

    x1, y1, x2, y2 = np.hsplit(row[None, :], [1, 2, 3])
    center = (np.hstack([x1 + x2, y1 + y2]) * 0.5)[0]
    scale = (np.hstack([x2 - x1, y2 - y1]) * padding)[0]
    aspect = in_w / in_h
    w, h = np.hsplit(scale, [1])
    scale = np.where(w > h * aspect, np.hstack([w, w / aspect]), np.hstack([h * aspect, h]))
    shift, sn, cs = np.array((0.0, 0.0)), np.sin(0.0), np.cos(0.0)
    src, dst = np.zeros((3, 2), np.float32), np.zeros((3, 2), np.float32)
    src[0] = center + scale * shift
    src[1] = center + np.array([[cs, -sn], [sn, cs]]) @ np.array([0.0, scale[0] * -0.5]) + scale * shift
    src[2] = third(src[0], src[1])
    dst[0] = [in_w * 0.5, in_h * 0.5]
    dst[1] = np.array([in_w * 0.5, in_h * 0.5]) + np.array([0.0, in_w * -0.5])
    dst[2] = third(dst[0], dst[1])
    return center, scale, cv2.getAffineTransform(src, dst)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("input_size", [(256, 192), (192, 256), (321, 97)])
def test_rtmlib_crop_matrices_equal_one_box_at_a_time(input_size, dtype):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(2)
    for n in (1, 3, 200):
        xy = rng.uniform(-50, 2000, (n, 2))
        boxes = np.hstack([xy, xy + rng.uniform(1.5, 900, (n, 2))]).astype(dtype)
        meta = fpp.TopDownMeta.from_boxes(boxes, input_size=input_size, rule="rtmlib")
        want = [rtmlib_matrix(b, *input_size, 1.25, cv2) for b in boxes]
        assert same_bits(meta.centers, np.stack([w[0] for w in want]))
        assert same_bits(meta.scales, np.stack([w[1] for w in want]))
        assert same_bits(meta.matrices, np.stack([w[2] for w in want]))


@pytest.mark.parametrize("threshold", [0.0, 1e-46, 1e-6, 0.05, 0.5, 0.999, 1.0])
@pytest.mark.parametrize("background", [0, 9])
@pytest.mark.parametrize("first", [True, False])
def test_softmax_of_the_rows_that_can_pass_equals_the_whole_softmax(threshold, background, first):
    """`first` says whether the class that does not count is the first or the last one."""
    rng = np.random.default_rng(4)
    for n, classes in ((0, 5), (1, 2), (60, 21), (900, 91)):
        x = rng.normal(0, 2, (n, classes)).astype(np.float32)
        x[:, 0 if first else -1] += background
        x[: n // 3] = np.round(x[: n // 3])
        whole = _decode_detect._softmax(x)
        counted = slice(1, None) if first else slice(0, -1)
        limit = np.float32(threshold)
        rows, prob = _decode_detect._softmax_above(x, threshold, counted)
        assert rows.dtype == np.int64 and np.all(np.diff(rows) > 0)
        assert same_bits(prob, whole[rows])
        skipped = np.setdiff1d(np.arange(n), rows)
        assert not (whole[skipped][:, counted] > limit).any()
    # scores on both sides of the threshold; with a small one the bound is tight
    for p, step in ((1e-6, 1e-5), (0.05, 6e-8), (0.5, 6e-8)):
        logit = (np.log(p / (1 - p)) + np.arange(-200, 200) * step).astype(np.float32)
        x = np.stack([np.zeros(400, np.float32), logit], 1)
        x = x if first else np.ascontiguousarray(x[:, ::-1])
        passed = np.flatnonzero(_decode_detect._softmax(x)[:, 1 if first else 0] > np.float32(p))
        rows, _ = _decode_detect._softmax_above(x, p, slice(1, None) if first else slice(0, -1))
        assert 100 < len(passed) < 300 and set(passed) <= set(rows)


def torchvision_nms_one_class_at_a_time(b, s, c, threshold):
    keep_mask, by = np.zeros(len(b), np.bool_), np.full(len(b), -1, np.int64)
    for cls in np.unique(c):
        idx = np.flatnonzero(c == cls)
        keep_c, by_c = _api._tv_core(np.ascontiguousarray(b[idx]), np.ascontiguousarray(s[idx]), threshold)
        keep_mask[idx[keep_c]] = True
        sup = by_c >= 0
        by[idx[sup]] = idx[by_c[sup]]
    kept = np.flatnonzero(keep_mask)
    return kept[np.argsort(-s[kept], kind="stable")].astype(np.int64), by


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("palette", [[4], range(80), [-5, 2**62, 0], range(0, 10**7, 9973)])
def test_torchvision_nms_equals_one_class_at_a_time(palette, dtype):
    rng = np.random.default_rng(6)
    for n in (1001, 3000):
        for grid in (False, True):
            xy, wh = rng.random((n, 2)) * 400, rng.random((n, 2)) * 60
            boxes = np.hstack([xy, xy + wh]).astype(dtype)
            scores = rng.random(n).astype(dtype)
            if grid:  # equal boxes, boxes without area and tied scores
                boxes, scores = np.round(boxes / 20) * 20, np.round(scores, 1)
            classes = rng.choice(np.array(palette, np.int64), n)
            for threshold in (0.0, 0.5, 1.0):
                got = _api._tv_batched(boxes, scores, classes, threshold)
                want = torchvision_nms_one_class_at_a_time(boxes, scores, classes, threshold)
                assert all(same_bits(g, w) for g, w in zip(got, want))


ORIENTED_SCORES = """
import numpy as np, fastpipo as fpp
rng = np.random.default_rng(0)
wrong = 0
for size in (2, 3, 5, 7, 9, 31):
    # 300 stacks of `size` equal boxes, so that each stack is one group and its mean often lies between two float32
    centers = np.stack([np.arange(300) * 500.0, np.zeros(300)], 1)
    half = rng.uniform(5, 200, (300, 1, 2))
    corners = centers[:, None] + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = np.repeat(corners, size, 0).astype(np.float32)
    scores = rng.random(len(corners)).astype(np.float32)
    r = fpp.greedy_nmm(corners, scores, None, threshold=0.5)
    env = np.concatenate([corners.min(1), corners.max(1)], 1).astype(np.float64)
    areas = (env[:, 2] - env[:, 0]) * (env[:, 3] - env[:, 1])
    for k in range(len(r.keep)):
        m = r.groups.indices[r.groups.indptr[k]:r.groups.indptr[k + 1]]
        assert len(m) == size
        wrong += r.scores[k] != np.float32(np.dot(areas[m], scores[m].astype(np.float64)) / areas[m].sum())
print(wrong)
"""


@pytest.mark.parametrize("kernel", ["", "Prescott"])
def test_oriented_scores_equal_one_dot_per_group_on_every_blas_kernel(kernel):
    """OpenBLAS's generic x86 kernel, which it uses on CPUs it does not know, adds in another order when a vector does
    not start on 16 bytes. Other platforms and libraries ignore the variable."""
    env = dict(os.environ, OPENBLAS_CORETYPE=kernel) if kernel else dict(os.environ)
    run = subprocess.run([sys.executable, "-c", ORIENTED_SCORES], env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split()[-1] == "0"
