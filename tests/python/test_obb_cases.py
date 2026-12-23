"""Oriented boxes (N, 4, 2): behavior that needs no reference library."""

import numpy as np

import fastpipo as fpp


def rect(cx, cy, w, h, deg, dtype=np.float64):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    local = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return (local @ np.array([[c, s], [-s, c]]) + [cx, cy]).astype(dtype)


def envelope(corners):
    return np.stack(
        [corners[..., 0].min(-1), corners[..., 1].min(-1), corners[..., 0].max(-1), corners[..., 1].max(-1)], -1
    )


def test_obb_x_shape_not_suppressed():
    obb = np.stack([rect(50, 50, 100, 20, 30), rect(50, 50, 100, 20, -30)])
    scores = np.array([0.9, 0.8])
    assert fpp.nms(obb, scores, threshold=0.5).keep.tolist() == [0, 1]
    assert fpp.nms(envelope(obb), scores, threshold=0.5, semantics="supervision").keep.tolist() == [0]
    r = fpp.greedy_nmm(obb, scores, metric="iou", threshold=0.5)
    assert np.diff(r.groups.indptr).tolist() == [1, 1]
    assert r.keep.tolist() == [0, 1]


def test_obb_degenerate_quads():
    normal = [rect(20, 20, 30, 10, 20), rect(21, 20, 30, 10, 20), rect(80, 80, 30, 10, -40)]
    point = np.full((4, 2), 22.0)
    line = np.array([[10, 10], [20, 10], [30, 10], [40, 10]], dtype=np.float64)
    obb = np.stack([normal[0], point, line, normal[1], normal[2]])
    scores = np.array([0.9, 0.85, 0.84, 0.8, 0.7])
    r = fpp.greedy_nmm(obb, scores, metric="iou", threshold=0.3)
    assert r.keep.tolist() == [0, 1, 2, 4]
    assert r.groups.indices.tolist() == [0, 3, 1, 2, 4]  # only the real near-duplicate joins keeper 0
    assert np.array_equal(r.boxes[1], point) and np.array_equal(r.boxes[2], line)
    assert fpp.nms(obb, scores, threshold=0.3).keep.tolist() == [0, 1, 2, 4]


def test_obb_semantics_default():
    obb = np.stack([rect(50, 50, 100, 20, 30), rect(52, 50, 100, 20, 30), rect(150, 50, 40, 20, 0)])
    s = np.array([0.9, 0.8, 0.7])
    assert np.array_equal(fpp.nms(obb, s).keep, fpp.nms(obb, s, semantics="supervision").keep)
    hbb = envelope(obb)
    assert np.array_equal(fpp.nms(hbb, s).keep, fpp.nms(hbb, s, semantics="sahi").keep)
    a, b = fpp.greedy_nmm(hbb, s), fpp.greedy_nmm(hbb, s, semantics="sahi")
    assert np.array_equal(a.boxes, b.boxes) and np.array_equal(a.scores, b.scores)


def test_obb_result_shapes():
    obb = np.stack([rect(50, 50, 100, 20, 30), rect(52, 50, 100, 20, 31), rect(150, 50, 40, 20, 0)])
    s = np.array([0.9, 0.8, 0.7])
    r = fpp.greedy_nmm(obb, s, metric="iou", threshold=0.5)
    assert r.boxes.shape == (2, 4, 2) and r.xyxy.shape == (2, 4)
    assert r.groups.indices.tolist() == [0, 1, 2]  # the first two merge
    assert np.array_equal(r.xyxy, envelope(r.boxes))
    n = fpp.nms(obb, s, threshold=0.5)
    assert n.xyxy.shape == (n.boxes.shape[0], 4)
    hbb = fpp.greedy_nmm(envelope(obb), s)
    assert hbb.xyxy is None and hbb.boxes.shape[1:] == (4,)


def test_obb_result_dtype_follows_input():
    obb = np.stack([rect(50, 50, 100, 20, 30), rect(52, 50, 100, 20, 31)]).astype(np.float32)
    r = fpp.greedy_nmm(obb, np.array([0.9, 0.8], np.float32), metric="iou", threshold=0.5)
    assert r.boxes.dtype == np.float32 and r.scores.dtype == np.float32 and r.xyxy.dtype == np.float32


def test_obb_empty():
    for dtype in (np.float32, np.float64):
        r = fpp.greedy_nmm(np.zeros((0, 4, 2), dtype), np.zeros(0, dtype))
        assert r.boxes.shape == (0, 4, 2) and r.xyxy.shape == (0, 4) and r.boxes.dtype == dtype
        assert fpp.nms(np.zeros((0, 4, 2), dtype), np.zeros(0, dtype)).keep.shape == (0,)


def test_obb_group_without_weight_area_keeps_the_input_score_dtype():
    corners = np.array([[[0, 0], [4, 0], [4, 4], [0, 4]]] * 2, np.float64)
    scores = np.array([19 / 21, 0.5])
    r = fpp.greedy_nmm(corners, scores, threshold=0.3, weight_boxes=np.full((2, 4), 5.0))
    assert r.scores.dtype == np.float64
    assert r.scores.tolist() == [19 / 21]
    assert fpp.greedy_nmm(corners, scores, threshold=0.3).scores.dtype == np.float32
