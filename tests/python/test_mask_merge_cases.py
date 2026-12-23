import numpy as np
import pytest

import fastpipo as fpp


def strips(w, spans, h=1):
    m = np.zeros((len(spans), h, w), bool)
    for i, (a, b) in enumerate(spans):
        m[i, :, a:b] = True
    return m


def boxes_of(spans, y=(0, 1)):
    return np.array([[a, y[0], b, y[1]] for a, b in spans], np.float32)


def test_nms_mask_suppresses_by_mask_not_box():
    # identical boxes, disjoint masks: nothing is suppressed
    boxes = np.array([[0, 0, 30, 1]] * 2, np.float32)
    keep = fpp.nms(boxes, [0.9, 0.8], masks=strips(30, [(0, 10), (20, 30)]), semantics="supervision").keep
    assert keep.tolist() == [0, 1]
    # disjoint boxes, masks that spill out of their boxes and overlap: suppressed
    boxes = np.array([[0, 0, 5, 1], [25, 0, 30, 1]], np.float32)
    keep = fpp.nms(boxes, [0.9, 0.8], masks=strips(30, [(0, 30), (0, 30)])).keep
    assert keep.tolist() == [0]


def test_empty_masks_never_suppress_or_merge():
    spans = [(0, 0), (0, 10), (0, 10)]
    m = strips(20, spans)
    b = boxes_of([(0, 10)] * 3)
    keep = fpp.nms(b, [0.99, 0.9, 0.8], masks=m, threshold=0.0).keep
    assert keep.tolist() == [0, 1]  # the empty mask (best score) suppressed nothing; 2 duplicates 1
    r = fpp.greedy_nmm(b, [0.99, 0.9, 0.8], masks=m, threshold=0.0, metric="iou")
    assert r.keep.tolist() == [0, 1]
    assert r.groups.indices.tolist() == [0, 1, 2]
    d = r.masks
    assert not d[0].any() and d[1].sum() == 10


def test_threshold_operators():
    m = strips(10, [(0, 6), (2, 8)])  # inter 4, union 8: IoU exactly 0.5
    b = boxes_of([(0, 6), (2, 8)])
    assert fpp.nms(b, [0.9, 0.8], masks=m, threshold=0.5, metric="iou").keep.tolist() == [0, 1]
    assert fpp.nms(b, [0.9, 0.8], masks=m, threshold=0.4999, metric="iou").keep.tolist() == [0]
    assert len(fpp.greedy_nmm(b, [0.9, 0.8], masks=m, threshold=0.5, metric="iou").keep) == 1
    assert len(fpp.greedy_nmm(b, [0.9, 0.8], masks=m, threshold=0.51, metric="iou").keep) == 2


def test_greedy_nmm_merged_row():
    spans = [(0, 10), (4, 14), (8, 18), (40, 50)]
    m = strips(60, spans)
    b = np.array([[0, 0, 10, 2], [4, 1, 14, 3], [8, 0, 18, 4], [40, 0, 50, 5]], np.float32)
    s = np.array([0.9, 0.8, 0.6, 0.7], np.float32)
    c = np.array([3, 3, 3, 3])
    r = fpp.greedy_nmm(b, s, c, masks=m, threshold=0.3, metric="iou")
    # IoU(0,1) = 6/14 merges; the union [0,14) vs mask 2 [8,18): 6/18 >= 0.3 merges too (transitive)
    assert r.keep.tolist() == [0, 3]
    assert r.groups.indptr.tolist() == [0, 3, 4]
    assert r.groups.indices.tolist() == [0, 1, 2, 3]
    members = [0, 1, 2]
    areas = np.array([(b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]) for i in members], np.float64)
    conf = s[members].astype(np.float64)
    assert r.scores[0] == np.float32(np.dot(areas, conf) / areas.sum())
    assert r.boxes[0].tolist() == [0, 0, 18, 4]
    assert r.class_ids.tolist() == [3, 3]
    assert r.boxes[1].tolist() == b[3].tolist() and r.masks[1].sum() == 10
    assert r.masks[0].sum() == 18 and r.masks[0][0, :18].all()


def test_output_form_follows_input():
    spans = [(0, 10), (4, 14), (30, 40)]
    dense = strips(60, spans, h=3)
    b = boxes_of(spans, y=(0, 3))
    s = [0.9, 0.8, 0.7]
    rd = fpp.greedy_nmm(b, s, masks=dense, threshold=0.3, metric="iou")
    rc = fpp.greedy_nmm(b, s, masks=fpp.CropMasks.from_dense(dense), threshold=0.3, metric="iou")
    assert isinstance(rd.masks, np.ndarray) and rd.masks.dtype == np.bool_
    assert isinstance(rc.masks, fpp.CropMasks)
    assert np.array_equal(rc.masks.to_dense(), rd.masks)
    assert np.array_equal(rc.boxes, rd.boxes) and np.array_equal(rc.scores, rd.scores)
    nd = fpp.nms(b, s, masks=dense, threshold=0.3, metric="iou")
    nc = fpp.nms(b, s, masks=fpp.CropMasks.from_dense(dense), threshold=0.3, metric="iou")
    assert isinstance(nc.masks, fpp.CropMasks) and np.array_equal(nc.masks.to_dense(), nd.masks)
    assert np.array_equal(nd.masks, dense[nd.keep])


def test_semantics_sahi_with_masks_raises():
    m = strips(10, [(0, 5)])
    b = boxes_of([(0, 5)])
    for sem in ("sahi", "ensemble_boxes"):
        with pytest.raises(ValueError, match="FastGreedyNMMPostprocess"):
            fpp.greedy_nmm(b, [0.9], masks=m, semantics=sem)
        with pytest.raises(ValueError, match="FastGreedyNMMPostprocess"):
            fpp.nms(b, [0.9], masks=m, semantics=sem).keep
    with pytest.raises(ValueError):
        fpp.greedy_nmm(np.zeros((1, 4, 2), np.float32), [0.9], masks=m)


def test_nmm_has_no_masks():
    with pytest.raises(TypeError):
        fpp.nmm(boxes_of([(0, 5)]), [0.9], masks=strips(10, [(0, 5)]))  # type: ignore[call-arg]


def test_masks_length_mismatch_raises():
    b = boxes_of([(0, 5), (1, 6)])
    with pytest.raises(ValueError):
        fpp.nms(b, [0.9, 0.8], masks=strips(10, [(0, 5)])).keep
    with pytest.raises(ValueError):
        fpp.nms(b, [0.9, 0.8], masks=strips(10, [(0, 5), (1, 6)]).astype(np.uint8)).keep
    with pytest.raises(ValueError):
        fpp.soft_nms(b, [0.9, 0.8], masks=strips(10, [(0, 5)]))


def test_masks_none_unchanged():
    rng = np.random.default_rng(0)
    b = rng.uniform(0, 50, (30, 4)).astype(np.float32)
    b[:, 2:] += b[:, :2] + 5
    s = rng.random(30).astype(np.float32)
    a = fpp.greedy_nmm(b, s)
    z = fpp.greedy_nmm(b, s, masks=None)
    assert z.masks is None and np.array_equal(a.boxes, z.boxes) and np.array_equal(a.scores, z.scores)
    assert fpp.soft_nms(b, s).masks is None


def test_soft_nms_masks_keep_rows():
    spans = [(0, 10), (2, 12), (30, 40)]
    m = strips(50, spans)
    b = boxes_of(spans)
    r = fpp.soft_nms(b, [0.9, 0.8, 0.7], masks=m, score_threshold=0.5, metric="iou", sigma=0.5)
    assert r.keep.tolist() == [0, 2]
    assert np.array_equal(r.masks, m[r.keep])
    iou = np.float64(np.float32(8) / np.float32(12))  # float32 counts, float32 quotient
    assert r.scores[1] == 0.8 * np.exp(-(iou**2) / 0.5)
    rc = fpp.soft_nms(b, [0.9, 0.8, 0.7], masks=fpp.CropMasks.from_dense(m), score_threshold=0.5)
    assert isinstance(rc.masks, fpp.CropMasks) and np.array_equal(rc.masks.to_dense(), m[[0, 2]])


def test_group_without_box_area_keeps_the_input_score_dtype():
    m = strips(20, [(0, 8), (0, 8), (10, 18), (10, 18)])
    scores = np.array([19 / 21, 0.5, 0.75, 0.25])
    boxes = np.array([[5, 5, 5, 5], [5, 5, 5, 5], [0, 0, 2, 2], [0, 0, 2, 2]], np.float64)
    r = fpp.greedy_nmm(boxes, scores, masks=m, threshold=0.3)
    assert r.scores.dtype == np.float64
    assert r.scores.tolist() == [19 / 21, 0.5]
    r = fpp.greedy_nmm(boxes[2:], scores[2:], masks=m[2:], threshold=0.3)  # every group is weighted
    assert r.scores.dtype == np.float32
