"""Mask NMS, NMM and soft-NMS against supervision 0.32.3 (distinct scores, so the tie rule never matters)."""

import types

import numpy as np
import pytest

import versions
import fastpipo as fpp

sv = pytest.importorskip("supervision")
from supervision import CompactMask, OverlapMetric  # noqa: E402
from sv_refs import ref  # noqa: E402

ian = types.SimpleNamespace(
    mask_non_max_suppression=ref("mask_non_max_suppression"),
    mask_non_max_merge=ref("mask_non_max_merge"),
    mask_soft_non_max_suppression=ref("mask_soft_non_max_suppression"),
)

METRICS = {"iou": OverlapMetric.IOU, "ios": OverlapMetric.IOS}


def blobs(n, h, w, seed, spread=0.25):
    """`n` masks of random rectangles and ellipses clustered so that many overlap."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((n, h, w), bool)
    centers = rng.uniform([h * 0.3, w * 0.3], [h * 0.7, w * 0.7], size=(max(1, n // 8), 2))
    for i in range(n):
        cy, cx = centers[rng.integers(len(centers))] + rng.normal(0, h * spread * 0.4, 2)
        ry, rx = rng.uniform(3, h * 0.3), rng.uniform(3, w * 0.3)
        if rng.random() < 0.5:
            m[i] = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        else:
            m[i] = (abs(yy - cy) <= ry) & (abs(xx - cx) <= rx)
        if rng.random() < 0.1:
            m[i] = False
        m[i] &= rng.random((h, w)) > 0.05
    return m


def inputs(masks, seed, with_classes=True):
    n = len(masks)
    rng = np.random.default_rng(seed + 1)
    ys, xs = [], []
    boxes = np.zeros((n, 4), np.float32)
    for i, m in enumerate(masks):
        if m.any():
            r, c = np.where(m)
            boxes[i] = [c.min(), r.min(), c.max(), r.max()]
        else:
            boxes[i] = [0, 0, 1, 1]
    boxes += rng.uniform(-2, 2, boxes.shape).astype(np.float32) * 0  # tight boxes, as supervision derives them
    scores = (rng.permutation(n) + 1).astype(np.float32) / (n + 1)  # distinct
    classes = rng.integers(0, 3, n) if with_classes else None
    return boxes, scores, classes


def predictions(boxes, scores, classes, agnostic):
    cols = [boxes, scores.reshape(-1, 1)]
    if classes is not None and not agnostic:
        cols.append(np.asarray(classes).reshape(-1, 1))
    return np.hstack(cols)


CASES = [(n, seed) for n, seed in [(5, 0), (30, 1), (80, 2), (200, 3)]]


@pytest.mark.parametrize("n,seed", CASES)
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("thr", [0.2, 0.5])
def test_nms_matches_supervision(n, seed, metric, agnostic, thr):
    m = blobs(n, 64, 64, seed)
    b, s, c = inputs(m, seed)
    want = np.flatnonzero(
        ian.mask_non_max_suppression(predictions(b, s, c, agnostic), m, thr, overlap_metric=METRICS[metric])
    )
    got = np.sort(fpp.nms(b, s, c, masks=m, threshold=thr, metric=metric, class_agnostic=agnostic).keep)
    assert np.array_equal(got, want)
    gc = np.sort(fpp.nms(b, s, c, masks=fpp.CropMasks.from_dense(m), threshold=thr, metric=metric, class_agnostic=agnostic).keep)
    assert np.array_equal(gc, want)
    # through Detections, dense and CompactMask
    det = sv.Detections(xyxy=b, mask=m, confidence=s, class_id=c)
    assert np.array_equal(det.with_nms(thr, agnostic, METRICS[metric]).confidence, s[want])


@pytest.mark.parametrize("n,seed", CASES)
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("thr", [0.1, 0.4])
@pytest.mark.parametrize("compact", [False, True])
def test_greedy_nmm_matches_supervision(n, seed, metric, agnostic, thr, compact):
    m = blobs(n, 64, 64, seed)
    b, s, c = inputs(m, seed)
    pred = predictions(b, s, c, agnostic)
    groups = ian.mask_non_max_merge(pred, m, thr, overlap_metric=METRICS[metric])
    mask_in = CompactMask.from_dense(m, b, (64, 64)) if compact else m
    # CompactMask.from_dense crops to the (truncated, inclusive) boxes, so compare on its own dense view
    dense = np.asarray(mask_in) if compact else m
    det = sv.Detections(xyxy=b, mask=mask_in, confidence=s, class_id=c)
    want = det.with_nmm(thr, agnostic, METRICS[metric])
    got_in = fpp.CropMasks.from_dense(dense) if compact else m
    r = fpp.greedy_nmm(b, s, c, masks=got_in, threshold=thr, metric=metric, class_agnostic=agnostic)
    want_groups = ian.mask_non_max_merge(predictions(b, s, c, agnostic), dense, thr, overlap_metric=METRICS[metric])
    got_groups = [r.groups.indices[r.groups.indptr[i] : r.groups.indptr[i + 1]].tolist() for i in range(len(r.keep))]
    assert got_groups == want_groups
    assert np.array_equal(r.boxes, want.xyxy) and r.boxes.dtype == want.xyxy.dtype
    assert np.array_equal(r.scores, want.confidence) and r.scores.dtype == want.confidence.dtype
    if c is not None:
        assert np.array_equal(r.class_ids, want.class_id)
    wm = np.asarray(want.mask)
    gm = r.masks.to_dense() if compact else r.masks
    if compact:
        # supervision keeps CompactMask crops; compare the pixels each result holds
        assert np.array_equal(gm, wm)
    else:
        assert np.array_equal(gm, wm)


@pytest.mark.parametrize("n,seed", CASES)
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
def test_soft_nms_matches_supervision(n, seed, metric, agnostic):
    m = blobs(n, 64, 64, seed)
    b, s, c = inputs(m, seed)
    want = ian.mask_soft_non_max_suppression(predictions(b, s, c, agnostic), m, 0.5, overlap_metric=METRICS[metric])
    r = fpp.soft_nms(b, s, c, masks=m, sigma=0.5, metric=metric, class_agnostic=agnostic, semantics=versions.sv_soft_semantics())
    assert r.scores.dtype == want.dtype
    assert np.array_equal(r.scores, want)
    assert np.array_equal(r.masks, m)


def test_five_and_six_columns_without_classes():
    m = blobs(40, 64, 64, 9)
    b, s, _ = inputs(m, 9, with_classes=False)
    pred5 = predictions(b, s, None, False)
    assert pred5.shape[1] == 5
    want = np.flatnonzero(ian.mask_non_max_suppression(pred5, m, 0.3))
    assert np.array_equal(np.sort(fpp.nms(b, s, masks=m, threshold=0.3, metric="iou").keep), want)


# The pixel-count type switches to float64 above 2**24 pixels: exactly 2**24 stays float32.
@pytest.mark.parametrize("side", [4096, 4099, 4100])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_count_type_boundary(side, metric):
    h = w = side
    m = np.zeros((4, h, w), bool)
    m[0] = True
    m[1] = True
    m[1, :, -1] = False
    m[2, : h // 2] = True
    m[3, 5:, 7:] = True
    b = np.array([[0, 0, w, h]] * 4, np.float32)
    s = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
    pred = predictions(b, s, None, True)
    mt = METRICS[metric]
    for thr in (0.3, 0.9999999):
        want = np.flatnonzero(ian.mask_non_max_suppression(pred, m, thr, overlap_metric=mt))
        assert np.array_equal(np.sort(fpp.nms(b, s, masks=m, threshold=thr, metric=metric).keep), want)
        wg = ian.mask_non_max_merge(pred, m, thr, overlap_metric=mt)
        r = fpp.greedy_nmm(b, s, masks=m, threshold=thr, metric=metric)
        assert r.keep.tolist() == [g[0] for g in wg]
    want = ian.mask_soft_non_max_suppression(pred, m, 0.5, overlap_metric=mt)
    got = fpp.soft_nms(b, s, masks=m, sigma=0.5, metric=metric, semantics=versions.sv_soft_semantics()).scores
    if versions.sv_033():
        assert np.array_equal(got, want)
    else:
        # supervision 0.32.3 rounds the float32 sum `a + b` of the two areas above 2**24 before it subtracts the
        # intersection; FastPiPo follows 0.33's exact union (docs/semantics.md), which moves a score by 1 float32 ulp.
        assert np.allclose(got, want, rtol=1e-6, atol=0)
