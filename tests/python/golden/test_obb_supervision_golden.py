"""OBB `nms` and `greedy_nmm` against supervision 0.32.3, compared bit for bit."""

import numpy as np
import pytest

sv = pytest.importorskip("supervision")

from supervision.detection.utils.iou_and_nms import (  # noqa: E402
    OverlapMetric,
    oriented_box_non_max_merge,
    oriented_box_non_max_suppression,
)

import fastpipo as fpp  # noqa: E402
from benchmarks.datasets import synthetic  # noqa: E402

METRIC = {"iou": OverlapMetric.IOU, "ios": OverlapMetric.IOS}
CASES = [
    (n, dtype, shift, thr, metric, agnostic)
    for n in (200, 1000)
    for dtype in (np.float32, np.float64)
    for shift in (0.0, 2.0**20)
    for thr in (0.0, 0.3, 0.5, 1.0)
    for metric in ("iou", "ios")
    for agnostic in (False, True)
    if not (n == 1000 and (shift or thr in (0.0, 1.0)))  # keep the matrix affordable
]


def make(n, dtype, shift, reverse=False):
    corners, _, classes = synthetic.obb_clustered(n, num_classes=3, seed=n)
    scores = (np.random.default_rng(n).permutation(n) + 1.0) / (n + 1.0)  # distinct
    corners = (corners + shift).astype(dtype)
    if reverse:
        corners = np.ascontiguousarray(corners[:, ::-1])
    env = np.stack(
        [corners[..., 0].min(-1), corners[..., 1].min(-1), corners[..., 0].max(-1), corners[..., 1].max(-1)], -1
    )
    return corners, env, scores.astype(dtype), classes


def predictions(env, scores, classes):
    return np.column_stack([env, scores, classes]).astype(np.float64)


def detections(corners, env, scores, classes):
    return sv.Detections(
        xyxy=env, confidence=scores, class_id=classes, data={"xyxyxyxy": corners}
    )


@pytest.mark.parametrize("n,dtype,shift,thr,metric,agnostic", CASES)
def test_obb_nms_matches_supervision(n, dtype, shift, thr, metric, agnostic):
    corners, env, scores, classes = make(n, dtype, shift)
    cls_col = np.zeros(n) if agnostic else classes
    ref = oriented_box_non_max_suppression(predictions(env, scores, cls_col), corners, thr, METRIC[metric])
    got = fpp.nms(corners, scores, classes, threshold=thr, metric=metric, class_agnostic=agnostic)
    assert np.array_equal(np.nonzero(ref)[0], got)
    # The Detections wrapper agrees as well.
    out = detections(corners, env, scores, classes).with_nms(
        threshold=thr, class_agnostic=agnostic, overlap_metric=METRIC[metric]
    )
    assert np.array_equal(out.data["xyxyxyxy"], corners[got])


def _groups_by_class(corners, env, scores, classes, thr, metric, agnostic):
    cls_col = np.zeros(len(scores)) if agnostic else classes
    return oriented_box_non_max_merge(predictions(env, scores, cls_col), corners, thr, METRIC[metric])


@pytest.mark.parametrize("n,dtype,shift,thr,metric,agnostic", CASES)
def test_obb_greedy_nmm_matches_supervision(n, dtype, shift, thr, metric, agnostic):
    corners, env, scores, classes = make(n, dtype, shift)
    ref_groups = _groups_by_class(corners, env, scores, classes, thr, metric, agnostic)
    ref = detections(corners, env, scores, classes).with_nmm(
        threshold=thr, class_agnostic=agnostic, overlap_metric=METRIC[metric]
    )
    got = fpp.greedy_nmm(
        corners, scores, classes, threshold=thr, metric=metric, class_agnostic=agnostic, xyxy=env
    )
    # Groups: keeper first, then members by descending score, in supervision's output order.
    mine = [[int(k), *got.groups.indices[got.groups.indptr[i] : got.groups.indptr[i + 1]].tolist()]
            for i, k in enumerate(got.keep)]
    assert mine == [list(map(int, g)) for g in ref_groups]
    assert np.array_equal(got.boxes, ref.data["xyxyxyxy"])
    assert got.boxes.dtype == ref.data["xyxyxyxy"].dtype
    assert np.array_equal(got.xyxy, ref.xyxy)
    assert np.array_equal(got.scores, ref.confidence)
    assert np.array_equal(got.class_ids, ref.class_id)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_obb_winding_matches_supervision(dtype, metric):
    corners, env, scores, classes = make(300, dtype, 0.0, reverse=True)
    ref = detections(corners, env, scores, classes).with_nmm(
        threshold=0.4, class_agnostic=False, overlap_metric=METRIC[metric]
    )
    got = fpp.greedy_nmm(corners, scores, classes, threshold=0.4, metric=metric, xyxy=env)
    assert np.array_equal(got.boxes, ref.data["xyxyxyxy"])
    assert np.array_equal(got.xyxy, ref.xyxy)
    assert np.array_equal(got.scores, ref.confidence)
    nms = oriented_box_non_max_suppression(predictions(env, scores, classes), corners, 0.4, METRIC[metric])
    assert np.array_equal(np.nonzero(nms)[0], fpp.nms(corners, scores, classes, threshold=0.4, metric=metric))


def test_obb_default_xyxy_is_the_corner_envelope():
    corners, env, scores, classes = make(200, np.float32, 0.0)
    a = fpp.greedy_nmm(corners, scores, classes, threshold=0.3, metric="iou")
    b = fpp.greedy_nmm(corners, scores, classes, threshold=0.3, metric="iou", xyxy=env)
    assert np.array_equal(a.boxes, b.boxes) and np.array_equal(a.scores, b.scores)
