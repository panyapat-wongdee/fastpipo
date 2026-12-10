import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.harness import synthetic  # noqa: E402

import versions
import fastpipo as fpp  # noqa: E402

IMAGE_WH = (4000.0, 3000.0)


def _dataset(name, n):
    arr = getattr(synthetic, name)(n)
    return arr


@pytest.mark.parametrize("dataset", ["clustered", "dense_cluster", "seam"])
@pytest.mark.parametrize("n", [1000, 5000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
def test_soft_nms_sv_golden(dataset, n, dtype, metric, agnostic):
    sv = pytest.importorskip("supervision")
    from sv_refs import ref
    from supervision import OverlapMetric

    box_soft_non_max_suppression = ref("box_soft_non_max_suppression")

    arr = synthetic.distinct_scores(_dataset(dataset, n)).astype(dtype)
    columns = 5 if agnostic else 6
    expected = box_soft_non_max_suppression(
        arr[:, :columns], sigma=0.5, overlap_metric=OverlapMetric.IOU if metric == "iou" else OverlapMetric.IOS
    )
    got = fpp.soft_nms(
        arr[:, :4],
        arr[:, 4],
        None if agnostic else arr[:, 5],
        sigma=0.5,
        metric=metric,
        class_agnostic=agnostic,
        semantics=versions.sv_soft_semantics(),
    )
    assert got.scores.dtype == expected.dtype
    assert np.array_equal(got.scores, expected)
    del sv


@pytest.mark.parametrize("dataset", ["clustered", "dense_cluster"])
@pytest.mark.parametrize("n", [500, 3000])
@pytest.mark.parametrize("box_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("score_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["linear", "gaussian"])
def test_soft_nms_eb_golden(dataset, n, box_dtype, score_dtype, method):
    pytest.importorskip("ensemble_boxes")
    from ensemble_boxes.ensemble_boxes_nms import cpu_soft_nms_float

    arr = _dataset(dataset, n)
    boxes = (arr[:, :4] / np.array([IMAGE_WH[0], IMAGE_WH[1]] * 2, dtype=np.float32)).astype(box_dtype)
    scores = arr[:, 4].astype(score_dtype)
    labels = arr[:, 5].astype(np.int64)
    nt, sigma, thresh = 0.3, 0.5, 0.001

    expected_keep, expected_scores = [], []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        keep, kept = cpu_soft_nms_float(
            boxes[idx].copy(), scores[idx].copy(), Nt=nt, sigma=sigma, thresh=thresh, method=1 if method == "linear" else 2
        )
        expected_keep.append(idx[keep])
        expected_scores.append(kept)
    expected_keep = np.concatenate(expected_keep)
    expected_scores = np.concatenate(expected_scores)
    by_index = np.argsort(expected_keep)  # fpp.soft_nms lists `keep` in ascending input order
    expected_keep, expected_scores = expected_keep[by_index], expected_scores[by_index]

    got = fpp.soft_nms(
        boxes, scores, labels, sigma=sigma, decay=method, **({"threshold": nt} if method == "linear" else {}), score_threshold=thresh,
        semantics="ensemble_boxes",
    )
    assert np.array_equal(got.keep, expected_keep)
    assert got.scores.dtype == expected_scores.dtype
    assert np.array_equal(got.scores[got.keep], expected_scores)


@pytest.mark.parametrize("method", ["linear", "gaussian"])
@pytest.mark.parametrize("score_dtype", [np.float32, np.float64])
def test_soft_nms_eb_ties(method, score_dtype):
    pytest.importorskip("ensemble_boxes")
    from ensemble_boxes.ensemble_boxes_nms import cpu_soft_nms_float

    arr = _dataset("dense_cluster", 800)
    boxes = (arr[:, :4] / np.array([IMAGE_WH[0], IMAGE_WH[1]] * 2, dtype=np.float32)).astype(np.float64)
    scores = (np.round(arr[:, 4] * 6) / 6).astype(score_dtype)  # many equal scores
    assert len(np.unique(scores)) < 10
    keep, kept = cpu_soft_nms_float(
        boxes.copy(), scores.copy(), Nt=0.2, sigma=0.5, thresh=-1.0, method=1 if method == "linear" else 2
    )
    got = fpp.soft_nms(
        boxes, scores, sigma=0.5, decay=method, **({"threshold": 0.2} if method == "linear" else {}), score_threshold=-1.0,
        class_agnostic=True, semantics="ensemble_boxes",
    )
    by_index = np.argsort(keep)  # fpp.soft_nms lists `keep` in ascending input order, the reference by class bucket
    assert np.array_equal(got.keep, keep[by_index])
    assert np.array_equal(got.scores[got.keep], kept[by_index])
