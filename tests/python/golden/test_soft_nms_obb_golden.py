"""Oriented soft-NMS (`fpp.soft_nms` on corners) against supervision 0.32.3, bit for bit."""

import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.harness import synthetic  # noqa: E402

import versions
import fastpipo as fpp  # noqa: E402


def _dataset(n, dtype, seed=0):
    corners, scores, classes = synthetic.obb_clustered(n, seed=seed)
    rng = np.random.default_rng(seed)
    levels = np.round(np.linspace(0.05, 0.999, n) * 65536.0) / 65536.0  # distinct also in float32
    scores = levels[rng.permutation(n)]
    return corners.astype(dtype), scores.astype(dtype), classes


def _predictions(corners, scores, classes, agnostic):
    xyxy = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)
    columns = [xyxy, scores[:, None]] + ([] if agnostic else [classes[:, None].astype(scores.dtype)])
    return np.hstack(columns)


@pytest.mark.parametrize("n", [50, 500, 3000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("sigma", [0.1, 0.5, 2.0])
def test_obb_soft_nms_matches_supervision(n, dtype, metric, agnostic, sigma):
    pytest.importorskip("supervision")
    from sv_refs import ref
    from supervision import OverlapMetric

    oriented_box_soft_non_max_suppression = ref("oriented_box_soft_non_max_suppression")

    corners, scores, classes = _dataset(n, dtype)
    expected = oriented_box_soft_non_max_suppression(
        _predictions(corners, scores, classes, agnostic),
        corners,
        sigma=sigma,
        overlap_metric=OverlapMetric.IOU if metric == "iou" else OverlapMetric.IOS,
    )
    got = fpp.soft_nms(
        corners, scores, None if agnostic else classes, sigma=sigma, metric=metric, class_agnostic=agnostic,
        semantics=versions.sv_soft_semantics(),
    )
    assert got.scores.dtype == expected.dtype == np.float64
    assert np.array_equal(got.scores, expected)
    assert np.array_equal(got.keep, np.arange(n))


def test_obb_soft_nms_score_threshold_keeps_a_subset():
    corners, scores, classes = _dataset(500, np.float64)
    full = fpp.soft_nms(corners, scores, classes)
    cut = fpp.soft_nms(corners, scores, classes, score_threshold=0.3)
    assert np.array_equal(cut.scores, full.scores)
    assert np.array_equal(cut.keep, np.flatnonzero(full.scores > 0.3))


def test_obb_soft_nms_empty_input():
    got = fpp.soft_nms(np.zeros((0, 4, 2)), np.zeros(0), np.zeros(0, dtype=np.int64))
    assert got.scores.shape == (0,) and got.scores.dtype == np.float64 and got.keep.shape == (0,)
