"""The OBB overlap metric must equal supervision 0.32.3's `oriented_box_iou_batch` bit for bit."""

import numpy as np
import pytest

sv = pytest.importorskip("supervision")

from supervision.detection.utils.iou_and_nms import (  # noqa: E402
    OverlapMetric,
    oriented_box_iou_batch,
)

from benchmarks.datasets import synthetic  # noqa: E402
from fastpipo import _core  # noqa: E402

METRICS = {0: OverlapMetric.IOU, 1: OverlapMetric.IOS}
FN = {np.float32: "_obb_metric_f32", np.float64: "_obb_metric_f64"}


def _pairs(dtype, shift, seed):
    corners, _, _ = synthetic.obb_clustered(300, seed=seed)
    corners = (corners + shift).astype(dtype)
    # Pairs of nearby boxes: sort by the first corner so that neighbours overlap often.
    order = np.lexsort((corners[:, 0, 1], corners[:, 0, 0]))
    corners = corners[order]
    idx = np.arange(len(corners))
    a = np.concatenate([corners[idx[:-1]], corners[idx[:-2]], corners[idx[:-3]]])
    b = np.concatenate([corners[idx[1:]], corners[idx[2:]], corners[idx[3:]]])
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shift", [0.0, 1000.5, 2.0**20])
@pytest.mark.parametrize("metric", [0, 1])
def test_metric_matches_supervision(dtype, shift, metric):
    a, b = _pairs(dtype, shift, seed=1)
    got = getattr(_core, FN[dtype])(a, b, metric)
    assert got.dtype == np.float64 and got.shape == (len(a),)
    positive = 0
    for p in range(len(a)):
        # Single-row arrays that are different objects: no self-comparison shortcut, a is the subject.
        ref = oriented_box_iou_batch(a[p : p + 1], b[p : p + 1].copy(), METRICS[metric])[0, 0]
        assert got[p] == ref, (p, got[p], ref)
        positive += ref > 0
    assert positive > 30  # the pairs exercise the clipping, not only the envelope gate


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", [0, 1])
def test_self_comparison_order(dtype, metric):
    a, _ = _pairs(dtype, 0.0, seed=2)
    x = np.ascontiguousarray(a[:120])
    mat = oriented_box_iou_batch(x, x, METRICS[metric])  # same object: upper triangle, mirrored
    rows, cols = np.nonzero(mat)
    keep = rows < cols
    rows, cols = rows[keep], cols[keep]
    assert len(rows) > 20
    got = getattr(_core, FN[dtype])(x[rows], x[cols], metric)
    assert np.array_equal(got, mat[rows, cols])
