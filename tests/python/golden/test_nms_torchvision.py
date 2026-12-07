"""Golden tests: FastPiPo NMS vs torchvision 0.26 `nms` / `batched_nms` (a different algorithm from SAHI's
phase 1 only at the threshold: torchvision suppresses when IoU > threshold, SAHI and FastPiPo when IoU >= threshold).
Pairs whose IoU lies within 1e-6 of the threshold are ambiguous and removed before the comparison."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tv_ops = pytest.importorskip("torchvision.ops")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import fastpipo as fpp  # noqa: E402
import sahi_reference as ref  # noqa: E402
from benchmarks.datasets import synthetic  # noqa: E402

DATASETS = ["uniform", "seam", "clustered"]
SIZES = [500, 2000, 5000]


def _data(name, n, seed=0):
    arr = getattr(synthetic, name)(n, seed=seed)
    return synthetic.distinct_scores(arr[:, :6], seed=seed)  # (x1, y1, x2, y2, score, class)


@pytest.mark.parametrize("threshold", [0.5, 0.7])
@pytest.mark.parametrize("agnostic", [True, False], ids=["agnostic", "class_aware"])
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("name", DATASETS)
def test_nms_matches_torchvision(name, n, agnostic, threshold, record_property):
    arr = _data(name, n)
    before = arr.shape[0]
    arr, dropped = ref.drop_ambiguous(arr, "iou", threshold, agnostic)
    record_property("ambiguous_dropped", dropped)
    print(f"{name} n={before} agnostic={agnostic} thr={threshold}: {dropped} ambiguous box(es) dropped")
    boxes, scores, classes = arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64)

    tb, ts = torch.from_numpy(boxes.copy()), torch.from_numpy(scores.copy())
    if agnostic:
        expected = tv_ops.nms(tb, ts, threshold)
    else:
        expected = tv_ops.batched_nms(tb, ts, torch.from_numpy(classes), threshold)
    got = fpp.nms(boxes, scores, None if agnostic else classes, threshold=threshold, metric="iou").keep
    assert sorted(got.tolist()) == sorted(expected.tolist())


def test_iou_equal_threshold_differs():
    """IoU exactly at the threshold: torchvision keeps both boxes, SAHI and FastPiPo suppress the second."""
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 5]], dtype=np.float32)  # IoU = 50 / 100 = 0.5 exactly
    scores = np.array([0.9, 0.8], dtype=np.float32)
    tv = tv_ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), 0.5)
    assert tv.tolist() == [0, 1]
    assert fpp.nms(boxes, scores, None, threshold=0.5, metric="iou").keep.tolist() == [0]
