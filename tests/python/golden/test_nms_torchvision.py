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


# ---- semantics="torchvision": the exact rule, in order, with no ambiguity removal (v0.13) ----

TV_SIZES = [500, 1000, 1001, 2000, 5000]  # 1,000 boxes is the last size of torchvision's coordinate trick


@pytest.mark.parametrize("threshold", [0.5, 0.7])
@pytest.mark.parametrize("agnostic", [True, False], ids=["agnostic", "class_aware"])
@pytest.mark.parametrize("n", TV_SIZES)
@pytest.mark.parametrize("name", DATASETS)
def test_torchvision_semantics_equals_torchvision_in_order(name, n, agnostic, threshold):
    arr = _data(name, n)
    boxes, scores, classes = arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64)
    tb, ts = torch.from_numpy(boxes.copy()), torch.from_numpy(scores.copy())
    if agnostic:
        expected = tv_ops.nms(tb, ts, threshold)
    else:
        expected = tv_ops.batched_nms(tb, ts, torch.from_numpy(classes), threshold)
    got = fpp.nms(boxes, scores, None if agnostic else classes, threshold=threshold, semantics="torchvision")
    assert got.keep.tolist() == expected.tolist()
    members = got.groups.indices[~got.groups.merged]
    assert not set(members.tolist()) & set(got.keep.tolist())


def test_torchvision_semantics_float64_equals_torchvision():
    arr = _data("clustered", 800).astype(np.float64)
    boxes, scores = arr[:, :4], arr[:, 4]
    expected = tv_ops.nms(torch.from_numpy(boxes.copy()), torch.from_numpy(scores.copy()), 0.5)
    assert fpp.nms(boxes, scores, threshold=0.5, semantics="torchvision").keep.tolist() == expected.tolist()


def test_tv_nms_inverted_boxes():
    """Unclamped areas: a doubly inverted box has a positive area in torchvision's IoU."""
    rng = np.random.default_rng(3)
    xy = rng.random((300, 2), dtype=np.float32) * 50
    wh = (rng.random((300, 2), dtype=np.float32) - 0.5) * 40  # half the boxes are inverted on an axis
    boxes = np.concatenate([xy, xy + wh], 1).astype(np.float32)
    scores = rng.permutation(300).astype(np.float32) / 300
    expected = tv_ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), 0.4)
    got = fpp.nms(boxes, scores, threshold=0.4, semantics="torchvision")
    assert got.keep.tolist() == expected.tolist()


def test_tv_nms_ties_follow_torchvision():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 5]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    assert fpp.nms(boxes, scores, threshold=0.5, semantics="torchvision").keep.tolist() == [0, 1]
    tied = np.tile(np.array([[0, 0, 10, 10]], np.float32), (6, 1))
    flat = np.full(6, 0.5, np.float32)
    expected = tv_ops.nms(torch.from_numpy(tied), torch.from_numpy(flat), 0.5)
    assert fpp.nms(tied, flat, threshold=0.5, semantics="torchvision").keep.tolist() == expected.tolist() == [0]
    # equal scores of distinct boxes: torchvision's stable order is the input order
    far = (np.arange(6, dtype=np.float32)[:, None] * 100 + np.array([[0, 0, 10, 10]], np.float32))
    assert (
        fpp.nms(far, flat, threshold=0.5, semantics="torchvision").keep.tolist()
        == tv_ops.nms(torch.from_numpy(far), torch.from_numpy(flat), 0.5).tolist()
    )


def test_tied_scores_above_1000_boxes_keep_the_same_set_in_another_order():
    """torchvision's per-class branch (above 1,000 boxes) re-sorts the keepers with an unstable sort: with tied scores the
    keep set is equal and the order is not reproducible (docs/semantics.md). Up to 1,000 boxes the order is exact."""
    rng = np.random.default_rng(1)
    for n, exact in ((800, True), (1500, False)):
        xy = rng.random((n, 2), dtype=np.float32) * 400
        boxes = np.concatenate([xy, xy + 40], 1).astype(np.float32)
        scores = (np.round(rng.random(n) * 6) / 6).astype(np.float32)  # 7 distinct values
        classes = rng.integers(0, 4, n)
        expected = tv_ops.batched_nms(torch.from_numpy(boxes), torch.from_numpy(scores), torch.from_numpy(classes), 0.5)
        got = fpp.nms(boxes, scores, classes, threshold=0.5, semantics="torchvision").keep
        assert sorted(got.tolist()) == sorted(expected.tolist())
        if exact:
            assert got.tolist() == expected.tolist()
