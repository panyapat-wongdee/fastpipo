"""Mask overlap precision at the H * W = 2**24 boundary against supervision 0.32.3.

FastPiPo counts pixels in float32 when H * W <= 2**24 and in float64 above (docs/semantics.md, v0.8). The pair below
has an IoU that the float32 quotient rounds above the threshold 0.3 while the exact value is not above it, so the
decision flips with the image size: the two sizes straddle the boundary and each must match supervision."""

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import supervision as fsv

sv = pytest.importorskip("supervision")
from supervision.detection.utils.iou_and_nms import OverlapMetric  # noqa: E402

AREA, INTER, THRESHOLD = 8_000_005, 3_692_310, 0.3  # IoU 3692310 / 12307700: float32 0.3000000119, float64 0.3


def detections(h, w):
    flat = np.zeros((2, h * w), dtype=bool)
    flat[0, :AREA] = True
    flat[1, AREA - INTER : 2 * AREA - INTER] = True
    masks = flat.reshape(2, h, w)
    boxes = np.empty((2, 4), dtype=np.float64)
    for k in range(2):
        ys = np.flatnonzero(masks[k].any(axis=1))
        xs = np.flatnonzero(masks[k].any(axis=0))
        boxes[k] = [xs[0], ys[0], xs[-1] + 1, ys[-1] + 1]
    return sv.Detections(
        xyxy=boxes, mask=masks, confidence=np.array([0.9, 0.8]), class_id=np.zeros(2, dtype=np.int64)
    )


def same(a, b):
    return len(a) == len(b) and np.array_equal(a.xyxy, b.xyxy) and np.array_equal(a.mask, b.mask)


@pytest.mark.parametrize("shape", [(4096, 4096), (4096, 4097)], ids=["2**24", "2**24+4096"])
def test_nms_matches_supervision(shape):
    det = detections(*shape)
    om = OverlapMetric.from_value("IOU")
    assert same(fsv.with_nms(det, THRESHOLD, False, "IOU"), det.with_nms(THRESHOLD, False, om))


@pytest.mark.parametrize("shape", [(4096, 4096), (4096, 4097)], ids=["2**24", "2**24+4096"])
def test_nmm_matches_supervision(shape):
    det = detections(*shape)
    om = OverlapMetric.from_value("IOU")
    assert same(fsv.with_nmm(det, THRESHOLD, False, "IOU"), det.with_nmm(THRESHOLD, False, om))


def test_the_two_sizes_decide_differently():
    """The pair is chosen so that the precision switch changes the outcome (this is what the boundary protects)."""
    kept = [len(fsv.with_nms(detections(*shape), THRESHOLD, False, "IOU")) for shape in [(4096, 4096), (4096, 4097)]]
    assert kept == [1, 2]
