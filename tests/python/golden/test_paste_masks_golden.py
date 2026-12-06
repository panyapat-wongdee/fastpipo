"""paste_masks against torchvision `paste_masks_in_image` (padding=1)."""

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo._decode import _expand_boxes

torch = pytest.importorskip("torch")
roi_heads = pytest.importorskip("torchvision.models.detection.roi_heads")
TOL = 1e-5


def _boxes(n, H, W, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-30, W - 20, n)
    y1 = rng.uniform(-30, H - 20, n)
    return np.stack([x1, y1, x1 + rng.uniform(1, 250, n), y1 + rng.uniform(1, 200, n)], 1).astype(np.float32)


def test_expanded_boxes_equal_expand_boxes():
    boxes = _boxes(10000, 480, 640, 0)
    want = roi_heads.expand_boxes(torch.from_numpy(boxes), float(28 + 2) / 28).to(torch.int64).numpy()
    assert np.array_equal(_expand_boxes(boxes, float(28 + 2) / 28), want)


def test_masks_match_torchvision():
    H, W = 480, 640
    rng = np.random.default_rng(1)
    masks = rng.random((300, 28, 28)).astype(np.float32)
    boxes = _boxes(300, H, W, 2)
    # torchvision raises on a box fully outside the image; keep the rows it can paste.
    inside = (boxes[:, 2] > 0) & (boxes[:, 3] > 0) & (boxes[:, 0] < W) & (boxes[:, 1] < H)
    masks, boxes = masks[inside], boxes[inside]
    ref_p = roi_heads.paste_masks_in_image(torch.from_numpy(masks)[:, None], torch.from_numpy(boxes), (H, W), padding=1)[:, 0].numpy()
    got = fpp.paste_masks(masks, boxes, (H, W), threshold=0.5)
    ambiguous = np.abs(ref_p - 0.5) < TOL
    diff = (got != (ref_p > 0.5)) & ~ambiguous
    print(f"ambiguous pixels: {int(ambiguous.sum())}")
    assert diff.sum() == 0
