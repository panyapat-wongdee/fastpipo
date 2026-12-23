import numpy as np
import pytest

import fastpipo as fpp
from bilinear_reference import resize


def ref_expand(box, scale):
    f = type(box[0])
    x1, y1, x2, y2 = box
    w_half = (x2 - x1) * f(0.5)
    h_half = (y2 - y1) * f(0.5)
    xc = (x2 + x1) * f(0.5)
    yc = (y2 + y1) * f(0.5)
    w_half = w_half * f(scale)
    h_half = h_half * f(scale)
    return [int(v) for v in (xc - w_half, yc - h_half, xc + w_half, yc + h_half)]


def reference(masks, boxes, shape, thr):
    n, M, _ = masks.shape
    H, W = shape
    scale = float(M + 2) / M
    padded = np.pad(masks, ((0, 0), (1, 1), (1, 1))).astype(np.float32)
    out = np.zeros((n, H, W), bool)
    for i in range(n):
        x1, y1, x2, y2 = ref_expand(list(boxes[i]), scale)
        w, h = max(x2 - x1 + 1, 1), max(y2 - y1 + 1, 1)
        m = resize(padded[i : i + 1], h, w)[0]
        xa, xb = max(x1, 0), min(x2 + 1, W)
        ya, yb = max(y1, 0), min(y2 + 1, H)
        if xb > xa and yb > ya:
            out[i, ya:yb, xa:xb] = m[ya - y1 : yb - y1, xa - x1 : xb - x1] > np.float32(thr)
    return out


def rand_boxes(n, H, W, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, W - 30, n)
    y1 = rng.uniform(0, H - 30, n)
    return np.stack([x1, y1, x1 + rng.uniform(5, 200, n), y1 + rng.uniform(5, 150, n)], 1).astype(np.float32)


def test_matches_reference():
    rng = np.random.default_rng(1)
    masks = rng.random((50, 28, 28)).astype(np.float32)
    boxes = rand_boxes(50, 480, 640)
    got = fpp.paste_masks(masks, boxes, (480, 640), threshold=0.5)
    assert got.dtype == np.bool_ and got.shape == (50, 480, 640)
    assert np.array_equal(got, reference(masks, boxes, (480, 640), 0.5))
    got4 = fpp.paste_masks(masks[:, None], boxes, (480, 640), threshold=0.5)
    assert np.array_equal(got4, got)


def test_boxes_outside_image():
    rng = np.random.default_rng(2)
    H, W = 100, 120
    boxes = np.array(
        [[-30, 10, 40, 60], [90, 10, 160, 60], [10, -25, 60, 30], [10, 70, 60, 140],
         [-40, -40, -10, -10], [W + 5, 5, W + 60, 40], [-20, -20, W + 20, H + 20]],
        np.float32,
    )
    masks = rng.random((len(boxes), 28, 28)).astype(np.float32)
    got = fpp.paste_masks(masks, boxes, (H, W), threshold=0.5)
    assert np.array_equal(got, reference(masks, boxes, (H, W), 0.5))
    assert not got[4].any() and not got[5].any()
    assert got[0].any() and got[1].any() and got[2].any() and got[3].any()


def test_tiny_box():
    masks = np.random.default_rng(3).random((3, 28, 28)).astype(np.float32)
    boxes = np.array([[10, 10, 10.3, 10.4], [20, 20, 20, 20], [30, 30, 29, 29]], np.float32)
    got = fpp.paste_masks(masks, boxes, (64, 64), threshold=0.3)
    assert np.array_equal(got, reference(masks, boxes, (64, 64), 0.3))


def test_crop_equals_dense():
    masks = np.random.default_rng(4).random((6, 28, 28)).astype(np.float32)
    boxes = rand_boxes(6, 200, 300, seed=5)
    dense = fpp.paste_masks(masks, boxes, (200, 300), threshold=0.5)
    crop = fpp.paste_masks(masks, boxes, (200, 300), threshold=0.5, output="crop")
    want = fpp.CropMasks.from_dense(dense)
    for a in ("data", "indptr", "offsets", "shapes"):
        assert np.array_equal(getattr(crop, a), getattr(want, a))


def test_empty_n():
    o = fpp.paste_masks(np.zeros((0, 28, 28), np.float32), np.zeros((0, 4), np.float32), (10, 12), threshold=0.5)
    assert o.shape == (0, 10, 12)
    c = fpp.paste_masks(np.zeros((0, 1, 28, 28), np.float32), np.zeros((0, 4), np.float32), (10, 12), threshold=0.5, output="crop")
    assert len(c) == 0 and c.image_shape == (10, 12)


def test_validation():
    m = np.zeros((2, 28, 28), np.float32)
    b = np.array([[1, 1, 9, 9]] * 2, np.float32)
    with pytest.raises(TypeError):
        fpp.paste_masks(m, b, (20, 20))  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        fpp.paste_masks(np.zeros((2, 28, 20), np.float32), b, (20, 20), threshold=0.5)
    with pytest.raises(ValueError):
        fpp.paste_masks(np.zeros((2, 2, 28, 28), np.float32), b, (20, 20), threshold=0.5)
    bad = m.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fpp.paste_masks(bad, b, (20, 20), threshold=0.5)
    bb = b.copy()
    bb[0, 0] = np.inf
    with pytest.raises(ValueError):
        fpp.paste_masks(m, bb, (20, 20), threshold=0.5)
    for shape in ((0, 5), (5,), (5, 5, 5), (-1, 5), (5.0, 5), (True, 5)):
        with pytest.raises(ValueError):
            fpp.paste_masks(m, b, shape, threshold=0.5)
    with pytest.raises(ValueError):
        fpp.paste_masks(m, b[:1], (20, 20), threshold=0.5)
    with pytest.raises(ValueError):
        fpp.paste_masks(m, b, (20, 20), threshold=float("nan"))
    with pytest.raises(ValueError):
        fpp.paste_masks(m, np.array([[0, 0, 1e12, 5]] * 2, np.float32), (20, 20), threshold=0.5)


def test_image_shape_from_the_meta_of_one_image():
    meta = fpp.ImageMeta((30, 40), (30, 40), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (30, 40))
    masks, boxes = np.ones((1, 4, 4), np.float32), np.array([[2, 3, 12, 13]], np.float32)
    want = fpp.paste_masks(masks, boxes, (30, 40), threshold=0.5)
    for shape in (meta, fpp.BatchMeta([meta])):
        assert np.array_equal(fpp.paste_masks(masks, boxes, shape, threshold=0.5), want)
    with pytest.raises(ValueError, match="batch of 2"):
        fpp.paste_masks(masks, boxes, fpp.BatchMeta([meta, meta]), threshold=0.5)
