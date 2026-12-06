import logging
import math

import numpy as np
import pytest

import fastpipo as fpp
from bilinear_reference import resize
from fastpipo import _decode


def meta(orig, resized, out, pad):
    return fpp.ImageMeta(orig, resized, (resized[1] / orig[1], resized[0] / orig[0]), (0, 0), pad, (0, 0), out)


def reference(protos, coef, boxes, m):
    p, mh, mw = protos.shape
    oh, ow = m.output_shape
    s = oh // mh
    pad_h, pad_w = m.pad[1] + m.pad[3], m.pad[0] + m.pad[2]
    pad = pad_h | pad_w
    gd = math.gcd(s, pad | pad // 2)
    f = s // gd
    logits = (coef.astype(np.float32) @ protos.astype(np.float32).reshape(p, -1)).reshape(-1, mh, mw)
    if f > 1:
        logits = resize(logits, mh * f, mw * f)
    top, left = m.pad[1] // gd, m.pad[0] // gd
    h, w = m.resized_shape[0] // gd, m.resized_shape[1] // gd
    logits = np.ascontiguousarray(logits[:, top : top + h, left : left + w])
    mask = resize(logits, *m.orig_shape) > 0
    H, W = m.orig_shape
    cols = np.arange(W, dtype=boxes.dtype)[None, None, :]
    rows = np.arange(H, dtype=boxes.dtype)[None, :, None]
    x1, y1, x2, y2 = (boxes[:, i][:, None, None] for i in range(4))
    return mask & (cols >= x1) & (cols < x2) & (rows >= y1) & (rows < y2)


def case(orig, resized, pad, mh=160, mw=160, s=4, n=5, seed=0, boxes=None):
    rng = np.random.default_rng(seed)
    m = meta(orig, resized, (mh * s, mw * s), pad)
    protos = rng.normal(size=(8, mh, mw)).astype(np.float32)
    coef = rng.normal(size=(n, 8)).astype(np.float32)
    if boxes is None:
        H, W = orig
        x1 = rng.uniform(0, W * 0.5, n)
        y1 = rng.uniform(0, H * 0.5, n)
        boxes = np.stack([x1, y1, x1 + rng.uniform(20, W * 0.5, n), y1 + rng.uniform(20, H * 0.5, n)], 1)
    return protos, coef, np.asarray(boxes, np.float32), m


def check(protos, coef, boxes, m):
    got = fpp.masks_from_prototypes(protos, coef, boxes, m)
    assert got.dtype == np.bool_ and got.shape == (len(coef), *m.orig_shape)
    assert np.array_equal(got, reference(protos, coef, boxes, m))
    return got


def test_matches_reference_letterbox_centered():
    check(*case((480, 640), (480, 640), (0, 80, 0, 80)))


def test_matches_reference_not_centered():
    check(*case((470, 640), (470, 640), (0, 86, 0, 84)))


def test_matches_reference_stretch_resize():
    check(*case((333, 517), (640, 640), (0, 0, 0, 0)))


def test_upsample_factor():
    assert _decode._proto_plan(meta((1, 1), (640, 640), (640, 640), (0, 0, 0, 0)), 160, 160)[1:] == (1, 4)
    assert _decode._proto_plan(meta((1, 1), (636, 640), (640, 640), (0, 2, 0, 2)), 160, 160)[1:] == (2, 2)
    assert _decode._proto_plan(meta((1, 1), (638, 640), (640, 640), (0, 1, 0, 1)), 160, 160)[1:] == (4, 1)
    assert _decode._proto_plan(meta((1, 1), (480, 640), (640, 640), (0, 80, 0, 80)), 80, 80)[1:] == (1, 8)
    for pads, resized in (((0, 2, 0, 2), (636, 640)), ((0, 1, 0, 1), (638, 640))):
        check(*case((300, 400), resized, pads))
    check(*case((480, 640), (480, 640), (0, 80, 0, 80), mh=80, mw=80, s=8))
    check(*case((300, 400), (630, 640), (0, 5, 0, 5), mh=80, mw=80, s=8))


def test_box_outside_image():
    H, W = 200, 300
    boxes = [[-50, -50, 10, 10], [W - 5, H - 5, W + 40, H + 40], [-80, -80, -20, -20], [W + 5, 0, W + 50, 50]]
    protos, coef, boxes, m = case((H, W), (200, 300), (0, 0, 0, 0), mh=50, mw=75, n=4, boxes=boxes)
    m = meta((H, W), (160, 240), (200, 300), (30, 20, 30, 20))
    got = fpp.masks_from_prototypes(protos, coef, boxes, m)
    assert np.array_equal(got, reference(protos, coef, boxes, m))
    assert not got[2].any() and not got[3].any()
    assert not got[0, 10:].any() and not got[0, :, 10:].any()


def test_crop_equals_dense():
    protos, coef, boxes, m = case((480, 640), (480, 640), (0, 80, 0, 80), n=7)
    dense = fpp.masks_from_prototypes(protos, coef, boxes, m)
    crop = fpp.masks_from_prototypes(protos, coef, boxes, m, output="crop")
    assert isinstance(crop, fpp.CropMasks)
    want = fpp.CropMasks.from_dense(dense)
    for a in ("data", "indptr", "offsets", "shapes"):
        assert np.array_equal(getattr(crop, a), getattr(want, a))
    # Pixels are only inside the boxes.
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        assert crop.offsets[i][0] >= math.floor(x1) and crop.offsets[i][1] >= math.floor(y1)


def test_empty_n():
    protos, _, _, m = case((480, 640), (480, 640), (0, 80, 0, 80))
    out = fpp.masks_from_prototypes(protos, np.zeros((0, 8), np.float32), np.zeros((0, 4), np.float32), m)
    assert out.shape == (0, 480, 640)
    c = fpp.masks_from_prototypes(protos, np.zeros((0, 8), np.float32), np.zeros((0, 4), np.float32), m, output="crop")
    assert len(c) == 0


def test_validation(caplog):
    protos, coef, boxes, m = case((480, 640), (480, 640), (0, 80, 0, 80))
    f = fpp.masks_from_prototypes
    with pytest.raises(ValueError):  # stride not an integer
        f(protos[:, :150], coef, boxes, meta((480, 640), (480, 640), (640, 640), (0, 80, 0, 80)))
    with pytest.raises(ValueError):  # unequal strides
        f(protos[:, :, :80], coef, boxes, m)
    with pytest.raises(ValueError):
        f(protos, coef[:, :3], boxes, m)
    with pytest.raises(ValueError):
        f(protos, coef, boxes[:, :3], m)
    bad = coef.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        f(protos, bad, boxes, m)
    badb = boxes.copy()
    badb[0, 0] = np.inf
    with pytest.raises(ValueError):
        f(protos, coef, badb, m)
    with pytest.raises(ValueError, match="ResizeCrop"):
        f(protos, coef, boxes, fpp.ImageMeta((480, 640), (480, 640), (1.0, 1.0), (4, 0), (0, 80, 0, 80), (0, 0), (640, 640)))
    with pytest.raises(ValueError):  # the padding cut is not whole at any resolution
        f(protos, coef, boxes, meta((480, 640), (480, 640), (640, 640), (0, 79, 0, 81)))
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        got = f(protos.astype(np.float16), coef, boxes, m)
    assert got.shape == (5, 480, 640)
    assert any("protos" in r for r in caplog.messages)
