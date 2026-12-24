"""`resize_masks(output="crop")` decodes one window per mask and returns the crops of the dense result."""

import time

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import fastpipo as fpp
from fastpipo import _core


def meta(orig, resized, out, pad=(0, 0, 0, 0), crop=(0, 0)):
    return fpp.ImageMeta(
        orig, resized, (resized[1] / orig[1], resized[0] / orig[0]), crop, pad, (0, 0), out
    )


def same_crops(a, b):
    assert a.image_shape == b.image_shape
    for f in ("data", "indptr", "offsets", "shapes"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert a.data.dtype == b.data.dtype and a.indptr.dtype == b.indptr.dtype


def check(maps, m, **kw):
    dense = fpp.resize_masks(maps, m, output="dense", **kw)
    crop = fpp.resize_masks(maps, m, output="crop", **kw)
    same_crops(crop, fpp.CropMasks.from_dense(dense))


def test_crop_output_never_builds_the_dense_masks(monkeypatch):
    m = meta((300, 400), (300, 400), (300, 400))
    x = np.random.default_rng(0).normal(size=(3, 20, 25)).astype(np.float32)
    want = fpp.CropMasks.from_dense(fpp.resize_masks(x, m, threshold=0.2))

    def boom(*a, **k):
        raise AssertionError("decode_threshold must not run for output='crop'")

    monkeypatch.setattr(_core, "decode_threshold", boom)
    same_crops(fpp.resize_masks(x, m, threshold=0.2, output="crop"), want)


@settings(max_examples=60, deadline=None)
@given(
    mh=st.integers(1, 12),
    mw=st.integers(1, 12),
    oh=st.integers(1, 60),
    ow=st.integers(1, 60),
    thr=st.sampled_from([0.0, 0.3, -1.2, 1e30, -1e30]),
    mode=st.sampled_from(["bilinear", "nearest", "nearest_cv2"]),
    seed=st.integers(0, 10_000),
)
def test_crop_equals_dense_crops_direct_and_two_step(mh, mw, oh, ow, thr, mode, seed):
    x = np.random.default_rng(seed).normal(size=(3, mh, mw)).astype(np.float32)
    m = meta((oh, ow), (oh, ow), (oh, ow))
    check(x, m, threshold=thr, mode=mode, chain="direct")
    padded = meta((oh, ow), (oh, ow), (oh + 6, ow + 4), pad=(2, 3, 2, 3))
    check(x, padded, threshold=thr, mode=mode)


@settings(max_examples=40, deadline=None)
@given(
    crop_x=st.integers(1, 6),
    fill=st.booleans(),
    mode=st.sampled_from(["bilinear", "nearest"]),
    seed=st.integers(0, 10_000),
)
def test_crop_equals_dense_crops_with_outside(crop_x, fill, mode, seed):
    # orig (20, 36), scale 1, model input (20, 30): visible columns [crop_x, crop_x + 30)
    m = meta((20, 36), (20, 36), (20, 30), crop=(crop_x, 0))
    x = np.random.default_rng(seed).normal(size=(2, 10, 15)).astype(np.float32)
    check(x, m, threshold=0.1, mode=mode, outside=fill)


@pytest.mark.parametrize("thr", [0.1, -3.3])
def test_window_threshold_plateau(thr):
    """Values within an ulp of the threshold: the rounding of the bilinear weights decides on which side an output falls
    (with torch 2.15's source index, values at or below the threshold alone never give an output above it)."""
    rng = np.random.default_rng(5)
    t = np.float32(thr)
    below = np.nextafter(t, np.float32(-np.inf))
    above = np.nextafter(t, np.float32(np.inf))
    vals = np.array([t, below, above, t - np.float32(abs(thr) * 1e-3 or 1e-3)], np.float32)
    found = 0
    for _ in range(300):
        n = int(rng.integers(2, 10))
        out = int(n * rng.uniform(1.1, 9))
        x = vals[rng.integers(0, 4, size=(2, n, n))]
        m = meta((out, out), (out, out), (out, out))
        dense = fpp.resize_masks(x, m, threshold=thr, chain="direct")
        found += int(dense.any())
        same_crops(
            fpp.resize_masks(x, m, threshold=thr, chain="direct", output="crop"),
            fpp.CropMasks.from_dense(dense),
        )
    assert found > 0


def test_border_full_image_and_empty_masks():
    m = meta((30, 40), (30, 40), (30, 40))
    x = np.full((4, 6, 8), -1.0, np.float32)
    x[1] = 1.0  # full image
    x[2, 0, 0] = 1.0  # a corner
    x[3, -1, -1] = 1.0
    check(x, m, threshold=0.0)
    crop = fpp.resize_masks(x, m, threshold=0.0, output="crop")
    assert tuple(crop.shapes[0]) == (0, 0) and tuple(crop.shapes[1]) == (30, 40)


def test_empty_input_gives_empty_crops():
    m = meta((30, 40), (30, 40), (30, 40))
    crop = fpp.resize_masks(np.zeros((0, 6, 8), np.float32), m, threshold=0.0, output="crop")
    assert len(crop) == 0 and crop.image_shape == (30, 40)


def _one_object(n, sentinel):
    x = np.full((n, 160, 160), -5.0, np.float32)
    x[:, 60:80, 60:80] = 5.0
    if sentinel:
        x[:, 0, 0] = -1e9
    return x, meta((1080, 1920), (1080, 1920), (1080, 1920))


def test_crops_next_to_a_large_value_equal_the_dense_masks():
    x, m = _one_object(4, sentinel=True)
    same_crops(
        fpp.resize_masks(x, m, threshold=0.0, chain="direct", output="crop"),
        fpp.CropMasks.from_dense(fpp.resize_masks(x, m, threshold=0.0, chain="direct")),
    )


@pytest.mark.wallclock
def test_a_large_value_elsewhere_does_not_widen_the_windows():
    """One sentinel pixel (-1e9) must not turn every window into the whole image (about 20 times slower)."""

    def best(sentinel):
        x, m = _one_object(40, sentinel)
        times = []
        for _ in range(6):  # the first one warms up
            t0 = time.thread_time()
            fpp.resize_masks(x, m, threshold=0.0, chain="direct", output="crop")
            times.append(time.thread_time() - t0)
        return min(times)

    with_sentinel, without = best(True), best(False)
    assert with_sentinel < 4 * without, (with_sentinel, without)


def _no_dense(monkeypatch):
    """`output="crop"` must not build dense masks."""

    def boom(*a, **k):
        raise AssertionError("no dense mask may be built for output='crop'")

    for name in ("decode_threshold", "paste_threshold", "dense_to_crops"):
        monkeypatch.setattr(_core, name, boom)


@pytest.mark.parametrize("outside", [False, True])
@pytest.mark.parametrize("kind", ["letterbox", "crop", "stretch"])
def test_prototype_crops_equal_the_dense_masks(monkeypatch, kind, outside):
    rng = np.random.default_rng(5)
    m = {
        "letterbox": meta((90, 160), (360, 640), (640, 640), pad=(0, 140, 0, 140)),
        "crop": meta((200, 300), (480, 720), (320, 320), crop=(200, 80)),
        "stretch": meta((77, 131), (640, 640), (640, 640)),
    }[kind]
    H, W = m.orig_shape
    size = m.output_shape[0] // 4
    protos = rng.normal(size=(8, size, size)).astype(np.float32)
    coef = rng.normal(size=(40, 8)).astype(np.float32)
    p = rng.random((40, 2, 2)) * [W * 1.2, H * 1.2] - [W * 0.1, H * 0.1]
    boxes = np.concatenate([p.min(1), p.max(1)], 1).astype(np.float32)
    boxes[3] = [5, 5, 5, 5]  # no pixel
    boxes[4] = [W + 5, 0, W + 9, H]  # outside the image
    kw = {"outside": outside} if kind == "crop" else {}
    want = fpp.CropMasks.from_dense(fpp.masks_from_prototypes(protos, coef, boxes, m, **kw))
    _no_dense(monkeypatch)
    same_crops(fpp.masks_from_prototypes(protos, coef, boxes, m, output="crop", **kw), want)


def test_pasted_crops_equal_the_dense_masks(monkeypatch):
    rng = np.random.default_rng(6)
    H, W = 120, 170
    p = rng.random((60, 2, 2)) * [W * 1.4, H * 1.4] - [W * 0.2, H * 0.2]
    boxes = np.concatenate([p.min(1), p.max(1)], 1).astype(np.float32)
    boxes[0] = [-90, -90, -50, -50]
    masks = rng.random((60, 28, 28)).astype(np.float32)
    masks[1] = 0
    want = fpp.CropMasks.from_dense(fpp.paste_masks(masks, boxes, (H, W), threshold=0.5))
    _no_dense(monkeypatch)
    same_crops(fpp.paste_masks(masks, boxes, (H, W), threshold=0.5, output="crop"), want)


@pytest.mark.parametrize("simd", [True, False])
def test_decoders_give_the_same_masks_with_the_baseline_loops(simd):
    rng = np.random.default_rng(8)
    m = meta((90, 160), (360, 640), (640, 640), pad=(0, 140, 0, 140))
    x = rng.normal(size=(5, 160, 160)).astype(np.float32)
    want = fpp.semantic_masks(x, m), fpp.resize_masks(x, m, threshold=0.1)
    prev = _core._masks_set_simd(simd)
    try:
        got = fpp.semantic_masks(x, m), fpp.resize_masks(x, m, threshold=0.1)
    finally:
        _core._masks_set_simd(prev)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
