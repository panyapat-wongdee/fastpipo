"""`resize_masks(output="crop")` decodes one window per mask and returns the crops of the dense result."""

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


def test_a_large_value_elsewhere_does_not_widen_the_windows():
    """One sentinel pixel (-1e9) must not turn every window into the whole image."""
    import time

    n, size, h, w = 40, 160, 1080, 1920
    m = meta((h, w), (h, w), (h, w))
    x = np.full((n, size, size), -5.0, np.float32)
    x[:, 60:80, 60:80] = 5.0
    x[:, 0, 0] = -1e9
    fpp.resize_masks(x[:2], m, threshold=0.0, chain="direct", output="crop")  # warm up

    def best(fn):
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return min(times)

    crop = best(lambda: fpp.resize_masks(x, m, threshold=0.0, chain="direct", output="crop"))
    dense = best(lambda: fpp.resize_masks(x, m, threshold=0.0, chain="direct"))
    assert crop < 0.5 * dense, (crop, dense)
    same_crops(
        fpp.resize_masks(x[:4], m, threshold=0.0, chain="direct", output="crop"),
        fpp.CropMasks.from_dense(fpp.resize_masks(x[:4], m, threshold=0.0, chain="direct")),
    )
