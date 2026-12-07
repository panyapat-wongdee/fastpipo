"""Nearest resizing against `cv2.resize(INTER_NEAREST)` and torch `interpolate(mode="nearest")`.

Nearest only selects pixels, so `value > threshold` and argmax commute with it and the results must be
equal with no ambiguous pixels.
"""

import numpy as np
import pytest

import fastpipo as fpp

SIZES = [(1, 1), (1, 9), (2, 218), (3, 7), (7, 3), (8, 8), (5, 10), (13, 29), (64, 33), (100, 37), (31, 300)]


def _meta(oh, ow, mh, mw, pad=(0, 0, 0, 0)):
    top, left = pad[1], pad[0]
    h, w = mh - pad[1] - pad[3], mw - pad[0] - pad[2]
    return fpp.ImageMeta((oh, ow), (h, w), (w / ow, h / oh), (0, 0), pad, (0, 0), (mh, mw))


def _maps(n, h, w, seed=0):
    return np.random.default_rng(seed).normal(size=(n, h, w)).astype(np.float32)


def _cv2_resize(x, h, w):
    cv2 = pytest.importorskip("cv2")
    return np.stack([cv2.resize(np.ascontiguousarray(c), (w, h), interpolation=cv2.INTER_NEAREST) for c in x])


def _torch_resize(x, h, w):
    torch = pytest.importorskip("torch")
    t = torch.from_numpy(np.ascontiguousarray(x))[None]
    return torch.nn.functional.interpolate(t, size=(h, w), mode="nearest")[0].numpy()


REFS = {"nearest_cv2": _cv2_resize, "nearest": _torch_resize}


@pytest.mark.parametrize("mode", ["nearest", "nearest_cv2"])
@pytest.mark.parametrize("src", SIZES)
@pytest.mark.parametrize("dst", SIZES[:7])
def test_direct_chain_equals_reference(mode, src, dst):
    (mh, mw), (oh, ow) = src, dst
    x = _maps(4, mh, mw)
    m = _meta(oh, ow, mh, mw)
    ref = REFS[mode](x, oh, ow)
    assert np.array_equal(fpp.resize_masks(x, m, threshold=0.0, chain="direct", mode=mode), ref > 0.0)
    assert np.array_equal(fpp.semantic_masks(x, m, chain="direct", mode=mode), ref.argmax(0))
    assert np.array_equal(fpp.semantic_masks(x[:1], m, threshold=0.3, chain="direct", mode=mode), ref[0] > np.float32(0.3))


@pytest.mark.parametrize("mode", ["nearest", "nearest_cv2"])
@pytest.mark.parametrize(
    "orig,model,pad,mapsize",
    [
        ((480, 640), (384, 384), (0, 32, 0, 32), (96, 96)),
        ((300, 200), (320, 320), (60, 10, 60, 10), (80, 80)),
        ((333, 517), (192, 288), (0, 0, 0, 0), (192, 288)),
        ((2, 3), (4, 6), (0, 0, 0, 0), (1, 1)),
    ],
)
def test_two_step_chain_equals_reference(mode, orig, model, pad, mapsize):
    ref_fn = REFS[mode]
    x = _maps(5, *mapsize, seed=3)
    m = _meta(*orig, *model, pad=pad)
    mid = x if mapsize == model else ref_fn(x, *model)
    top, left = pad[1], pad[0]
    h, w = m.resized_shape
    ref = ref_fn(np.ascontiguousarray(mid[:, top : top + h, left : left + w]), *orig)
    assert np.array_equal(fpp.semantic_masks(x, m, mode=mode), ref.argmax(0))
    assert np.array_equal(fpp.resize_masks(x, m, threshold=0.1, mode=mode), ref > np.float32(0.1))
