"""`mode=` of `resize_masks` and `semantic_masks`: bilinear stays the default, nearest gathers pixels."""

import numpy as np
import pytest

import fastpipo as fpp


def meta(orig=(480, 640), resized=(320, 320), out=(384, 384), pad=(0, 32, 0, 32)):
    return fpp.ImageMeta(
        orig, resized, (resized[1] / orig[1], resized[0] / orig[0]), (0, 0), pad, (0, 0), out
    )


def index(n_in, n_out, mode):
    """Source index of each output index (the rules probed in git 4feadc5, benchmarks/python/probe_nearest.py)."""
    j = np.arange(n_out)
    if mode == "nearest":
        scale = np.float32(n_in) / np.float32(n_out)
        src = np.floor(j.astype(np.float32) * scale).astype(np.int64)
    else:
        src = np.floor(j * (1.0 / (n_out / n_in))).astype(np.int64)
    return np.minimum(src, n_in - 1)


def gather(maps, h, w, mode):
    """Resize (C, mh, mw) maps to (h, w) by index gathering."""
    return maps[:, index(maps.shape[1], h, mode)[:, None], index(maps.shape[2], w, mode)[None, :]]


def ref_two_step(maps, m, mode):
    oh, ow = m.output_shape
    if maps.shape[1:] != (oh, ow):
        maps = gather(maps, oh, ow, mode)
    top, left = m.pad[1], m.pad[0]
    h, w = m.resized_shape
    return gather(maps[:, top : top + h, left : left + w], *m.orig_shape, mode)


METAS = [
    meta(),
    meta(orig=(300, 200), resized=(300, 200), out=(320, 320), pad=(60, 10, 60, 10)),
    meta(orig=(333, 517), resized=(192, 288), out=(192, 288), pad=(0, 0, 0, 0)),
]


@pytest.mark.parametrize("mode", ["nearest", "nearest_cv2"])
@pytest.mark.parametrize("m", METAS)
def test_resize_masks_two_step_gathers(mode, m):
    x = np.random.default_rng(0).normal(size=(4, 40, 52)).astype(np.float32)
    want = ref_two_step(x, m, mode) > np.float32(0.1)
    assert np.array_equal(fpp.resize_masks(x, m, threshold=0.1, mode=mode), want)
    crop = fpp.resize_masks(x, m, threshold=0.1, mode=mode, output="crop")
    assert np.array_equal(crop.to_dense(), want)


@pytest.mark.parametrize("mode", ["nearest", "nearest_cv2"])
def test_resize_masks_direct_gathers_once(mode):
    m = meta(orig=(100, 170), resized=(100, 170), out=(100, 170), pad=(0, 0, 0, 0))
    x = np.random.default_rng(1).normal(size=(3, 7, 9)).astype(np.float32)
    want = gather(x, 100, 170, mode) > np.float32(0.0)
    assert np.array_equal(fpp.resize_masks(x, m, threshold=0.0, chain="direct", mode=mode), want)


@pytest.mark.parametrize("mode", ["nearest", "nearest_cv2"])
@pytest.mark.parametrize("m", METAS)
def test_semantic_masks_labels_and_single_channel(mode, m):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 40, 52)).astype(np.float32)
    got = fpp.semantic_masks(x, m, mode=mode)
    assert got.dtype == np.int32
    assert np.array_equal(got, ref_two_step(x, m, mode).argmax(0))
    one = x[:1]
    got1 = fpp.semantic_masks(one, m, threshold=0.2, mode=mode)
    assert np.array_equal(got1, ref_two_step(one, m, mode)[0] > np.float32(0.2))


def test_semantic_masks_direct_nearest():
    m = meta(orig=(50, 61), resized=(50, 61), out=(50, 61), pad=(0, 0, 0, 0))
    x = np.random.default_rng(3).normal(size=(3, 9, 11)).astype(np.float32)
    got = fpp.semantic_masks(x, m, chain="direct", mode="nearest_cv2")
    assert np.array_equal(got, gather(x, 50, 61, "nearest_cv2").argmax(0))


def test_torch_and_cv2_nearest_differ_where_expected():
    m = meta(orig=(1, 218), resized=(1, 218), out=(1, 218), pad=(0, 0, 0, 0))
    x = np.array([[[0.0, 1.0]]], np.float32)
    a = fpp.resize_masks(x, m, threshold=0.5, chain="direct", mode="nearest")[0, 0]
    b = fpp.resize_masks(x, m, threshold=0.5, chain="direct", mode="nearest_cv2")[0, 0]
    assert np.flatnonzero(a != b).tolist() == [109]


def test_bilinear_is_the_default():
    rng = np.random.default_rng(4)
    m = meta()
    x = rng.normal(size=(3, 48, 48)).astype(np.float32)
    assert np.array_equal(
        fpp.resize_masks(x, m, threshold=0.0), fpp.resize_masks(x, m, threshold=0.0, mode="bilinear")
    )
    assert np.array_equal(fpp.semantic_masks(x, m), fpp.semantic_masks(x, m, mode="bilinear"))


@pytest.mark.parametrize("bad", ["nearest-exact", "Bilinear", ""])
def test_unknown_mode_names_the_choices(bad):
    x = np.zeros((1, 4, 4), np.float32)
    with pytest.raises(ValueError, match="'bilinear', 'nearest', 'nearest_cv2'"):
        fpp.resize_masks(x, meta(), threshold=0.0, mode=bad)
    with pytest.raises(ValueError, match="mode"):
        fpp.semantic_masks(np.zeros((2, 4, 4), np.float32), meta(), mode=bad)


def test_mode_must_be_a_string_and_keyword_only():
    x = np.zeros((1, 4, 4), np.float32)
    with pytest.raises(TypeError):
        fpp.resize_masks(x, meta(), threshold=0.0, mode=1)
    with pytest.raises(TypeError):
        fpp.resize_masks(x, meta(), "two_step", "dense", "nearest", threshold=0.0)  # type: ignore[misc]
