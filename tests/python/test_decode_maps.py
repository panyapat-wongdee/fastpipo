try:
    import resource
except ImportError:  # Windows
    resource = None
import sys

import numpy as np
import pytest

import fastpipo as fpp
from bilinear_reference import resize


def meta(orig=(480, 640), resized=(320, 320), out=(384, 384), pad=(0, 32, 0, 32), crop=(0, 0)):
    return fpp.ImageMeta(
        orig, resized, (resized[1] / orig[1], resized[0] / orig[0]), crop, pad, (0, 0), out
    )


def ref_two_step(maps, m, thr=None):
    """NumPy pipeline: upsample to the model input, cut the valid region, resize, argmax / threshold."""
    maps = maps.astype(np.float32)
    oh, ow = m.output_shape
    if maps.shape[1:] != (oh, ow):
        maps = resize(maps, oh, ow)
    top, left = m.pad[1], m.pad[0]
    h, w = m.resized_shape
    maps = np.ascontiguousarray(maps[:, top : top + h, left : left + w])
    maps = resize(maps, *m.orig_shape)
    if thr is None:
        return np.argmax(maps, axis=0).astype(np.int32)
    return maps > np.float32(thr)


def test_semantic_two_step_letterbox():
    rng = np.random.default_rng(0)
    m = meta()
    logits = rng.normal(size=(5, 96, 96)).astype(np.float32)
    got = fpp.semantic_masks(logits, m)
    assert got.dtype == np.int32 and got.shape == (480, 640)
    assert np.array_equal(got, ref_two_step(logits, m))


def test_semantic_no_stage_one_when_sizes_equal():
    rng = np.random.default_rng(1)
    m = meta()
    logits = rng.normal(size=(3, 384, 384)).astype(np.float32)
    assert np.array_equal(fpp.semantic_masks(logits, m), ref_two_step(logits, m))


def test_semantic_batch_returns_list():
    rng = np.random.default_rng(2)
    m1 = meta()
    m2 = meta(orig=(300, 200), resized=(300, 200), out=(320, 320), pad=(60, 10, 60, 10))
    logits = rng.normal(size=(2, 4, 80, 80)).astype(np.float32)
    out = fpp.semantic_masks(logits, fpp.BatchMeta([m1, m2]))
    assert isinstance(out, list) and out[0].shape == (480, 640) and out[1].shape == (300, 200)
    assert np.array_equal(out[0], ref_two_step(logits[0], m1))
    assert np.array_equal(out[1], ref_two_step(logits[1], m2))


def test_semantic_single_channel_threshold():
    m = meta()
    x = np.random.default_rng(3).normal(size=(1, 96, 96)).astype(np.float32)
    with pytest.raises(ValueError):
        fpp.semantic_masks(x, m)
    got = fpp.semantic_masks(x, m, threshold=0)
    assert got.dtype == np.bool_ and np.array_equal(got, ref_two_step(x, m, 0.0)[0])


def test_threshold_with_many_classes_raises():
    with pytest.raises(ValueError):
        fpp.semantic_masks(np.zeros((3, 8, 8), np.float32), meta(), threshold=0.5)


def test_resize_crop_meta_raises():
    with pytest.raises(ValueError, match="ResizeCrop"):
        fpp.semantic_masks(np.zeros((3, 8, 8), np.float32), meta(crop=(5, 0)))
    with pytest.raises(ValueError, match="ResizeCrop"):
        fpp.resize_masks(np.zeros((1, 8, 8), np.float32), meta(crop=(0, 5)), threshold=0.0)


def test_meta_length_mismatch_raises():
    with pytest.raises(ValueError):
        fpp.semantic_masks(np.zeros((2, 3, 8, 8), np.float32), fpp.BatchMeta([meta()]))
    with pytest.raises(ValueError):
        fpp.semantic_masks(np.zeros((3, 8, 8), np.float32), fpp.BatchMeta([meta(), meta()]))


def test_resize_masks_requires_threshold():
    with pytest.raises(TypeError):
        fpp.resize_masks(np.zeros((1, 8, 8), np.float32), meta())  # type: ignore[call-arg]


def test_unknown_chain_raises():
    with pytest.raises(ValueError):
        fpp.semantic_masks(np.zeros((3, 8, 8), np.float32), meta(), chain="one_step")
    with pytest.raises(ValueError):
        fpp.resize_masks(np.zeros((1, 8, 8), np.float32), meta(), threshold=0.0, chain="x")


def test_nan_and_dtype():
    bad = np.zeros((3, 8, 8), np.float32)
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fpp.semantic_masks(bad, meta())
    x = np.random.default_rng(4).normal(size=(3, 12, 12))
    assert np.array_equal(
        fpp.semantic_masks(x, meta()), fpp.semantic_masks(x.astype(np.float32), meta())
    )


def test_resize_masks_dense_and_crop_agree():
    rng = np.random.default_rng(5)
    m = meta()
    x = rng.normal(size=(4, 40, 52)).astype(np.float32)
    dense = fpp.resize_masks(x, m, threshold=0.2)
    assert dense.dtype == np.bool_ and dense.shape == (4, 480, 640)
    assert np.array_equal(dense, ref_two_step(x, m, 0.2))
    crop = fpp.resize_masks(x, m, threshold=0.2, output="crop")
    want = fpp.CropMasks.from_dense(dense)
    assert isinstance(crop, fpp.CropMasks)
    for a in ("data", "indptr", "offsets", "shapes"):
        assert np.array_equal(getattr(crop, a), getattr(want, a))
    assert crop.image_shape == (480, 640)
    z = fpp.resize_masks(np.zeros((0, 8, 8), np.float32), m, threshold=0.0)
    assert z.shape == (0, 480, 640)
    zc = fpp.resize_masks(np.zeros((0, 8, 8), np.float32), m, threshold=0.0, output="crop")
    assert len(zc) == 0 and zc.image_shape == (480, 640)


def test_resize_masks_crop_chunks(monkeypatch):
    import fastpipo._decode as d

    monkeypatch.setattr(d, "_CHUNK_PIXELS", 480 * 640 * 2)
    x = np.random.default_rng(6).normal(size=(5, 16, 16)).astype(np.float32)
    got = fpp.resize_masks(x, meta(), threshold=0.0, output="crop")
    assert np.array_equal(got.to_dense(), fpp.resize_masks(x, meta(), threshold=0.0))


def test_direct_chain():
    rng = np.random.default_rng(7)
    m = meta(orig=(100, 150), resized=(64, 96), out=(64, 96), pad=(0, 0, 0, 0))
    logits = rng.normal(size=(4, 20, 30)).astype(np.float32)
    got = fpp.semantic_masks(logits, m, chain="direct")
    assert np.array_equal(got, np.argmax(resize(logits, 100, 150), axis=0).astype(np.int32))
    x = rng.normal(size=(3, 20, 30)).astype(np.float32)
    got = fpp.resize_masks(x, m, threshold=0.1, chain="direct")
    assert np.array_equal(got, resize(x, 100, 150) > np.float32(0.1))
    with pytest.raises(ValueError, match="padding"):
        fpp.semantic_masks(logits, meta(), chain="direct")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ru_maxrss units")
def test_no_full_size_float_intermediate():
    m = meta(orig=(3000, 4000), resized=(480, 640), out=(640, 640), pad=(0, 80, 0, 80))
    logits = np.random.default_rng(8).normal(size=(150, 128, 128)).astype(np.float32)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = fpp.semantic_masks(logits, m)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert out.shape == (3000, 4000)
    assert (after - before) * 1024 < 2 * 2**30
