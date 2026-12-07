"""`fpp.box_iou` must equal supervision 0.32.3 bit for bit (values and dtype)."""

import numpy as np
import pytest

sv = pytest.importorskip("supervision")

from supervision.detection.utils.iou_and_nms import OverlapMetric, box_iou_batch, oriented_box_iou_batch  # noqa: E402

from benchmarks.datasets import synthetic  # noqa: E402
import fastpipo as fpp  # noqa: E402

METRICS = {"iou": OverlapMetric.IOU, "ios": OverlapMetric.IOS}


def hbb(n, seed, dtype=np.float64, scale=100.0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, scale, size=(n, 2))
    wh = rng.uniform(0, scale / 3, size=(n, 2))
    b = np.concatenate([xy, xy + wh], axis=1)
    if n >= 6:  # zero-size, touching and nested boxes
        b[0] = [10, 10, 10, 10]
        b[1] = [0, 0, 5, 5]
        b[2] = [5, 0, 10, 5]
        b[3] = [0, 0, 50, 50]
        b[4] = [10, 10, 20, 20]
        b[5] = b[4]
    return b.astype(dtype)


def check(got, want):
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(got, want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hbb_matches_box_iou_batch(dtype, metric, seed):
    a, b = hbb(70, seed, np.float64), hbb(55, seed + 10, np.float64)
    if np.issubdtype(dtype, np.integer):
        a, b = np.round(a), np.round(b)
    a, b = a.astype(dtype), b.astype(dtype)
    want = box_iou_batch(a, b, METRICS[metric])
    check(fpp.box_iou(a, b, metric=metric), want)
    check(fpp.box_iou(a, a, metric=metric), box_iou_batch(a, a, METRICS[metric]))
    assert (want > 0).sum() > 100


def test_hbb_mixed_dtypes_and_large_coordinates():
    a = hbb(40, 3, np.float32, scale=1e6)
    b = hbb(30, 4, np.float64, scale=1e6)
    check(fpp.box_iou(a, b), box_iou_batch(a, b))
    ai = (hbb(40, 5, np.float64, scale=1e9)).astype(np.int64)
    check(fpp.box_iou(ai, ai[::-1].copy()), box_iou_batch(ai, ai[::-1].copy()))


def obb(n, seed, dtype, shift=0.0):
    corners, _, _ = synthetic.obb_clustered(n, seed=seed)
    return np.ascontiguousarray((corners + shift).astype(dtype))


def obb_pair(n, m, seed, dtype, shift=0.0):
    """Two sets of boxes whose members often overlap: the second is the first, moved a little."""
    a = obb(max(n, m), seed, np.float64, shift)
    rng = np.random.default_rng(seed)
    b = a[rng.permutation(len(a))[:m]] + rng.uniform(-3, 3, size=(m, 1, 2))
    return np.ascontiguousarray(a[:n].astype(dtype)), np.ascontiguousarray(b.astype(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("shift", [0.0, 1000.5])
def test_obb_matches_oriented_box_iou_batch(dtype, metric, shift):
    a, b = obb_pair(150, 120, 1, dtype, shift)
    want = oriented_box_iou_batch(a, b, METRICS[metric])
    check(fpp.box_iou(a, b, metric=metric), want)
    assert (want > 0).sum() > 100


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_obb_same_object_and_copy_follow_supervision(dtype, metric):
    a = obb(160, 3, dtype)
    same = oriented_box_iou_batch(a, a, METRICS[metric])  # upper triangle, mirrored
    copy = oriented_box_iou_batch(a, a.copy(), METRICS[metric])  # every pair, a is the subject
    check(fpp.box_iou(a, a, metric=metric), same)
    check(fpp.box_iou(a, a.copy(), metric=metric), copy)
    assert np.array_equal(same, same.T)


def test_obb_mixed_dtypes_and_integers():
    a, b = obb_pair(80, 60, 4, np.float32)[0], obb_pair(80, 60, 4, np.float64)[1]
    check(fpp.box_iou(a, b), oriented_box_iou_batch(a, b))
    ai, bi = np.round(obb(60, 6, np.float64) * 10).astype(np.int32), np.round(obb(50, 7, np.float64) * 10).astype(np.int64)
    check(fpp.box_iou(ai, bi), oriented_box_iou_batch(ai, bi))


def test_supervision_result_dtypes():
    """Probe of the reference dtypes the API promises (see docs/semantics.md)."""
    assert box_iou_batch(hbb(5, 0, np.float32), hbb(5, 1, np.float32)).dtype == np.float32
    assert box_iou_batch(hbb(5, 0, np.float64), hbb(5, 1, np.float64)).dtype == np.float32
    assert oriented_box_iou_batch(obb(5, 0, np.float32), obb(5, 1, np.float32)).dtype == np.float64


# ---- masks ----

from supervision.detection.utils.iou_and_nms import mask_iou_batch  # noqa: E402
from supervision.detection.compact_mask import CompactMask  # noqa: E402

from fastpipo import supervision as fsv  # noqa: E402


def blobs(n, h, w, seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((n, h, w), bool)
    for i in range(n):
        y, x = rng.integers(0, h // 2), rng.integers(0, w // 2)
        hh, ww = rng.integers(h // 8, h // 2), rng.integers(w // 8, w // 2)
        m[i, y : y + hh, x : x + ww] = rng.random((min(hh, h - y), min(ww, w - x))) > 0.25
    m[n // 3] = False  # an empty mask
    return m


@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("shape", [(60, 80), (128, 128), (3, 7)])
def test_mask_iou_matches_dense_supervision(metric, shape):
    a, b = blobs(9, *shape, 1), blobs(6, *shape, 2)
    want = mask_iou_batch(a, b, METRICS[metric])
    check(fpp.mask_iou(a, b, metric=metric), want)
    check(fpp.mask_iou(fpp.CropMasks.from_dense(a), fpp.CropMasks.from_dense(b), metric=metric), want)
    check(fpp.mask_iou(a, a, metric=metric), mask_iou_batch(a, a, METRICS[metric]))
    assert shape[0] < 10 or (want > 0).sum() > 10


@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_mask_iou_matches_compact_mask_supervision(metric):
    a, b = blobs(9, 60, 80, 3), blobs(7, 60, 80, 4)
    ca, cb = fpp.CropMasks.from_dense(a), fpp.CropMasks.from_dense(b)
    want = mask_iou_batch(fsv.to_compact_mask(ca), fsv.to_compact_mask(cb), METRICS[metric])
    assert isinstance(fsv.to_compact_mask(ca), CompactMask)
    check(fpp.mask_iou(ca, cb, metric=metric), want)
    check(want, mask_iou_batch(a, b, METRICS[metric]))  # the two supervision paths agree


@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_mask_iou_above_2_pow_24_pixels_counts_in_float64(metric):
    h, w = 4097, 4096  # 16,781,312 pixels: supervision counts in float64
    a = np.zeros((2, h, w), bool)
    b = np.zeros((2, h, w), bool)
    a[0, :3000, :3000] = True
    b[0, 100:3100, 50:3050] = True
    a[1, 4000:, 4000:] = True
    b[1, 3990:, 3990:] = True
    want = mask_iou_batch(a, b, METRICS[metric])
    check(fpp.mask_iou(a, b, metric=metric), want)
    check(fpp.mask_iou(fpp.CropMasks.from_dense(a), fpp.CropMasks.from_dense(b), metric=metric), want)
    assert want[0, 0] > 0 and want[1, 1] > 0
