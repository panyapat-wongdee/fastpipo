"""merge_tiles with keypoints= and metric="oks"."""

import numpy as np
import pytest

import fastpipo as fpp

COUNTS = np.array([30, 25, 20])
OFFSETS = np.array([[0, 0], [100, 50], [200, 0]])
ROW_OFFSETS = np.repeat(OFFSETS, COUNTS, axis=0)


def data(seed=0, kdtype=np.float32, k=17, d=3, bdtype=np.float32):
    rng = np.random.default_rng(seed)
    n = int(COUNTS.sum())
    c = rng.uniform(20, 200, (n, 1, 2))
    kpts = (c + rng.normal(0, 12, (n, k, 2)))
    if d == 3:
        kpts = np.concatenate([kpts, rng.uniform(0, 1, (n, k, 1))], axis=2)
    ext_min, ext_max = kpts[..., :2].min(1), kpts[..., :2].max(1)
    boxes = np.concatenate([ext_min, ext_max], axis=1).astype(bdtype)
    scores = rng.permutation(n).astype(np.float32) / n + 0.01
    return boxes, scores, kpts.astype(kdtype)


def shifted(kpts, rows):
    out = kpts[rows].astype(np.float64)
    out[..., 0] += ROW_OFFSETS[rows, 0][:, None]
    out[..., 1] += ROW_OFFSETS[rows, 1][:, None]
    return out.astype(kpts.dtype)


@pytest.mark.parametrize("method", ["greedy_nmm", "nmm", "nms"])
@pytest.mark.parametrize("semantics", [None, "supervision"])
@pytest.mark.parametrize("kdtype", [np.float32, np.float64])
def test_shift_box_methods(method, semantics, kdtype):
    if method == "nmm" and semantics == "supervision":
        pytest.skip("supervision has no transitive NMM")
    b, s, k = data(kdtype=kdtype)
    plain = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method=method, semantics=semantics)
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method=method, semantics=semantics, keypoints=k)
    assert np.array_equal(r.keep, plain.keep) and np.array_equal(r.boxes, plain.boxes)
    assert r.keypoints.dtype == kdtype
    assert np.array_equal(r.keypoints, shifted(k, r.keep))
    assert plain.keypoints is None


def test_shift_soft_nms():
    b, s, k = data(seed=2)
    plain = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="soft_nms")
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="soft_nms", keypoints=k)
    assert np.array_equal(r.keep, plain.keep) and np.array_equal(r.scores, plain.scores)
    assert np.array_equal(r.keypoints, shifted(k, r.keep))


def test_wbf_rejects_keypoints():
    b, s, k = data()
    with pytest.raises(ValueError, match="wbf"):
        fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="wbf", keypoints=k)


def test_merge_tiles_keypoints_sahi_drop():
    b, s, k = data(seed=3)
    b = b.copy()
    b[[0, 7, 40]] = [-30, -30, -5, -5]  # empty after the clamp to >= 0: SAHI drops them
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", image_shape=(400, 600), keypoints=k)
    plain = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", image_shape=(400, 600))
    assert np.array_equal(r.keep, plain.keep)
    assert not {0, 7, 40} & set(r.keep.tolist())
    assert np.array_equal(r.keypoints, shifted(k, r.keep))
    assert r.keypoints.shape[0] == r.boxes.shape[0]
    g = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="greedy_nmm", image_shape=(400, 600), keypoints=k)
    assert np.array_equal(g.keypoints, shifted(k, g.keep))


def test_tiles_object_and_validation():
    tiles = fpp.tile_grid((300, 500), 256, overlap_ratio=0.2)
    t = len(tiles)
    counts = np.full(t, 4)
    n = 4 * t
    rng = np.random.default_rng(5)
    k = rng.uniform(0, 100, (n, 5, 2)).astype(np.float32)
    b = np.concatenate([k.min(1), k.max(1)], axis=1)
    s = rng.random(n).astype(np.float32)
    r = fpp.merge_tiles(b, s, tile_counts=counts, tiles=tiles, keypoints=k)
    off = np.repeat(np.asarray(tiles.offsets), counts, axis=0)
    want = k[r.keep].astype(np.float64) + off[r.keep][:, None, :]
    assert np.array_equal(r.keypoints, want.astype(np.float32))
    with pytest.raises(ValueError, match="keypoints has length"):
        fpp.merge_tiles(b, s, tile_counts=counts, tiles=tiles, keypoints=k[:-1])
    with pytest.raises(TypeError):
        fpp.merge_tiles(b, s, tile_counts=counts, tiles=tiles, sigmas=np.ones(5))
    with pytest.raises(TypeError):
        fpp.merge_tiles(b, s, tile_counts=counts, tiles=tiles, visibility_threshold=0.5)


# ---- metric="oks" ----


def box_areas(b, rows):
    b64 = b[rows].astype(np.float64)
    return (b64[:, 2] - b64[:, 0]) * (b64[:, 3] - b64[:, 1])


def test_oks_nms_matches_manual():
    b, s, k = data(seed=4)
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k, threshold=0.7)
    rows = np.arange(len(b))
    ref = fpp.oks_nms(shifted(k, rows), s, threshold=0.7, areas=box_areas(b, rows))
    assert isinstance(r, fpp.MergeResult)
    assert np.array_equal(r.keep, ref.keep) and np.array_equal(r.keypoints, ref.keypoints)
    assert np.array_equal(r.scores, ref.scores)
    want_boxes = b[r.keep].astype(np.float64) + np.concatenate([ROW_OFFSETS[r.keep]] * 2, axis=1)
    assert np.array_equal(r.boxes, want_boxes.astype(b.dtype))
    assert r.class_ids is None
    assert np.array_equal(r.groups.indices, ref.groups.indices) and np.array_equal(r.groups.indptr, ref.groups.indptr)


def test_oks_default_threshold_and_sigmas():
    b, s, k = data(seed=6, k=5, d=2)
    sig = np.full(5, 0.05)
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k, sigmas=sig)
    rows = np.arange(len(b))
    ref = fpp.oks_nms(shifted(k, rows), s, threshold=0.9, areas=box_areas(b, rows), sigmas=sig)
    assert np.array_equal(r.keep, ref.keep)
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k, sigmas=sig,
                        threshold=0.5)
    ref = fpp.oks_nms(shifted(k, rows), s, threshold=0.5, areas=box_areas(b, rows), sigmas=sig)
    assert np.array_equal(r.keep, ref.keep)


def test_oks_visibility_threshold():
    b, s, k = data(seed=8)
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k,
                        visibility_threshold=0.4)
    rows = np.arange(len(b))
    ref = fpp.oks_nms(shifted(k, rows), s, areas=box_areas(b, rows), visibility_threshold=0.4)
    assert np.array_equal(r.keep, ref.keep)


def test_oks_soft_nms_keeps_every_row():
    b, s, k = data(seed=9)
    r = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="soft_nms", metric="oks", keypoints=k)
    rows = np.arange(len(b))
    ref = fpp.soft_oks_nms(shifted(k, rows), s, sigma=0.9, max_det=None, areas=box_areas(b, rows))
    assert isinstance(r, fpp.SoftNmsResult)
    assert r.keep.tolist() == list(range(len(b)))  # input order, as SoftNmsResult says
    assert np.array_equal(r.keep, ref.keep) and np.array_equal(r.scores, ref.scores) and np.array_equal(r.order, ref.order)
    assert np.array_equal(r.keypoints, ref.keypoints)
    r2 = fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="soft_nms", metric="oks", keypoints=k, sigma=0.5)
    ref2 = fpp.soft_oks_nms(shifted(k, rows), s, sigma=0.5, max_det=None, areas=box_areas(b, rows))
    assert np.array_equal(r2.order, ref2.order)


def test_oks_class_ids_pass_through_when_agnostic():
    b, s, k = data(seed=10)
    c = np.random.default_rng(1).integers(0, 3, len(b))
    r = fpp.merge_tiles(b, s, c, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k,
                        class_agnostic=True)
    assert np.array_equal(r.class_ids, c[r.keep])


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        (dict(method="greedy_nmm"), ValueError),
        (dict(method="nmm"), ValueError),
        (dict(method="wbf"), ValueError),
        (dict(keypoints=None), ValueError),
        (dict(masks=[np.zeros((n, 8, 8), bool) for n in COUNTS]), ValueError),
        (dict(semantics="sahi"), ValueError),
        (dict(semantics="supervision"), ValueError),
        (dict(image_shape=(400, 600)), ValueError),
        (dict(recheck_match=True), TypeError),
        (dict(metric="oks", sigma=0.5), TypeError),  # sigma belongs to soft_nms
        (dict(visibility_threshold=0.5, keypoints="d2"), ValueError),
    ],
)
def test_oks_raises(kwargs, exc):
    b, s, k = data(seed=11)
    args = dict(tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k)
    if kwargs.get("keypoints") == "d2":
        kwargs = dict(kwargs, keypoints=k[..., :2])
    args.update(kwargs)
    with pytest.raises(exc):
        fpp.merge_tiles(b, s, **args)


def test_oks_class_aware_and_oriented_raise():
    b, s, k = data(seed=12)
    c = np.zeros(len(b), np.int64)
    with pytest.raises(ValueError, match="class"):
        fpp.merge_tiles(b, s, c, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k)
    obb = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    with pytest.raises(ValueError, match="oriented"):
        fpp.merge_tiles(obb, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k)


def test_soft_oks_threshold_raises():
    b, s, k = data(seed=13)
    with pytest.raises(TypeError, match="threshold"):
        fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="soft_nms", metric="oks", keypoints=k,
                        threshold=0.5)


def test_oks_empty():
    r = fpp.merge_tiles(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), tile_counts=[0, 0], tiles=[[0, 0], [5, 5]],
                        method="nms", metric="oks", keypoints=np.zeros((0, 17, 3), np.float32))
    assert r.keep.shape == (0,) and r.keypoints.shape == (0, 17, 3) and r.boxes.shape == (0, 4)


def test_oks_inverted_boxes_count_as_zero_area():
    # two skeletons 30 px apart; a doubly inverted box has a positive signed area, a clamped one has none
    k = np.zeros((2, 17, 2), np.float32)
    k[1, :, 0] = 30.0
    s = np.array([0.9, 0.8], np.float32)
    inverted = np.array([[0, 0, 60, 60], [0, 120, 60, 0]], np.float32)
    flat = np.array([[0, 0, 60, 60], [0, 120, 60, 120]], np.float32)  # zero height
    a = fpp.merge_tiles(inverted, s, tile_counts=[2], tiles=[[0, 0]], method="nms", metric="oks", keypoints=k)
    b = fpp.merge_tiles(flat, s, tile_counts=[2], tiles=[[0, 0]], method="nms", metric="oks", keypoints=k)
    assert a.keep.tolist() == b.keep.tolist()
    both = np.array([[60, 60, 0, 0], [60, 120, 0, 0]], np.float32)  # every side inverted
    c = fpp.merge_tiles(both, s, tile_counts=[2], tiles=[[0, 0]], method="nms", metric="oks", keypoints=k)
    assert c.keep.tolist() == fpp.merge_tiles(flat * 0, s, tile_counts=[2], tiles=[[0, 0]], method="nms", metric="oks", keypoints=k).keep.tolist()


def test_oks_threshold_range_applies_in_merge_tiles():
    b, s, k = data(seed=14)
    with pytest.raises(ValueError, match="threshold"):
        fpp.merge_tiles(b, s, tile_counts=COUNTS, tiles=OFFSETS, method="nms", metric="oks", keypoints=k, threshold=1.5)
