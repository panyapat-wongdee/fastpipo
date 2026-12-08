"""fpp.oks_nms without a reference library (the mmpose comparison is in golden/test_oks_nms_golden.py)."""

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _keypoints


def skeletons(n, k=17, seed=0, spread=20.0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 200, (1, k, 2))
    return (base + rng.normal(0, spread, (n, 1, 2)) + rng.normal(0, 2, (n, k, 2))).astype(np.float32)


def test_keeps_top_and_suppresses_duplicates():
    k = skeletons(1)
    kpts = np.concatenate([k, k, skeletons(1, seed=5, spread=0) + 500], axis=0)
    r = fpp.oks_nms(kpts, [0.5, 0.9, 0.3], threshold=0.5)
    assert r.keep.tolist() == [1, 2]
    assert r.scores.tolist() == pytest.approx([0.9, 0.3])
    assert r.groups.indices.tolist() == [1, 0, 2]
    assert r.groups.indptr.tolist() == [0, 2, 3]
    assert r.groups.merged.tolist() == [True, False, True]
    assert r.class_ids is None


def test_result_rows():
    kpts = skeletons(6, seed=1, spread=80)
    r = fpp.oks_nms(kpts, np.linspace(1, 0, 6), threshold=0.9)
    assert np.array_equal(r.keypoints, kpts[r.keep])
    assert r.keypoints.dtype == np.float32
    ext = np.stack([r.keypoints[..., 0].min(1), r.keypoints[..., 1].min(1),
                    r.keypoints[..., 0].max(1), r.keypoints[..., 1].max(1)], axis=1)
    assert np.array_equal(r.boxes, ext)


def test_areas_none_is_the_extent_area():
    kpts = skeletons(8, seed=2, spread=15).astype(np.float64)
    s = np.random.default_rng(2).random(8)
    areas = _keypoints._fallback_areas(kpts)
    assert areas.dtype == np.float64
    exp = (kpts[..., 0].max(1) - kpts[..., 0].min(1)) * (kpts[..., 1].max(1) - kpts[..., 1].min(1))
    assert np.array_equal(areas, exp)
    a = fpp.oks_nms(kpts, s, threshold=0.5)
    b = fpp.oks_nms(kpts, s, threshold=0.5, areas=areas)
    assert np.array_equal(a.keep, b.keep)


def test_ties_follow_descending_index():
    k = skeletons(1)
    kpts = np.concatenate([k, k, k])
    assert fpp.oks_nms(kpts, [0.5, 0.5, 0.5], threshold=0.5).keep.tolist() == [2]


def test_dtypes_are_kept():
    kpts = skeletons(5)
    for sd in (np.float32, np.float64):
        for ad in (np.float32, np.float64):
            r = fpp.oks_nms(kpts, np.linspace(1, 0, 5, dtype=sd), areas=np.full(5, 900, ad))
            assert r.scores.dtype == sd
    assert fpp.oks_nms(kpts, np.arange(5)).scores.dtype == np.float64  # integer scores become float64
    assert fpp.oks_nms(kpts.astype(np.float64), np.arange(5.0)).keypoints.dtype == np.float64
    assert fpp.oks_nms(kpts.astype(np.int16), np.arange(5.0)).keypoints.dtype == np.float32


def test_empty():
    r = fpp.oks_nms(np.zeros((0, 17, 3), np.float64), np.zeros(0, np.float32))
    assert r.keep.shape == (0,) and r.keep.dtype == np.int64
    assert r.boxes.shape == (0, 4) and r.boxes.dtype == np.float64
    assert r.scores.shape == (0,) and r.scores.dtype == np.float32
    assert r.keypoints is not None and r.keypoints.shape == (0, 17, 3)
    assert r.groups.indptr.tolist() == [0]


def test_single_instance():
    r = fpp.oks_nms(skeletons(1), [0.7])
    assert r.keep.tolist() == [0]


def test_oks_degenerate():
    # every keypoint at one point: fallback area 0, only the eps term remains
    p = np.full((1, 17, 2), 7.0)
    kpts = np.concatenate([p, p, p + 1.0])
    with np.errstate(all="raise"):
        r = fpp.oks_nms(kpts, [0.9, 0.8, 0.7], threshold=0.9)
    assert r.keep.tolist() == [0, 2]  # identical instances have OKS 1; the shifted one has exp(-huge) = 0
    # visibility threshold that leaves no counted pair: OKS 0, both kept
    v = np.concatenate([skeletons(1), skeletons(1)], axis=0)
    v = np.concatenate([v, np.zeros((2, 17, 1), np.float32)], axis=2)
    r = fpp.oks_nms(v, [0.9, 0.8], threshold=0.0, visibility_threshold=0.5)
    assert r.keep.tolist() == [0, 1]


def test_threshold_rounds_to_float32():
    # float32(0.8) > 0.8: an instance with OKS exactly float32(0.8) is kept, as in the reference
    from fastpipo import _core

    vars_ = (np.array(_keypoints._COCO_SIGMAS) * 2) ** 2
    lo, hi = 0.0, 50.0
    g = np.zeros((1, 17, 2))
    target = float(np.float32(0.8))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        x = g.copy()
        x[..., 0] = mid
        oks = float(np.mean(np.exp(-(mid**2) / vars_ / (1.0 + np.spacing(1)) / 2)))
        (lo, hi) = (mid, hi) if oks > target else (lo, mid)
    x = g.copy()
    x[..., 0] = hi
    kpts = np.concatenate([g, x])
    r = fpp.oks_nms(kpts, [0.9, 0.5], threshold=0.8, areas=[1.0, 1.0])
    assert r.keep.tolist() == [0, 1]
    assert _core is not None


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        (dict(keypoints=np.zeros((3, 17))), ValueError),
        (dict(keypoints=np.zeros((3, 0, 3))), ValueError),
        (dict(keypoints=np.zeros((3, 17, 4))), ValueError),
        (dict(keypoints=np.zeros((3, 17, 1))), ValueError),
        (dict(keypoints=np.full((3, 17, 2), np.nan)), ValueError),
        (dict(keypoints=np.full((3, 17, 2), np.inf)), ValueError),
        (dict(keypoints=np.array([[["a", "b"]]])), TypeError),
        (dict(keypoints=np.zeros((3, 17, 2), np.complex64)), TypeError),
        (dict(scores=[1.0, 2.0]), ValueError),
        (dict(scores=[1.0, np.nan, 2.0]), ValueError),
        (dict(areas=[1.0, 2.0]), ValueError),
        (dict(areas=[1.0, np.inf, 2.0]), ValueError),
        (dict(sigmas=np.ones(16)), ValueError),
        (dict(sigmas=np.zeros(17)), ValueError),
        (dict(sigmas=-np.ones(17)), ValueError),
        (dict(sigmas=np.full(17, np.nan)), ValueError),
        (dict(visibility_threshold=0.5), ValueError),  # D = 2
        (dict(threshold=True), TypeError),
        (dict(threshold="0.5"), TypeError),
        (dict(threshold=float("nan")), ValueError),
        (dict(visibility_threshold=True, keypoints=np.zeros((3, 17, 3))), TypeError),
    ],
)
def test_validation(kwargs, exc):
    args = dict(keypoints=np.zeros((3, 17, 2)), scores=[1.0, 2.0, 3.0])
    args.update(kwargs)
    with pytest.raises(exc):
        fpp.oks_nms(**args)


def test_sigmas_none_needs_17_keypoints():
    with pytest.raises(ValueError, match="17"):
        fpp.oks_nms(np.zeros((2, 133, 2)), [1.0, 2.0])
    r = fpp.oks_nms(np.zeros((2, 133, 2)), [1.0, 2.0], sigmas=np.full(133, 0.05))
    assert r.keep.tolist() == [1]


def test_non_contiguous_input_is_copied():
    kpts = skeletons(6, seed=3)
    view = np.asfortranarray(kpts)
    a = fpp.oks_nms(kpts, np.linspace(1, 0, 6))
    b = fpp.oks_nms(view, np.linspace(1, 0, 6))
    assert np.array_equal(a.keep, b.keep)


# ---- soft OKS NMS ----


def test_soft_keeps_all_by_default_cut_at_20():
    kpts = skeletons(30, seed=4, spread=300)
    r = fpp.soft_oks_nms(kpts, np.linspace(1, 0, 30))
    assert r.keep.shape == (20,) and np.all(np.diff(r.keep) > 0)  # input order, as SoftNmsResult says
    assert r.order.shape == (20,) and sorted(r.order.tolist()) == r.keep.tolist()
    assert r.scores.shape == (30,)
    assert np.array_equal(r.keypoints, kpts[r.keep])
    all_rows = fpp.soft_oks_nms(kpts, np.linspace(1, 0, 30), max_det=None)
    assert all_rows.keep.tolist() == list(range(30)) and sorted(all_rows.order.tolist()) == list(range(30))


def test_soft_rescores_and_resorts():
    k = skeletons(1)
    kpts = np.concatenate([k, k, skeletons(1, seed=8) + 900])
    r = fpp.soft_oks_nms(kpts, [0.9, 0.85, 0.5], max_det=None)
    assert r.order.tolist() == [0, 2, 1]  # the duplicate of 0 falls below the far instance
    assert r.keep.tolist() == [0, 1, 2]
    assert r.scores[0] == 0.9 and r.scores[2] == 0.5  # the score each row had when it was kept
    assert r.scores[1] == pytest.approx(0.85 * np.exp(-1.0 / 0.9), rel=1e-6)


def test_soft_scores_of_rows_cut_by_max_det_are_their_last_rescored_values():
    k = skeletons(1)
    kpts = np.concatenate([k, k, skeletons(1, seed=8) + 900])
    r = fpp.soft_oks_nms(kpts, [0.9, 0.85, 0.5], max_det=1)
    assert r.keep.tolist() == [0] and r.order.tolist() == [0]
    assert r.scores.shape == (3,) and r.scores[0] == 0.9 and r.scores[2] == 0.5
    assert r.scores[1] == pytest.approx(0.85 * np.exp(-1.0 / 0.9), rel=1e-6)
    assert r.keypoints.shape == (1, 17, 2)


def test_soft_score_dtypes():
    kpts = skeletons(6, seed=5, spread=60)
    assert fpp.soft_oks_nms(kpts, np.linspace(1, 0, 6, dtype=np.float32)).scores.dtype == np.float32
    assert fpp.soft_oks_nms(kpts, np.linspace(1, 0, 6)).scores.dtype == np.float64
    assert fpp.soft_oks_nms(kpts, np.arange(6)).scores.dtype == np.float64


def test_soft_empty_and_single():
    r = fpp.soft_oks_nms(np.zeros((0, 17, 2), np.float32), np.zeros(0, np.float32))
    assert r.keep.shape == (0,) and r.order.shape == (0,) and r.scores.shape == (0,) and r.scores.dtype == np.float32
    assert r.keypoints.shape == (0, 17, 2)
    r = fpp.soft_oks_nms(skeletons(1), [0.3])
    assert r.keep.tolist() == [0] and r.scores.tolist() == pytest.approx([0.3])


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        (dict(sigma=0.0), ValueError),
        (dict(sigma=-1.0), ValueError),
        (dict(sigma=float("nan")), ValueError),
        (dict(sigma=float("inf")), ValueError),
        (dict(sigma=1e-60), ValueError),  # zero as float32
        (dict(sigma=True), TypeError),
        (dict(sigma="0.9"), TypeError),
        (dict(max_det=0), ValueError),
        (dict(max_det=-1), ValueError),
        (dict(max_det=True), TypeError),
        (dict(max_det=2.5), TypeError),
        (dict(keypoints=np.zeros((3, 17))), ValueError),
        (dict(scores=[1.0, 2.0]), ValueError),
        (dict(areas=[1.0, 2.0]), ValueError),
        (dict(sigmas=np.zeros(17)), ValueError),
        (dict(visibility_threshold=0.5), ValueError),
    ],
)
def test_soft_validation(kwargs, exc):
    args = dict(keypoints=np.zeros((3, 17, 2)), scores=[1.0, 2.0, 3.0])
    args.update(kwargs)
    with pytest.raises(exc):
        fpp.soft_oks_nms(**args)


# ---- empty lists, thresholds, missing values ----


def test_empty_lists_are_n_equals_zero():
    r = fpp.oks_nms([], [])
    assert r.keep.shape == (0,) and r.boxes.shape == (0, 4) and r.keypoints.shape[0] == 0
    assert r.scores.shape == (0,) and r.groups.indptr.tolist() == [0]
    s = fpp.soft_oks_nms([], [])
    assert s.keep.shape == (0,) and s.scores.shape == (0,) and s.keypoints.shape[0] == 0
    r = fpp.oks_nms(np.zeros((0, 5, 2)), np.zeros(0), sigmas=np.full(5, 0.1))
    assert r.keypoints.shape == (0, 5, 2)


@pytest.mark.parametrize("threshold", [-0.1, 1.5, float("inf")])
def test_oks_threshold_is_a_fraction(threshold):
    with pytest.raises(ValueError, match="threshold"):
        fpp.oks_nms(np.zeros((3, 17, 2)), [1.0, 2.0, 3.0], threshold=threshold)
    assert fpp.oks_nms(np.zeros((3, 17, 2)), [1.0, 2.0, 3.0], threshold=0.0).keep.size >= 1
    assert fpp.oks_nms(np.zeros((3, 17, 2)), [1.0, 2.0, 3.0], threshold=1.0).keep.tolist() == [2, 1, 0]


def test_carried_keypoints_may_hold_missing_values_and_no_keypoints():
    b = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
    kp = np.full((2, 17, 3), np.nan, np.float32)  # undetected joints: carried, never read
    r = fpp.nms(b, [0.9, 0.8], keypoints=kp)
    assert np.array_equal(r.keypoints, kp[r.keep], equal_nan=True)
    none = np.zeros((2, 0, 2), np.float32)
    assert fpp.nms(b, [0.9, 0.8], keypoints=none).keypoints.shape == (2, 0, 2)
    assert fpp.nms(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), keypoints=[]).keypoints.shape[0] == 0
    with pytest.raises(ValueError, match="NaN or inf"):  # the OKS functions still read the values
        fpp.oks_nms(kp, [0.9, 0.8])


def test_soft_oks_nan_scores_do_not_break_the_sort():
    # an area sum of -2 * spacing(1) makes the denominator 0 and the OKS of identical poses NaN
    eps = float(np.spacing(1))
    n = 300
    kpts = np.zeros((n, 17, 2))
    r = fpp.soft_oks_nms(kpts, np.linspace(1, 0.5, n), areas=np.full(n, -eps), max_det=None)
    assert sorted(r.keep.tolist()) == list(range(n)) and sorted(r.order.tolist()) == list(range(n))
    again = fpp.soft_oks_nms(kpts, np.linspace(1, 0.5, n), areas=np.full(n, -eps), max_det=None)
    assert np.array_equal(r.order, again.order)
