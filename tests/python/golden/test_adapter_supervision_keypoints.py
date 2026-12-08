"""fastpipo.supervision key_points_with_nms (supervision 0.32.3 `KeyPoints.with_nms`) and key_points_with_oks_nms."""

import numpy as np
import pytest

import fastpipo as fpp
import fastpipo.supervision as fsv

sv = pytest.importorskip("supervision")


def make_key_points(n=200, k=17, seed=0, visible=False, classes=True, conf_dtype=np.float64, with_data=True, d=2):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(50, 450, (max(n // 5, 1), 1, 2))
    which = rng.integers(0, centers.shape[0], n)
    xy = centers[which] + rng.uniform(-40, 40, (n, k, 2)) * rng.uniform(0.5, 1.5, (n, 1, 1))
    xy = xy.astype(np.float32)
    zero = rng.random((n, k)) < 0.08
    xy[zero] = 0.0  # supervision's "missing joint" marker
    nan = rng.random((n, k)) < 0.04
    xy[nan] = np.nan
    if d == 3:
        xy = np.concatenate([xy, rng.uniform(0, 1, (n, k, 1)).astype(np.float32)], axis=2)
    all_zero = rng.random(n) < 0.05
    xy[all_zero, :, :2] = 0.0  # skeletons without any valid keypoint: zero box, they pass through
    return sv.KeyPoints(
        xy=xy,
        class_id=rng.integers(0, 3, n) if classes else None,
        keypoint_confidence=rng.random((n, k)).astype(np.float32),
        detection_confidence=(rng.permutation(n) / n + 0.01).astype(conf_dtype),
        visible=(rng.random((n, k)) < 0.8) if visible else None,
        data={"name": np.array([f"p{i}" for i in range(n)])} if with_data else {},
    )


def dense_xy(kp):
    """The skeletons' xy without missing joints (no zeros, no NaN): the plain array functions see what the adapter sees."""
    xy = np.nan_to_num(np.asarray(kp.xy, np.float32), nan=1.0)
    xy[xy == 0] = 1.0
    return xy


def assert_same(a, b):
    assert np.array_equal(a.xy, b.xy, equal_nan=True) and a.xy.dtype == b.xy.dtype
    for name in ("class_id", "keypoint_confidence", "detection_confidence", "visible"):
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            assert np.array_equal(x, y) and x.dtype == y.dtype, name
    assert a.data.keys() == b.data.keys()
    for key in a.data:
        assert np.array_equal(a.data[key], b.data[key])


@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("class_agnostic", [False, True])
@pytest.mark.parametrize("metric", ["IOU", "IOS"])
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.8])
def test_with_nms_equals_supervision(visible, class_agnostic, metric, threshold):
    kp = make_key_points(visible=visible, seed=int(threshold * 10))
    ref = kp.with_nms(threshold=threshold, class_agnostic=class_agnostic, overlap_metric=sv.OverlapMetric(metric))
    got = fsv.key_points_with_nms(kp, threshold, class_agnostic, metric)
    assert len(got) < len(kp)
    assert_same(got, ref)


def test_with_nms_variants():
    for kp in (
        make_key_points(classes=False, seed=1),
        make_key_points(conf_dtype=np.float32, seed=2),
        make_key_points(with_data=False, seed=3, d=3),
        make_key_points(n=1, seed=4),
    ):
        agnostic = kp.class_id is None
        ref = kp.with_nms(threshold=0.4, class_agnostic=agnostic)
        assert_same(fsv.key_points_with_nms(kp, 0.4, agnostic), ref)
    # the enum is accepted as supervision does
    kp = make_key_points(seed=5)
    assert_same(fsv.key_points_with_nms(kp, 0.5, False, sv.OverlapMetric.IOS), kp.with_nms(0.5, False, sv.OverlapMetric.IOS))


def test_with_nms_empty_and_errors():
    empty = sv.KeyPoints.empty()
    assert fsv.key_points_with_nms(empty) is empty
    kp = make_key_points(n=10)
    no_conf = sv.KeyPoints(xy=kp.xy, class_id=kp.class_id)
    cases = [
        (no_conf, dict(threshold=0.5)),
        (sv.KeyPoints(xy=kp.xy, detection_confidence=kp.detection_confidence), dict(threshold=0.5)),
        (kp, dict(threshold=1.5)),
        (kp, dict(threshold=-0.1)),
    ]
    for k, kw in cases:
        with pytest.raises(ValueError) as ref:
            k.with_nms(**kw)
        with pytest.raises(ValueError) as got:
            fsv.key_points_with_nms(k, **kw)
        assert str(got.value) == str(ref.value)


# ---- OKS ----


def test_key_points_with_oks_nms_equals_the_array_function():
    kp = make_key_points(n=120, seed=7)
    xy = dense_xy(kp)
    kp = sv.KeyPoints(xy=xy, class_id=kp.class_id, keypoint_confidence=kp.keypoint_confidence,
                      detection_confidence=kp.detection_confidence, data=kp.data)
    got = fsv.key_points_with_oks_nms(kp, 0.7)
    ref = fpp.oks_nms(xy, kp.detection_confidence, threshold=0.7, areas=fsv._box_areas(kp))
    assert 0 < len(got) < len(kp)
    assert_same(got, kp.select(np.sort(ref.keep)))


def test_key_points_with_oks_nms_visibility_and_sigmas():
    kp = make_key_points(n=80, k=5, seed=8)
    xy = dense_xy(kp)
    kp = sv.KeyPoints(xy=xy, class_id=kp.class_id, keypoint_confidence=kp.keypoint_confidence,
                      detection_confidence=kp.detection_confidence)
    sig = np.full(5, 0.06)
    got = fsv.key_points_with_oks_nms(kp, 0.6, sigmas=sig, visibility_threshold=0.3)
    arr = np.concatenate([xy, kp.keypoint_confidence[..., None]], axis=2)
    ref = fpp.oks_nms(arr, kp.detection_confidence, threshold=0.6, areas=fsv._box_areas(kp), sigmas=sig,
                      visibility_threshold=0.3)
    assert_same(got, kp.select(np.sort(ref.keep)))
    with pytest.raises(ValueError, match="keypoint_confidence"):
        fsv.key_points_with_oks_nms(sv.KeyPoints(xy=xy, detection_confidence=kp.detection_confidence), 0.6, sigmas=sig,
                                    visibility_threshold=0.3)


def test_key_points_with_oks_nms_soft_rescores_confidence():
    kp = make_key_points(n=60, seed=9)
    xy = dense_xy(kp)
    kp = sv.KeyPoints(xy=xy, detection_confidence=kp.detection_confidence)
    got = fsv.key_points_with_oks_nms(kp, 0.9, soft=True, max_det=10)
    ref = fpp.soft_oks_nms(xy, kp.detection_confidence, sigma=0.9, max_det=10, areas=fsv._box_areas(kp))
    assert len(got) == 10
    assert np.array_equal(got.xy, xy[ref.keep])
    assert np.array_equal(got.detection_confidence, ref.scores[ref.keep])
    assert got.detection_confidence.dtype == kp.detection_confidence.dtype


def test_key_points_with_oks_nms_excludes_missing_joints_like_the_box():
    # (0, 0), non-finite and invisible joints are missing: the area already ignores them, so the OKS does too
    rng = np.random.default_rng(11)
    n, k = 40, 17
    base = rng.uniform(100, 300, (n // 4, 1, 2)) + rng.uniform(-30, 30, (n // 4, k, 2))
    xy = (base[rng.integers(0, n // 4, n)] + rng.normal(0, 3, (n, k, 2))).astype(np.float32)
    xy[rng.random((n, k)) < 0.15] = 0.0
    xy[rng.random((n, k)) < 0.05] = np.nan
    visible = rng.random((n, k)) < 0.9
    conf = (rng.permutation(n) / n + 0.01)
    kp = sv.KeyPoints(xy=xy, detection_confidence=conf, visible=visible)
    got = fsv.key_points_with_oks_nms(kp, 0.6)  # no ValueError for the NaN joints
    valid = ~np.all(xy == 0, axis=-1) & np.isfinite(xy).all(axis=-1) & visible
    clean = np.concatenate([np.where(valid[..., None], xy, 0.0), valid[..., None].astype(np.float32)], axis=2)
    ref = fpp.oks_nms(clean, conf, threshold=0.6, areas=fsv._box_areas(kp), visibility_threshold=0.5)
    assert_same(got, kp.select(np.sort(ref.keep)))
    assert 0 < len(got) < n
    # keypoint_confidence on top of validity
    kc = rng.random((n, k)).astype(np.float32)
    kp2 = sv.KeyPoints(xy=xy, detection_confidence=conf, visible=visible, keypoint_confidence=kc)
    got2 = fsv.key_points_with_oks_nms(kp2, 0.6, visibility_threshold=0.3)
    counted = valid & (kc > 0.3)
    clean2 = np.concatenate([np.where(valid[..., None], xy, 0.0), counted[..., None].astype(np.float32)], axis=2)
    ref2 = fpp.oks_nms(clean2, conf, threshold=0.6, areas=fsv._box_areas(kp2), visibility_threshold=0.5)
    assert_same(got2, kp2.select(np.sort(ref2.keep)))


def test_key_points_with_oks_nms_validation():
    kp = make_key_points(n=10, seed=10)
    xy = dense_xy(kp)
    kp = sv.KeyPoints(xy=xy, detection_confidence=kp.detection_confidence)
    with pytest.raises(ValueError, match="detection_confidence"):
        fsv.key_points_with_oks_nms(sv.KeyPoints(xy=xy), 0.9)
    with pytest.raises(TypeError, match="max_det"):
        fsv.key_points_with_oks_nms(kp, 0.9, max_det=5)
    empty = sv.KeyPoints.empty()
    assert fsv.key_points_with_oks_nms(empty) is empty
    with pytest.raises(ValueError, match="threshold"):
        fsv.key_points_with_oks_nms(kp, 1.5)
