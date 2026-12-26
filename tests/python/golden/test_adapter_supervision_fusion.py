"""`fpp.supervision.with_fusion` equals `Detections.with_fusion` (supervision 0.34 and later): every field, the groups,
the dtypes, the errors."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sv = pytest.importorskip("supervision")
if not hasattr(sv.Detections, "with_fusion"):
    pytest.skip("this supervision has no Detections.with_fusion", allow_module_level=True)

import fastpipo.supervision as fs  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

pytestmark = pytest.mark.filterwarnings("ignore:.*class_id.*to promote")


def detections(rng, n, box=np.float32, score=np.float32, ties=False, sizes=(8, 60)):
    centers = rng.uniform(40, 260, (max(1, n // 5), 2))
    xy = centers[rng.integers(0, len(centers), n)] + rng.normal(0, 5, (n, 2))
    wh = rng.uniform(*sizes, (n, 2))
    conf = rng.choice([0.0, 0.25, 0.5, 0.75], n) if ties else (rng.permutation(n) + 1) / (n + 1)
    return sv.Detections(
        xyxy=np.concatenate([xy - wh / 2, xy + wh / 2], 1).astype(box),
        confidence=conf.astype(score),
        class_id=rng.integers(0, 3, n),
        tracker_id=np.arange(n) * 3,
        data={"class_name": np.array([f"c{i}" for i in range(n)]), "v": rng.random((n, 2)), "l": list(range(n))},
        metadata={"camera": "a"},
    )


def assert_same(want, got):
    (want, want_groups), (got, got_groups) = want, got
    assert got_groups == want_groups
    assert type(got) is type(want)
    for name in ("xyxy", "confidence", "class_id", "tracker_id"):
        w, g = getattr(want, name), getattr(got, name)
        assert (w is None) == (g is None), name
        if w is not None:
            assert g.dtype == w.dtype, name
            np.testing.assert_array_equal(g, w, err_msg=name)
    assert (want.mask is None) == (got.mask is None)
    if want.mask is not None:
        assert type(got.mask) is type(want.mask)
        if isinstance(want.mask, sv.CompactMask):  # the same encoding, not only the same pixels
            np.testing.assert_array_equal(got.mask.offsets, want.mask.offsets)
            np.testing.assert_array_equal(got.mask._crop_shapes, want.mask._crop_shapes)
            for w, g in zip(want.mask._rles, got.mask._rles, strict=True):
                np.testing.assert_array_equal(g, w)
        np.testing.assert_array_equal(np.asarray(got.mask), np.asarray(want.mask))
        assert np.asarray(got.mask).dtype == np.asarray(want.mask).dtype
    assert set(got.data) == set(want.data)
    for key, w in want.data.items():
        assert type(got.data[key]) is type(w)
        np.testing.assert_array_equal(np.asarray(got.data[key]), np.asarray(w), err_msg=key)
        assert np.asarray(got.data[key]).dtype == np.asarray(w).dtype
    assert got.metadata == want.metadata


def both(d, **kwargs):
    want = d.with_fusion(**kwargs, return_groups=True)
    got = fs.with_fusion(d, **kwargs, return_groups=True)
    assert_same(want, got)
    return want


@pytest.fixture
def no_reference_fusion(monkeypatch):
    """Fails when the adapter hands more than one row to supervision's own method."""
    own = sv.Detections.with_fusion

    def guarded(self, *args, **kwargs):
        assert len(self) <= 1, "the adapter delegated"
        return own(self, *args, **kwargs)

    def use():
        monkeypatch.setattr(sv.Detections, "with_fusion", guarded)

    return use


@pytest.mark.parametrize("seed", range(40))
def test_boxes(seed):
    rng = np.random.default_rng(seed)
    d = detections(
        rng, int(rng.choice([1, 2, 30, 150])), rng.choice([np.float32, np.float64]), rng.choice([np.float32, np.float64]),
        ties=seed % 4 == 0,
    )
    if seed % 5 == 0:
        d.class_id = d.class_id.astype(np.int16)
    both(
        d,
        threshold=float(rng.choice([0, 0.3, 0.55, 1])),
        class_agnostic=bool(rng.random() < 0.3),
        overlap_metric=[sv.OverlapMetric.IOU, sv.OverlapMetric.IOS, "ios"][int(rng.integers(3))],
        overlap_on=[None, "box", sv.OverlapOn.BOX][int(rng.integers(3))],
        num_models=None if rng.random() < 0.5 else int(rng.integers(1, 5)),
    )


def test_boxes_are_fused_by_fastpipo(no_reference_fusion):
    d = detections(np.random.default_rng(0), 60)
    want = d.with_fusion(0.4, num_models=2, return_groups=True)
    no_reference_fusion()
    assert_same(want, fs.with_fusion(d, 0.4, num_models=2, return_groups=True))


def test_without_groups_the_detections_come_back_alone():
    d = detections(np.random.default_rng(1), 20)
    assert isinstance(fs.with_fusion(d), sv.Detections)
    np.testing.assert_array_equal(fs.with_fusion(d).xyxy, d.with_fusion().xyxy)


def test_the_input_is_not_changed():
    d = detections(np.random.default_rng(2), 40)
    before = [d.xyxy.copy(), d.confidence.copy(), d.class_id.copy()]
    fs.with_fusion(d, 0.3).xyxy[:] = 0
    for a, b in zip(before, [d.xyxy, d.confidence, d.class_id], strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_dtype_warning_of_supervision_is_kept():
    d = detections(np.random.default_rng(3), 20)  # float32 boxes and int64 class ids
    with warnings.catch_warnings(record=True) as want:
        warnings.simplefilter("always")
        d.with_fusion()
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        fs.with_fusion(d)
    assert [str(w.message) for w in got] == [str(w.message) for w in want]


def test_empty():
    d = sv.Detections.empty()
    assert fs.with_fusion(d) is d
    assert fs.with_fusion(d, return_groups=True) == (d, [])


def test_scores_that_need_exact_arithmetic():
    d = detections(np.random.default_rng(4), 30, np.float64, np.float64)
    d.confidence[::7] = 5e-324
    both(d, threshold=0.3)
    d.xyxy *= 1e305
    both(d, threshold=0.3)


ERRORS = {
    "threshold": dict(threshold=1.5),
    "num_models": dict(num_models=0),
    "metric": dict(overlap_metric="giou"),
    "overlap_on": dict(overlap_on="circle"),
    "no mask": dict(overlap_on="mask"),
    "box_weights": dict(box_weights="area"),
    "sources alone": dict(sources=np.zeros(20, int)),
    "weights alone": dict(source_weights=[1, 2]),
    "can_seed": dict(can_seed=np.ones(20)),
}


def assert_same_error(d, kwargs):
    with pytest.raises(ValueError) as want:
        d.with_fusion(**kwargs)
    with pytest.raises(ValueError) as got:
        fs.with_fusion(d, **kwargs)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("name", ERRORS)
def test_bad_arguments(name):
    assert_same_error(detections(np.random.default_rng(5), 20), ERRORS[name])


@pytest.mark.parametrize("field", ["confidence", "class_id", "negative", "unordered"])
def test_bad_detections(field):
    d = detections(np.random.default_rng(6), 20)
    if field in ("confidence", "class_id"):
        setattr(d, field, None)
    elif field == "negative":
        d.confidence[3] = -0.5
    else:
        d.xyxy[4, 0] = d.xyxy[4, 2] + 1
    assert_same_error(d, {})


# ---------------------------------------------------------------------------------------------------------------------
# sources, source_weights, box_weights, can_seed; oriented boxes; masks

SIDE = 300


def with_corners(rng, d, dtype=np.float64, flat=False):
    """The boxes of ``d`` turned by up to half a radian, a few by a quarter turn."""
    n = len(d)
    centre, half = (d.xyxy[:, :2] + d.xyxy[:, 2:]) / 2, (d.xyxy[:, 2:] - d.xyxy[:, :2]) / 2
    angle = rng.uniform(-0.5, 0.5, n) + rng.choice([0, 0, 0, np.pi / 2], n)
    unit = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)[None] * half[:, None]
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    corners = np.stack([unit[..., 0] * c - unit[..., 1] * s, unit[..., 0] * s + unit[..., 1] * c], -1) + centre[:, None]
    corners = corners.astype(dtype)
    d.data["xyxyxyxy"] = corners.reshape(n, 8) if flat else corners
    d.xyxy = np.concatenate([corners.min(1), corners.max(1)], 1).astype(d.xyxy.dtype)
    return d


def with_masks(rng, d, compact):
    masks = np.zeros((len(d), SIDE, SIDE), bool)
    for mask, (x1, y1, x2, y2) in zip(masks, d.xyxy.round().astype(int).clip(0, SIDE), strict=True):
        mask[y1:y2, x1:x2] = rng.random((y2 - y1, x2 - x1)) < rng.choice([0.7, 0.95, 1.0])
    masks[rng.random(len(d)) < 0.05] = False  # an empty mask joins nothing
    d.mask = sv.CompactMask.from_dense(masks, d.xyxy.clip(0, SIDE), (SIDE, SIDE)) if compact else masks
    return d


def random_options(rng, n):
    """Every option of the method, each present about half of the time."""
    models = int(rng.integers(1, 5))
    options = dict(
        threshold=float(rng.choice([0, 0.2, 0.4, 0.6, 1])),
        class_agnostic=bool(rng.random() < 0.3),
        overlap_metric=[sv.OverlapMetric.IOU, "IOS"][int(rng.integers(2))],
        box_weights=["confidence", "uniform", sv.detection.overlap.nms.FusionBoxWeights.UNIFORM][int(rng.integers(3))],
    )
    if rng.random() < 0.7:
        options.update(num_models=models)
        if rng.random() < 0.8:
            sources = rng.integers(0, models, n)
            options.update(sources=sources.tolist() if rng.random() < 0.3 else sources.astype(rng.choice([np.int64, np.uint8])))
            if rng.random() < 0.6:
                options.update(source_weights=rng.choice([0.5, 0.7, 1, 3], models).tolist())
    if rng.random() < 0.4:
        options.update(can_seed=rng.random(n) < rng.choice([0, 0.3, 0.8]))
    return options


def random_detections(rng, geometry):
    n = int(rng.choice([1, 2, 25, 90]))
    d = detections(rng, n, rng.choice([np.float32, np.float64]), rng.choice([np.float32, np.float64]), ties=rng.random() < 0.3,
                   sizes=(8, 60) if geometry == "box" else (30, 45))
    if geometry == "obb":
        return with_corners(rng, d, rng.choice([np.float32, np.float64]), flat=rng.random() < 0.3)
    return d if geometry == "box" else with_masks(rng, d, compact=geometry == "compact")


GEOMETRIES = ["box", "obb", "dense", "compact"]


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("seed", range(50))
def test_all_options(seed, geometry):
    rng = np.random.default_rng([seed, GEOMETRIES.index(geometry)])
    d = random_detections(rng, geometry)
    both(d, **random_options(rng, len(d)))


@pytest.mark.parametrize("compact", [False, True])
def test_masks_grouped_by_their_boxes(compact):
    rng = np.random.default_rng(7)
    both(with_masks(rng, detections(rng, 40), compact), threshold=0.4, overlap_on="box", num_models=2)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_options_are_computed_by_fastpipo(geometry, no_reference_fusion):
    if geometry == "obb" and fs._matmul_fma() is None:
        pytest.skip("NumPy's matrix product uses neither of the two arithmetics here")
    rng = np.random.default_rng(8)
    d = random_detections(rng, geometry)
    while len(d) < 25:
        d = random_detections(rng, geometry)
    n = len(d)
    options = dict(threshold=0.3, num_models=3, sources=rng.integers(0, 3, n), source_weights=[1, 0.7, 2],
                   can_seed=rng.random(n) < 0.8)
    want = d.with_fusion(**options, return_groups=True)
    assert max(map(len, want[1])) > 1
    no_reference_fusion()
    assert_same(want, fs.with_fusion(d, **options, return_groups=True))


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_scores_far_apart(geometry):
    """Votes and sums that need more than 128 bits, or exact fractions, are left to supervision."""
    rng = np.random.default_rng(9)
    d = random_detections(rng, geometry)
    while len(d) < 25:
        d = random_detections(rng, geometry)
    d.confidence = d.confidence.astype(np.float64)
    for small in (1e-12, 1e-45, 1e-300, 5e-324):
        d.confidence[::3] *= small
        for weights in ("confidence", "uniform"):
            both(d, threshold=0.2, box_weights=weights, num_models=2, sources=np.arange(len(d)) % 2, source_weights=[1, 0.3])


def test_votes_that_tie_keep_the_pixel():
    masks = np.zeros((3, 20, 20), bool)
    masks[0, 2:10, 2:10] = masks[1, 2:10, 3:11] = masks[2, 3:11, 2:10] = True
    d = sv.Detections(np.array([[2, 2, 10, 10], [3, 2, 11, 10], [2, 3, 10, 11]], float), mask=masks,
                      confidence=np.array([0.5, 0.25, 0.25]), class_id=np.zeros(3, int))
    for weights in ("confidence", "uniform"):
        both(d, threshold=0.3, box_weights=weights)


def test_votes_that_keep_no_pixel_give_the_seed():
    masks = np.zeros((4, 12, 12), bool)
    for k in range(4):
        masks[k, 0, k * 3 : k * 3 + 3] = True
        masks[k, 1, 0] = True
    masks[0, 1, 0] = False
    d = sv.Detections(np.tile([0.0, 0, 12, 2], (4, 1)), mask=masks, confidence=np.array([0.5, 0.49, 0.48, 0.47]),
                      class_id=np.zeros(4, int))
    both(d, threshold=0.0, box_weights="uniform")
    both(d, threshold=0.0, overlap_metric="IOS")


@pytest.mark.parametrize("kwargs", [
    dict(sources=[0, 1]), dict(sources=np.zeros(25)), dict(sources=np.full(25, 3)), dict(sources=np.full(25, -1)),
    dict(sources=np.zeros(25, int), source_weights=[1, 2]), dict(sources=np.zeros(25, int), source_weights=[1, 0, 1]),
    dict(sources=np.zeros(25, int), source_weights=[1, 1e40, 1]), dict(can_seed=np.ones(24, bool)),
])
def test_bad_sources(kwargs):
    assert_same_error(detections(np.random.default_rng(10), 25), dict(num_models=3, **kwargs))


def test_masks_with_oriented_boxes_are_an_error():
    rng = np.random.default_rng(11)
    assert_same_error(with_masks(rng, with_corners(rng, detections(rng, 10)), False), {})


@pytest.mark.parametrize("scale", [1.7e308, 1e-320])
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_weighted_scores_that_need_exact_arithmetic(geometry, scale):
    """With source weights supervision adds the scores as exact fractions when a float sum could overflow or lose a term."""
    for seed in range(12):
        rng = np.random.default_rng([seed, 11])
        d = detections(rng, 14, np.float64, np.float64, sizes=(30, 45))
        if geometry == "obb":
            d = with_corners(rng, d)
        elif geometry != "box":
            d = with_masks(rng, d, geometry == "compact")
        d.confidence = d.confidence * scale
        options = dict(threshold=0.2, num_models=3, sources=rng.integers(0, 3, 14), source_weights=[1.0, 0.3, 4e-5],
                       return_groups=True)
        with np.errstate(all="ignore"):
            assert_same(d.with_fusion(**options), fs.with_fusion(d, **options))
