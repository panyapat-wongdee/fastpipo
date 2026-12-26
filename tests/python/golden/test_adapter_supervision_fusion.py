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


def detections(rng, n, box=np.float32, score=np.float32, ties=False):
    centers = rng.uniform(40, 260, (max(1, n // 5), 2))
    xy = centers[rng.integers(0, len(centers), n)] + rng.normal(0, 5, (n, 2))
    wh = rng.uniform(8, 60, (n, 2))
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
