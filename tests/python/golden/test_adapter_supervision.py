"""fpp.supervision.with_nms / with_nmm vs Detections.with_nms / with_nmm (supervision 0.32.3)."""

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("supervision")

import supervision as sv  # noqa: E402

import fastpipo.supervision as fsv  # noqa: E402
from benchmarks import datasets  # noqa: E402

import sahi_reference  # noqa: E402,F401  (puts benchmarks/python on sys.path)

DATASETS = ("uniform", "seam", "clustered", "mixed_scale")


def make_detections(dataset, n, dtype, seed=7, extras=True):
    arr = datasets.distinct_scores(getattr(datasets, dataset)(n, seed=seed), seed=2)
    kw = dict(
        xyxy=arr[:, :4].astype(dtype),
        confidence=arr[:, 4].copy(),
        class_id=arr[:, 5].astype(np.int64),
    )
    if extras:
        kw["tracker_id"] = np.arange(n, dtype=np.int64) + 1000
        kw["data"] = {"class_name": np.array([f"c{int(c)}" for c in arr[:, 5]]), "area_id": np.arange(n) * 3}
        kw["metadata"] = {"source": "test"}
    return sv.Detections(**kw)


def assert_same(a, b):
    assert len(a) == len(b)
    assert a.xyxy.dtype == b.xyxy.dtype and np.array_equal(a.xyxy, b.xyxy)
    assert a.confidence.dtype == b.confidence.dtype and np.array_equal(a.confidence, b.confidence)
    assert np.array_equal(a.class_id, b.class_id)
    assert (a.tracker_id is None and b.tracker_id is None) or np.array_equal(a.tracker_id, b.tracker_id)
    assert a.data.keys() == b.data.keys()
    for k in a.data:
        assert np.array_equal(a.data[k], b.data[k])
    assert a.metadata == b.metadata
    assert (a.mask is None) == (b.mask is None)


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["IOU", "IOS"])
@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dataset", DATASETS)
def test_matches_supervision(dataset, dtype, threshold, metric, agnostic, fn):
    det = make_detections(dataset, 800, dtype)
    expected = getattr(det, fn)(threshold=threshold, class_agnostic=agnostic, overlap_metric=metric)
    got = getattr(fsv, fn)(det, threshold=threshold, class_agnostic=agnostic, overlap_metric=metric)
    assert_same(expected, got)


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_without_optional_fields(fn):
    det = make_detections("uniform", 400, np.float32, extras=False)
    assert_same(getattr(det, fn)(0.5, False, "IOS"), getattr(fsv, fn)(det, 0.5, False, "IOS"))
    assert getattr(fsv, fn)(det, 0.5).tracker_id is None


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_overlap_metric_enum_and_inputs_unchanged(fn):
    det = make_detections("seam", 500, np.float32)
    before = (det.xyxy.copy(), det.confidence.copy())
    metric = sv.detection.utils.iou_and_nms.OverlapMetric.IOS
    assert_same(getattr(det, fn)(0.4, False, metric), getattr(fsv, fn)(det, 0.4, False, metric))
    assert np.array_equal(det.xyxy, before[0]) and np.array_equal(det.confidence, before[1])


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_empty_returns_the_same_object(fn):
    det = sv.Detections.empty()
    assert getattr(fsv, fn)(det) is det


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_masks_are_delegated(fn):
    masks = np.zeros((3, 20, 20), dtype=bool)
    masks[0, :10, :10] = masks[1, :10, :9] = True
    masks[2, 12:, 12:] = True
    det = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [0, 0, 9, 10], [12, 12, 20, 20]], dtype=np.float32),
        mask=masks, confidence=np.array([0.9, 0.8, 0.7], np.float32), class_id=np.array([0, 0, 0]),
    )
    expected = getattr(det, fn)(0.5)
    got = getattr(fsv, fn)(det, 0.5)
    assert len(got) == len(expected) and got.mask is not None
    assert np.array_equal(got.mask, expected.mask)


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_integer_boxes_are_delegated(fn):
    det = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [0, 0, 10, 9], [30, 30, 40, 40]], dtype=np.int32),
        confidence=np.array([0.9, 0.8, 0.7], np.float32), class_id=np.array([0, 0, 0]),
    )
    assert_same(getattr(det, fn)(0.5), getattr(fsv, fn)(det, 0.5))


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_error_cases_match_supervision(fn):
    xyxy = np.array([[0, 0, 10, 10], [0, 0, 10, 9]], dtype=np.float32)
    no_conf = sv.Detections(xyxy=xyxy, class_id=np.array([0, 0]))
    no_cls = sv.Detections(xyxy=xyxy, confidence=np.array([0.9, 0.8], np.float32))
    good = sv.Detections(xyxy=xyxy, confidence=np.array([0.9, 0.8], np.float32), class_id=np.array([0, 0]))
    for det, kw in [(no_conf, {}), (no_cls, {}), (good, {"threshold": 1.5}), (good, {"threshold": -0.1}),
                    (good, {"overlap_metric": "GIOU"})]:
        with pytest.raises(ValueError) as expected:
            getattr(det, fn)(**kw)
        with pytest.raises(ValueError) as got:
            getattr(fsv, fn)(det, **kw)
        # same exception type; the message comes from supervision whenever it is delegated
        assert type(expected.value) is type(got.value)
    # a missing class_id is fine when class-agnostic
    assert_same(getattr(no_cls, fn)(0.5, True), getattr(fsv, fn)(no_cls, 0.5, True))


def test_float64_confidence_with_float32_boxes_is_delegated():
    det = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [0, 0, 10, 5]], dtype=np.float32),
        confidence=np.array([0.9123456789, 0.6], np.float64), class_id=np.array([0, 0]),
    )
    assert_same(det.with_nmm(0.5), fsv.with_nmm(det, 0.5))


@pytest.mark.parametrize("all_merged", [True, False])
def test_with_nmm_float64_confidence_dtype(all_merged):
    """Merged groups get float32 confidences; with no singleton left the result is float32."""
    boxes = [[0, 0, 10, 10], [1, 0, 11, 10]] + ([] if all_merged else [[50, 50, 60, 60]])
    det = sv.Detections(
        xyxy=np.array(boxes, np.float64), confidence=np.linspace(0.9, 0.7, len(boxes)),
        class_id=np.zeros(len(boxes), int),
    )
    assert_same(det.with_nmm(0.5), fsv.with_nmm(det, 0.5))


def test_importing_the_adapter_does_not_import_supervision():
    code = "import sys, fastpipo, fastpipo.supervision; assert 'supervision' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
