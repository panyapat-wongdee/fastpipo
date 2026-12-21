"""fpp.supervision.with_nms / with_nmm vs Detections.with_nms / with_nmm (supervision 0.32.3)."""

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("supervision")

import supervision as sv  # noqa: E402

import fastpipo.supervision as fsv  # noqa: E402
from supervision import OverlapMetric  # noqa: E402
from benchmarks.harness import synthetic as datasets  # noqa: E402

import sahi_reference  # noqa: E402,F401  (the SAHI reference helpers, from benchmarks/harness/references.py)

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
    metric = OverlapMetric.IOS
    assert_same(getattr(det, fn)(0.4, False, metric), getattr(fsv, fn)(det, 0.4, False, metric))
    assert np.array_equal(det.xyxy, before[0]) and np.array_equal(det.confidence, before[1])


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_empty_returns_the_same_object(fn):
    det = sv.Detections.empty()
    assert getattr(fsv, fn)(det) is det


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_masks_match_supervision(fn):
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


# ---- oriented boxes -----------------------------------------------------------------------------


def make_obb_detections(n, dtype, seed=7, extras=True, conf_dtype=None, xyxy_dtype=None):
    corners, _, classes = datasets.obb_clustered(n, num_classes=3, seed=seed)
    corners = corners.astype(dtype)
    scores = ((np.random.default_rng(seed).permutation(n) + 1.0) / (n + 1.0)).astype(conf_dtype or dtype)
    env = np.stack(
        [corners[..., 0].min(-1), corners[..., 1].min(-1), corners[..., 0].max(-1), corners[..., 1].max(-1)], -1
    ).astype(xyxy_dtype or dtype)
    data = {"xyxyxyxy": corners}
    kw = {}
    if extras:
        data["class_name"] = np.array([f"c{int(c)}" for c in classes])
        data["area_id"] = np.arange(n) * 3
        kw = dict(tracker_id=np.arange(n, dtype=np.int64) + 1000, metadata={"source": "test"})
    return sv.Detections(xyxy=env, confidence=scores, class_id=classes, data=data, **kw)


def assert_same_obb(a, b):
    assert_same(a, b)
    assert a.data["xyxyxyxy"].dtype == b.data["xyxyxyxy"].dtype


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["IOU", "IOS"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_obb_matches_supervision(dtype, metric, agnostic, fn):
    metric = OverlapMetric.from_value(metric)  # supervision's OBB path rejects strings
    det = make_obb_detections(500, dtype)
    for threshold in (0.3, 0.5):
        expected = getattr(det, fn)(threshold=threshold, class_agnostic=agnostic, overlap_metric=metric)
        got = getattr(fsv, fn)(det, threshold=threshold, class_agnostic=agnostic, overlap_metric=metric)
        assert_same_obb(expected, got)
        assert len(got) < len(det)


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_obb_uses_the_fast_path(fn, monkeypatch):
    det = make_obb_detections(200, np.float32)
    assert fsv._fast_path(det, False)

    def boom(*a, **k):
        raise AssertionError("delegated to supervision")

    monkeypatch.setattr(fsv, "_delegate", boom)
    getattr(fsv, fn)(det, 0.5)


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
@pytest.mark.parametrize(
    "kw",
    [
        dict(conf_dtype=np.float64),  # float64 confidences with float32 corners would be rounded
        dict(xyxy_dtype=np.float64),  # xyxy dtype differs from the corners
    ],
    ids=["conf64", "xyxy64"],
)
def test_obb_mixed_dtype_delegates(fn, kw):
    det = make_obb_detections(300, np.float32, **kw)
    assert not fsv._fast_path(det, False)
    assert_same_obb(getattr(det, fn)(threshold=0.4), getattr(fsv, fn)(det, threshold=0.4))
    assert_same_obb(
        getattr(det, fn)(threshold=0.4, overlap_metric=OverlapMetric.IOS),
        getattr(fsv, fn)(det, threshold=0.4, overlap_metric="IOS"),
    )


@pytest.mark.parametrize("fn", ["with_nms", "with_nmm"])
def test_obb_malformed_corners_delegate(fn):
    det = make_obb_detections(50, np.float32, extras=False)
    det.data["xyxyxyxy"] = det.data["xyxyxyxy"].astype(np.int32)
    assert not fsv._fast_path(det, False)


@pytest.mark.filterwarnings("ignore:Detections returned by the callback")
@pytest.mark.filterwarnings("ignore:InferenceSlicer detected oriented bounding boxes")  # supervision 0.34
@pytest.mark.parametrize("filt,fn", [("NON_MAX_MERGE", "with_nmm"), ("NON_MAX_SUPPRESSION", "with_nms")])
@pytest.mark.parametrize("metric", ["IOU", "IOS"])
def test_obb_inference_slicer(filt, fn, metric):
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    counts = [int(c) for c in np.random.default_rng(1).integers(0, 80, 40)]
    all_scores = ((np.random.default_rng(2).permutation(sum(counts)) + 1.0) / (sum(counts) + 1.0)).astype(np.float32)
    starts = np.concatenate([[0], np.cumsum(counts)])

    def make_slicer(overlap_filter):
        calls = iter(range(len(counts)))

        def callback(_tile):
            i = next(calls)
            n = counts[i]
            corners, _, classes = datasets.obb_clustered(max(n, 1), num_classes=3, image_wh=(320, 320), seed=100 + i)
            corners, classes = corners[:n].astype(np.float32), classes[:n]
            env = np.stack(
                [corners[..., 0].min(-1), corners[..., 1].min(-1), corners[..., 0].max(-1), corners[..., 1].max(-1)],
                -1,
            ) if n else np.zeros((0, 4), np.float32)
            return sv.Detections(
                xyxy=env, confidence=all_scores[starts[i] : starts[i + 1]], class_id=classes,
                data={"xyxyxyxy": corners},
            )

        return sv.InferenceSlicer(
            callback=callback, slice_wh=(320, 320), overlap_wh=(100, 100), overlap_filter=overlap_filter,
            iou_threshold=0.4, overlap_metric=OverlapMetric.from_value(metric), thread_workers=1,
        )

    plain = make_slicer(sv.OverlapFilter.NONE)(image)
    expected = make_slicer(getattr(sv.OverlapFilter, filt))(image)
    assert plain.xyxy.dtype == np.float64 and plain.data["xyxyxyxy"].dtype == np.float64
    assert len(expected) < len(plain)
    got = getattr(fsv, fn)(plain, threshold=0.4, class_agnostic=False, overlap_metric=metric)
    assert_same_obb(expected, got)
