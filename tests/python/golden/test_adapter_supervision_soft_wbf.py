"""fpp.supervision soft-NMS and WBF vs the installed supervision (0.32.3 or 0.33)."""

import numpy as np
import pytest

pytest.importorskip("supervision")

import supervision as sv  # noqa: E402
from supervision.detection.utils.iou_and_nms import (  # noqa: E402
    OverlapMetric,
    box_soft_non_max_suppression,
    box_weighted_box_fusion,
)

import versions  # noqa: E402
import fastpipo.supervision as fsv  # noqa: E402
from benchmarks.harness import synthetic as datasets  # noqa: E402

from test_adapter_supervision import assert_same, make_detections  # noqa: E402


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("score_threshold", [None, 0.3])
@pytest.mark.parametrize("dataset", ["clustered", "seam"])
def test_with_soft_nms_matches(dtype, agnostic, score_threshold, dataset):
    det = make_detections(dataset, 1500, dtype)
    expected = det.with_soft_nms(sigma=0.5, class_agnostic=agnostic, score_threshold=score_threshold)
    got = fsv.with_soft_nms(det, sigma=0.5, class_agnostic=agnostic, score_threshold=score_threshold)
    assert_same(expected, got)
    assert np.array_equal(expected.tracker_id, got.tracker_id)
    for key in expected.data:
        assert np.array_equal(expected.data[key], got.data[key])
    assert expected.metadata == got.metadata
    # the input is not modified
    assert det.confidence.dtype == np.float32 and len(det) == 1500


def test_with_soft_nms_dtype_follows_supervision():
    det = make_detections("clustered", 300, np.float32)
    det.confidence = det.confidence.astype(np.float32)
    det.class_id = det.class_id.astype(np.int16)
    assert_same(det.with_soft_nms(), fsv.with_soft_nms(det))  # float32 stays float32 with small ints
    det.class_id = det.class_id.astype(np.int64)
    assert_same(det.with_soft_nms(), fsv.with_soft_nms(det))  # float64


@pytest.mark.parametrize("overlap_metric", ["IOU", "ios", OverlapMetric.IOS])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("columns", [5, 6])
def test_soft_nms_array_matches(overlap_metric, dtype, columns):
    arr = datasets.distinct_scores(datasets.dense_cluster(1200, seed=3), seed=1).astype(dtype)[:, :columns]
    expected = box_soft_non_max_suppression(arr, sigma=0.4, overlap_metric=OverlapMetric.from_value(overlap_metric))
    got = fsv.box_soft_non_max_suppression(arr, sigma=0.4, overlap_metric=overlap_metric)
    assert got.dtype == expected.dtype and np.array_equal(got, expected)


def test_soft_nms_array_fractional_categories():
    arr = datasets.distinct_scores(datasets.clustered(600, seed=5), seed=1).astype(np.float64)
    arr[:, 5] = arr[:, 5] * 0.5 + 0.25  # 0.25, 0.75, 1.25: grouped by exact value
    expected = box_soft_non_max_suppression(arr)
    assert np.array_equal(fsv.box_soft_non_max_suppression(arr), expected)


@pytest.mark.parametrize("num_models", [None, 3])
@pytest.mark.parametrize("with_class", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("overlap_metric", ["IOU", OverlapMetric.IOS])
def test_wbf_array_matches(num_models, with_class, dtype, overlap_metric):
    arr = datasets.clustered(1500, seed=9).astype(dtype)
    arr = arr if with_class else arr[:, :5]
    metric = OverlapMetric.from_value(overlap_metric)
    expected = box_weighted_box_fusion(arr, iou_threshold=0.45, overlap_metric=metric, num_models=num_models)
    got = fsv.box_weighted_box_fusion(arr, iou_threshold=0.45, overlap_metric=overlap_metric, num_models=num_models)
    assert got.dtype == expected.dtype and got.shape == expected.shape and np.array_equal(got, expected)


def test_wbf_array_fractional_and_negative_classes():
    arr = datasets.clustered(500, seed=2).astype(np.float64)
    arr[:, 5] = (arr[:, 5] - 1) * 0.5
    expected = box_weighted_box_fusion(arr)
    got = fsv.box_weighted_box_fusion(arr)
    assert np.array_equal(got, expected)


def test_wbf_array_raises_like_supervision():
    good = np.array([[0.0, 0.0, 10.0, 10.0, 0.9, 0], [1.0, 1.0, 11.0, 11.0, 0.8, 0]])
    bad_cases = [
        (np.array([[0, 0, 10, 10, -0.1, 0]], dtype=float), {}),
        (np.array([[0, 0, np.nan, 10, 0.5, 0]]), {}),
        (np.array([[5.0, 0, 1, 10, 0.5, 0]]), {}),
        (np.array([[0, 0, 10, 10, 0.5, np.inf]]), {}),
        (np.zeros((2, 4)), {}),
        (good, {"iou_threshold": 1.5}),
        (good, {"num_models": 0}),
        (good, {"overlap_metric": "giou"}),
    ]
    for arr, kwargs in bad_cases:
        with pytest.raises(ValueError) as expected:
            box_weighted_box_fusion(arr, **kwargs)
        with pytest.raises(ValueError) as got:
            fsv.box_weighted_box_fusion(arr, **kwargs)
        assert str(got.value) == str(expected.value)
    empty = np.zeros((0, 6), dtype=np.float32)
    assert fsv.box_weighted_box_fusion(empty).dtype == box_weighted_box_fusion(empty).dtype


def test_wbf_array_exact_path_matches():
    arr = np.array([[1e305, 1e305, 1.001e305, 1.001e305, 0.9, 0], [1.0001e305, 1e305, 1.0011e305, 1.001e305, 0.8, 0],
                    [3.0, 3.0, 4.0, 4.0, 0.5, 1], [3.0, 3.0, 4.0, 4.1, 1e-310, 1]])
    assert np.array_equal(fsv.box_weighted_box_fusion(arr), box_weighted_box_fusion(arr))


def test_with_soft_nms_inf_delegates():
    det = make_detections("clustered", 200, np.float64, extras=False)
    conf = det.confidence.copy()
    conf[7] = np.inf
    det.confidence = conf
    assert_same(det.with_soft_nms(), fsv.with_soft_nms(det))
    # supervision's Detections rejects an infinite coordinate itself: same error through the adapter
    xyxy = det.xyxy.copy()
    xyxy[3, 2] = np.inf
    det.xyxy = xyxy
    with pytest.raises(ValueError) as expected:
        det.with_soft_nms()
    with pytest.raises(ValueError) as got:
        fsv.with_soft_nms(det)
    assert str(got.value) == str(expected.value)
    # the array function delegates, and gets supervision's defined result for an infinite box
    arr = np.hstack([xyxy, conf[:, None], det.class_id[:, None]])
    assert np.array_equal(fsv.box_soft_non_max_suppression(arr), box_soft_non_max_suppression(arr))


def test_with_soft_nms_nan_raises():
    det = make_detections("clustered", 50, np.float64, extras=False)
    conf = det.confidence.copy()
    conf[2] = np.nan
    det.confidence = conf
    with pytest.raises(ValueError, match="NaN"):
        fsv.with_soft_nms(det)
    det = make_detections("clustered", 50, np.float64, extras=False)
    xyxy = det.xyxy.copy()
    xyxy[1, 0] = np.nan
    det.xyxy = xyxy
    with pytest.raises(ValueError, match="NaN"):
        fsv.with_soft_nms(det)
    arr = np.hstack([det.xyxy, det.confidence[:, None], det.class_id[:, None]])
    with pytest.raises(ValueError, match="NaN"):
        fsv.box_soft_non_max_suppression(arr)
    with pytest.raises(ValueError, match="sigma"):
        fsv.with_soft_nms(make_detections("clustered", 20, np.float64), sigma=float("nan"))
    # sigma = inf is accepted: no decay
    good = make_detections("clustered", 20, np.float64)
    assert_same(good.with_soft_nms(sigma=np.inf), fsv.with_soft_nms(good, sigma=np.inf))


def test_with_soft_nms_mask_matches_supervision():
    det = make_detections("clustered", 30, np.float64, extras=False)
    masks = np.zeros((30, 20, 20), dtype=bool)
    for i in range(30):
        masks[i, i % 10 : i % 10 + 8, 2:12] = True
    det.mask = masks
    assert_same(det.with_soft_nms(), fsv.with_soft_nms(det))


def test_with_soft_nms_edge_cases():
    empty = sv.Detections.empty()
    assert fsv.with_soft_nms(empty) is empty
    det = make_detections("clustered", 10, np.float32, extras=False)
    det.confidence = None
    with pytest.raises(ValueError):
        fsv.with_soft_nms(det)
    det = make_detections("clustered", 10, np.float32, extras=False)
    det.class_id = None
    with pytest.raises(ValueError):
        fsv.with_soft_nms(det)
    assert_same(det.with_soft_nms(class_agnostic=True), fsv.with_soft_nms(det, class_agnostic=True))
    with pytest.raises(ValueError, match="sigma"):
        fsv.with_soft_nms(make_detections("clustered", 10, np.float32), sigma=0)


# ---- the installed version decides the rule, the options and the warnings ----


def _forbid_public_kernels(monkeypatch):
    """supervision 0.33 deprecates its public array kernels: a call from fastpipo.supervision would warn the user."""
    import supervision.detection.overlap.nms as nms

    def boom(*args, **kwargs):
        raise AssertionError("a deprecated supervision array function was called")

    for name in ("box_soft_non_max_suppression", "oriented_box_soft_non_max_suppression", "box_weighted_box_fusion",
                 "mask_soft_non_max_suppression"):
        monkeypatch.setattr(nms, name, boom)
    import supervision.detection.utils.iou_and_nms as old

    for name in ("box_soft_non_max_suppression", "oriented_box_soft_non_max_suppression", "box_weighted_box_fusion",
                 "mask_soft_non_max_suppression"):
        monkeypatch.setattr(old, name, boom, raising=False)


@pytest.mark.skipif(not versions.sv_033(), reason="supervision 0.32.3 does not deprecate its array functions")
def test_array_drop_ins_do_not_call_deprecated_functions(monkeypatch):
    arr = datasets.distinct_scores(datasets.clustered(200, seed=5), seed=1).astype(np.float32)
    corners = np.stack([arr[:, [0, 1]], arr[:, [2, 1]], arr[:, [2, 3]], arr[:, [0, 3]]], 1).astype(np.float32)
    inf = arr.copy()
    inf[3, 4] = np.inf
    expected = {
        "soft": box_soft_non_max_suppression(arr),
        "wbf": box_weighted_box_fusion(arr),
        "soft_inf": box_soft_non_max_suppression(inf),
        "soft_empty": box_soft_non_max_suppression(arr[:0]),
    }
    from supervision.detection.utils.iou_and_nms import oriented_box_soft_non_max_suppression

    expected["obb"] = oriented_box_soft_non_max_suppression(arr, corners)
    _forbid_public_kernels(monkeypatch)
    assert np.array_equal(fsv.box_soft_non_max_suppression(arr), expected["soft"])
    assert np.array_equal(fsv.box_weighted_box_fusion(arr), expected["wbf"])
    assert np.array_equal(fsv.box_soft_non_max_suppression(inf), expected["soft_inf"], equal_nan=True)
    assert fsv.box_soft_non_max_suppression(arr[:0]).shape == expected["soft_empty"].shape
    assert np.array_equal(fsv.oriented_box_soft_non_max_suppression(arr, corners), expected["obb"])


def test_with_soft_nms_inf_delegates_to_the_method_and_equals_it():
    det = make_detections("clustered", 60, np.float64)
    det.confidence = det.confidence.copy()
    det.confidence[2] = np.inf
    assert_same(det.with_soft_nms(), fsv.with_soft_nms(det))


def test_overlap_options_follow_the_installed_supervision():
    det = make_detections("clustered", 80, np.float32)
    if versions.sv_033():
        with pytest.raises(ValueError):
            det.with_nms(overlap_on="mask")  # no masks: the reference's error
        with pytest.raises(ValueError):
            fsv.with_nms(det, overlap_on="mask")
        assert_same(det.with_nms(overlap_on="box"), fsv.with_nms(det, overlap_on="box"))
        assert_same(det.with_nmm(overlap_on="BOX"), fsv.with_nmm(det, overlap_on="BOX"))
        assert_same(
            det.with_soft_nms(overlap_on="box", overlap_metric="IOS"),
            fsv.with_soft_nms(det, overlap_on="box", overlap_metric="IOS"),
        )
        assert_same(det.with_soft_nms(overlap_metric=OverlapMetric.IOS), fsv.with_soft_nms(det, overlap_metric="ios"))
    else:
        for function in (fsv.with_nms, fsv.with_nmm, fsv.with_soft_nms):
            with pytest.raises(TypeError, match="overlap_on"):
                function(det, overlap_on="box")
        with pytest.raises(TypeError, match="overlap_metric"):
            fsv.with_soft_nms(det, overlap_metric="IOS")


@pytest.mark.skipif(not versions.sv_033(), reason="overlap_on exists from supervision 0.33")
def test_overlap_on_with_masks_oriented_boxes_and_the_enum():
    from test_adapter_supervision import assert_same_obb, make_obb_detections
    from test_adapter_supervision_masks import make as make_masks
    from test_adapter_supervision_masks import assert_same as assert_same_masks

    masked = make_masks(40, 3, compact=False)
    for value in ("mask", "MASK", sv.OverlapOn.MASK, "box", sv.OverlapOn.BOX):  # "box" ignores the masks
        for name, kwargs in (("with_nms", {}), ("with_nmm", {}), ("with_soft_nms", {"overlap_metric": "ios"})):
            expected = getattr(masked, name)(overlap_on=value, **kwargs)
            got = getattr(fsv, name)(masked, overlap_on=value, **kwargs)
            assert_same_masks(expected, got)
    oriented = make_obb_detections(60, np.float32)
    for name in ("with_nms", "with_nmm", "with_soft_nms"):
        assert_same_obb(getattr(oriented, name)(overlap_on="box"), getattr(fsv, name)(oriented, overlap_on="box"))
    with pytest.raises(ValueError):
        oriented.with_nms(overlap_on="mask")
    with pytest.raises(ValueError):
        fsv.with_nms(oriented, overlap_on="mask")
    with pytest.raises(ValueError):
        fsv.with_nms(oriented, overlap_on="nonsense")


@pytest.mark.skipif(not versions.sv_033(), reason="supervision 0.32.3 does not deprecate its array functions")
def test_with_soft_nms_inf_confidence_emits_no_warning_from_fastpipo():
    import warnings

    det = make_detections("clustered", 60, np.float64)
    det.confidence = det.confidence.copy()
    det.confidence[2] = np.inf
    det.with_soft_nms()  # supervision's own call: any once-only warning has been emitted before the next one
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fsv.with_soft_nms(det)
    assert [str(w.message)[:60] for w in caught if w.filename.endswith("fastpipo/supervision.py")] == []
