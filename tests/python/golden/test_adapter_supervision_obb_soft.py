"""Oriented soft-NMS through fpp.supervision and merge_tiles vs supervision 0.32.3."""

import numpy as np
import pytest

pytest.importorskip("supervision")

import supervision as sv  # noqa: E402
from supervision import OverlapMetric  # noqa: E402
from sv_refs import ref  # noqa: E402

oriented_box_soft_non_max_suppression = ref("oriented_box_soft_non_max_suppression")

import versions  # noqa: E402
import fastpipo as fpp  # noqa: E402
import fastpipo.supervision as fsv  # noqa: E402
from benchmarks.harness import synthetic as datasets  # noqa: E402

from test_adapter_supervision import assert_same_obb, make_obb_detections  # noqa: E402


def _same_detections(expected, got):
    assert_same_obb(expected, got)
    assert np.array_equal(expected.tracker_id, got.tracker_id)
    for key in expected.data:
        assert np.array_equal(expected.data[key], got.data[key]), key
    assert expected.metadata == got.metadata


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("score_threshold", [None, 0.3])
def test_with_soft_nms_obb_matches(dtype, agnostic, score_threshold):
    det = make_obb_detections(500, dtype)
    expected = det.with_soft_nms(sigma=0.5, class_agnostic=agnostic, score_threshold=score_threshold)
    got = fsv.with_soft_nms(det, sigma=0.5, class_agnostic=agnostic, score_threshold=score_threshold)
    _same_detections(expected, got)
    assert got.confidence.dtype == np.float64
    assert det.confidence.dtype == dtype and len(det) == 500  # the input is not modified


def test_with_soft_nms_obb_uses_the_engine(monkeypatch):
    det = make_obb_detections(200, np.float32)
    calls = []
    real = fsv._soft_nms
    monkeypatch.setattr(fsv, "_soft_nms", lambda *a, **k: calls.append(1) or real(*a, **k))
    fsv.with_soft_nms(det)
    assert calls == [1]


def _delegation_cases():
    def mask(d):
        d.mask = np.zeros((len(d), 4, 4), dtype=bool)

    def corners16(d):
        d.data["xyxyxyxy"] = d.data["xyxyxyxy"].astype(np.float16)

    def corners_int(d):
        d.data["xyxyxyxy"] = np.round(d.data["xyxyxyxy"]).astype(np.int32)

    def float_class(d):
        d.class_id = d.class_id.astype(np.float64)

    def inf_corner(d):
        d.data["xyxyxyxy"] = d.data["xyxyxyxy"].copy()
        d.data["xyxyxyxy"][0, 0, 0] = np.inf

    def huge_class(d):
        d.class_id = d.class_id.astype(np.int64) + 2**60

    return {"mask": mask, "float16": corners16, "int": corners_int, "float_class": float_class,
            "inf": inf_corner, "huge_class": huge_class}


# The "inf" case is handed to supervision on purpose; its NumPy arithmetic on inf warns.
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("case", list(_delegation_cases()))
def test_with_soft_nms_obb_delegation_matrix(case, monkeypatch):
    det = make_obb_detections(60, np.float32, extras=False)
    _delegation_cases()[case](det)
    calls = []
    real = fsv._soft_nms
    monkeypatch.setattr(fsv, "_soft_nms", lambda *a, **k: calls.append(1) or real(*a, **k))
    try:
        expected = det.with_soft_nms()
    except Exception as exc:  # noqa: BLE001  (the same error must come out of the adapter)
        with pytest.raises(type(exc)):
            fsv.with_soft_nms(det)
    else:
        got = fsv.with_soft_nms(det)
        assert np.array_equal(expected.confidence, got.confidence, equal_nan=True)
    assert calls == [], "delegated input reached the FastPiPo engine"


def test_with_soft_nms_obb_agnostic_without_class_ids_uses_the_engine(monkeypatch):
    det = make_obb_detections(80, np.float32, extras=False)
    det.class_id = None
    calls = []
    real = fsv._soft_nms
    monkeypatch.setattr(fsv, "_soft_nms", lambda *a, **k: calls.append(1) or real(*a, **k))
    got = fsv.with_soft_nms(det, class_agnostic=True)
    assert calls == [1]
    assert np.array_equal(got.confidence, det.with_soft_nms(class_agnostic=True).confidence)


def test_with_soft_nms_obb_nan_raises():
    det = make_obb_detections(30, np.float32, extras=False)
    det.data["xyxyxyxy"] = det.data["xyxyxyxy"].copy()
    det.data["xyxyxyxy"][3, 1, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fsv.with_soft_nms(det)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("columns", [5, 6])
@pytest.mark.parametrize("metric", ["IOU", "ios", OverlapMetric.IOS])
def test_array_dropin_obb_matches(dtype, columns, metric):
    det = make_obb_detections(400, dtype, extras=False)
    cols = [det.xyxy, det.confidence[:, None]] + ([det.class_id[:, None].astype(dtype)] if columns == 6 else [])
    predictions = np.hstack(cols)
    corners = det.data["xyxyxyxy"]
    expected = oriented_box_soft_non_max_suppression(
        predictions, corners, sigma=0.4, overlap_metric=OverlapMetric.from_value(metric)
    )
    got = fsv.oriented_box_soft_non_max_suppression(predictions, corners, sigma=0.4, overlap_metric=metric)
    assert got.dtype == expected.dtype == np.float64
    assert np.array_equal(got, expected)


@pytest.mark.parametrize(
    "args",
    [
        dict(predictions=np.zeros((5, 4)), oriented_boxes=np.zeros((5, 4, 2))),  # predictions need 5 or 6 columns
        dict(predictions=np.zeros((5, 6)), oriented_boxes=np.zeros((5, 3, 2))),  # corners need (N, 4, 2)
        dict(predictions=np.zeros((5, 6)), oriented_boxes=np.zeros((4, 4, 2))),  # length mismatch
        dict(predictions=np.zeros((5, 6)), oriented_boxes=np.zeros((5, 4, 2)), sigma=0.0),  # sigma must be > 0
    ],
    ids=["predictions", "corners", "length", "sigma"],
)
def test_array_dropin_obb_errors_match(args):
    with pytest.raises(Exception) as ref:  # noqa: B017
        oriented_box_soft_non_max_suppression(**args)
    with pytest.raises(type(ref.value)) as got:
        fsv.oriented_box_soft_non_max_suppression(**args)
    assert str(got.value) == str(ref.value)


def test_array_dropin_obb_empty_and_flat_layout_delegate():
    predictions = np.zeros((0, 6), dtype=np.float32)
    corners = np.zeros((0, 4, 2), dtype=np.float32)
    expected = oriented_box_soft_non_max_suppression(predictions, corners)
    got = fsv.oriented_box_soft_non_max_suppression(predictions, corners)
    assert got.dtype == expected.dtype and got.shape == expected.shape == (0,)
    det = make_obb_detections(40, np.float32, extras=False)
    flat = det.data["xyxyxyxy"].reshape(-1, 8)
    preds = np.hstack([det.xyxy, det.confidence[:, None], det.class_id[:, None].astype(np.float32)])
    assert np.array_equal(
        fsv.oriented_box_soft_non_max_suppression(preds, flat), oriented_box_soft_non_max_suppression(preds, flat)
    )


# ---- merge_tiles on corners ---------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:Detections returned by the callback")
@pytest.mark.filterwarnings("ignore:InferenceSlicer detected oriented bounding boxes")  # supervision 0.34
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
def test_merge_tiles_soft_nms_obb_matches_slicer(metric, agnostic):
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    pool = iter((np.random.default_rng(2).permutation(20000) + 1.0) / np.float32(20001))
    recorded = []

    def callback(_tile):
        i = len(recorded) - 1
        n = int(np.random.default_rng(10 + i).integers(0, 90))
        corners, _, classes = datasets.obb_clustered(max(n, 1), num_classes=3, image_wh=(320, 320), seed=100 + i)
        corners, classes = corners[:n].astype(np.float32), classes[:n]
        scores = np.array([next(pool) for _ in range(n)], dtype=np.float32)
        env = (
            np.stack([corners[..., 0].min(-1), corners[..., 1].min(-1), corners[..., 0].max(-1), corners[..., 1].max(-1)], -1)
            if n
            else np.zeros((0, 4), np.float32)
        )
        recorded[-1].update(corners=corners, scores=scores, classes=classes)
        return sv.Detections(xyxy=env, confidence=scores, class_id=classes, data={"xyxyxyxy": corners})

    slicer = sv.InferenceSlicer(
        callback=callback, slice_wh=(320, 320), overlap_wh=(100, 100), overlap_filter=sv.OverlapFilter.NONE,
        thread_workers=1,
    )
    original = slicer._run_callback

    def recording(img, offset):
        recorded.append({"offset": (int(offset[0]), int(offset[1]))})
        return original(img, offset)

    slicer._run_callback = recording
    plain = slicer(image)
    counts = np.array([len(r["scores"]) for r in recorded])
    offsets = np.array([r["offset"] for r in recorded], dtype=np.int64)
    corners = np.concatenate([r["corners"] for r in recorded])
    scores = np.concatenate([r["scores"] for r in recorded])
    classes = np.concatenate([r["classes"] for r in recorded])
    assert len(plain) == counts.sum() > 200

    columns = [plain.xyxy, plain.confidence[:, None]] + ([] if agnostic else [plain.class_id[:, None]])
    expected = oriented_box_soft_non_max_suppression(
        np.hstack(columns), plain.data["xyxyxyxy"], sigma=0.5, overlap_metric=OverlapMetric.from_value(metric)
    )
    got = fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=offsets, method="soft_nms", semantics=versions.sv_soft_semantics(), metric=metric, class_agnostic=agnostic, sigma=0.5)
    assert got.scores.dtype == expected.dtype == np.float64
    assert np.array_equal(got.scores, expected)
    assert got.keep.tolist() == list(range(len(expected)))
    if metric == "iou":
        assert np.array_equal(fsv.with_soft_nms(plain, class_agnostic=agnostic).confidence, expected)


def test_merge_tiles_wbf_and_fpp_wbf_on_corners_raise():
    corners = np.zeros((3, 4, 2))
    with pytest.raises(NotImplementedError, match="neither reference defines oriented WBF"):
        fpp.merge_tiles(corners, np.ones(3), None, tile_counts=[3], tiles=[[0, 0]], method="wbf")
    with pytest.raises(NotImplementedError, match="neither reference defines oriented WBF"):
        fpp.non_maximum_weighted(corners, np.ones(3))


# ---- private supervision helpers -----------------------------------------------------------------


def test_sv_private_returns_none_when_a_helper_is_missing():
    from fastpipo import _sv_compat

    found = _sv_compat.private("_validate_sigma", "_validate_oriented_nms_inputs")
    assert found is not None and all(callable(f) for f in found)  # in the module this supervision keeps them in
    assert _sv_compat.private("_validate_sigma", "_renamed_in_a_later_release") is None


def test_array_functions_delegate_when_supervision_renamed_its_private_helpers(monkeypatch):
    box_weighted_box_fusion = ref("box_weighted_box_fusion")

    det = make_obb_detections(120, np.float32, extras=False)
    preds = np.hstack([det.xyxy, det.confidence[:, None], det.class_id[:, None].astype(np.float32)])
    corners = det.data["xyxyxyxy"]
    expected = oriented_box_soft_non_max_suppression(preds, corners)
    wbf_expected = box_weighted_box_fusion(np.abs(preds))
    calls = []
    engine = "_sv_reselect_obb" if versions.sv_033() else "_sv_decayed_obb"
    real = getattr(fsv, engine)
    monkeypatch.setattr(fsv, engine, lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(fsv._sv_compat, "private", lambda *names: None)
    assert np.array_equal(fsv.oriented_box_soft_non_max_suppression(preds, corners), expected)
    assert np.array_equal(fsv.box_weighted_box_fusion(np.abs(preds)), wbf_expected)
    assert calls == [], "the engine ran although the helpers were reported missing"
