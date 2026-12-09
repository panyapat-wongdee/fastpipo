"""FastNMSPostprocess / FastNMMPostprocess / FastGreedyNMMPostprocess vs SAHI's classes,
and get_sliced_prediction with register() (skipped when the VisDrone image or weights are missing).
"""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sahi")

from benchmarks.harness.synthetic import seam, uniform  # noqa: E402
from sahi.prediction import ObjectPrediction  # noqa: E402

import fastpipo.sahi as fsahi  # noqa: E402
import sahi_reference as ref  # noqa: E402
from test_adapter_sahi import as_arrays  # noqa: E402

GENERATORS = {"uniform": uniform, "seam": seam}
CLASSES = {
    "nms": fsahi.FastNMSPostprocess,
    "nmm": fsahi.FastNMMPostprocess,
    "greedy_nmm": fsahi.FastGreedyNMMPostprocess,
}
NAMES = {"iou": "IOU", "ios": "IOS"}


@pytest.mark.parametrize("method", sorted(CLASSES))
@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_class_matches_sahi_class(dataset, metric, agnostic, size, method, backend):
    n = 1500 if size == "small" else (2600 if agnostic else 7800)
    arr = GENERATORS[dataset](n, seed=29)
    arr, _ = ref.drop_ambiguous(arr, metric, 0.5, agnostic)
    preds = ref.to_object_predictions(arr)
    snapshot = list(preds)
    mine = CLASSES[method](match_threshold=0.5, match_metric=NAMES[metric], class_agnostic=agnostic)(preds)
    assert all(a is b for a, b in zip(preds, snapshot)) and len(preds) == len(snapshot)
    theirs = ref.sahi_post(method, preds, metric, 0.5, agnostic)
    assert len(mine) == len(theirs)
    if method == "nms":
        assert all(a is b for a, b in zip(mine, theirs))  # the same kept objects in the same order
        return
    groups = ref.sahi_groups(arr, metric, 0.5, agnostic, method)
    flagged = set()  # phase 2 is exact
    b1, s1, c1, n1 = as_arrays(mine)
    b2, s2, c2, n2 = as_arrays(theirs)
    ok = np.array([k not in flagged for k in groups], dtype=bool)
    assert np.array_equal(c1[ok], c2[ok]) and np.array_equal(s1[ok], s2[ok])
    assert np.array_equal(b1[ok], b2[ok])
    assert [n1[i] for i in np.flatnonzero(ok)] == [n2[i] for i in np.flatnonzero(ok)]


def test_nmm_chain_matches_sahi(backend):
    arr = ref_case = np.array(
        [[0, 0, 10, 10, 0.9, 0], [3, 0, 13, 10, 0.8, 0], [6, 0, 16, 10, 0.7, 0]], dtype=np.float32
    )
    preds = ref.to_object_predictions(arr)
    mine = fsahi.FastNMMPostprocess(match_threshold=0.5, match_metric="IOU", class_agnostic=False)(preds)
    theirs = ref.sahi_post("nmm", preds, "iou", 0.5, False)
    assert [p.bbox.to_xyxy() for p in mine] == [p.bbox.to_xyxy() for p in theirs]
    assert [p.score.value for p in mine] == [p.score.value for p in theirs]


@pytest.mark.parametrize("method", sorted(CLASSES))
def test_small_inputs_pass_through_and_masks_match_sahi(method):
    cls = CLASSES[method]
    assert cls()([]) == []
    one = ref.to_object_predictions(np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32))
    out = cls()(one)
    assert out == one and out is not one
    seg1, seg2 = [[0, 0, 10, 0, 10, 10, 0, 10]], [[0, 0, 12, 0, 12, 10, 0, 10]]
    a = ObjectPrediction(segmentation=seg1, category_id=0, category_name="a", score=0.9, shift_amount=[0, 0], full_shape=[50, 50])
    b = ObjectPrediction(segmentation=seg2, category_id=0, category_name="a", score=0.8, shift_amount=[0, 0], full_shape=[50, 50])
    out = cls(match_threshold=0.5, match_metric="IOU")([a, b])
    expected = ref.sahi_post(method, [a, b], "iou", 0.5, True)
    assert len(out) == len(expected)
    assert [p.bbox.to_xyxy() for p in out] == [p.bbox.to_xyxy() for p in expected]
    assert [None if p.mask is None else p.mask.segmentation for p in out] == [
        None if p.mask is None else p.mask.segmentation for p in expected
    ]


def test_register_and_unregister_restore_the_table():
    import sahi.predict as predict

    before = dict(predict.POSTPROCESS_NAME_TO_CLASS)
    saved = fsahi.register()
    try:
        assert predict.POSTPROCESS_NAME_TO_CLASS["NMS"] is fsahi.FastNMSPostprocess
        assert predict.POSTPROCESS_NAME_TO_CLASS["NMM"] is fsahi.FastNMMPostprocess
        assert predict.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] is fsahi.FastGreedyNMMPostprocess
        assert predict.POSTPROCESS_NAME_TO_CLASS["LSNMS"] is before["LSNMS"]
        assert saved["NMS"] is before["NMS"]
        assert fsahi.register()["NMS"] is before["NMS"]  # second call keeps the originals
    finally:
        fsahi.unregister()
    assert predict.POSTPROCESS_NAME_TO_CLASS == before


# ------------------------------------------------------- get_sliced_prediction


def _paths():
    root = Path(os.environ.get("VISDRONE_DIR", "~/datasets/VisDrone2019-DET-val/images")).expanduser()
    image = root / "0000295_02000_d_0000031.jpg"
    model = Path(os.environ.get("VD_MODEL", "~/datasets/models/visdrone-yolo26n.pt")).expanduser()
    return image, model


@pytest.fixture(scope="module")
def sliced_model():
    image, model = _paths()
    if not image.exists() or not model.exists():
        pytest.skip("VisDrone image or weights not available (set VISDRONE_DIR / VD_MODEL)")
    pytest.importorskip("ultralytics")
    from sahi import AutoDetectionModel

    device = os.environ.get("VD_DEVICE", "cpu")
    det = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(model), confidence_threshold=0.1, device=device
    )
    return det, str(image), device


def _summary(result):
    return [(tuple(p.bbox.to_xyxy()), p.score.value, p.category.id) for p in result.object_prediction_list]


@pytest.mark.parametrize("postprocess_type", ["GREEDYNMM", "NMM", "NMS"])
@pytest.mark.parametrize("confidence", [0.1, 0.05])
def test_get_sliced_prediction_with_register(sliced_model, postprocess_type, confidence, monkeypatch):
    from sahi.predict import get_sliced_prediction

    effective = "NMS" if confidence < 0.1 else postprocess_type  # SAHI's low-confidence switch
    fast_class = {"GREEDYNMM": fsahi.FastGreedyNMMPostprocess, "NMM": fsahi.FastNMMPostprocess,
                  "NMS": fsahi.FastNMSPostprocess}[effective]
    calls = []
    original_call = fast_class.__call__
    monkeypatch.setattr(fast_class, "__call__", lambda self, preds: (calls.append(len(preds)), original_call(self, preds))[1])

    det, image, _ = sliced_model
    det.confidence_threshold = confidence  # below 0.1 SAHI switches to NMS on its own
    kw = dict(
        slice_height=512, slice_width=512, overlap_height_ratio=0.2, overlap_width_ratio=0.2,
        postprocess_type=postprocess_type, postprocess_match_metric="IOS", postprocess_match_threshold=0.5,
        postprocess_class_agnostic=False, verbose=0,
    )
    plain = _summary(get_sliced_prediction(image, det, **kw))
    fsahi.register()
    try:
        fast = _summary(get_sliced_prediction(image, det, **kw))
    finally:
        fsahi.unregister()
    assert calls, f"{fast_class.__name__} was never called"
    assert len(fast) == len(plain) and len(plain) > 0
    assert [f[2] for f in fast] == [p[2] for p in plain]
    assert np.array_equal([f[1] for f in fast], [p[1] for p in plain])
    assert [f[0] for f in fast] == [p[0] for p in plain]  # bit-exact boxes
