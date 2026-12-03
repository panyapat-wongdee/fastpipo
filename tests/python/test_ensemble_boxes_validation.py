import sys

import numpy as np
import pytest

from fastpipo import ensemble_boxes as fpp_eb

BOXES = [np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.52, 0.5], [0.6, 0.6, 0.9, 0.9]])]
SCORES = [np.array([0.9, 0.8, 0.7])]
LABELS = [np.array([0, 0, 1])]
FUSION = ["weighted_boxes_fusion", "non_maximum_weighted", "weighted_boxes_fusion_experimental"]
ALL = FUSION + ["soft_nms", "nms"]


def _call(name, boxes=BOXES, scores=SCORES, labels=LABELS, **kwargs):
    return getattr(fpp_eb, name)(boxes, scores, labels, **kwargs)


@pytest.mark.parametrize("name", ALL)
def test_eb_nan_raises(name):
    nan_box = [BOXES[0].copy()]
    nan_box[0][1, 2] = np.nan
    if name != "weighted_boxes_fusion_experimental":  # the experimental prefilter drops NaN areas silently
        with pytest.raises(ValueError, match="boxes"):
            _call(name, boxes=nan_box)
    if name != "weighted_boxes_fusion_experimental":  # its `>=` filter drops a NaN score silently
        with pytest.raises(ValueError, match="scores"):
            _call(name, scores=[np.array([0.9, np.nan, 0.7])])
    with pytest.raises(ValueError, match="scores"):
        _call(name, scores=[np.array([0.9, np.inf, 0.7])])
    with pytest.raises(ValueError, match="weights"):
        _call(name, weights=[np.nan])
    with pytest.raises(ValueError, match="weights"):
        _call(name, weights=[np.inf])


@pytest.mark.parametrize(
    "name,param",
    [
        ("weighted_boxes_fusion", "iou_thr"), ("weighted_boxes_fusion", "skip_box_thr"),
        ("non_maximum_weighted", "iou_thr"), ("non_maximum_weighted", "skip_box_thr"),
        ("weighted_boxes_fusion_experimental", "iou_thr"), ("weighted_boxes_fusion_experimental", "skip_box_thr"),
        ("soft_nms", "iou_thr"), ("soft_nms", "sigma"), ("soft_nms", "thresh"),
        ("nms", "iou_thr"), ("nms_method", "sigma"), ("nms_method", "thresh"),
    ],
)
def test_eb_nan_parameter_raises(name, param):
    with pytest.raises(ValueError, match=param):
        _call(name, **{param: float("nan")})


def test_eb_unequal_lengths_raise():
    with pytest.raises(ValueError) as exc:
        fpp_eb.weighted_boxes_fusion(BOXES, [np.array([0.9, 0.8])], LABELS)
    assert str(exc.value) == "Error. Length of boxes arrays not equal to length of scores array: 3 != 2"
    with pytest.raises(ValueError) as exc:
        fpp_eb.weighted_boxes_fusion(BOXES, SCORES, [np.array([0, 0])])
    assert str(exc.value) == "Error. Length of boxes arrays not equal to length of labels array: 3 != 2"
    with pytest.raises(ValueError):
        fpp_eb.non_maximum_weighted(BOXES, [np.array([0.9, 0.8])], LABELS)


@pytest.mark.parametrize("name", ["weighted_boxes_fusion", "weighted_boxes_fusion_experimental"])
def test_eb_unknown_conf_type_raises(name):
    with pytest.raises(ValueError) as exc:
        _call(name, conf_type="median")
    assert str(exc.value) == (
        'Unknown conf_type: median. Must be "avg", "max" or "box_and_model_avg", or "absent_model_aware_avg"'
    )


@pytest.mark.parametrize("name", ["weighted_boxes_fusion_rotated", "weighted_boxes_fusion_quadrangle"])
def test_eb_forwarder_without_reference(monkeypatch, name):
    monkeypatch.setitem(sys.modules, "ensemble_boxes", None)
    with pytest.raises(ImportError, match=r"v0\.5"):
        getattr(fpp_eb, name)([], [], [])


@pytest.mark.parametrize("name", ["weighted_boxes_fusion_3d", "weighted_boxes_fusion_1d"])
def test_eb_forwarder_without_reference_v06(monkeypatch, name):
    monkeypatch.setitem(sys.modules, "ensemble_boxes", None)
    with pytest.raises(ImportError, match=r"v0\.6"):
        getattr(fpp_eb, name)([], [], [])


def test_eb_warnings_are_reproduced():
    boxes = [np.array([[0.5, 0.5, 0.1, 0.1], [-0.2, 0.1, 0.5, 1.5], [0.3, 0.3, 0.3, 0.6]])]
    with pytest.warns(UserWarning) as record:
        fpp_eb.weighted_boxes_fusion(boxes, [np.array([0.9, 0.8, 0.7])], [np.array([0, 0, 0])])
    messages = [str(w.message) for w in record]
    assert "X2 < X1 value in box. Swap them." in messages
    assert "Y2 < Y1 value in box. Swap them." in messages
    assert "X1 < 0 in box. Set it to 0." in messages
    assert "Y2 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range." in messages
    assert any(m.startswith("Zero area box skipped: ") for m in messages)
