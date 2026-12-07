import warnings

import numpy as np
import pytest

import fastpipo as fpp


def test_sigmoid_of_very_negative_logits_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = fpp.classify(np.array([[-200.0, 0.0]], np.float32), activation="sigmoid")
    assert r.probs[0, 0] == 0.0 and r.probs[0, 1] == 0.5


def test_select_negative_and_out_of_range_indices():
    m = np.zeros((3, 4, 4), bool)
    m[0, 0, 0] = m[2, 3, 3] = True
    c = fpp.CropMasks.from_dense(m)
    assert np.array_equal(c.select([-1]).to_dense(), m[[-1]])
    assert np.array_equal(c.select([-3, 1]).to_dense(), m[[-3, 1]])
    for bad in ([3], [-4]):
        with pytest.raises(IndexError):
            c.select(bad)


def test_paste_masks_rejects_boxes_whose_expanded_size_overflows():
    masks = np.zeros((1, 28, 28), np.float32)
    big = np.array([[0, 0, 2.0**30, 10]], np.float32)
    with pytest.raises(ValueError, match="too large"):
        fpp.paste_masks(masks, big, (10, 10), threshold=0.5)
    ok = np.array([[0, 0, 2.0**28, 10]], np.float32)
    assert fpp.paste_masks(masks, ok, (10, 10), threshold=0.5).shape == (1, 10, 10)


def test_wrong_box_columns_get_a_hint():
    with pytest.raises(ValueError, match=r"fpp\.sahi"):
        fpp.nms(np.zeros((3, 6), np.float32), np.zeros(3), masks=np.zeros((3, 4, 4), bool)).keep
    with pytest.raises(ValueError, match="reshape"):
        fpp.nms(np.zeros((3, 8), np.float32), np.zeros(3)).keep


def test_adapter_delegates_a_compact_mask_that_crop_masks_rejects():
    sv = pytest.importorskip("supervision")
    from supervision.detection.compact_mask import CompactMask

    from fastpipo import supervision as fsv

    m = np.zeros((2, 10, 10), bool)
    m[:, 2:5, 2:5] = True
    b = np.array([[2, 2, 4, 4]] * 2, np.float32)
    cm = CompactMask.from_dense(m, b, (10, 10))
    cm._offsets[0] = (8, 8)  # the crop now ends outside the image
    det = sv.Detections(xyxy=b, mask=cm, confidence=np.array([0.9, 0.8], np.float32), class_id=np.array([0, 0]))
    assert fsv._masks_ok(det) is False
