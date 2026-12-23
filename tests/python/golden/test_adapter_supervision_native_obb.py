"""``with_nmm`` on native Inference oriented boxes (``data["native_obb"]``): supervision's own rule applies."""

import numpy as np
import pytest

sv = pytest.importorskip("supervision")

import fastpipo.supervision as fsv  # noqa: E402

from supervision import config  # noqa: E402

needs_native = pytest.mark.skipif(
    not hasattr(config, "NATIVE_OBB_DATA_FIELD"), reason="native oriented boxes need supervision 0.33 or newer")

CORNERS = np.array(
    [[[30, 38], [70, 42], [68, 62], [28, 58]], [[32, 38], [73, 44], [70, 64], [29, 58]],
     [[180, 180], [220, 180], [220, 200], [180, 200]]], np.float32)


def _detections(native, heading=(True, True, True)):
    data = {"xyxyxyxy": CORNERS.copy(), "native_obb": np.array(native, bool)}
    if heading is not None:
        data["heading"] = np.array(heading, bool)
    return sv.Detections(
        xyxy=np.concatenate([CORNERS.min(1), CORNERS.max(1)], 1), confidence=np.array([0.9, 0.8, 0.7], np.float32),
        class_id=np.array([0, 0, 0]), data=data)


@pytest.mark.parametrize("native", [(True, True, True), (False, False, False)])
def test_with_nmm_matches_supervision(native):
    want, got = _detections(native).with_nmm(0.3), fsv.with_nmm(_detections(native), 0.3)
    assert len(want) == 2  # the first two rows form one group
    for name in ("xyxy", "confidence", "class_id"):
        a, b = getattr(want, name), getattr(got, name)
        assert a.dtype == b.dtype and np.array_equal(a, b)
    for key in ("xyxyxyxy", "native_obb", "heading"):
        assert np.array_equal(want.data[key], got.data[key])


@needs_native
@pytest.mark.parametrize("native, heading", [
    ((True, False, True), (True, True, True)),  # native and ordinary rows in one group
    ((True, True, True), None),  # no heading column
    ((True, True, True), (True, False, True)),  # one class with two heading capabilities
])
def test_with_nmm_raises_as_supervision(native, heading):
    with pytest.raises(ValueError) as want:
        _detections(native, heading).with_nmm(0.3)
    with pytest.raises(ValueError) as got:
        fsv.with_nmm(_detections(native, heading), 0.3)
    assert str(got.value) == str(want.value)
