"""Model-input normalization of top-down crops against rtmlib 0.0.16 and the transformers VitPose processor (bit-exact)."""

import numpy as np
import pytest

import fastpipo as fpp
import rtmlib_reference
from test_top_down_crop_golden import make_boxes, make_image

cv2 = pytest.importorskip("cv2")

MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)


@pytest.mark.parametrize("in_hw", [(256, 192), (384, 288)])
@pytest.mark.parametrize("kind", ["inside", "across"])
def test_rtmlib_input_bit_exact(in_hw, kind):
    rt = rtmlib_reference.load()
    tool = rtmlib_reference.tool(rt.rtmpose.RTMPose, (in_hw[1], in_hw[0]), MEAN, STD)
    img = make_image()
    boxes = make_boxes(kind, n=6).astype(np.float32)
    crops, _ = fpp.top_down_crop(img, boxes, input_size=in_hw, rule="rtmlib")
    pre = fpp.Preprocessor(
        resize=None,
        normalize=fpp.Normalize(1.0, MEAN, STD, arithmetic="float64"),
        input_order="bgr",
        output_order="bgr",
        layout="nhwc",
    )
    got, _ = pre(list(crops))
    for i, box in enumerate(boxes):
        ref, _, _ = tool.preprocess(img, box)
        assert ref.dtype == np.float64
        np.testing.assert_array_equal(got[i], ref.astype(np.float32), err_msg=f"box {i}")


@pytest.mark.parametrize("kind", ["inside", "across"])
def test_transformers_input_bit_exact(monkeypatch, kind):
    pytest.importorskip("scipy")
    pytest.importorskip("transformers")
    from transformers import VitPoseImageProcessor
    from transformers.models.vitpose import image_processing_vitpose as mod

    seen = []
    real = mod.scipy_warp_affine

    def spy(src, M, size):
        out = real(src, M, size)
        seen.append(np.array(out))
        return out

    monkeypatch.setattr(mod, "scipy_warp_affine", spy)
    proc = VitPoseImageProcessor()
    img = make_image()[..., ::-1].copy()  # RGB
    xyxy = make_boxes(kind, n=5)
    xywh = np.concatenate([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]], axis=1)
    pixel_values = proc(images=img, boxes=[xywh], return_tensors="pt")["pixel_values"].numpy()
    assert len(seen) == 5
    pre = fpp.Preprocessor(
        resize=None,
        normalize=fpp.Normalize.transformers(proc.image_mean, proc.image_std),
        input_order="rgb",
        output_order="rgb",
    )
    got, _ = pre(seen)
    np.testing.assert_array_equal(got, pixel_values)
