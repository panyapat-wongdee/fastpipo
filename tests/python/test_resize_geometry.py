import json
import sys

import numpy as np
import pytest

from fastpipo._resize import (
    Letterbox,
    NoResize,
    Resize,
    ResizeCrop,
    ResizeShorter,
    resize_from_dict,
)


def test_letterbox_square_pads_top_and_bottom():
    g = Letterbox(640).geometry(480, 640)
    assert g.resized_shape == (480, 640)
    assert g.pad == (0, 80, 0, 80)
    assert g.crop == (0, 0)
    assert g.valid_shape == (480, 640)
    assert g.fixed_output == (640, 640)


def test_letterbox_non_square_needs_no_pad_when_stride_fits():
    g = Letterbox(640, square=False, stride=32).geometry(480, 640)
    assert g.pad == (0, 0, 0, 0)
    assert g.fixed_output is None


def test_letterbox_non_square_uses_ultralytics_mod_rule():
    g = Letterbox(650, square=False).geometry(433, 650)
    top, bottom = g.pad[1], g.pad[3]
    assert top + bottom == (650 - 433) % 32
    assert 433 + top + bottom == 433 + (650 - 433) % 32


def test_letterbox_odd_pad_gives_left_the_smaller_half():
    g = Letterbox(640).geometry(479, 640)
    assert g.pad == (0, 80, 0, 81)
    g = Letterbox(640).geometry(640, 479)
    assert g.pad == (80, 0, 81, 0)


def test_letterbox_without_centering_pads_right_and_bottom():
    g = Letterbox(640, center=False).geometry(480, 640)
    assert g.pad == (0, 0, 0, 160)


def test_letterbox_scaleup_false_keeps_small_images():
    g = Letterbox(640, scaleup=False).geometry(100, 100)
    assert g.resized_shape == (100, 100)
    assert g.pad == (270, 270, 270, 270)
    g = Letterbox(640, scaleup=True).geometry(100, 100)
    assert g.resized_shape == (640, 640)


def test_letterbox_accepts_rectangular_size():
    g = Letterbox((384, 640)).geometry(480, 640)
    assert g.fixed_output == (384, 640)
    assert g.resized_shape == (384, 512)
    assert g.pad == (64, 0, 64, 0)


def test_resize_shorter_follows_detectron2_rule():
    r = ResizeShorter(800, max_size=1333)
    assert r.geometry(480, 640).resized_shape == (800, 1067)
    assert r.geometry(400, 1600).resized_shape == (333, 1333)
    assert r.geometry(640, 480).resized_shape == (1067, 800)
    g = r.geometry(480, 640)
    assert g.pad == (0, 0, 0, 0) and g.fixed_output is None


def test_resize_shorter_without_max_size():
    assert ResizeShorter(100).geometry(50, 200).resized_shape == (100, 400)


def test_resize_crop_follows_torchvision_rule():
    g = ResizeCrop(256, 224).geometry(480, 640)
    assert g.resized_shape == (256, 341)
    assert g.crop == (58, 16)
    assert g.valid_shape == (224, 224)
    assert g.fixed_output == (224, 224)


def test_resize_crop_larger_than_image_raises():
    with pytest.raises(ValueError, match="crop"):
        ResizeCrop(100, 224).geometry(480, 640)


def test_resize_stretches():
    g = Resize((300, 500)).geometry(10, 20)
    assert g.resized_shape == (300, 500) and g.fixed_output == (300, 500)
    assert Resize(224).geometry(10, 20).resized_shape == (224, 224)


def test_no_resize_is_identity():
    g = NoResize(stride=32, pad_value=0).geometry(37, 51)
    assert g.resized_shape == (37, 51) and g.valid_shape == (37, 51) and g.fixed_output is None
    assert g.pad == (0, 0, 0, 0)


@pytest.mark.parametrize("shape", [(1, 4000), (4000, 1), (1, 1)])
@pytest.mark.parametrize(
    "mode",
    [
        Letterbox(640),
        Letterbox(640, square=False),
        Letterbox(640, center=False, scaleup=False),
        ResizeShorter(800, max_size=1333),
        ResizeShorter(8, max_size=8),
        Resize(224),
        NoResize(),
    ],
)
def test_extreme_aspect_ratios_never_give_empty_sides(mode, shape):
    g = mode.geometry(*shape)
    assert min(g.resized_shape) >= 1
    assert min(g.valid_shape) >= 1
    assert min(g.pad) >= 0


def test_extreme_aspect_ratio_with_crop_still_has_valid_geometry():
    g = ResizeCrop(4, 2).geometry(1, 4000)
    assert min(g.resized_shape) >= 1 and g.valid_shape == (2, 2)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Letterbox(0),
        lambda: Letterbox(-640),
        lambda: Letterbox(640.0),
        lambda: Letterbox(True),
        lambda: Letterbox((640,)),
        lambda: Letterbox(640, stride=0),
        lambda: Resize(0),
        lambda: ResizeShorter(0),
        lambda: ResizeShorter(800, max_size=100),
        lambda: ResizeShorter(800, max_size=0),
        lambda: ResizeShorter(800, stride=0),
        lambda: ResizeCrop(0, 224),
        lambda: ResizeCrop(256, 0),
        lambda: ResizeCrop(256, (224, -1)),
        lambda: NoResize(stride=0),
        lambda: Letterbox(640, pad_value=float("nan")),
        lambda: Letterbox(640, pad_value="median"),
        lambda: Letterbox(640, pad_value=()),
        lambda: Letterbox(640, interpolation="linear"),
    ],
)
def test_invalid_arguments_raise_value_error(factory):
    with pytest.raises(ValueError):
        factory()


def test_pad_value_forms_are_kept():
    assert Letterbox(640, pad_value=114).pad_value == 114
    assert Letterbox(640, pad_value=(0, 114, 255)).pad_value == (0, 114, 255)
    assert Letterbox(640, pad_value="mean").pad_value == "mean"


def test_geometry_rejects_empty_image():
    with pytest.raises(ValueError):
        Letterbox(640).geometry(0, 10)


def test_resize_without_cv2_raises_import_error_but_geometry_works(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    mode = Letterbox(64)
    g = mode.geometry(10, 20)
    with pytest.raises(ImportError) as e:
        mode.resize(np.zeros((10, 20, 3), np.uint8), g)
    assert "opencv-python" in str(e.value) and "opencv-python-headless" in str(e.value)
    # nothing to resize: no cv2 needed
    same = NoResize()
    img = np.zeros((10, 20, 3), np.uint8)
    assert same.resize(img, same.geometry(10, 20)) is img
    exact = Letterbox(20, scaleup=False)
    g2 = exact.geometry(10, 20)
    assert exact.resize(img, g2) is img


def test_resize_keeps_dtype_and_trailing_channel_axis():
    pytest.importorskip("cv2")
    mode = Resize((8, 6))
    for dtype in (np.uint8, np.uint16, np.float32):
        for shape in ((10, 12, 3), (10, 12), (10, 12, 1), (10, 12, 4)):
            img = np.ones(shape, dtype)
            out = mode.resize(img, mode.geometry(10, 12))
            assert out.dtype == dtype
            assert out.shape == (8, 6, *shape[2:])


def test_resize_accepts_negative_strides():
    pytest.importorskip("cv2")
    base = np.random.default_rng(0).integers(0, 255, (10, 12, 3), dtype=np.uint8)
    view = base[..., ::-1]
    mode = Resize((8, 6))
    a = mode.resize(view, mode.geometry(10, 12))
    b = mode.resize(np.ascontiguousarray(view), mode.geometry(10, 12))
    assert np.array_equal(a, b)


def test_interpolation_is_stored_as_an_int():
    assert Letterbox(640).to_dict()["interpolation"] == 1
    assert Resize(224, interpolation=3).to_dict()["interpolation"] == 3


@pytest.mark.parametrize(
    "mode",
    [
        Resize((300, 500), interpolation=3),
        Letterbox(640, square=False, stride=16, pad_value=(1, 2, 3), center=False, scaleup=False),
        Letterbox((384, 640), pad_value="mean"),
        ResizeShorter(800, max_size=1333, stride=32, pad_value=0),
        ResizeShorter(256),
        ResizeCrop(256, (224, 200)),
        NoResize(stride=32, pad_value=7),
    ],
)
def test_dict_round_trip(mode):
    d = json.loads(json.dumps(mode.to_dict()))
    again = resize_from_dict(d)
    assert type(again) is type(mode)
    assert again.to_dict() == mode.to_dict()
    assert again == mode


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        resize_from_dict({"kind": "nope"})


def test_pad_value_must_fit_float32():
    for v in (1e300, -1e300, (0, 1e39, 0)):
        with pytest.raises(ValueError, match="float32"):
            Letterbox(640, pad_value=v)


def test_resized_side_beyond_the_cv2_limit_raises():
    with pytest.raises(ValueError, match="32767"):
        ResizeCrop(256, 224).geometry(1, 4000)
    with pytest.raises(ValueError, match="32767"):
        ResizeShorter(800).geometry(1, 4000)
    assert ResizeShorter(800, max_size=1333).geometry(1, 4000).resized_shape == (1, 1333)
    assert ResizeCrop(256, 224).geometry(1000, 4000).resized_shape == (256, 1024)


# ---- v0.15: Letterbox(rounding="floor"), the rtmlib YOLOX / RTMO rule ---------------------------------------------------


@pytest.mark.parametrize("hw", [(480, 640), (333, 500), (1, 4000), (1080, 1920), (100, 333), (7, 11), (587, 1000)])
def test_letterbox_floor_truncates_like_int(hw):
    h, w = hw
    r = min(640 / h, 640 / w)
    g = Letterbox(640, center=False, rounding="floor").geometry(h, w)
    assert g.resized_shape == (min(max(1, int(h * r)), 640), min(max(1, int(w * r)), 640))
    assert g.pad[:2] == (0, 0)  # center=False: image at the top-left


def test_letterbox_floor_differs_from_round_on_a_fraction_above_half():
    g_floor = Letterbox(640, rounding="floor").geometry(587, 1000)  # r = 0.64: 587 * 0.64 = 375.68
    g_round = Letterbox(640).geometry(587, 1000)
    assert g_floor.resized_shape == (375, 640)
    assert g_round.resized_shape == (376, 640)


def test_letterbox_rounding_validation_and_dict():
    with pytest.raises(ValueError):
        Letterbox(640, rounding="ceil")
    with pytest.raises(TypeError):
        Letterbox(640, rounding=1)
    f = Letterbox(640, center=False, rounding="floor")
    assert resize_from_dict(json.loads(json.dumps(f.to_dict()))) == f
    assert f != Letterbox(640, center=False)
    old = {k: v for k, v in Letterbox(640).to_dict().items() if k != "rounding"}  # dicts written before v0.15
    assert resize_from_dict(old) == Letterbox(640)
    assert "rounding" not in Letterbox(640).to_dict() or Letterbox(640).to_dict()["rounding"] == "round"


def test_letterbox_floor_clamps_to_one_pixel():
    g = Letterbox(640, rounding="floor").geometry(1, 4000)  # 1 * 0.16 = 0.16 -> int 0 -> clamped to 1
    assert g.resized_shape[0] == 1
