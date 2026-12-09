import json

import numpy as np
import pytest

from fastpipo._normalize import PRESETS, Normalize, Quantize, resolve_normalize


def _f32(*v):
    return np.asarray(v, dtype=np.float32)


def test_preset_follows_output_order():
    n = Normalize.preset("imagenet", "bgr")
    div, mean, std = n.constants(3)
    assert np.array_equal(mean, _f32(0.406, 0.456, 0.485))
    assert np.array_equal(std, _f32(0.225, 0.224, 0.229))
    assert np.array_equal(div, _f32(255, 255, 255))
    assert div.dtype == mean.dtype == std.dtype == np.float32


def test_caffe_reverses_with_order():
    _, rgb, _ = Normalize.preset("caffe", "rgb").constants(3)
    _, bgr, _ = Normalize.preset("caffe", "bgr").constants(3)
    assert np.array_equal(rgb, _f32(123.675, 116.28, 103.53))
    assert np.array_equal(bgr, _f32(103.53, 116.28, 123.675))


def test_every_preset_name_resolves_for_rgb():
    for name in PRESETS:
        div, mean, std = Normalize.preset(name, "rgb").constants(3)
        assert div.shape == mean.shape == std.shape == (3,)


def test_gray_with_color_varying_preset_raises():
    for name in ("imagenet", "imagenet_255", "caffe", "clip"):
        with pytest.raises(ValueError, match=name):
            Normalize.preset(name, "gray")


def test_gray_with_uniform_preset_works():
    div, mean, std = Normalize.preset("unit", "gray").constants(1)
    assert np.array_equal(div, _f32(255)) and np.array_equal(mean, _f32(0)) and np.array_equal(std, _f32(1))
    _, mean, std = Normalize.preset("signed", "gray").constants(1)
    assert np.array_equal(mean, _f32(0.5)) and np.array_equal(std, _f32(0.5))


def test_unknown_preset_lists_valid_names():
    with pytest.raises(ValueError) as e:
        Normalize.preset("resnet", "rgb")
    for name in PRESETS:
        assert name in str(e.value)


def test_unknown_output_order_raises():
    with pytest.raises(ValueError, match="output_order"):
        Normalize.preset("unit", "rgba")


def test_scalar_broadcasts_and_tuple_is_per_channel():
    div, mean, std = Normalize(divisor=255, mean=0.5, std=(1, 2, 4)).constants(3)
    assert np.array_equal(mean, _f32(0.5, 0.5, 0.5))
    assert np.array_equal(std, _f32(1, 2, 4))
    assert np.array_equal(div, _f32(255, 255, 255))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"std": 0},
        {"std": (1, 0, 1)},
        {"std": -1},
        {"divisor": -1},
        {"divisor": 0},
        {"mean": float("nan")},
        {"mean": (0, float("inf"), 0)},
        {"std": float("nan")},
        {"divisor": float("inf")},
        {"mean": "x"},
    ],
)
def test_invalid_constants_raise_at_construction(kwargs):
    with pytest.raises(ValueError):
        Normalize(**kwargs)


def test_tuple_length_must_match_channels():
    n = Normalize(mean=(1, 2))
    with pytest.raises(ValueError, match="3"):
        n.constants(3)
    assert np.array_equal(n.constants(2)[1], _f32(1, 2))


def test_per_image_statistics_are_float64_then_float32():
    rng = np.random.default_rng(0)
    valid = rng.random((2, 2, 3)) * 255
    valid = valid.astype(np.float32)
    n = Normalize.per_image()
    assert n.is_per_image
    mean, std = n.image_constants(valid)
    ref_mean = valid.astype(np.float64).mean(axis=(0, 1)).astype(np.float32)
    ref_std = valid.astype(np.float64).std(axis=(0, 1)).astype(np.float32)
    assert mean.dtype == std.dtype == np.float32
    assert np.array_equal(mean, ref_mean)
    assert np.array_equal(std, ref_std)


def test_per_image_all_channels_and_eps_floor():
    valid = np.full((2, 2, 3), 7, dtype=np.uint8)
    mean, std = Normalize.per_image(per_channel=True, eps=1e-3).image_constants(valid)
    assert np.array_equal(mean, _f32(7, 7, 7))
    assert np.array_equal(std, _f32(1e-3, 1e-3, 1e-3))
    valid = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
    mean, std = Normalize.per_image(per_channel=False).image_constants(valid)
    assert mean.shape == std.shape == (3,)
    assert np.all(mean == np.float32(valid.astype(np.float64).mean()))
    assert np.all(std == np.float32(valid.astype(np.float64).std()))


def test_per_image_has_no_constants_and_validates_eps():
    with pytest.raises(ValueError):
        Normalize.per_image().constants(3)
    with pytest.raises(ValueError):
        Normalize.per_image(eps=0)
    with pytest.raises(ValueError):
        Normalize(1.0).image_constants(np.zeros((1, 1, 3)))


def test_quantize_validation():
    q = Quantize(0.5, -3)
    assert q.scale == 0.5 and q.zero_point == -3
    for scale in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Quantize(scale, 0)
    with pytest.raises(ValueError):
        Quantize(1.0, 1.5)
    with pytest.raises(ValueError):
        Quantize(1.0, True)


def test_resolve_normalize():
    assert resolve_normalize("unit", "rgb") == Normalize.preset("unit", "rgb")
    custom = Normalize(255, 0.5, 0.5)
    assert resolve_normalize(custom, "bgr") is custom
    with pytest.raises(TypeError):
        resolve_normalize(3, "rgb")


@pytest.mark.parametrize(
    "n",
    [
        Normalize.preset("imagenet", "bgr"),
        Normalize(255, (0.1, 0.2, 0.3), 0.5),
        Normalize.per_image(per_channel=False, eps=1e-4),
    ],
)
def test_dict_round_trip(n):
    d = json.loads(json.dumps(n.to_dict()))
    assert Normalize.from_dict(d) == n


def test_quantize_dict_round_trip():
    q = Quantize(0.0078125, 3)
    assert Quantize.from_dict(json.loads(json.dumps(q.to_dict()))) == q


@pytest.mark.parametrize(
    "kwargs",
    [{"std": 1e-50}, {"std": (1, 1e-50, 1)}, {"divisor": 1e50}, {"mean": 1e50}, {"std": 1e39}],
)
def test_constants_that_leave_the_float32_range_raise(kwargs):
    with pytest.raises(ValueError, match="float32"):
        Normalize(**kwargs)


def test_per_image_eps_and_quantize_scale_must_survive_float32():
    with pytest.raises(ValueError, match="float32"):
        Normalize.per_image(eps=1e-50)
    with pytest.raises(ValueError, match="float32"):
        Quantize(1e-50, 0)
    with pytest.raises(ValueError, match="float32"):
        Quantize(1e39, 0)


def test_float32_subnormal_std_is_still_positive():
    n = Normalize(std=1e-40)
    assert n.constants(1)[2][0] > 0


def test_zero_point_must_fit_a_32_bit_integer():
    for z in (2**40, -(2**40)):
        with pytest.raises(ValueError, match="zero_point"):
            Quantize(1.0, z)


# ---- v0.15: float64 arithmetic and the transformers constants --------------------------------------------------------

RTMLIB_MEAN = (123.675, 116.28, 103.53)
RTMLIB_STD = (58.395, 57.12, 57.375)


def _all_values_image():
    v = np.arange(256, dtype=np.uint8)
    return np.stack([v, v, v], axis=1).reshape(1, 256, 3).copy()


def test_arithmetic_float64_all_uint8():
    from fastpipo import Preprocessor

    pre = Preprocessor(
        resize=None,
        normalize=Normalize(1.0, RTMLIB_MEAN, RTMLIB_STD, arithmetic="float64"),
        input_order="bgr",
        output_order="bgr",
        layout="nhwc",
    )
    out, _ = pre([_all_values_image()])
    x = np.arange(256, dtype=np.uint8)[:, None] * np.ones(3, dtype=np.uint8)
    want = ((x - np.array(RTMLIB_MEAN)) / np.array(RTMLIB_STD)).astype(np.float32)
    np.testing.assert_array_equal(out[0, 0], want)
    plain = Preprocessor(resize=None, normalize=Normalize(1.0, RTMLIB_MEAN, RTMLIB_STD), input_order="bgr", output_order="bgr", layout="nhwc")
    assert (plain(_all_values_image())[0][0, 0] != want).any()  # float32 arithmetic differs in the last bit


def test_arithmetic_default_unchanged():
    n = Normalize(255, 0.5, 0.5)
    assert n.arithmetic == "float32"
    assert n == Normalize(255, 0.5, 0.5, arithmetic="float32")
    assert n != Normalize(255, 0.5, 0.5, arithmetic="float64")
    assert Normalize.preset("imagenet", "rgb").arithmetic == "float32"


def test_arithmetic_validation():
    from fastpipo import Preprocessor

    with pytest.raises(ValueError):
        Normalize(arithmetic="float16")
    with pytest.raises(TypeError):
        Normalize(arithmetic=64)
    n64 = Normalize(1.0, 0.5, 2.0, arithmetic="float64")
    kw = dict(resize=None, input_order="rgb", output_order="rgb")
    img16 = np.zeros((2, 2, 3), np.uint16)
    imgf = np.zeros((2, 2, 3), np.float32)
    with pytest.raises(ValueError, match="uint16"):
        Preprocessor(normalize=n64, **kw)([img16])
    with pytest.raises(ValueError, match="float32"):
        Preprocessor(normalize=n64, **kw)([imgf])
    with pytest.raises(ValueError, match="float64"):
        Preprocessor(normalize=n64, dtype="float16", **kw)
    with pytest.raises(ValueError, match="float64"):
        Preprocessor(normalize=n64, dtype="int8", quantize=Quantize(0.1, 0), **kw)
    with pytest.raises(TypeError):  # presets and per-image statistics keep float32: no keyword
        Normalize.per_image(arithmetic="float64")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Normalize.preset("imagenet", "rgb", arithmetic="float64")  # type: ignore[call-arg]


def test_arithmetic_dict_round_trip():
    n = Normalize(1.0, RTMLIB_MEAN, RTMLIB_STD, arithmetic="float64")
    d = n.to_dict()
    assert d["arithmetic"] == "float64"
    assert Normalize.from_dict(d) == n
    old = {"kind": "constant", "divisor": 255.0, "mean": 0.5, "std": 0.5}  # dicts written before v0.15
    assert Normalize.from_dict(old) == Normalize(255.0, 0.5, 0.5)
    assert "arithmetic" not in Normalize(255.0, 0.5, 0.5).to_dict() or Normalize(255.0, 0.5, 0.5).to_dict()["arithmetic"] == "float32"


def test_float64_pad_value_uses_the_float64_expression():
    pytest.importorskip("cv2")  # the 2 x 4 image is resized to 8 x 8
    from fastpipo import Letterbox, Preprocessor

    n = Normalize(1.0, RTMLIB_MEAN, RTMLIB_STD, arithmetic="float64")
    pre = Preprocessor(resize=Letterbox(8, pad_value=114), normalize=n, input_order="bgr", output_order="bgr", layout="nhwc")
    out, _ = pre([np.zeros((2, 4, 3), np.uint8)])
    want = ((np.float64(114) - np.array(RTMLIB_MEAN)) / np.array(RTMLIB_STD)).astype(np.float32)
    np.testing.assert_array_equal(out[0, 0, 0], want)


def test_transformers_constants():
    mean, std, rf = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 1 / 255
    n = Normalize.transformers(mean, std)
    div, m, s = n.constants(3)
    fused = np.float32(1 / rf)
    np.testing.assert_array_equal(div, np.ones(3, np.float32))
    np.testing.assert_array_equal(m, (np.asarray(mean, np.float32) * fused).astype(np.float32))
    np.testing.assert_array_equal(s, (np.asarray(std, np.float32) * fused).astype(np.float32))
    assert n.arithmetic == "float32"
    n2 = Normalize.transformers(mean, std, rescale_factor=1 / 127.5)
    np.testing.assert_array_equal(n2.constants(3)[1], (np.asarray(mean, np.float32) * np.float32(1 / (1 / 127.5))).astype(np.float32))
    with pytest.raises(ValueError):
        Normalize.transformers(mean, std, rescale_factor=0.0)
