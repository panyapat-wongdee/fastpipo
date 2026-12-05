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
