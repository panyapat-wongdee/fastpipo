import numpy as np
import pytest

import fastpipo as fpp

pytest.importorskip("cv2")


def build(**kw):
    args = dict(resize=fpp.Letterbox(32), normalize="unit", input_order="rgb", output_order="rgb")
    args.update(kw)
    return fpp.Preprocessor(**args)


def rgb(h=20, w=30, c=3, dtype=np.uint8):
    return np.zeros((h, w, c), dtype)


# ---- construction ----------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["input_order", "output_order", "normalize", "resize"])
def test_required_arguments_have_no_default(missing):
    args = dict(resize=fpp.Letterbox(32), normalize="unit", input_order="rgb", output_order="rgb")
    del args[missing]
    with pytest.raises(TypeError):
        fpp.Preprocessor(**args)


def test_arguments_are_keyword_only():
    with pytest.raises(TypeError):
        fpp.Preprocessor(fpp.Letterbox(32), "unit", "rgb", "rgb")


@pytest.mark.parametrize(
    "kw",
    [
        {"input_order": "RGB"},
        {"input_order": "grey"},
        {"input_order": "rgba", "output_order": "rgba"},
        {"output_order": "bgra"},
        {"layout": "chw"},
        {"layout": "nchw8"},
        {"dtype": "float64"},
        {"dtype": "int16"},
        {"input_order": "gray", "output_order": "rgb"},  # needs gray_to_3ch
        {"input_order": "gray", "output_order": "bgr"},
        {"input_order": "rgb", "output_order": "gray"},  # color to gray is not converted
        {"input_order": "bgra", "output_order": "gray"},
        {"gray_to_3ch": True},  # color input
        {"input_order": "gray", "output_order": "gray", "gray_to_3ch": True},
        {"normalize": "nope"},
        {"normalize": "imagenet", "input_order": "gray", "output_order": "gray"},
        {"normalize": fpp.Normalize(mean=(1, 2))},
        {"dtype": "int8"},  # needs quantize
        {"dtype": "uint8"},  # raw uint8 needs normalize='none'
        {"dtype": "uint8", "normalize": "imagenet"},
        {"quantize": fpp.Quantize(0.1, 0)},  # float32 output
        {"dtype": "float16", "quantize": fpp.Quantize(0.1, 0)},
        {"resize": fpp.Letterbox(32, pad_value="mean"), "dtype": "uint8", "normalize": "none"},
        {"resize": fpp.Letterbox(32, pad_value=(1, 2)), "normalize": "none"},
        {"resize": fpp.Letterbox(32, pad_value=300), "dtype": "uint8", "normalize": "none"},
        {"resize": fpp.Letterbox(32, pad_value=1.5), "dtype": "uint8", "normalize": "none"},
        {"resize": fpp.Letterbox(32, pad_value=-1), "dtype": "uint8", "normalize": "none"},
        {"quantize": 3},
    ],
)
def test_invalid_configurations_raise_value_error(kw):
    with pytest.raises((ValueError, TypeError)) as e:
        build(**kw)
    if "quantize" in kw and not isinstance(kw["quantize"], fpp.Quantize):
        assert isinstance(e.value, TypeError)


def test_resize_must_be_a_mode_or_none():
    with pytest.raises(TypeError):
        build(resize="letterbox")
    build(resize=None)


def test_gray_to_3ch_is_accepted_for_gray_input():
    build(input_order="gray", output_order="rgb", gray_to_3ch=True)


# ---- per call --------------------------------------------------------------------------------


def test_channel_count_must_match_input_order():
    with pytest.raises(ValueError, match="channel"):
        build(input_order="bgr")(rgb(c=4))
    with pytest.raises(ValueError, match="channel"):
        build(input_order="rgba")(rgb(c=3))
    with pytest.raises(ValueError, match="channel"):
        build(input_order="gray", output_order="gray")(rgb(c=3))
    with pytest.raises(ValueError):
        build()(np.zeros((20, 30), np.uint8))


def test_pil_modes():
    Image = pytest.importorskip("PIL.Image")
    arr = rgb()
    with pytest.raises(ValueError, match="RGB"):
        build(input_order="bgr")(Image.fromarray(arr, "RGB"))
    with pytest.raises(ValueError, match="mode"):
        build()(Image.fromarray(arr[..., 0]).convert("P"))
    build()(Image.fromarray(arr, "RGB"))
    build(input_order="rgba")(Image.fromarray(rgb(c=4), "RGBA"))
    build(input_order="gray", output_order="gray")(Image.fromarray(arr[..., 0], "L"))


def test_other_array_likes_raise_type_error():
    torch = pytest.importorskip("torch")
    with pytest.raises(TypeError, match="numpy"):
        build()(torch.zeros(20, 30, 3, dtype=torch.uint8))
    with pytest.raises(TypeError):
        build()("path/to/image.jpg")
    with pytest.raises(TypeError):
        build()(None)


def test_list_entries_are_checked_by_index():
    with pytest.raises(TypeError, match=r"images\[1\]"):
        build()([rgb(), "x"])


def test_batch_must_be_a_list_not_a_4d_array():
    with pytest.raises(ValueError, match="list"):
        build()(np.zeros((2, 20, 30, 3), np.uint8))


def test_mixed_channel_counts_name_the_index():
    pre = build(input_order="rgba")
    with pytest.raises(ValueError, match=r"images\[1\]"):
        pre([rgb(c=4), rgb(c=3)])
    pre = build(input_order="gray", output_order="gray")
    with pytest.raises(ValueError, match=r"images\[1\]"):
        pre([np.zeros((5, 5), np.uint8), np.zeros((5, 5, 3), np.uint8)])


def test_mixed_dtypes_name_the_index():
    with pytest.raises(ValueError, match=r"images\[1\]"):
        build()([rgb(), rgb(dtype=np.uint16)])


@pytest.mark.parametrize("dtype", [np.float64, np.int32, np.int8, np.bool_, np.float16])
def test_unsupported_input_dtypes(dtype):
    with pytest.raises(ValueError, match="dtype"):
        build()(rgb(dtype=dtype))


def test_nan_and_inf_in_float_images():
    for v in (np.nan, np.inf, -np.inf):
        img = rgb(dtype=np.float32)
        img[3, 4, 1] = v
        with pytest.raises(ValueError, match="NaN or inf"):
            build()(img)


def test_zero_size_images():
    for shape in ((0, 30, 3), (20, 0, 3)):
        with pytest.raises(ValueError, match="pixel"):
            build()(np.zeros(shape, np.uint8))


def test_uint16_above_255_with_raw_uint8_output():
    img = rgb(dtype=np.uint16)
    img[0, 0, 0] = 300
    pre = build(normalize="none", dtype="uint8")
    with pytest.raises(ValueError, match="255"):
        pre(img)
    img[0, 0, 0] = 255
    pre(img)


def test_float_input_with_raw_uint8_output_must_be_integer_valued_in_range():
    pre = build(resize=None, normalize="none", dtype="uint8")
    img = rgb(dtype=np.float32)
    img[0, 0, 0] = 1.5
    with pytest.raises(ValueError, match="integer"):
        pre(img)
    img[0, 0, 0] = 256
    with pytest.raises(ValueError, match="integer"):
        pre(img)
    img[0, 0, 0] = 255
    pre(img)


@pytest.mark.parametrize(
    "make_out",
    [
        lambda: np.zeros((1, 3, 32, 31), np.float32),
        lambda: np.zeros((1, 3, 32, 32), np.float64),
        lambda: np.zeros((1, 3, 32, 32, 2), np.float32)[..., 0],
        lambda: np.zeros((1, 32, 32, 3), np.float32).transpose(0, 3, 1, 2),
        lambda: np.zeros((2, 3, 32, 32), np.float32),
    ],
)
def test_out_buffer_must_match_exactly(make_out):
    with pytest.raises(ValueError, match="out"):
        build()(rgb(), out=make_out())


def test_out_must_be_writable_ndarray():
    buf = np.zeros((1, 3, 32, 32), np.float32)
    buf.flags.writeable = False
    with pytest.raises(ValueError, match="out"):
        build()(rgb(), out=buf)
    with pytest.raises(TypeError):
        build()(rgb(), out=[1, 2])


def test_empty_list_with_variable_size_mode_raises():
    for resize in (fpp.ResizeShorter(32), fpp.NoResize(), fpp.Letterbox(32, square=False)):
        with pytest.raises(ValueError, match="empty"):
            build(resize=resize)([])


def test_output_shape_matches_call():
    pre = build(resize=fpp.ResizeShorter(20, max_size=40, stride=8), layout="nhwc")
    imgs = [rgb(30, 60), rgb(60, 30)]
    x, _ = pre(imgs)
    assert pre.output_shape(imgs) == x.shape


def test_error_leaves_out_untouched():
    buf = np.full((1, 3, 32, 32), 5, np.float32)
    bad = rgb(dtype=np.float32)
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        build()(bad, out=buf)
    assert (buf == 5).all()


# ---- final-review findings -------------------------------------------------------------------


def _raw_u8(**kw):
    import cv2

    args = dict(resize=fpp.Resize(33, interpolation=cv2.INTER_CUBIC), normalize="none", dtype="uint8",
                input_order="gray", output_order="gray")
    args.update(kw)
    return fpp.Preprocessor(**args)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_raw_uint8_rejects_resize_results_outside_the_pixel_range(dtype):
    im = np.zeros((16, 16), dtype)
    im[:, ::2] = 255
    im[::3] = 0
    with pytest.raises(ValueError, match="after resizing"):
        _raw_u8()(im)


def test_raw_uint8_rejects_fractional_values_made_by_a_float_resize():
    im = np.zeros((16, 16), np.float32)
    im[:, ::2] = 255
    with pytest.raises(ValueError, match="after resizing"):
        _raw_u8(resize=fpp.Resize(10))(im)  # linear interpolation of 0 and 255 gives fractions


def test_raw_uint8_still_accepts_uint8_input_and_exact_resizes():
    im = np.random.default_rng(0).integers(0, 256, (16, 16), dtype=np.uint8)
    x, _ = _raw_u8()(im)  # uint8 resize saturates and rounds inside cv2
    assert x.dtype == np.uint8
    flat = np.full((16, 16), 7.0, np.float32)
    x, _ = _raw_u8(resize=fpp.Resize(10))(flat)
    assert (x == 7).all()


def test_out_must_not_share_memory_with_an_input():
    buf = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1)
    pre = build(resize=None, normalize=fpp.Normalize(1, 1, 2), input_order="gray", output_order="gray",
                layout="nhwc")
    with pytest.raises(ValueError, match="share memory"):
        pre(buf[0], out=buf)
    with pytest.raises(ValueError, match="share memory"):
        pre([buf[0, ::-1]], out=buf)
    before = buf.copy()
    other = np.zeros_like(buf)
    pre(buf[0], out=other)  # a separate buffer is fine, and the input is untouched
    assert np.array_equal(buf, before)


@pytest.mark.parametrize("dtype,zp,ok", [("int8", 127, True), ("int8", -128, True), ("int8", 128, False),
                                         ("int8", -129, False), ("uint8", 255, True), ("uint8", 0, True),
                                         ("uint8", 256, False), ("uint8", -1, False)])
def test_zero_point_must_fit_the_output_dtype(dtype, zp, ok):
    kw = dict(normalize="signed", dtype=dtype, quantize=fpp.Quantize(0.1, zp))
    if ok:
        build(**kw)
    else:
        with pytest.raises(ValueError, match="zero_point"):
            build(**kw)
