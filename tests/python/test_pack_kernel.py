"""The fused pack kernel (`_core.pack_<in>_<out>`) against a NumPy reference."""

import itertools

import numpy as np
import pytest

from fastpipo import _core

pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered in cast")

IN_TYPES = {"u8": np.uint8, "u16": np.uint16, "f32": np.float32}
OUT_TYPES = {"f32": np.float32, "f16": np.float16, "u8": np.uint8, "i8": np.int8}


def _run(kind_in, kind_out, src, out_hw, off, src_channel, divisor, mean, std, pad, nchw, quantize=None):
    fn = getattr(_core, f"pack_{kind_in}_{kind_out}")
    c = len(src_channel)
    dtype = OUT_TYPES[kind_out]
    shape = (c, *out_hw) if nchw else (*out_hw, c)
    dst = np.zeros(shape, dtype=dtype)
    view = dst.view(np.uint16) if dtype == np.float16 else dst
    q_scale, q_zp = quantize if quantize is not None else (1.0, 0)
    fn(src, view, off[0], off[1], list(src_channel), list(divisor), list(mean), list(std), list(pad),
       quantize is not None, q_scale, q_zp, nchw)
    return dst


def _image(kind, shape, rng):
    if kind == "u8":
        return rng.integers(0, 256, shape, dtype=np.uint8)
    if kind == "u16":
        return rng.integers(0, 65536, shape, dtype=np.uint16)
    return rng.random(shape, dtype=np.float32) * 255


def _bits(a):
    return a.view(np.uint16) if a.dtype == np.float16 else a


@pytest.mark.parametrize("kind_in,kind_out", list(itertools.product(IN_TYPES, OUT_TYPES)))
@pytest.mark.parametrize("nchw", [True, False])
def test_every_pair_matches_numpy(kind_in, kind_out, nchw):
    rng = np.random.default_rng(0)
    src = _image(kind_in, (5, 7, 3), rng)
    chan = (2, 1, 0)
    if kind_out in ("u8", "i8"):
        quant = (0.05, 3 if kind_out == "i8" else 100)
        divisor, mean, std = [255.0] * 3, [0.4, 0.5, 0.6], [0.2, 0.3, 0.25]
        pad = [3, 4, 5]
    else:
        quant = None
        divisor, mean, std = [255.0, 255.0, 1.0], [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        pad = [-1.5, 0.25, 7.0]
    # per-channel constants: the reference broadcasts over the last axis
    got = _run(kind_in, kind_out, src, (9, 11), (2, 3), chan, divisor, mean, std, pad, nchw, quant)
    ref_src = src[:, :, list(chan)]
    d = np.asarray(divisor, np.float32)
    m = np.asarray(mean, np.float32)
    s = np.asarray(std, np.float32)
    y = ((ref_src.astype(np.float32) / d) - m) / s
    if quant is not None:
        info = np.iinfo(OUT_TYPES[kind_out])
        y = np.clip(np.rint(y / np.float32(quant[0])) + np.float32(quant[1]), info.min, info.max)
    y = y.astype(OUT_TYPES[kind_out])
    ref = np.empty((9, 11, 3), OUT_TYPES[kind_out])
    ref[:] = np.asarray(pad).astype(OUT_TYPES[kind_out])
    ref[2:7, 3:10] = y
    if nchw:
        ref = np.ascontiguousarray(ref.transpose(2, 0, 1))
    assert np.array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize(
    "make_view",
    [lambda a: a[..., ::-1], lambda a: a[:, ::-1], lambda a: a[::2, ::3], lambda a: a[::-1, ::-1, ::-1]],
)
def test_strided_views_equal_contiguous_copy(make_view):
    rng = np.random.default_rng(1)
    base = rng.integers(0, 256, (12, 15, 3), dtype=np.uint8)
    view = make_view(base)
    args = dict(out_hw=(14, 20), off=(1, 2), src_channel=(0, 1, 2), divisor=[255.0] * 3,
                mean=[0.0] * 3, std=[1.0] * 3, pad=[0.0] * 3, nchw=True)
    a = _run("u8", "f32", view, args["out_hw"], args["off"], args["src_channel"], args["divisor"],
             args["mean"], args["std"], args["pad"], True)
    b = _run("u8", "f32", np.ascontiguousarray(view), args["out_hw"], args["off"], args["src_channel"],
             args["divisor"], args["mean"], args["std"], args["pad"], True)
    assert np.array_equal(a, b)


def test_gray_replication_and_single_channel():
    g = np.arange(12, dtype=np.uint8).reshape(3, 4, 1)
    out = _run("u8", "f32", g, (3, 4), (0, 0), (0, 0, 0), [1.0] * 3, [0.0] * 3, [1.0] * 3, [0.0] * 3, True)
    assert out.shape == (3, 3, 4)
    for k in range(3):
        assert np.array_equal(out[k], g[:, :, 0].astype(np.float32))


def test_float16_overflow_and_subnormals_match_numpy():
    src = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    # y = x / 1 / 1e-3: up to 255000 (> 65504 -> inf); values around the subnormal range as well
    for std in (1e-3, 1e5, 4e6, 3e6):
        got = _run("u8", "f16", src, (16, 16), (0, 0), (0,), [1.0], [0.0], [std], [0.0], False)
        y = (src.astype(np.float32) / np.float32(1.0) - np.float32(0.0)) / np.float32(std)
        with np.errstate(over="ignore"):
            ref = y.astype(np.float16)
        assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
    assert np.isinf(_run("u8", "f16", src, (16, 16), (0, 0), (0,), [1.0], [0.0], [1e-3], [0.0], False)).any()


def test_float16_nan_and_inf_inputs():
    src = np.array([[[np.nan], [np.inf], [-np.inf], [65519.0], [65520.0]]], dtype=np.float32)
    got = _run("f32", "f16", src, (1, 5), (0, 0), (0,), [1.0], [0.0], [1.0], [0.0], False)
    with np.errstate(over="ignore"):
        ref = src.astype(np.float16)
    assert np.array_equal(np.isnan(got), np.isnan(ref))
    assert np.array_equal(got[~np.isnan(got)].view(np.uint16), ref[~np.isnan(ref)].view(np.uint16))


def test_out_of_bounds_offset_raises():
    src = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(ValueError):
        _run("u8", "f32", src, (5, 5), (2, 0), (0, 1, 2), [1.0] * 3, [0.0] * 3, [1.0] * 3, [0.0] * 3, True)
    with pytest.raises(ValueError):
        _run("u8", "f32", src, (5, 5), (0, -1), (0, 1, 2), [1.0] * 3, [0.0] * 3, [1.0] * 3, [0.0] * 3, True)


def test_bad_source_channel_and_list_lengths_raise():
    src = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(ValueError):
        _run("u8", "f32", src, (4, 4), (0, 0), (0, 1, 3), [1.0] * 3, [0.0] * 3, [1.0] * 3, [0.0] * 3, True)
    with pytest.raises(ValueError):
        _run("u8", "f32", src, (4, 4), (0, 0), (0, 1, 2), [1.0] * 2, [0.0] * 3, [1.0] * 3, [0.0] * 3, True)


def test_wrong_destination_shape_raises():
    src = np.zeros((4, 4, 3), np.uint8)
    fn = _core.pack_u8_f32
    dst = np.zeros((3, 4, 5), np.float32)  # nchw expects (3, H, W) but we ask nhwc
    with pytest.raises(ValueError):
        fn(src, dst, 0, 0, [0, 1, 2], [1.0] * 3, [0.0] * 3, [1.0] * 3, [0.0] * 3, False, 1.0, 0, False)


@pytest.mark.parametrize("kind_out", list(OUT_TYPES))
@pytest.mark.parametrize("nchw", [True, False])
def test_every_uint8_value_matches_numpy(kind_out, nchw):
    """All 256 input values per channel, so a lookup-table implementation cannot hide a wrong entry."""
    vals = np.arange(256, dtype=np.uint8)
    src = np.stack([vals, vals[::-1], np.roll(vals, 77)], axis=-1).reshape(16, 16, 3)
    divisor, mean, std = [255.0, 255.0, 1.0], [0.485, 0.456, 100.0], [0.229, 0.224, 31.0]
    quant = None
    if kind_out in ("u8", "i8"):
        quant = (0.0123, 5 if kind_out == "i8" else 90)
    got = _run("u8", kind_out, src, (16, 16), (0, 0), (2, 0, 1), divisor, mean, std, [0.0] * 3, nchw, quant)
    d, m, s = (np.asarray(v, np.float32) for v in (divisor, mean, std))
    y = ((src[:, :, [2, 0, 1]].astype(np.float32) / d) - m) / s
    if quant is not None:
        info = np.iinfo(OUT_TYPES[kind_out])
        y = np.clip(np.rint(y / np.float32(quant[0])) + np.float32(quant[1]), info.min, info.max)
    with np.errstate(over="ignore"):
        ref = y.astype(OUT_TYPES[kind_out])
    ref = np.ascontiguousarray(ref.transpose(2, 0, 1)) if nchw else ref
    assert np.array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("kind_in", list(IN_TYPES))
@pytest.mark.parametrize("nchw", [True, False])
@pytest.mark.parametrize("placement", ["origin", "far_corner", "exact_fit", "middle", "single_pixel_row"])
def test_pad_cells_are_exactly_the_cells_outside_the_image(kind_in, nchw, placement):
    rng = np.random.default_rng(3)
    h, w, out_hw, off = {
        "origin": (4, 5, (9, 11), (0, 0)),
        "far_corner": (4, 5, (9, 11), (5, 6)),
        "exact_fit": (6, 7, (6, 7), (0, 0)),
        "middle": (3, 3, (9, 9), (3, 3)),
        "single_pixel_row": (1, 8, (5, 8), (2, 0)),
    }[placement]
    src = _image(kind_in, (h, w, 3), rng)
    pad = [-7.0, 0.5, 9.0] if kind_in == "f32" else [200.0, 1.0, 9.0]
    got = _run(kind_in, "f32", src, out_hw, off, (0, 1, 2), [1.0] * 3, [0.0] * 3, [1.0] * 3, pad, nchw)
    hwc = got.transpose(1, 2, 0) if nchw else got
    expect = np.empty((*out_hw, 3), np.float32)
    expect[:] = np.asarray(pad, np.float32)
    expect[off[0] : off[0] + h, off[1] : off[1] + w] = src.astype(np.float32)
    assert np.array_equal(hwc, expect)


def _simd(on):
    return _core._pack_set_simd(on)


def _random_float32(n, rng):
    """Random bit patterns (every exponent, subnormals, +-inf) with NaN removed, plus exact ties."""
    bits = rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32)
    x = bits.view(np.float32)
    x = x[~np.isnan(x)]
    ties = np.arange(-300, 300, dtype=np.float32) + np.float32(0.5)
    return np.concatenate([x, ties]).astype(np.float32)


@pytest.mark.parametrize("kind_in", list(IN_TYPES))
@pytest.mark.parametrize("kind_out", list(OUT_TYPES))
@pytest.mark.parametrize("nchw", [True, False])
def test_vector_and_baseline_loops_give_the_same_bits(kind_in, kind_out, nchw):
    """Widths above the 2048-element chunk and odd tails; random bit patterns for float32 input."""
    rng = np.random.default_rng(11)
    h, w = 5, 4099  # > 2 chunks, odd tail
    if kind_in == "f32":
        flat = _random_float32(h * w * 3, rng)
        src = np.resize(flat, (h, w, 3)).astype(np.float32)
    elif kind_in == "u16":
        src = rng.integers(0, 65536, (h, w, 3), dtype=np.uint16)
    else:
        src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    quant = (0.37, 5) if kind_out == "i8" else ((0.37, 120) if kind_out == "u8" else None)
    if kind_out in ("u8", "i8"):
        divisor, mean, std = [1.0, 3.0, 255.0], [0.5, 0.0, 10.0], [1.0, 2.0, 7.0]
        if kind_in == "f32":  # keep the values in a range where the integer cast of an unquantized value cannot overflow
            src = np.clip(src, -1e4, 1e4)
    else:
        divisor, mean, std = [255.0, 1.0, 3.0], [0.485, 0.0, 2.0], [0.229, 1.0, 1e-3]
    args = (src, (h + 2, w + 3), (1, 2), (2, 0, 1), divisor, mean, std, [1.0, 2.0, 3.0], nchw, quant)
    prev = _simd(False)
    try:
        base = _run(kind_in, kind_out, *args[:1], *args[1:])
    finally:
        _simd(prev)
    fast = _run(kind_in, kind_out, *args[:1], *args[1:])
    assert np.array_equal(_bits(base), _bits(fast))
    # and both equal the NumPy reference
    d, m, s = (np.asarray(v, np.float32) for v in (divisor, mean, std))
    with np.errstate(all="ignore"):
        y = ((src[:, :, [2, 0, 1]].astype(np.float32) / d) - m) / s
        if quant is not None:
            info = np.iinfo(OUT_TYPES[kind_out])
            y = np.clip(np.rint(y / np.float32(quant[0])) + np.float32(quant[1]), info.min, info.max)
        ref_core = y.astype(OUT_TYPES[kind_out])
    ref = np.empty((h + 2, w + 3, 3), OUT_TYPES[kind_out])
    ref[:] = np.asarray([1.0, 2.0, 3.0]).astype(OUT_TYPES[kind_out])
    ref[1 : 1 + h, 2 : 2 + w] = ref_core
    ref = np.ascontiguousarray(ref.transpose(2, 0, 1)) if nchw else ref
    if kind_out == "f16":
        assert np.array_equal(np.isnan(fast), np.isnan(ref))
        keep = ~np.isnan(ref)
        assert np.array_equal(fast[keep].view(np.uint16), ref[keep].view(np.uint16))
    else:
        assert np.array_equal(fast, ref)


@pytest.mark.parametrize("kind_out", ["u8", "i8"])
@pytest.mark.parametrize("quantize", [None, (1.0, 0)])
@pytest.mark.parametrize("simd", [False, True])
def test_pack_clamp_matches_reference(kind_out, quantize, simd):
    vals = np.array(
        [-1e9, -1, 0, 127.5, 255, 300, 1e9, np.nan, np.inf, -np.inf, 2.5, 3.5, -0.5, 127, 128, 254.9],
        dtype=np.float32,
    )
    info = np.iinfo(OUT_TYPES[kind_out])
    ref = np.rint(vals) if quantize else vals
    ref = np.where(np.isnan(ref), info.min, np.clip(ref, info.min, info.max)).astype(OUT_TYPES[kind_out])
    prev = _core._pack_set_simd(simd)
    try:
        got = _run("f32", kind_out, vals.reshape(1, -1, 1), (1, vals.size), (0, 0), (0,), (1.0,), (0.0,), (1.0,), (0,), True, quantize)
    finally:
        _core._pack_set_simd(prev)
    assert np.array_equal(got.reshape(-1), ref)
