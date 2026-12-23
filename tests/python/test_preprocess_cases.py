import itertools
import json
import multiprocessing
import sys

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo._normalize import Normalize, Quantize

pytest.importorskip("cv2")

SRC = {
    ("rgb", "rgb"): (0, 1, 2), ("rgb", "bgr"): (2, 1, 0), ("bgr", "rgb"): (2, 1, 0), ("bgr", "bgr"): (0, 1, 2),
    ("rgba", "rgb"): (0, 1, 2), ("rgba", "bgr"): (2, 1, 0), ("bgra", "rgb"): (2, 1, 0), ("bgra", "bgr"): (0, 1, 2),
    ("gray", "gray"): (0,), ("gray", "rgb"): (0, 0, 0), ("gray", "bgr"): (0, 0, 0),
}
CHANNELS = {"rgb": 3, "bgr": 3, "rgba": 4, "bgra": 4, "gray": 1}


def make_image(order, h, w, seed=0, dtype=np.uint8):
    rng = np.random.default_rng(seed)
    shape = (h, w) if order == "gray" else (h, w, CHANNELS[order])
    if dtype == np.uint8:
        return rng.integers(0, 256, shape, dtype=np.uint8)
    if dtype == np.uint16:
        return rng.integers(0, 256, shape, dtype=np.uint16)
    return (rng.random(shape) * 255).astype(np.float32)


def _ceil(v, stride):
    return -(-v // stride) * stride


def reference_preprocess(images, resize, norm, input_order, output_order, gray_to_3ch=False, layout="nchw",
                         dtype="float32", quantize=None):
    """NumPy-only reference: geometry and cv2 resize from the resize mode, then crop, pad in pixel units,
    channel reorder, the float32 formula, quantize, cast, transpose."""
    chans = list(SRC[(input_order, output_order)])
    C = len(chans)
    parts = []
    for img in images:
        a = img if img.ndim == 3 else img[..., None]
        g = resize.geometry(*a.shape[:2])
        r = resize.resize(a, g)
        cx, cy = g.crop
        vh, vw = g.valid_shape
        parts.append((r[cy : cy + vh, cx : cx + vw][..., chans], g))
    fixed = parts[0][1].fixed_output if parts else None
    ext = [(v.shape[0] + g.pad[1] + g.pad[3], v.shape[1] + g.pad[0] + g.pad[2]) for v, g in parts]
    if fixed is not None:
        H, W = fixed
    else:
        H = _ceil(max(e[0] for e in ext), resize.stride)
        W = _ceil(max(e[1] for e in ext), resize.stride)
    pad_value = resize.pad_value
    mean_pad = isinstance(pad_value, str)
    pad_px = np.zeros(C, np.float32) if mean_pad else np.broadcast_to(np.asarray(pad_value, np.float32), (C,))
    outs = []
    for (v, g), (eh, ew) in zip(parts, ext):
        left, top = g.pad[0], g.pad[1]
        if norm.is_per_image:
            mean, std = norm.image_constants(v)
            div = np.full(C, 1, np.float32)
        else:
            div, mean, std = norm.constants(C)
        canvas = np.empty((H, W, C), np.float32)
        canvas[:] = pad_px
        canvas[top : top + v.shape[0], left : left + v.shape[1]] = v.astype(np.float32)
        y = ((canvas / div) - mean) / std
        if mean_pad:
            mask = np.ones((H, W), bool)
            mask[top : top + v.shape[0], left : left + v.shape[1]] = False
            y[mask] = 0.0
        if quantize is not None:
            info = np.iinfo(dtype)
            y = np.clip(np.rint(y / np.float32(quantize.scale)) + np.float32(quantize.zero_point), info.min, info.max)
        y = y.astype(dtype)
        outs.append(y.transpose(2, 0, 1) if layout == "nchw" else y)
    shape = (0, C, H, W) if layout == "nchw" else (0, H, W, C)
    return np.ascontiguousarray(np.stack(outs)) if outs else np.zeros(shape, dtype)


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    if a.dtype == np.float16:
        a, b = a.view(np.uint16), b.view(np.uint16)
    assert np.array_equal(a, b)


MODES = {
    "letterbox": lambda: fpp.Letterbox(64),
    "letterbox_rect": lambda: fpp.Letterbox((48, 80), pad_value=(1, 2, 3)),
    "letterbox_auto": lambda: fpp.Letterbox(64, square=False, stride=16, center=False),
    "resize": lambda: fpp.Resize((48, 40)),
    "shorter": lambda: fpp.ResizeShorter(40, max_size=70, stride=8, pad_value=9),
    "crop": lambda: fpp.ResizeCrop(40, 32),
    "none": lambda: fpp.NoResize(stride=8, pad_value=5),
}
NORMS = {
    "none": lambda o: fpp.Normalize(),
    "unit": lambda o: "unit",
    "imagenet": lambda o: "imagenet",
    "caffe": lambda o: "caffe",
    "per_image": lambda o: fpp.Normalize.per_image(),
    "custom": lambda o: fpp.Normalize(255, (0.1, 0.2, 0.3)[: 3 if o != "gray" else 1], 0.5),
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("norm", list(NORMS))
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_matches_reference_for_every_mode_normalization_layout_dtype(mode, norm, layout, dtype):
    images = [make_image("bgr", 30, 50, 1), make_image("bgr", 41, 23, 2)]
    resize = MODES[mode]()
    n = NORMS[norm]("rgb")
    pre = fpp.Preprocessor(resize=resize, normalize=n, input_order="bgr", output_order="rgb", layout=layout,
                           dtype=dtype)
    x, meta = pre(images)
    from fastpipo._normalize import resolve_normalize

    same(x, reference_preprocess(images, resize, resolve_normalize(n, "rgb"), "bgr", "rgb", layout=layout,
                                 dtype=dtype))
    assert len(meta) == 2


@pytest.mark.parametrize("pair", list(SRC))
def test_channel_order_pairs(pair):
    inp, outp = pair
    img = make_image(inp, 20, 30, 3)
    gray3 = inp == "gray" and outp != "gray"
    pre = fpp.Preprocessor(resize=fpp.Letterbox(32), normalize="unit", input_order=inp, output_order=outp,
                           gray_to_3ch=gray3)
    x, _ = pre(img)
    same(x, reference_preprocess([img], fpp.Letterbox(32), Normalize.preset("unit", outp), inp, outp))
    assert x.shape == (1, 1 if outp == "gray" else 3, 32, 32)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_input_dtypes(dtype):
    img = make_image("rgb", 25, 35, 4, dtype)
    pre = fpp.Preprocessor(resize=fpp.Resize(16), normalize="imagenet", input_order="rgb", output_order="rgb")
    x, _ = pre(img)
    same(x, reference_preprocess([img], fpp.Resize(16), Normalize.preset("imagenet", "rgb"), "rgb", "rgb"))


def test_pad_value_per_channel_lands_in_output_order():
    img = make_image("bgr", 10, 40, 5)
    mode = fpp.Letterbox(40, pad_value=(0, 114, 255))
    pre = fpp.Preprocessor(resize=mode, normalize=fpp.Normalize(), input_order="bgr", output_order="rgb")
    x, meta = pre(img)
    assert meta[0].pad == (0, 15, 0, 15)
    assert (x[0, 0, :15] == 0).all() and (x[0, 1, :15] == 114).all() and (x[0, 2, :15] == 255).all()
    assert (x[0, 0, 25:] == 0).all() and (x[0, 2, 25:] == 255).all()


def test_pad_value_is_in_pixel_units_before_normalization():
    img = make_image("rgb", 10, 40, 5)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(40, pad_value=114), normalize="unit", input_order="rgb",
                           output_order="rgb")
    x, _ = pre(img)
    assert x[0, 0, 0, 0] == np.float32(114) / np.float32(255)


@pytest.mark.parametrize("norm", ["imagenet", "caffe", fpp.Normalize.per_image()])
def test_pad_mean_gives_exact_zero(norm):
    img = make_image("rgb", 10, 40, 5)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(40, pad_value="mean"), normalize=norm, input_order="rgb",
                           output_order="rgb")
    x, _ = pre(img)
    assert (x[0, :, :15] == 0).all() and (x[0, :, 25:] == 0).all()


def test_pad_mean_with_quantize_is_zero_point():
    img = make_image("rgb", 10, 40, 5)
    q = fpp.Quantize(1 / 64, 7)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(40, pad_value="mean"), normalize="signed", input_order="rgb",
                           output_order="rgb", dtype="int8", quantize=q)
    x, _ = pre(img)
    assert (x[0, :, :15] == 7).all()
    ref = reference_preprocess([img], fpp.Letterbox(40, pad_value="mean"), Normalize.preset("signed", "rgb"),
                               "rgb", "rgb", dtype="int8", quantize=q)
    same(x, ref)


@pytest.mark.parametrize("dtype,q", [("int8", fpp.Quantize(1 / 32, -5)), ("uint8", fpp.Quantize(1 / 32, 128))])
def test_quantized_outputs(dtype, q):
    img = make_image("rgb", 20, 20, 6)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(32, pad_value=0), normalize="signed", input_order="rgb",
                           output_order="bgr", dtype=dtype, quantize=q, layout="nhwc")
    x, _ = pre(img)
    same(x, reference_preprocess([img], fpp.Letterbox(32, pad_value=0), Normalize.preset("signed", "bgr"), "rgb",
                                 "bgr", layout="nhwc", dtype=dtype, quantize=q))
    assert x.dtype == getattr(np, dtype)


def test_raw_uint8_output_keeps_pixels():
    img = make_image("bgr", 20, 30, 7)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(32, pad_value=114), normalize="none", input_order="bgr",
                           output_order="bgr", dtype="uint8", layout="nhwc")
    x, _ = pre(img)
    assert x.dtype == np.uint8
    same(x, reference_preprocess([img], fpp.Letterbox(32, pad_value=114), Normalize.preset("none", "bgr"), "bgr",
                                 "bgr", layout="nhwc", dtype="uint8"))
    assert (x[0, :5] == 114).all()


def test_batch_padding_is_recorded_in_meta():
    a, b = make_image("rgb", 30, 60, 1), make_image("rgb", 60, 30, 2)
    mode = fpp.ResizeShorter(32, max_size=64, stride=16, pad_value=3)
    pre = fpp.Preprocessor(resize=mode, normalize="none", input_order="rgb", output_order="rgb",
                           dtype="float32")
    x, meta = pre([a, b])
    ga, gb = mode.geometry(30, 60), mode.geometry(60, 30)
    H = -(-max(ga.resized_shape[0], gb.resized_shape[0]) // 16) * 16
    W = -(-max(ga.resized_shape[1], gb.resized_shape[1]) // 16) * 16
    assert x.shape == (2, 3, H, W)
    for m, g in zip(meta, (ga, gb)):
        assert m.output_shape == (H, W)
        assert m.batch_pad == (W - g.resized_shape[1], H - g.resized_shape[0])
        assert m.pad == (0, 0, m.batch_pad[0], m.batch_pad[1])
    assert meta[0].batch_pad != (0, 0)
    ref = reference_preprocess([a, b], mode, Normalize.preset("none", "rgb"), "rgb", "rgb")
    same(x, ref)
    assert (x[0, :, ga.resized_shape[0] :] == 3).all()


def test_negative_stride_view_equals_its_contiguous_copy():
    base = make_image("rgb", 33, 47, 8)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(40), normalize="imagenet", input_order="bgr", output_order="rgb")
    for view in (base[..., ::-1], base[:, ::-1], base[::2], base[::-1, ::-1]):
        a, _ = pre(view)
        b, _ = pre(np.ascontiguousarray(view))
        same(a, b)


def test_negative_stride_without_resize():
    base = make_image("rgb", 33, 47, 8)
    pre = fpp.Preprocessor(resize=None, normalize="unit", input_order="rgb", output_order="rgb")
    a, _ = pre(base[::-1, ::-1])
    b, _ = pre(np.ascontiguousarray(base[::-1, ::-1]))
    same(a, b)
    assert a.shape == (1, 3, 33, 47)


def test_out_buffer_is_filled_and_returned():
    img = make_image("rgb", 20, 30, 9)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(32), normalize="unit", input_order="rgb", output_order="rgb")
    shape = pre.output_shape(img)
    assert shape == (1, 3, 32, 32)
    buf = np.full(shape, 7, np.float32)
    x, _ = pre(img, out=buf)
    assert x is buf
    same(buf, pre(img)[0])


def test_float16_out_buffer():
    img = make_image("rgb", 20, 30, 9)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(32), normalize="unit", input_order="rgb", output_order="rgb",
                           dtype="float16")
    buf = np.zeros(pre.output_shape(img), np.float16)
    x, _ = pre(img, out=buf)
    assert x is buf
    same(buf, pre(img)[0])


def test_empty_list_gives_empty_batch_for_fixed_size_modes():
    for resize, shape in ((fpp.Letterbox(64), (0, 3, 64, 64)), (fpp.Resize((8, 9)), (0, 3, 8, 9)),
                          (fpp.ResizeCrop(10, 6), (0, 3, 6, 6))):
        pre = fpp.Preprocessor(resize=resize, normalize="unit", input_order="rgb", output_order="rgb")
        x, meta = pre([])
        assert x.shape == shape and len(meta) == 0
    pre = fpp.Preprocessor(resize=fpp.Letterbox(64), normalize="unit", input_order="rgb", output_order="rgb",
                           layout="nhwc")
    assert pre([])[0].shape == (0, 64, 64, 3)


def test_pil_image_matches_array():
    Image = pytest.importorskip("PIL.Image")
    arr = make_image("rgb", 20, 30, 10)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(32), normalize="imagenet", input_order="rgb", output_order="rgb")
    same(pre(Image.fromarray(arr))[0], pre(arr)[0])


def test_single_image_and_one_element_list_agree():
    img = make_image("rgb", 20, 30, 11)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(32), normalize="unit", input_order="rgb", output_order="rgb")
    a, ma = pre(img)
    b, mb = pre([img])
    same(a, b)
    assert ma == mb


def test_dict_round_trip_gives_equal_output():
    img = make_image("bgr", 25, 40, 12)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(48, square=False, pad_value=(1, 2, 3)), normalize="clip",
                           input_order="bgr", output_order="rgb", layout="nhwc", dtype="float16")
    d = json.loads(json.dumps(pre.to_dict()))
    again = fpp.Preprocessor.from_dict(d)
    same(pre(img)[0], again(img)[0])
    assert again.to_dict() == pre.to_dict()
    q = fpp.Preprocessor(resize=fpp.Resize(8), normalize=fpp.Normalize.per_image(), input_order="rgb",
                         output_order="rgb", dtype="int8", quantize=fpp.Quantize(0.1, 3))
    assert fpp.Preprocessor.from_dict(json.loads(json.dumps(q.to_dict()))).to_dict() == q.to_dict()


def test_boxes_map_back_to_the_original_image():
    h, w = 90, 160
    img = np.zeros((h, w, 3), np.uint8)
    img[30:60, 40:120] = 255  # the object, original box (40, 30, 120, 60)
    pre = fpp.Preprocessor(resize=fpp.Letterbox(64), normalize="unit", input_order="rgb", output_order="rgb")
    x, meta = pre(img)
    ys, xs = np.nonzero(x[0, 0] > 0.5)
    box_in = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float64)
    back = meta.to_original(box_in)
    assert np.abs(back - [[40, 30, 120, 60]]).max() <= 1.5
    assert np.abs(meta.to_original(meta.to_input(np.array([[40.0, 30, 120, 60]]))) - [[40, 30, 120, 60]]).max() < 1e-9


def test_crop_meta_maps_back():
    img = make_image("rgb", 60, 80, 13)
    pre = fpp.Preprocessor(resize=fpp.ResizeCrop(30, 20), normalize="unit", input_order="rgb", output_order="rgb")
    _, meta = pre(img)
    m = meta[0]
    assert m.crop != (0, 0) and m.output_shape == (20, 20)
    assert np.allclose(m.to_original(np.array([[0.0, 0.0, 20.0, 20.0]])),
                       [[m.crop[0] / m.scale[0], m.crop[1] / m.scale[1], (m.crop[0] + 20) / m.scale[0],
                         (m.crop[1] + 20) / m.scale[1]]])


def test_gray_image_forms():
    g2 = make_image("gray", 12, 16, 14)
    pre = fpp.Preprocessor(resize=fpp.Resize(8), normalize="unit", input_order="gray", output_order="gray")
    a, _ = pre(g2)
    b, _ = pre(g2[..., None])
    same(a, b)
    assert a.shape == (1, 1, 8, 8)


def test_float_input_is_not_clipped_or_modified():
    img = (np.random.default_rng(0).random((8, 8, 3)) * 1000 - 300).astype(np.float32)
    pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize(1, 0, 1), input_order="rgb", output_order="rgb")
    x, _ = pre(img)
    assert np.array_equal(x[0].transpose(1, 2, 0), img)


@pytest.mark.parametrize("shape", [(1, 4000), (4000, 1)])
@pytest.mark.parametrize("mode", [lambda: fpp.Letterbox(64), lambda: fpp.Resize(32),
                                  lambda: fpp.ResizeShorter(40, max_size=80, stride=8)])
def test_extreme_aspect_ratios_preprocess_without_error(shape, mode):
    img = make_image("rgb", *shape, seed=15)
    resize = mode()
    pre = fpp.Preprocessor(resize=resize, normalize="unit", input_order="rgb", output_order="rgb")
    x, meta = pre(img)
    same(x, reference_preprocess([img], resize, Normalize.preset("unit", "rgb"), "rgb", "rgb"))
    assert min(meta[0].resized_shape) >= 1


def _mixed_batch(n=8):
    sizes = [(30, 50), (41, 23), (64, 64), (17, 90), (50, 30), (33, 33), (72, 40), (25, 60)]
    return [make_image("bgr", *sizes[i % len(sizes)], seed=40 + i) for i in range(n)]


@pytest.mark.parametrize("mode", ["letterbox", "shorter", "crop", "none"])
@pytest.mark.parametrize("workers", [2, 8])
def test_workers_give_the_same_batch_and_meta(mode, workers):
    images = _mixed_batch(8)
    kw = dict(resize=MODES[mode](), normalize="imagenet", input_order="bgr", output_order="rgb")
    one = fpp.Preprocessor(**kw)
    many = fpp.Preprocessor(**kw, workers=workers)
    a, ma = one(images)
    b, mb = many(images)
    same(a, b)
    assert ma == mb
    many(images)  # the pool is reused


def test_workers_with_per_image_statistics_and_quantize():
    images = _mixed_batch(6)
    kw = dict(resize=fpp.Letterbox(48, pad_value="mean"), normalize=fpp.Normalize.per_image(), input_order="bgr",
              output_order="rgb", dtype="int8", quantize=fpp.Quantize(0.05, 2))
    same(fpp.Preprocessor(**kw)(images)[0], fpp.Preprocessor(**kw, workers=4)(images)[0])


def test_workers_validation_and_dict_round_trip():
    for bad, error in ((0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError), ("2", TypeError)):
        with pytest.raises(error, match="workers"):
            fpp.Preprocessor(resize=fpp.Resize(8), normalize="unit", input_order="rgb", output_order="rgb",
                             workers=bad)
    pre = fpp.Preprocessor(resize=fpp.Resize(8), normalize="unit", input_order="rgb", output_order="rgb", workers=3)
    assert pre.to_dict()["workers"] == 3
    assert fpp.Preprocessor.from_dict(pre.to_dict()).workers == 3
    d = pre.to_dict()
    del d["workers"]
    assert fpp.Preprocessor.from_dict(d).workers == 1


def test_workers_errors_propagate_and_leave_out_untouched():
    import cv2

    ok = np.zeros((16, 16), np.uint16)
    bad = np.zeros((16, 16), np.uint16)
    bad[:, ::2] = 255
    pre = fpp.Preprocessor(resize=fpp.Resize(33, interpolation=cv2.INTER_CUBIC), normalize="none", dtype="uint8",
                           input_order="gray", output_order="gray", workers=4)
    out = np.full(pre.output_shape([ok, bad]), 9, np.uint8)
    with pytest.raises(ValueError, match="after resizing"):
        pre([ok, bad], out=out)
    assert (out == 9).all()


def test_preprocessor_with_workers_can_be_pickled_and_copied():
    import copy
    import pickle

    pre = fpp.Preprocessor(resize=fpp.Resize(8), normalize="unit", input_order="rgb", output_order="rgb", workers=2)
    imgs = [make_image("rgb", 20, 20, 1), make_image("rgb", 20, 20, 2)]
    pre(imgs)
    for clone in (copy.deepcopy(pre), pickle.loads(pickle.dumps(pre))):
        assert clone.workers == 2
        same(clone(imgs)[0], pre(imgs)[0])


def _preprocess_in_child(pre, images, queue) -> None:
    queue.put(pre(images)[0].tobytes())


@pytest.mark.skipif(sys.platform == "win32", reason="the fork start method is POSIX only")
# Python 3.12 warns that fork() in a multi-threaded process may deadlock: the fork is what this test checks.
@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
def test_workers_used_before_a_fork_work_in_the_child():
    """A `DataLoader` worker is a forked child: the threads of the parent's pool do not exist there."""
    pre = fpp.Preprocessor(resize=None, normalize="unit", input_order="rgb", output_order="rgb", workers=2)
    images = [make_image("rgb", 20, 20, 1), make_image("rgb", 20, 20, 2)]
    expected = pre(images)[0].tobytes()  # starts the pool
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_preprocess_in_child, args=(pre, images, queue), daemon=True)
    child.start()
    try:
        assert queue.get(timeout=20) == expected
        child.join(timeout=20)
        assert child.exitcode == 0
    finally:
        child.kill()
    assert pre(images)[0].tobytes() == expected  # the parent keeps its pool
