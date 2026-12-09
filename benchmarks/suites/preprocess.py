"""Preprocessing: ``fpp.Preprocessor`` against the usual NumPy chain, cv2 and torchvision (ported from ``bench_preprocess.py``).

Speed is a by-product, not the pitch, and FastPiPo does not beat OpenCV at resizing: the resize is a cv2 call in every
variant and is the floor both share (``full_cv2_resize_only``). Two levels are reported separately:

- kernel: ``_core.pack_u8_f32`` (pad + channel order + float32 normalize + NCHW in one pass) against the NumPy chain on the
  same, already resized image (cv2.resize is not part of this level), and the other input and output types.
- full: ``Preprocessor.__call__`` (cv2.resize + the kernel) against cv2.resize + the NumPy chain, cv2.resize alone,
  ``cv2.dnn.blobFromImages`` where it expresses the same operation (a plain resize and ``divisor`` only), and the
  torchvision PIL pipeline (a different resize algorithm, labeled as such).

Input is uint8 BGR, output float32 NCHW RGB. The thread count is recorded and applied to cv2 and torch. The
``ResizeCrop(256, 224)`` rows are the ones where the kernel does not pay: the crop makes the tensor small.
"""

from __future__ import annotations

import numpy as np

from benchmarks.harness.registry import Case, Context, benchmark

QSCALE, QZP = 0.05, 3
_PARAMS = {"shapes": ("1080x1920", "2160x3840"), "batches": (1, 8), "warmup": 5, "repeats": 100, "threads": 1}
_QUICK = {"shapes": ("1080x1920",), "batches": (1, 8), "warmup": 2, "repeats": 20}
_SMOKE = {"shapes": ("270x480",), "batches": (1,)}


def _cases():
    import fastpipo as fpp

    return {
        "letterbox640": dict(mode=lambda: fpp.Letterbox(640, pad_value=114), norm="unit"),
        "shorter800_max1333": dict(mode=lambda: fpp.ResizeShorter(800, max_size=1333, stride=32), norm="imagenet"),
        "resizecrop256_224": dict(mode=lambda: fpp.ResizeCrop(256, 224), norm="imagenet"),
    }


def numpy_pack(valid, geom, mode, norm, H, W, out="f32"):
    """The usual chain on one resized image: pad, BGR->RGB, float32 normalize, optional cast, HWC->CHW."""
    left, top = geom.pad[0], geom.pad[1]
    pad = mode.pad_value if not isinstance(mode.pad_value, str) else 0
    canvas = np.full((H, W, 3), pad, dtype=valid.dtype)
    canvas[top : top + valid.shape[0], left : left + valid.shape[1]] = valid
    d, m, s = norm.constants(3)
    y = (canvas[..., ::-1].astype(np.float32) / d - m) / s
    if out == "f16":
        y = y.astype(np.float16)
    elif out == "i8":
        y = np.clip(np.rint(y / np.float32(QSCALE)) + np.float32(QZP), -128, 127).astype(np.int8)
    return np.ascontiguousarray(y.transpose(2, 0, 1))


def _setup(images, case):
    import fastpipo as fpp

    mode = case["mode"]()
    norm = fpp.Normalize.preset(case["norm"], "rgb")
    pre = fpp.Preprocessor(resize=mode, normalize=norm, input_order="bgr", output_order="rgb")
    geoms = [mode.geometry(*im.shape[:2]) for im in images]
    H, W = pre.output_shape(images)[2:]
    resized = [mode.resize(im, g) for im, g in zip(images, geoms)]
    valids = [r[g.crop[1] : g.crop[1] + g.valid_shape[0], g.crop[0] : g.crop[0] + g.valid_shape[1]]
              for r, g in zip(resized, geoms)]
    return mode, norm, pre, geoms, (H, W), valids


def kernel_variants(images, case):
    """The kernel for other input and output types, on the resized valid region of the first image."""
    import fastpipo as fpp
    from fastpipo import _core

    mode = case["mode"]()
    norm = fpp.Normalize.preset(case["norm"], "rgb")
    g = mode.geometry(*images[0].shape[:2])
    resized = mode.resize(images[0], g)
    valid8 = resized[g.crop[1] : g.crop[1] + g.valid_shape[0], g.crop[0] : g.crop[0] + g.valid_shape[1]]
    rng = np.random.default_rng(1)
    valid16 = rng.integers(0, 4096, valid8.shape, dtype=np.uint16)
    valid32 = (rng.random(valid8.shape) * 255).astype(np.float32)
    H, W = mode.fixed_output_shape() or (g.valid_shape[0] + g.pad[1] + g.pad[3], g.valid_shape[1] + g.pad[0] + g.pad[2])
    d, m, s = norm.constants(3)
    pad_f = [float(v) for v in ((np.float32(float(mode.pad_value)) / d) - m) / s]
    pad_q = [float(np.clip(np.rint(v / np.float32(QSCALE)) + QZP, -128, 127)) for v in pad_f]
    outs = {k: np.empty((3, H, W), dt) for k, dt in (("f32", np.float32), ("f16", np.float16), ("i8", np.int8))}
    variants = {}

    def add(name, kin, valid, kout):
        dst = outs[kout]
        view = dst.view(np.uint16) if kout == "f16" else dst
        kernel = getattr(_core, f"pack_{kin}_{kout}")
        padv = pad_q if kout == "i8" else pad_f
        variants[f"kernel_{name}_fastpipo"] = lambda: kernel(
            valid, view, g.pad[1], g.pad[0], [2, 1, 0], d.tolist(), m.tolist(), s.tolist(), padv, kout == "i8",
            QSCALE, QZP, True)
        variants[f"kernel_{name}_numpy_chain"] = lambda: numpy_pack(valid, g, mode, norm, H, W, kout)

    add("u16_in_f32_out", "u16", valid16, "f32")
    add("f32_in_f32_out", "f32", valid32, "f32")
    add("u8_in_f16_out", "u8", valid8, "f16")
    add("u8_in_i8_quantized_out", "u8", valid8, "i8")
    return variants


def _images(ctx: Context):
    rng = np.random.default_rng(0)
    for text in ctx.params["shapes"]:
        h, w = (int(v) for v in text.lower().split("x"))
        base = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        for b in ctx.params["batches"]:
            yield h, w, b, [base] * b


def _threads(ctx):
    import cv2

    cv2.setNumThreads(ctx.params["threads"])
    try:
        import torch

        torch.set_num_threads(ctx.params["threads"])
    except ImportError:
        pass


@benchmark(
    name="preprocess.kernel.synthetic", level="kernel", suites=("quick",), params=_PARAMS, quick_params=_QUICK,
    smoke_params=_SMOKE,
    notes=("The fused pack kernel (pad, channel order, normalize, NCHW in one pass) against the NumPy chain on the same "
           "resized image: 10x to 23x for uint8 to float32. cv2.resize is not part of this level. Speed is a by-product."),
)
def kernel(ctx: Context):
    from fastpipo import _core

    _threads(ctx)
    for h, w, b, images in _images(ctx):
        for name, case in _cases().items():
            mode, norm, _, geoms, (H, W), valids = _setup(images, case)
            d, m, s = norm.constants(3)
            out = np.empty((len(images), 3, H, W), np.float32)
            pad_out = [float(v) for v in ((np.float32(mode.pad_value) / d) - m) / s]

            def kernel_fastpipo():
                for i, (v, g) in enumerate(zip(valids, geoms)):
                    _core.pack_u8_f32(v, out[i], g.pad[1], g.pad[0], [2, 1, 0], d.tolist(), m.tolist(), s.tolist(),
                                      pad_out, False, 1.0, 0, True)

            def kernel_numpy():
                return np.stack([numpy_pack(v, g, mode, norm, H, W) for v, g in zip(valids, geoms)])

            def check():
                kernel_fastpipo()
                if not np.array_equal(out, kernel_numpy()):
                    raise AssertionError(f"{name}: the pack kernel differs from the NumPy chain")
                return "equal"

            variants = {"kernel_fastpipo": kernel_fastpipo, "kernel_numpy_chain": kernel_numpy}
            if name == "letterbox640" and b == 1:
                variants |= kernel_variants(images, case)
            pairs = {"kernel_fastpipo": "kernel_numpy_chain"}
            pairs.update({k: k.replace("_fastpipo", "_numpy_chain") for k in variants if k.endswith("_fastpipo")
                          and k != "kernel_fastpipo"})
            yield Case(f"{name}/{h}x{w}/b{b}", {"shape_hw": [h, w], "batch": b, "case": name}, variants, check=check,
                       pairs=pairs)


@benchmark(
    name="preprocess.full.synthetic", level="postprocess", suites=("quick",), params=_PARAMS, quick_params=_QUICK,
    smoke_params=_SMOKE,
    notes=("Preprocessor.__call__ against cv2.resize plus the NumPy chain: 2.6x to 7.9x, and 1.3x to 2.1x against "
           "cv2.dnn.blobFromImages on a plain resize. full_cv2_resize_only is the floor both share; FastPiPo does not beat "
           "OpenCV at resizing. ResizeCrop(256, 224) is about on par (0.93x to 1.05x): the crop makes the tensor small. "
           "full_torchvision_pil_different_resize is a different resize algorithm, a reference point only."),
)
def full(ctx: Context):
    import cv2

    import fastpipo as fpp

    _threads(ctx)
    for h, w, b, images in _images(ctx):
        for name, case in _cases().items():
            mode, norm, pre, geoms, (H, W), valids = _setup(images, case)
            out = np.empty((len(images), 3, H, W), np.float32)

            def full_numpy():
                outs = []
                for im, g in zip(images, geoms):
                    r = mode.resize(im, g)
                    v = r[g.crop[1] : g.crop[1] + g.valid_shape[0], g.crop[0] : g.crop[0] + g.valid_shape[1]]
                    outs.append(numpy_pack(v, g, mode, norm, H, W))
                return np.stack(outs)

            variants = {}
            if len(images) > 1:
                workers = fpp.Preprocessor(resize=mode, normalize=norm, input_order="bgr", output_order="rgb", workers=4)
                variants["full_fastpipo_workers4"] = lambda workers=workers: workers(images)
            variants |= {
                "full_fastpipo": lambda: pre(images),
                "full_fastpipo_out": lambda: pre(images, out=out),
                "full_numpy_chain": full_numpy,
                "full_cv2_resize_only": lambda: [mode.resize(im, g) for im, g in zip(images, geoms)],
            }
            if name == "resizecrop256_224":
                tv = _torchvision(images)
                if tv is not None:
                    variants["full_torchvision_pil_different_resize"] = tv
            if name == "letterbox640":
                pre_resize = fpp.Preprocessor(resize=fpp.Resize((640, 640)), normalize="unit", input_order="bgr",
                                              output_order="rgb")
                variants["plainresize640_fastpipo"] = lambda pre_resize=pre_resize: pre_resize(images)
                variants["plainresize640_cv2_blobFromImages"] = lambda: cv2.dnn.blobFromImages(
                    images, 1 / 255.0, (640, 640), swapRB=True)

            def check():
                if not np.array_equal(pre(images)[0], full_numpy()):
                    raise AssertionError(f"{name}: Preprocessor differs from the NumPy chain")
                return "equal"

            pairs = {"full_fastpipo": "full_numpy_chain", "full_fastpipo_out": "full_numpy_chain",
                     "full_fastpipo_workers4": "full_numpy_chain",
                     "plainresize640_fastpipo": "plainresize640_cv2_blobFromImages"}
            yield Case(f"{name}/{h}x{w}/b{b}", {"shape_hw": [h, w], "batch": b, "case": name}, variants, check=check,
                       pairs=pairs)


def _torchvision(images):
    try:
        import torch
        from PIL import Image
        from torchvision import transforms as T
    except ImportError:
        return None
    t = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                   T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    pil = [Image.fromarray(np.ascontiguousarray(im[..., ::-1])) for im in images]
    return lambda: torch.stack([t(p) for p in pil])
