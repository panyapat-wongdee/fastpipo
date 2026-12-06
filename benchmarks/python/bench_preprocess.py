"""Timing of preprocessing: FastPiPo Preprocessor vs the usual NumPy chain, cv2 and torchvision.

Record only: v0.7 makes no speed claim and has no gate. Two levels are reported separately:

- kernel: ``_core.pack_u8_f32`` (pad + channel order + float32 normalize + NCHW in one pass) against the NumPy chain
  on the same, already resized image. cv2.resize is not part of this level.
- full: ``Preprocessor.__call__`` (cv2.resize + the kernel) against cv2.resize + the NumPy chain, cv2.resize alone
  (the floor both share), ``cv2.dnn.blobFromImage`` where it expresses the same operation (a plain resize and
  ``divisor`` only), and the torchvision PIL pipeline (a different resize algorithm, labeled as such).

Input is uint8 BGR; output float32 NCHW RGB. Median and p95 in ms, thread count recorded and applied to cv2 and torch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

import fastpipo as fpp  # noqa: E402
from bench_common import interleaved, start_report, summarize, write_report  # noqa: E402
from fastpipo import _core  # noqa: E402

QSCALE, QZP = 0.05, 3
DEFAULT_SHAPES = ("1080x1920", "2160x3840")
CASES = {
    "letterbox640": dict(mode=lambda: fpp.Letterbox(640, pad_value=114), norm="unit"),
    "shorter800_max1333": dict(mode=lambda: fpp.ResizeShorter(800, max_size=1333, stride=32), norm="imagenet"),
    "resizecrop256_224": dict(mode=lambda: fpp.ResizeCrop(256, 224), norm="imagenet"),
}


def parse_shape(text):
    h, w = text.lower().split("x")
    return int(h), int(w)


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


def kernel_variants(images, case):
    """Kernel level for other input and output types, on the resized valid region of the first image."""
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
    pad = float(mode.pad_value)
    pad_f = [float(v) for v in ((np.float32(pad) / d) - m) / s]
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


def build_variants(images, case):
    mode = case["mode"]()
    norm = fpp.Normalize.preset(case["norm"], "rgb")
    pre = fpp.Preprocessor(resize=mode, normalize=norm, input_order="bgr", output_order="rgb")
    geoms = [mode.geometry(*im.shape[:2]) for im in images]
    H, W = pre.output_shape(images)[2:]
    resized = [mode.resize(im, g) for im, g in zip(images, geoms)]
    valids = [r[g.crop[1] : g.crop[1] + g.valid_shape[0], g.crop[0] : g.crop[0] + g.valid_shape[1]]
              for r, g in zip(resized, geoms)]
    d, m, s = norm.constants(3)
    out = np.empty((len(images), 3, H, W), np.float32)

    pad_out = [float(v) for v in ((np.float32(mode.pad_value) / d) - m) / s]

    def kernel_fastpipo():
        for i, (v, g) in enumerate(zip(valids, geoms)):
            _core.pack_u8_f32(v, out[i], g.pad[1], g.pad[0], [2, 1, 0], d.tolist(), m.tolist(), s.tolist(),
                              pad_out, False, 1.0, 0, True)

    def kernel_numpy():
        return np.stack([numpy_pack(v, g, mode, norm, H, W) for v, g in zip(valids, geoms)])

    def full_fastpipo():
        return pre(images)

    def full_fastpipo_out():
        return pre(images, out=out)

    def cv2_resize_only():
        return [mode.resize(im, g) for im, g in zip(images, geoms)]

    def full_numpy():
        outs = []
        for im, g in zip(images, geoms):
            r = mode.resize(im, g)
            v = r[g.crop[1] : g.crop[1] + g.valid_shape[0], g.crop[0] : g.crop[0] + g.valid_shape[1]]
            outs.append(numpy_pack(v, g, mode, norm, H, W))
        return np.stack(outs)

    variants = {}
    if len(images) > 1:
        pre_workers = fpp.Preprocessor(resize=mode, normalize=norm, input_order="bgr", output_order="rgb", workers=4)
        variants["full_fastpipo_workers4"] = lambda: pre_workers(images)
    variants |= {
        "kernel_fastpipo": kernel_fastpipo,
        "kernel_numpy_chain": kernel_numpy,
        "full_fastpipo": full_fastpipo,
        "full_fastpipo_out": full_fastpipo_out,
        "full_numpy_chain": full_numpy,
        "full_cv2_resize_only": cv2_resize_only,
    }
    return variants, mode


def torchvision_variant(images):
    try:
        import torch
        from PIL import Image
        from torchvision import transforms as T
    except ImportError:
        return None
    t = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                   T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    pil = [Image.fromarray(np.ascontiguousarray(im[..., ::-1])) for im in images]

    def run():
        return torch.stack([t(p) for p in pil])

    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", action="append", help="HxW, repeatable")
    ap.add_argument("--batch", action="append", type=int, help="batch size, repeatable")
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1, help="threads for cv2 and torch")
    ap.add_argument("--out", default="benchmarks/results/v0.7/preprocess.json")
    args = ap.parse_args()

    cv2.setNumThreads(args.threads)
    try:
        import torch

        torch.set_num_threads(args.threads)
        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    import torchvision  # noqa: F401  (version recorded below when present)

    shapes = [parse_shape(s) for s in (args.shape or DEFAULT_SHAPES)]
    batches = args.batch or [1, 8]
    report = start_report({
        "repeat": args.repeat, "warmup": args.warmup, "threads": args.threads, "shapes_hw": shapes,
        "batches": batches, "note": "record only, no speed claim",
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "torch": torch_version,
                     "torchvision": getattr(torchvision, "__version__", None), "fastpipo": fpp.__version__},
    })
    rng = np.random.default_rng(0)
    for h, w in shapes:
        base = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        for b in batches:
            images = [base] * b
            for name, case in CASES.items():
                variants, mode = build_variants(images, case)
                if name == "resizecrop256_224":
                    tv = torchvision_variant(images)
                    if tv is not None:
                        variants["full_torchvision_pil_different_resize"] = tv
                if name == "letterbox640" and b == 1:
                    variants.update(kernel_variants(images, case))
                if name == "letterbox640":
                    res = fpp.Resize((640, 640))
                    pre_resize = fpp.Preprocessor(resize=res, normalize="unit", input_order="bgr", output_order="rgb")
                    variants["plainresize640_fastpipo"] = lambda: pre_resize(images)
                    variants["plainresize640_cv2_blobFromImages"] = lambda: cv2.dnn.blobFromImages(
                        images, 1 / 255.0, (640, 640), swapRB=True)
                samples = interleaved(variants, args.warmup, args.repeat)
                summ = {k: summarize(v) for k, v in samples.items()}
                report["results"].append({"shape_hw": [h, w], "batch": b, "case": name, "variants": summ})
                for k, s in summ.items():
                    print(f"{h}x{w} b{b} {name:20s} {k:40s} median {s['median_ms']:9.3f} ms  p95 {s['p95_ms']:9.3f} ms")
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
