"""Timing of the v0.15 top-down pose and RTMO functions against the reference code.

Record only: v0.15 has no speed gate (equality with the reference is the gate, see tests/python/golden/). Speed is a
by-product. Parts:

- kernel (``--part kernel``): ``_core.row_argmax_*`` against ``np.argmax`` + ``np.amax`` on SimCC rows,
  ``_core.gaussian_reflect_f32`` against ``scipy.ndimage.gaussian_filter`` per map, ``_core.rtmlib_nms_f32`` against
  rtmlib's ``nms``.
- full call (``--part full``): ``fpp.top_down_crop`` + ``Preprocessor`` against rtmlib's per-box ``preprocess`` and
  against transformers' ``VitPoseImageProcessor``; ``fpp.decode_simcc`` against rtmlib's per-box ``RTMPose.postprocess``;
  ``fpp.decode_vitpose`` (both rules) against ``ViTPose.postprocess`` and ``keypoints_from_heatmaps`` per box;
  ``fpp.decode_rtmo`` against ``RTMO.postprocess``.

Level 3 (a real pose model end to end) is not part of this script: it needs ONNX or checkpoint files that are never
committed. Median and p95 in ms; variants interleaved; machine, versions and thread count in the JSON.

    FASTPIPO_RTMLIB_WHEEL=... python benchmarks/python/bench_top_down.py --part all --out benchmarks/results/v0.15/top_down.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "python" / "golden"))

import fastpipo as fpp  # noqa: E402
from bench_common import interleaved, start_report, summarize, write_report  # noqa: E402
from fastpipo import _core  # noqa: E402

IN_HW = (256, 192)


def row(report, level, name, case, samples):
    stats = {k: summarize(v) for k, v in samples.items()}
    report["results"].append({"level": level, "name": name, "case": case, "stats": stats})
    cells = ", ".join(f"{k} {v['median_ms']:.3f} ({v['p95_ms']:.3f})" for k, v in stats.items())
    print(f"[{level}] {name} {case}: {cells}", flush=True)


def boxes_for(n, seed=0):
    rng = np.random.default_rng(seed)
    x1, y1 = rng.uniform(0, 400, n), rng.uniform(0, 250, n)
    w, h = rng.uniform(40, 200, n), rng.uniform(80, 220, n)
    return np.stack([x1, y1, x1 + w, y1 + h], axis=1).astype(np.float32)


def image():
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)


def synthetic_heatmaps(n, k, h=64, w=48, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0, w - 1, (n, k, 1, 1)), rng.uniform(0, h - 1, (n, k, 1, 1))
    maps = np.exp(-0.5 * (((xx - cx) / 2.5) ** 2 + ((yy - cy) / 2.5) ** 2))
    return (maps + rng.normal(0, 0.004, maps.shape)).astype(np.float32)


def synthetic_simcc(n, k, seed=0):
    rng = np.random.default_rng(seed)

    def axis(width):
        grid = np.arange(width)[None, None, :]
        c = rng.uniform(0, width, (n, k, 1))
        return (np.exp(-0.5 * ((grid - c) / 6.0) ** 2) + rng.normal(0, 0.01, (n, k, width))).astype(np.float32)

    return axis(IN_HW[1] * 2), axis(IN_HW[0] * 2)


def part_kernel(report, args):
    rng = np.random.default_rng(0)
    for rows in (17 * 8, 133 * 32):
        x = rng.random((rows, 384)).astype(np.float32)
        row(report, "kernel", "row_argmax", f"{rows} rows x 384",
            interleaved({"fastpipo_core_row_argmax": lambda: _core.row_argmax_f32(x),
                         "numpy_argmax_amax": lambda: (np.argmax(x, axis=1), np.amax(x, axis=1))}, args.warmup, args.repeat))
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        print("scipy is not installed: the blur kernel is not timed")
    else:
        from fastpipo._top_down import _gaussian_weights

        weights = _gaussian_weights(5)
        for count in (17 * 8, 133 * 8):
            maps = synthetic_heatmaps(1, count)[0]
            row(report, "kernel", "gaussian_reflect", f"{count} maps 64x48, radius 5",
                interleaved({"fastpipo_core_gaussian_reflect": lambda: _core.gaussian_reflect_f32(maps, weights),
                             "scipy_gaussian_filter": lambda: [gaussian_filter(m, sigma=0.8, radius=(5, 5), axes=(0, 1)) for m in maps]},
                            args.warmup, args.repeat))
    import rtmlib_reference

    rt = rtmlib_reference.load()
    for n in (2000, 8400):
        b = rng.uniform(0, 600, (n, 2))
        boxes = np.concatenate([b, b + rng.uniform(20, 80, (n, 2))], axis=1).astype(np.float32)
        scores = rng.random(n).astype(np.float32)
        order = np.ascontiguousarray(np.argsort(scores, kind="stable")[::-1], dtype=np.int64)
        thr = float(np.float32(0.45))
        row(report, "kernel", "rtmlib_nms", f"N={n}",
            interleaved({"fastpipo_core_rtmlib_nms": lambda: _core.rtmlib_nms_f32(boxes, order, thr),
                         "rtmlib_nms": lambda: rt.od_post_processings.nms(boxes, scores, 0.45)},
                        args.warmup, args.repeat if n < 5000 else args.slow_repeat))


def part_full(report, args):
    import rtmlib_reference

    rt = rtmlib_reference.load()
    img = image()
    mean, std = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)
    pose_tool = rtmlib_reference.tool(rt.rtmpose.RTMPose, (IN_HW[1], IN_HW[0]), mean, std)
    pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize(1.0, mean, std, arithmetic="float64"),
                           input_order="bgr", output_order="bgr", layout="nhwc")
    tv_proc = None
    try:
        from transformers import VitPoseImageProcessor

        tv_proc = VitPoseImageProcessor()
    except ImportError:
        print("transformers is not installed: its processor is not timed")
    for n in (1, 8, 32, 128):
        boxes = boxes_for(n)

        def fast_input():
            crops, _ = fpp.top_down_crop(img, boxes, input_size=IN_HW, rule="rtmlib")
            return pre(list(crops))

        variants = {"fastpipo_crop_normalize": fast_input,
                    "rtmlib_preprocess_loop": lambda: [pose_tool.preprocess(img, b) for b in boxes]}
        row(report, "full", "rtmlib input", f"N={n}, 256x192", interleaved(variants, args.warmup, args.repeat))
        if tv_proc is not None:
            rgb = img[..., ::-1].copy()
            xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
            tv_pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize.transformers(tv_proc.image_mean, tv_proc.image_std),
                                      input_order="rgb", output_order="rgb")

            def fast_tv():
                crops, _ = fpp.top_down_crop(rgb, xywh, input_size=IN_HW, rule="transformers", box_format="xywh")
                return tv_pre(list(crops))

            variants = {"fastpipo_crop_normalize": fast_tv,
                        "transformers_processor": lambda: tv_proc(images=rgb, boxes=[xywh], return_tensors="pt")}
            row(report, "full", "transformers input", f"N={n}, 256x192", interleaved(variants, args.warmup, args.repeat))
    for n in (1, 8, 32, 128):
        meta = fpp.TopDownMeta.from_boxes(boxes_for(n), input_size=IN_HW, rule="rtmlib")
        sx, sy = synthetic_simcc(n, 133)
        row(report, "full", "decode_simcc", f"N={n}, K=133",
            interleaved({"fastpipo_decode_simcc": lambda: fpp.decode_simcc(sx, sy, meta),
                         "rtmlib_postprocess_loop": lambda: [pose_tool.postprocess((sx[i : i + 1], sy[i : i + 1]), meta.centers[i], meta.scales[i]) for i in range(n)]},
                        args.warmup, args.repeat))
    vit_tool = rtmlib_reference.tool(rt.vitpose.ViTPose, (IN_HW[1], IN_HW[0]))
    for n in (1, 8, 32):
        maps = synthetic_heatmaps(n, 17)
        meta = fpp.TopDownMeta.from_boxes(boxes_for(n), input_size=IN_HW, rule="rtmlib")
        row(report, "full", "decode_vitpose rtmlib rule", f"N={n}, K=17, 64x48",
            interleaved({"fastpipo_decode_vitpose": lambda: fpp.decode_vitpose(maps, meta),
                         "rtmlib_postprocess_loop": lambda: [vit_tool.postprocess([maps[i : i + 1].copy()], meta.centers[i], meta.scales[i]) for i in range(n)]},
                        args.warmup, args.repeat))
        if tv_proc is not None:
            tmeta = fpp.TopDownMeta.from_boxes(boxes_for(n), input_size=IN_HW, rule="transformers")
            row(report, "full", "decode_vitpose transformers rule", f"N={n}, K=17, 64x48",
                interleaved({"fastpipo_decode_vitpose": lambda: fpp.decode_vitpose(maps, tmeta),
                             "transformers_keypoints_from_heatmaps_loop": lambda: [tv_proc.keypoints_from_heatmaps(maps[i : i + 1], tmeta.centers[i : i + 1], tmeta.scales[i : i + 1]) for i in range(n)]},
                            args.warmup, args.repeat))
    rtmo_tool = rtmlib_reference.tool(rt.rtmo.RTMO, (640, 640), None, None)
    rng = np.random.default_rng(3)
    for n in (2000, 8400):
        centers = rng.uniform(100, 540, (max(n // 12, 3), 2))
        c = centers[rng.integers(0, len(centers), n)] + rng.normal(0, 14, (n, 2))
        wh = rng.uniform(30, 90, (n, 2))
        det = np.concatenate([c - wh / 2, c + wh / 2, rng.random((n, 1))], axis=1)[None].astype(np.float32)
        pose = np.concatenate([rng.uniform(0, 640, (n, 17, 2)), rng.random((n, 17, 1))], axis=2)[None].astype(np.float32)
        row(report, "full", "decode_rtmo", f"N={n}, K=17, score_thr 0.7",
            interleaved({"fastpipo_decode_rtmo": lambda: fpp.decode_rtmo(det, pose, ratio=0.5),
                         "rtmlib_postprocess": lambda: rtmo_tool.postprocess([det.copy(), pose.copy()], 0.5, 0.45, 0.7)},
                        args.warmup, args.repeat))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["kernel", "full", "all"], default="all")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--slow-repeat", type=int, default=5)
    ap.add_argument("--out", default="benchmarks/results/v0.15/top_down.json")
    args = ap.parse_args()
    report = start_report({"repeat": args.repeat, "warmup": args.warmup, "slow_repeat": args.slow_repeat, "threads": 1})
    if args.part in ("kernel", "all"):
        part_kernel(report, args)
    if args.part in ("full", "all"):
        part_full(report, args)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
