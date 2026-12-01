"""Timing of tile cutting: FastPiPo tile_grid + crop_tiles vs SAHI slice_image and supervision.

Record only: v0.2 makes no speed claim and has no gate. Tile 512, SAHI overlap ratio 0.2, supervision
overlap 102 px (the same pixel overlap as int(0.2 * 512)). Median and p95 in ms, single-threaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
from bench_common import interleaved, start_report, summarize, write_report  # noqa: E402

TILE = 512
DEFAULT_SHAPES = ("1080x1920", "2160x3840", "4320x7680")


def parse_shape(text):
    h, w = text.lower().split("x")
    return int(h), int(w)


def variants(image):
    from sahi.slicing import slice_image
    from supervision.detection.tools.inference_slicer import InferenceSlicer
    from supervision.utils.image import crop_image

    shape = image.shape[:2]
    h, w = shape

    def fpp_sahi():
        return fpp.crop_tiles(image, fpp.tile_grid(shape, TILE, overlap_ratio=0.2))

    def fpp_supervision():
        return fpp.crop_tiles(image, fpp.tile_grid(shape, TILE, overlap_px=102, semantics="supervision"))

    def sahi_slice():
        return slice_image(
            image, slice_height=TILE, slice_width=TILE, overlap_height_ratio=0.2, overlap_width_ratio=0.2
        ).images

    def supervision_slice():
        offsets = InferenceSlicer._generate_offset((w, h), (TILE, TILE), (102, 102))
        return [crop_image(image, xyxy) for xyxy in offsets]

    return {
        "fastpipo_sahi": fpp_sahi,
        "sahi_slice_image": sahi_slice,
        "fastpipo_supervision": fpp_supervision,
        "supervision_generate_offset_crop": supervision_slice,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", action="append", help="HxW, repeatable")
    ap.add_argument("--repeat", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="benchmarks/results/v0.2/tiling.json")
    args = ap.parse_args()

    shapes = [parse_shape(s) for s in (args.shape or DEFAULT_SHAPES)]
    report = start_report({"tile": TILE, "repeat": args.repeat, "warmup": args.warmup,
                           "shapes_hw": shapes, "note": "record only, no speed claim"})
    rng = np.random.default_rng(0)
    for h, w in shapes:
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        fns = variants(image)
        counts = {name: len(fn()) for name, fn in fns.items()}
        samples = interleaved(fns, args.warmup, args.repeat)
        report["results"].append({
            "shape_hw": [h, w],
            "tiles": counts,
            "variants": {name: summarize(s) for name, s in samples.items()},
        })
        for name, s in report["results"][-1]["variants"].items():
            print(f"{h}x{w} {name:34s} median {s['median_ms']:.4f} ms  p95 {s['p95_ms']:.4f} ms  ({counts[name]} tiles)")
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
