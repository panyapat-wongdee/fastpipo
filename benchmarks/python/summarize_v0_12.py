"""Markdown tables from benchmarks/results/v0.12/masks_{iou,modes,window}.json (median and p95 in ms, ratio of medians)."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v0.12"

# result name -> list of (label, FastPiPo variant, reference variant)
PAIRS = {
    "box_iou": [
        ("box_iou", "fastpipo_box_iou", "supervision_box_iou_batch"),
        ("box_iou", "fastpipo_box_iou", "supervision_oriented_box_iou_batch"),
    ],
    "mask_iou": [
        ("mask_iou, crops", "fastpipo_mask_iou_crops", "supervision_mask_iou_batch_compact"),
        ("mask_iou, crops", "fastpipo_mask_iou_crops", "supervision_mask_iou_batch_dense"),
        ("mask_iou, dense input", "fastpipo_mask_iou_dense_input", "supervision_mask_iou_batch_dense"),
    ],
    "resize_modes": [
        ("bilinear", "fastpipo_bilinear", "torch_bilinear_gt"),
        ("nearest", "fastpipo_nearest", "torch_nearest_gt"),
        ("nearest_cv2", "fastpipo_nearest_cv2", "cv2_nearest_gt"),
    ],
    "semantic_modes": [
        ("semantic_masks nearest", "fastpipo_semantic_nearest", "torch_nearest_argmax"),
    ],
    "crop_window": [
        ("crop window", "crop_window", "dense_then_from_dense"),
        ("crop window", "crop_window", "dense_only"),
    ],
}


def cell(s):
    return f"{s['median_ms']:.2f} ({s['p95_ms']:.2f})"


def main():
    for name in ("masks_iou", "masks_modes", "masks_window"):
        path = RESULTS / f"{name}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        env = data["environment"]
        print(f"\n## {name}\n")
        print(f"{env['cpu']}, {env['logical_cpus']} logical CPUs, git {env['git_commit']}, libs {env['libs']}\n")
        print("| case | what | FastPiPo | reference | speedup |")
        print("| --- | --- | ---: | ---: | ---: |")
        for r in data["results"]:
            for label, mine, ref in PAIRS.get(r["name"], []):
                if mine in r["stats"] and ref in r["stats"]:
                    a, b = r["stats"][mine], r["stats"][ref]
                    print(f"| {r['name']} {r['case']} | {label} vs {ref} | {cell(a)} | {cell(b)} | {b['median_ms'] / a['median_ms']:.2f}x |")


if __name__ == "__main__":
    main()
