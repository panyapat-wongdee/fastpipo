"""Markdown tables from benchmarks/results/v0.8/masks_{kernel,full,e2e}.json (median and p95 in ms, ratio of medians)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v0.8"

# result name -> list of (label, fastpipo variant, reference variant)
PAIRS = {
    "mask_merge": [
        ("NMS", "nms_fastpipo_crops", "nms_supervision_dense"),
        ("NMS", "nms_fastpipo_crops", "nms_supervision_compact"),
        ("NMM grouping", "nmm_groups_fastpipo", "nmm_groups_supervision_dense"),
        ("NMM grouping", "nmm_groups_fastpipo", "nmm_groups_supervision_compact"),
    ],
    "masks_from_prototypes": [("YOLO-seg masks", "fastpipo_dense", "ultralytics_process_mask_native"),
                              ("YOLO-seg masks, crop output", "fastpipo_crop", "ultralytics_process_mask_native")],
    "paste_masks": [("paste_masks", "fastpipo_dense", "torchvision_paste_masks_in_image_gt"),
                    ("paste_masks, crop output", "fastpipo_crop", "torchvision_paste_masks_in_image_gt")],
    "semantic_masks": [("semantic_masks", "fastpipo", "torch_interpolate_argmax")],
    "supervision_adapter": [
        ("with_nms", "with_nms_fastpipo", "with_nms_supervision"),
        ("with_nmm", "with_nmm_fastpipo", "with_nmm_supervision"),
        ("with_soft_nms", "with_soft_nms_fastpipo", "with_soft_nms_supervision"),
    ],
    "sahi_dropin_masks": [("Greedy NMM drop-in", "fastpipo_FastGreedyNMMPostprocess", "sahi_GreedyNMMPostprocess")],
    "inference_slicer": [
        ("end to end", "fastpipo_slicer_none_plus_with_nmm", "supervision_slicer_own_filter"),
        ("post-processing only", "postprocess_fastpipo_with_nmm", "postprocess_supervision_with_nmm"),
    ],
}


def cell(s):
    return f"{s['median_ms']:.2f} ({s['p95_ms']:.2f})"


def main():
    for name in ("masks_kernel", "masks_full", "masks_e2e", "masks_e2e_compact", "masks_e2e_dense_compact", "masks_scale"):
        path = RESULTS / f"{name}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        env = data["environment"]
        print(f"\n## {name}\n")
        print(f"{env['cpu']}, {env['logical_cpus']} logical CPUs, git {env['git_commit']}, libs {env['libs']}\n")
        print("| level | case | what | FastPiPo | reference | speedup |")
        print("| --- | --- | --- | ---: | ---: | ---: |")
        for r in data["results"]:
            if r["level"] == "scale":
                cells = " | ".join(f"{k} {cell(v)}" for k, v in r["stats"].items())
                print(f"| scale | {r['case']} | {cells} |")
                continue
            for label, mine, ref in PAIRS.get(r["name"], []):
                if mine in r["stats"] and ref in r["stats"]:
                    a, b = r["stats"][mine], r["stats"][ref]
                    print(f"| {r['level']} | {r['name']} {r['case']} | {label} vs {ref} | {cell(a)} | {cell(b)} | "
                          f"{b['median_ms'] / a['median_ms']:.2f}x |")


if __name__ == "__main__":
    sys.exit(main())
