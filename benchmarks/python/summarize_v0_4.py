"""Markdown tables for benchmarks/results/v0.4/v0_4.json (levels 1-3, FastPiPo vs ensemble-boxes and supervision)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def cell(v):
    return f"{v['median_ms']:.2f} ({v['p95_ms']:.2f})" if v["median_ms"] < 10 else f"{v['median_ms']:.1f} ({v['p95_ms']:.1f})"


def ratio(a, b):
    r = a["median_ms"] / b["median_ms"]
    return f"{r:.1f}×" if r >= 10 else f"{r:.2f}×"


def pair_cells(v, ref, got):
    if ref not in v or got not in v:
        return "skipped"
    return f"{cell(v[ref])} / {cell(v[got])} = **{ratio(v[ref], v[got])}**"


def table(title, head, rows):
    out = [f"### {title}", "", "| " + " | ".join(head) + " |", "| --- " + "| ---: " * (len(head) - 1) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


POST = [
    ("WBF", "wbf"), ("NMW", "nmw"), ("soft-NMS", "soft_nms"), ("NMS", "nms"), ("experimental WBF", "wbf_experimental"),
]
SV = [("soft-NMS array", "sv_soft_array"), ("`with_soft_nms`", "sv_with_soft_nms"), ("WBF array", "sv_wbf_array")]
KERNELS = [("eb soft-NMS", "kernel_ref_eb_soft", "kernel_fpp_eb_soft"), ("eb NMS", "kernel_ref_eb_nms", "kernel_fpp_eb_nms"),
           ("sv soft-NMS (IoU matrix + decay / pairs + sum)", "kernel_sv_soft", "kernel_fpp_sv_soft")]
FPP_ONLY = [("eb WBF core", "kernel_fpp_wbf_eb"), ("NMW core", "kernel_fpp_nmw"), ("sv WBF core", "kernel_fpp_wbf_sv")]


def main(path):
    data = json.loads(Path(path).read_text())
    syn = [r for r in data["results"] if r["level"] == "kernel+postprocess"]
    e2e = [r for r in data["results"] if r["level"] == "end-to-end"]
    for dataset in ("ensemble_lists", "clustered"):
        rows = [r for r in syn if r["dataset"] == dataset]
        if not rows:
            continue
        print(table(f"Level 2, {dataset}: ensemble-boxes functions (reference / FastPiPo, ms, median (p95))",
                    ["Boxes"] + [n for n, _ in POST],
                    [[str(r["boxes"])] + [pair_cells(r["variants"], f"post_ref_{k}", f"post_fpp_{k}") for _, k in POST]
                     for r in rows]))
        print()
        print(table(f"Level 2, {dataset}: supervision functions (supervision / FastPiPo, ms)",
                    ["Boxes"] + [n for n, _ in SV],
                    [[str(r["boxes"])] + [pair_cells(r["variants"], f"post_ref_{k}", f"post_fpp_{k}") for _, k in SV]
                     for r in rows]))
        print()
        print(table(f"Level 1, {dataset}: kernels (reference / FastPiPo, ms)",
                    ["Boxes"] + [n for n, *_ in KERNELS] + [n for n, _ in FPP_ONLY],
                    [[str(r["boxes"])]
                     + [pair_cells(r["variants"], a, b) for _, a, b in KERNELS]
                     + [cell(r["variants"][k]) if k in r["variants"] else "n/a" for _, k in FPP_ONLY]
                     for r in rows]))
        print()
        skipped = [(r["boxes"], k, why) for r in rows for k, why in r["skipped"].items()]
        if skipped:
            print("Skipped: " + "; ".join(f"{n} boxes {k}: {why}" for n, k, why in skipped))
            print()
    if e2e:
        print(table("Level 3a: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))",
                    ["Image", "TTA boxes", "inference only", "+ ensemble-boxes WBF", "+ FastPiPo WBF", "WBF alone, ref / FastPiPo"],
                    [[r["image"], str(r["tta_boxes"]), cell(r["variants"]["tta_infer"]), cell(r["variants"]["tta_ref_wbf"]),
                      cell(r["variants"]["tta_fpp_wbf"]),
                      pair_cells(r["variants"], "tta_post_ref_wbf", "tta_post_fpp_wbf")] for r in e2e]))
        print()
        print(table("Level 3b: `InferenceSlicer(overlap_filter=NONE)` plus post-processing, end to end (ms, median (p95))",
                    ["Image", "Raw boxes", "slicer alone", "soft-NMS sv / FastPiPo", "WBF sv / FastPiPo", "array-native tiles + `merge_tiles`"],
                    [[r["image"], str(r["slicer_boxes"]), cell(r["variants"]["slicer_none"]),
                      pair_cells(r["variants"], "slicer_sv_soft", "slicer_fpp_soft"),
                      pair_cells(r["variants"], "slicer_sv_wbf", "slicer_fpp_wbf"),
                      cell(r["variants"]["fpp_tiles_wbf"])] for r in e2e]))
        print()
    bad = [(r.get("dataset", r.get("image")), r.get("boxes"), k) for r in data["results"]
           for k, a in r["agreement"].items() if not a["equal"]]
    print("Agreement: every timed result equal to the reference" if not bad else f"NOT EQUAL: {bad}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/v0.4/v0_4.json")
