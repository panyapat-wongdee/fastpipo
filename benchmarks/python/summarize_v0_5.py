"""Markdown tables for benchmarks/results/v0.5/v0_5.json (levels 1-3, FastPiPo vs ensemble-boxes and supervision)."""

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


def main(path):
    data = json.loads(Path(path).read_text())
    syn = [r for r in data["results"] if r["level"] == "kernel+postprocess"]
    e2e = [r for r in data["results"] if r["level"] == "end-to-end"]
    wbf = [r for r in syn if r["function"] in ("rotated", "quadrangle")]
    if wbf:
        print(table(
            "Level 2: `weighted_boxes_fusion_rotated` / `_quadrangle` (ensemble-boxes / FastPiPo, ms, median (p95)) "
            "and where the FastPiPo time goes (ms)",
            ["Function", "Boxes", "ensemble-boxes / FastPiPo", "NumPy per join", "NumPy batched", "C++ steps and loop"],
            [[r["function"], str(r["boxes"]), pair_cells(r["variants"], "post_ref", "post_fpp"),
              f"{r['breakdown']['numpy_join_ms']:.1f}", f"{r['breakdown']['numpy_batch_ms']:.1f}",
              f"{r['breakdown']['cpp_and_loop_ms']:.1f}"] if "breakdown" in r else
             [r["function"], str(r["boxes"]), "skipped", "", "", ""] for r in wbf]))
        print()
    soft = [r for r in syn if r["function"] == "oriented_soft_nms"]
    if soft:
        print(table(
            "Levels 1 and 2: oriented soft-NMS (supervision / FastPiPo, ms, median (p95)). Kernel: supervision's "
            "oriented IoU matrix plus decay against the pair search plus sum (the `exp` runs in NumPy in the full call)",
            ["Boxes", "kernel", "`with_soft_nms`"],
            [[str(r["boxes"]), pair_cells(r["variants"], "kernel_ref", "kernel_fpp"),
              pair_cells(r["variants"], "post_ref", "post_fpp")] for r in soft]))
        print()
        skipped = [(r["boxes"], why) for r in syn for why in r["skipped"].values()]
        if skipped:
            print("Skipped: " + "; ".join(f"{n} boxes: {why}" for n, why in skipped))
            print()
    if e2e:
        for kind in ("rotated", "quadrangle"):
            print(table(
                f"Level 3a, {kind}: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))",
                ["Image", "TTA boxes", "inference only", f"+ ensemble-boxes", "+ FastPiPo", "fusion alone, ref / FastPiPo"],
                [[r["image"], str(r["tta_boxes"]), cell(r["variants"]["tta_infer"]),
                  cell(r["variants"][f"tta_ref_{kind}"]), cell(r["variants"][f"tta_fpp_{kind}"]),
                  pair_cells(r["variants"], f"tta_post_ref_{kind}", f"tta_post_fpp_{kind}")] for r in e2e]))
            print()
        print(table(
            "Level 3b: `InferenceSlicer(overlap_filter=NONE)` plus oriented soft-NMS, end to end (ms, median (p95))",
            ["Image", "Raw boxes", "slicer alone", "soft-NMS sv / FastPiPo", "array-native tiles + `merge_tiles`"],
            [[r["image"], str(r["slicer_boxes"]), cell(r["variants"]["slicer_none"]),
              pair_cells(r["variants"], "slicer_sv_soft", "slicer_fpp_soft"), cell(r["variants"]["fpp_tiles_soft"])]
             for r in e2e]))
        print()
    bad = [(r.get("function", r.get("image")), r.get("boxes"), k) for r in data["results"]
           for k, a in r["agreement"].items() if not a["equal"]]
    print("Agreement: every timed result equal to the reference" if not bad else f"NOT EQUAL: {bad}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/v0.5/v0_5.json")
