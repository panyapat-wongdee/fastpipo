"""Markdown tables for benchmarks/results/v0.6/v0_6.json (levels 1-3, FastPiPo vs ensemble-boxes)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def cell(v):
    """`median (p95)`; with fewer than 10 samples the cell adds `, n=<samples>` (the p95 is then close to the maximum)."""
    digits = 2 if v["median_ms"] < 10 else 1
    note = "" if v.get("n", 10) >= 10 else f", n={v['n']}"
    return f"{v['median_ms']:.{digits}f} ({v['p95_ms']:.{digits}f}{note})"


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


def synthetic_tables(syn):
    for kind, label in (("wbf_3d", "3D (`weighted_boxes_fusion_3d`)"), ("wbf_1d", "1D (`weighted_boxes_fusion_1d`)")):
        rows = [r for r in syn if r["function"] == kind]
        if not rows:
            continue
        print(table(
            f"Levels 1 and 2, {label}: ensemble-boxes / FastPiPo, ms, median (p95). Kernel: clustering of one label "
            "(the reference's loop against the C++ call). Full call: the drop-in; native: `fpp.weighted_boxes_fusion`",
            ["Boxes", "kernel", "drop-in", "native vs reference"],
            [[str(r["boxes"]), pair_cells(r["variants"], "kernel_ref", "kernel_fpp"),
              pair_cells(r["variants"], "post_ref", "post_fpp"), pair_cells(r["variants"], "post_ref", "post_native")]
             if r["variants"] else [str(r["boxes"]), "skipped", "skipped", "skipped"] for r in rows]))
        print()
    skipped = [(r["function"], r["boxes"], why) for r in syn for why in r["skipped"].values()]
    if skipped:
        print("Skipped: " + "; ".join(f"{f} {n} boxes: {why}" for f, n, why in skipped))
        print()


def main(path):
    data = json.loads(Path(path).read_text())
    syn = [r for r in data["results"] if r["level"] == "kernel+postprocess"]
    e2e = [r for r in data["results"] if r["level"] == "end-to-end"]
    synthetic_tables(syn)
    for kind in ("3d", "1d"):
        for config in sorted({r.get("config") for r in e2e if r.get("kind") == kind}, key=str):
            rows = [r for r in e2e if r.get("kind") == kind and r.get("config") == config and r["variants"]]
            if not rows:
                continue
            what = {"3d": "3D, MONAI lung nodule detection on LUNA16, flip TTA", "1d": "1D, ActionFormer on THUMOS14"}[kind]
            title = f"Level 3 ({what}{', ' + config if config else ''}): end to end (ms, median (p95); n is given where there are fewer than 10 samples)"
            head = ["Case", "Boxes fused", "inference only", "+ ensemble-boxes", "+ FastPiPo drop-in", "+ native",
                    "fusion alone, ref / drop-in"]
            body = [[r["case"], str(r["boxes"]), cell(r["variants"]["infer"]), cell(r["variants"]["e2e_ref"]),
                     cell(r["variants"]["e2e_dropin"]), cell(r["variants"]["e2e_native"]),
                     pair_cells(r["variants"], "post_ref", "post_dropin")] for r in rows]
            if kind == "1d":
                head.append("ActionFormer soft-NMS alone (different algorithm)")
                for line, r in zip(body, rows):
                    line.append(cell(r["variants"]["post_actionformer_soft_nms"]))
            print(table(title, head, body))
            print()
    bad = [(r.get("function", r.get("case")), r.get("boxes"), k) for r in data["results"]
           for k, a in r["agreement"].items() if not a["equal"]]
    print("Agreement: every timed result equal to the reference" if not bad else f"NOT EQUAL: {bad}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/v0.6/v0_6.json")
