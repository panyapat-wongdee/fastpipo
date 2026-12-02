"""Markdown tables for benchmarks/results/v0.3/obb.json (levels 1-3, FastPiPo vs supervision)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def cell(v):
    return f"{v['median_ms']:.1f} ({v['p95_ms']:.1f})"


def ratio(a, b):
    return f"{a['median_ms'] / b['median_ms']:.1f}×"


def table(rows, title, pairs, extra=()):
    head = ["Image", "Raw boxes"] + [f"{n}" for n, *_ in pairs] + list(extra)
    out = [f"### {title}", "", "| " + " | ".join(head) + " |", "| --- | ---: " + "| ---: " * (len(head) - 2) + "|"]
    for r in rows:
        v = r["variants"]
        cells = [r["image"], str(r["raw_boxes"])]
        for _, sv_name, fpp_name in pairs:
            if sv_name not in v:
                cells.append("n/a")
                continue
            cells.append(f"{cell(v[sv_name])} / {cell(v[fpp_name])} = **{ratio(v[sv_name], v[fpp_name])}**")
        for e in extra:
            cells.append(cell(v[e]) if e in v else "n/a")
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(path):
    data = json.loads(Path(path).read_text())
    rows = data["results"]
    print(table(rows, "Level 1: kernel (supervision / FastPiPo core, ms; groups only)",
                [("NMS", "kernel_sv_nms", "kernel_fpp_nms"), ("greedy NMM", "kernel_sv_nmm", "kernel_fpp_nmm")],
                extra=("fpp_merge_groups",)))
    print()
    print(table(rows, "Level 2: full postprocess (`Detections.with_*` / `fastpipo.supervision.with_*`, ms)",
                [("NMS", "post_sv_nms", "post_fpp_nms"), ("NMM", "post_sv_nmm", "post_fpp_nmm")]))
    print()
    print(table(rows, "Level 3: end to end (`InferenceSlicer` own filter / filter NONE + adapter, ms)",
                [("NMS", "e2e_sv_nms", "e2e_fpp_nms"), ("NMM", "e2e_sv_nmm", "e2e_fpp_nmm")], extra=("e2e_none",)))
    print()
    print("### Agreement and sizes")
    print()
    print("| Image | Size | Tiles | Raw boxes | Kept NMS | Kept NMM | Tied pairs | Equal outputs |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in rows:
        ag = r["agreement"]
        eq = "all" if all(a["equal"] for a in ag.values()) else "NOT: " + ", ".join(k for k, a in ag.items() if not a["equal"])
        h, w = r["shape_hw"]
        print(f"| {r['image']} | {w}×{h} | {r['tiles']} | {r['raw_boxes']} | {r['kept_nms']} | {r['kept_nmm']} "
              f"| {r['tied_pairs']} | {eq} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/v0.3/obb.json")
