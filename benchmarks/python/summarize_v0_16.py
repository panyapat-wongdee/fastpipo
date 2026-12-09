"""Markdown tables from benchmarks/results/v0.16/ultralytics_tiles.json (median and p95 in ms, ratio of medians)."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v0.16"


def cell(s):
    return f"{s['median_ms']:.2f} ({s['p95_ms']:.2f})"


def main():
    data = json.loads((RESULTS / "ultralytics_tiles.json").read_text())
    env = data["environment"]
    print(f"{env['cpu']}, {env['logical_cpus']} logical CPUs, git {env['git_commit']} (dirty: {env['git_dirty']}), "
          f"config {data['config']}, libs {env['libs']}\n")
    for level in ("kernel", "merge", "e2e"):
        rows = [r for r in data["results"] if r["level"] == level]
        if not rows:
            continue
        print(f"\n## {level}\n")
        print("| what | case | FastPiPo | reference | speedup |")
        print("| --- | --- | ---: | ---: | ---: |")
        for r in rows:
            names = list(r["stats"])
            mine = [n for n in names if n.startswith("fastpipo")]
            ref = [n for n in names if not n.startswith("fastpipo")]
            for m in mine:
                for b in ref:
                    a, c = r["stats"][m], r["stats"][b]
                    print(f"| {r['name']}: {m} vs {b} | {r['case']} | {cell(a)} | {cell(c)} | {c['median_ms'] / a['median_ms']:.2f}x |")


if __name__ == "__main__":
    main()
