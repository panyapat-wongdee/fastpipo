"""Markdown tables from benchmarks/results/v0.14/keypoints.json (median and p95 in ms, ratio of medians, seam counts)."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v0.14"


def cell(s):
    return f"{s['median_ms']:.2f} ({s['p95_ms']:.2f})"


def main():
    data = json.loads((RESULTS / "keypoints.json").read_text())
    env = data["environment"]
    print(f"{env['cpu']}, {env['logical_cpus']} logical CPUs, git {env['git_commit']} (dirty: {env['git_dirty']}), "
          f"threads {data['config']['threads']}, libs {env['libs']}\n")
    for level in ("kernel", "full"):
        print(f"\n## {level}\n")
        print("| what | case | FastPiPo | reference | speedup |")
        print("| --- | --- | ---: | ---: | ---: |")
        for r in data["results"]:
            if r["level"] != level:
                continue
            names = list(r["stats"])
            mine = [n for n in names if n.startswith("fastpipo")]
            ref = [n for n in names if not n.startswith("fastpipo")]
            for m in mine:
                for b in ref:
                    a, c = r["stats"][m], r["stats"][b]
                    print(f"| {r['name']}: {m} vs {b} | {r['case']} | {cell(a)} | {cell(c)} | {c['median_ms'] / a['median_ms']:.2f}x |")
    print("\n## seam\n")
    print("| scene | detections | people in 2+ tiles | method | rows kept | people kept 2+ times | people lost |")
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
    for r in data["results"]:
        if r["level"] != "seam":
            continue
        t = r["tally"]
        for key, v in t.items():
            if isinstance(v, dict):
                print(f"| {r['case']} | {t['detections']} | {t['people_in_two_or_more_tiles']} | {key} | {v['kept_rows']} | {v['people_kept_twice_or_more']} | {v['people_lost']} |")


if __name__ == "__main__":
    main()
