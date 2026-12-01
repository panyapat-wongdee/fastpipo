"""Print the day 2 result tables as Markdown, straight from the JSON files.

    python summarize_day2.py ../results/spike_day2 > tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(d, name):
    return json.loads((Path(d) / name).read_text())


def level12(d):
    data = load(d, "level12.json")
    rows = data["results"]
    out = ["### Levels 1 and 2: SAHI numba vs FastPiPo (median ms, IoS 0.5, class-aware)", "",
           "L1 = SAHI numba kernel (phase 1 only) / `fpp_array` (phase 1 and 2). L2 adapter = SAHI numba full / "
           "`FastGreedyNMMPostprocess`. L2 array = SAHI numba full / `fpp_array`. "
           "\"vs auto\" = SAHI auto full (torchvision on GPU) / adapter.", "",
           "| Case | N | SAHI kernel | fpp_array | L1 | SAHI full | adapter | L2 adapter | L2 array | SAHI auto full | vs auto | Gate |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        v, q, g = r["variants"], r["ratios"], r.get("gate")
        gate = f"{g['verdict']} (≥{g['required']:.1f}×)" if g else ""
        out.append(
            f"| {r['name']} | {r['n']:,} | {v['sahi_numba_kernel']['median_ms']:.2f} | {v['fpp_array']['median_ms']:.2f} | "
            f"{q['level1_kernel_vs_fpp_array']:.1f}× | {v['sahi_numba_full']['median_ms']:.1f} | {v['fpp_adapter']['median_ms']:.2f} | "
            f"{q['level2_adapter']:.1f}× | {q['level2_array']:.0f}× | {v['sahi_auto_full']['median_ms']:.1f} | "
            f"{q['level2_adapter_vs_auto']:.1f}× | {gate} |"
        )
    out += ["", "### Reference: torchvision `batched_nms` (different algorithm: IoU NMS, not merging)", "",
            "Median ms, IoU 0.5, class-aware. `fpp IoU` is `fpp.sahi.greedy_nmm` with IoU 0.5 (full merge). GPU rows: "
            "`resident` = boxes already on the GPU; `+transfer` = includes host-to-device and device-to-host copies.", "",
            "| Case | N | tv CPU | tv GPU resident | tv GPU +transfer | fpp IoU (merge, CPU) |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if r["set"] in ("uniform", "real") or r["name"] in ("clustered_20000", "mixed_scale_20000", "seam_5000"):
            v = r["variants"]
            out.append(f"| {r['name']} | {r['n']:,} | {v['ref_tv_nms_cpu']['median_ms']:.2f} | "
                       f"{v['ref_tv_nms_gpu_resident']['median_ms']:.2f} | {v['ref_tv_nms_gpu_with_transfer']['median_ms']:.2f} | "
                       f"{v['fpp_array_iou']['median_ms']:.2f} |")
    e = data["environment"]
    out += ["", f"Machine load average at start / end: {e['loadavg'][0]:.2f} / {e['loadavg_end'][0]:.2f}. "
            f"Variants flagged noisy (p95 > 3× median): "
            f"{sum(1 for r in rows for x in r['variants'].values() if x['noisy'])}. "
            f"Boxes dropped by the ambiguity filter on synthetic sets: "
            f"{', '.join(f'{r['name']} {r['ambiguous_dropped']}' for r in rows if r['ambiguous_dropped'])}."]
    return out


def level3(d):
    out = []
    for name, title in (("level3_img640_bs8_conf0.1.json", "Config A (gate): imgsz 640, batch 8, conf 0.1"),
                        ("level3_img1280_bs1_conf0.25.json", "Config B (context): imgsz 1280, batch 1, conf 0.25")):
        data = load(d, name)
        out += [f"### Level 3, {title}", "",
                "Median ms per image. Ratios are SAHI numba / variant (> 1 means faster than the baseline). "
                "`SAHI post` is SAHI's own postprocess time inside the call.", "",
                "| Image | SAHI numba | SAHI + adapter | array-native | SAHI auto | array-native | adapter | array-native vs auto | SAHI post (numba) | merge (array-native) | Gate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in data["results"]:
            f = r["final"]
            v, q = f["variants"], f["ratios"]
            g = r.get("gate")
            gate = f"{g['verdict']} (≥{g['required']}×)" if g else ""
            out.append(
                f"| {r['image']} | {v['sahi_numba']['median_ms']:.1f} | {v['sahi_adapter']['median_ms']:.1f} | "
                f"{v['array_native']['median_ms']:.1f} | {v['sahi_auto']['median_ms']:.1f} | "
                f"**{q['array_native_vs_numba']:.2f}×** | {q['adapter_vs_numba']:.2f}× | {q['array_native_vs_auto']:.2f}× | "
                f"{f['sahi_postprocess_median_ms']['sahi_numba_pp']:.1f} | {r['array_native_stage_median_ms']['merge']:.2f} | {gate} |")
        e = data["environment"]
        out += ["", f"Load average at start / end: {e['loadavg'][0]:.2f} / {e['loadavg_end'][0]:.2f}. Reruns: "
                f"{sum(len(r['attempts']) - 1 for r in data['results'])}. Noisy variants: "
                f"{sum(1 for r in data['results'] for x in r['final']['variants'].values() if x['noisy'])}.", ""]
    return out


def supervision(d):
    data = load(d, "supervision.json")
    out = ["### supervision 0.32.3 `InferenceSlicer` (imgsz 640, conf 0.1, slice 512, overlap 102 px)", "",
           "`filter` is the NMS or NMM step the slicer runs at the end. `ceiling` = total / (total − filter). "
           "supervision runs no full-image pass, so box counts differ from SAHI's.", "",
           "| Image | Variant | Total ms | Inference ms | Filter ms | Filter share | Ceiling | Boxes in → out |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in data["results"]:
        for k, v in r["variants"].items():
            out.append(f"| {r['image']} | {k} | {v['median_ms']:.1f} | {v['callback_median_ms']:.1f} | {v['filter_median_ms']:.1f} | "
                       f"{100 * v['filter_share']:.0f}% | {v['zero_cost_filter_ceiling']:.2f}× | {v['boxes_into_filter']:,} → {v['boxes_out']:,} |")
        f = r["fpp_reference"]
        out.append(f"| {r['image']} | `fpp.greedy_nmm` on the same boxes | {f['median_ms']:.2f} | | | | | {f['boxes']:,} (different semantics) |")
    return out


def main():
    d = sys.argv[1]
    print("\n".join(level12(d) + [""] + level3(d) + supervision(d)))


if __name__ == "__main__":
    main()
