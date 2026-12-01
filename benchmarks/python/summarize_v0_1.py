"""Print the v0.1 benchmark tables as Markdown, straight from the JSON files.

    python summarize_v0_1.py ../results/v0.1 > ../results/v0.1/tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import summarize_day2 as day2  # noqa: E402


def fx(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}×"


def ms(v, name, nd=2):
    return "n/a" if name not in v else f"{v[name]['median_ms']:.{nd}f}"


def equiv(r):
    e = r.get("equivalence")
    if r.get("baseline_infeasible"):
        return "baseline infeasible"
    if not e:
        return ""
    if e.get("ok"):
        return "equal"
    return "explained (split pairs)" if e.get("explained") else "MISMATCH"


def nms(rows):
    out = ["### NMS (IoU 0.5, class-aware): SAHI numba vs FastPiPo (median ms)", "",
           "L1 = SAHI numba `batched_nms` / `fpp_array`. L2 adapter = SAHI numba `NMSPostprocess` / `FastNMSPostprocess`. "
           "L2 array = SAHI numba full / `fpp_array`.", "",
           "| Case | N | SAHI kernel | fpp_array | L1 | SAHI full | adapter | L2 adapter | L2 array | check |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        v, q = r["variants"], r["ratios"]
        out.append(f"| {r['name']} | {r['n']:,} | {ms(v, 'sahi_numba_kernel')} | {ms(v, 'fpp_array')} | {fx(q.get('level1_kernel'))} | "
                   f"{ms(v, 'sahi_numba_full', 1)} | {ms(v, 'fpp_adapter')} | {fx(q.get('level2_adapter'))} | {fx(q.get('level2_array'), 0)} | {equiv(r)} |")
    out += ["", "### NMS, class-agnostic IoU 0.5: FastPiPo vs SAHI numba `nms` and powerboxes `rtree_nms` (median ms)", "",
            "powerboxes is class-agnostic and uses a strict `>` comparison; its kept set is compared with SAHI's before timing "
            "(column `pb kept set`: `equal`, or the number of boxes in the symmetric difference). "
            "Ratios are other / FastPiPo (above 1 means FastPiPo is faster). Single-threaded.", "",
            "| Case | N | SAHI nms | powerboxes | fpp | vs SAHI | vs powerboxes | pb kept set |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        v, q, e = r["variants"], r["ratios"], r.get("equivalence", {})
        pb = e.get("powerboxes_kept_set_equal")
        pbs = "n/a" if pb is None else ("equal" if pb else f"{e.get('powerboxes_kept_diff')} differ")
        out.append(f"| {r['name']} | {r['n']:,} | {ms(v, 'sahi_numba_agnostic_kernel')} | {ms(v, 'ref_powerboxes_rtree_nms_agnostic')} | "
                   f"{ms(v, 'fpp_array_agnostic')} | {fx(q.get('agnostic_vs_sahi_kernel'))} | {fx(q.get('agnostic_vs_powerboxes'))} | {pbs} |")
    out += ["", "### NMS reference: torchvision `batched_nms` (IoU 0.5, class-aware; same algorithm, different tool)", "",
            "| Case | N | tv CPU | tv GPU resident | fpp_array (CPU) |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        if r["set"] in ("uniform", "real") or r["name"] in ("clustered_20000", "mixed_scale_20000", "seam_5000"):
            v = r["variants"]
            out.append(f"| {r['name']} | {r['n']:,} | {ms(v, 'ref_tv_batched_nms_cpu')} | {ms(v, 'ref_tv_batched_nms_gpu_resident')} | {ms(v, 'fpp_array')} |")
    return out


def nmm(rows):
    out = ["### Transitive NMM (IoS 0.5, class-aware): SAHI numba vs FastPiPo (median ms)", "",
           "L1 = SAHI numba `batched_nmm` (phase 1 only) / `fpp_array` (phase 1 and 2). L2 adapter = SAHI numba `NMMPostprocess` / "
           "`FastNMMPostprocess`. L2 array = SAHI numba full / `fpp_array`.", "",
           "| Case | N | SAHI kernel | fpp_array | L1 | SAHI full | adapter | L2 adapter | L2 array | check |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        v, q = r["variants"], r["ratios"]
        out.append(f"| {r['name']} | {r['n']:,} | {ms(v, 'sahi_numba_kernel')} | {ms(v, 'fpp_array')} | {fx(q.get('level1_kernel'))} | "
                   f"{ms(v, 'sahi_numba_full', 1)} | {ms(v, 'fpp_adapter')} | {fx(q.get('level2_adapter'))} | {fx(q.get('level2_array'), 0)} | {equiv(r)} |")
    return out


def supervision(rows):
    out = ["### supervision: `Detections.with_nms` (IoU) and `with_nmm` (IoS) vs `fpp.supervision` (median ms)", "",
           "Threshold 0.5, class-aware, distinct scores. Outputs are compared before timing. `reps` is the number of timed "
           "repeats (reduced when one reference call takes longer than 0.2 s).", "",
           "| Case | N | with_nms | fpp | ratio | with_nmm | fpp | ratio | reps | check |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        v, q = r["variants"], r["ratios"]
        out.append(f"| {r['name']} | {r['n']:,} | {ms(v, 'sv_with_nms', 1)} | {ms(v, 'fpp_with_nms')} | {fx(q.get('with_nms'), 0)} | "
                   f"{ms(v, 'sv_with_nmm', 1)} | {ms(v, 'fpp_with_nmm')} | {fx(q.get('with_nmm'), 0)} | {r['repeats']['repeats']} | {equiv(r)} |")
    return out


def supervision_level3(d):
    path = Path(d) / "supervision_level3.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    c = data["config"]
    out = ["### Level 3, supervision `InferenceSlicer`: own filter vs `overlap_filter=NONE` + `fastpipo.supervision` (median ms per image)", "",
           f"imgsz {c['imgsz']}, conf {c['conf']}, slice {c['slice_wh'][0]}, overlap {c['overlap_wh'][0]} px, threshold 0.5, "
           "thread_workers 1. `filter` is the slicer's own filter step; `merge` is the FastPiPo call. `ceiling` is the speedup "
           "if the filter cost nothing. `check`: outputs compared before timing (`equal`, or `ties` when the model reported equal "
           "confidences in a class and supervision's unstable tie order differs).", "",
           "| Image | Config | boxes in | supervision | filter | InferenceSlicer(NONE) + fpp | merge | speedup | ceiling | check |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in data["results"]:
        for name in ("nms_iou_b1", "nms_iou_b8", "nmm_ios_b1", "nmm_ios_b8"):
            a, b, q = r["variants"][name], r["variants"][name + "_fpp"], r["equivalence"][name]
            check = "equal" if q["equal"] else f"ties ({q['tied_pairs_in_input']} tied pairs)"
            out.append(f"| {r['image']} | {name} | {a['boxes_into_filter']:,} | {a['median_ms']:.1f} | {a['filter_median_ms']:.1f} | "
                       f"{b['median_ms']:.1f} | {b['filter_median_ms']:.2f} | **{r['ratios'][name]:.2f}×** | "
                       f"{a['zero_cost_filter_ceiling']:.2f}× | {check} |")
    e = data["environment"]
    out += ["", f"Load average at start / end: {e['loadavg'][0]:.2f} / {e['loadavg_end'][0]:.2f}. Noisy variants: "
            f"{sum(1 for r in data['results'] for x in r['variants'].values() if x['noisy'])}."]
    return out


def grid(d):
    b = json.loads((Path(d) / "grid_before.json").read_text())["rows"]
    a = json.loads((Path(d) / "grid_after.json").read_text())["rows"]
    out = ["### Grid: day 2 grid (one level plus overflow list) vs multi-level grid (greedy NMM kernel, median ms)", "",
           "| case | metric | before | after | before / after |", "| --- | --- | ---: | ---: | ---: |"]
    for x, y in zip(b, a):
        out.append(f"| {x['case']} | {x['metric']} | {x['auto']['median_ms']:.2f} | {y['auto']['median_ms']:.2f} | "
                   f"{x['auto']['median_ms'] / y['auto']['median_ms']:.2f} |")
    return out


def main():
    d = sys.argv[1]
    data = json.loads((Path(d) / "level12.json").read_text())
    methods = data.get("method_results", {})
    out = [*day2.level12(d), ""]
    if "nms" in methods:
        out += [*nms(methods["nms"]), ""]
    if "nmm" in methods:
        out += [*nmm(methods["nmm"]), ""]
    if "supervision" in methods:
        out += [*supervision(methods["supervision"]), ""]
    out += [*supervision_level3(d), ""]
    if (Path(d) / "grid_before.json").exists():
        out += [*grid(d), ""]
    e = data["environment"]
    infeasible = [(k, r["name"], list(r["infeasible"])) for k, rows in methods.items() for r in rows if r["infeasible"]]
    out += [f"Machine load average at start / end: {e['loadavg'][0]:.2f} / {e['loadavg_end'][0]:.2f}. "
            f"Infeasible reference variants (call over 60 s, skipped): {infeasible if infeasible else 'none'}."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
