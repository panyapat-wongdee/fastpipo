"""Benchmark levels 1 (kernel) and 2 (full postprocess) on five box sets.

Sets: uniform, seam, clustered, mixed_scale (synthetic, 500..20,000 boxes) and real
(raw outputs captured by capture_raw.py). Config: IoS 0.5, class-aware, greedy NMM.

``--methods`` also benchmarks (all class-aware, threshold 0.5, with an equivalence check before
timing):

- ``nms`` (IoU): FastPiPo vs SAHI numba ``batched_nms`` / ``NMSPostprocess``; class-agnostic
  FastPiPo vs SAHI numba ``nms`` and powerboxes ``rtree_nms``; torchvision ``batched_nms`` as a
  reference point.
- ``nmm`` (IoS, transitive): FastPiPo vs SAHI numba ``batched_nmm`` / ``NMMPostprocess``.
- ``supervision``: ``Detections.with_nms`` (IoU) and ``with_nmm`` (IoS) vs ``fpp.supervision``,
  on versions of the sets with distinct scores. With a slow reference (> 0.2 s per call) the
  number of timed repeats is reduced and recorded.

Baseline is SAHI with the numba backend, warmed up; "vs auto" (torchvision on GPU) and the
numpy backend are separate, labeled variants. torchvision batched_nms rows are a different
algorithm (NMS) and only a reference point. FastPiPo and SAHI numba are both single-threaded.

Run with CUDA_VISIBLE_DEVICES set to the GPU to use for the torchvision variants.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bench_common as bc  # noqa: E402

THRESHOLD = 0.5
METRIC = "ios"
SYNTHETIC = ("uniform", "seam", "clustered", "mixed_scale")
DEFAULT_SIZES = (500, 1000, 2000, 5000, 20000)
SAHI_FULL = ("sahi_numba_full", "sahi_numpy_full", "sahi_auto_full")


# ------------------------------------------------------------------ cases


def synthetic_case(set_name, n, seed=1, metric=METRIC, semantics="sahi"):
    from benchmarks.harness import synthetic as datasets

    arr = getattr(datasets, set_name)(n, seed=seed)
    if semantics == "supervision":
        arr = datasets.distinct_scores(arr, seed=2)
    arr, dropped = bc.drop_ambiguous(arr, metric, THRESHOLD, False, semantics=semantics)
    preds = bc.to_object_predictions(arr)
    return {"set": set_name, "name": f"{set_name}_{n}", "requested_n": n, "n": int(arr.shape[0]),
            "ambiguous_dropped": int(dropped), "arr": arr, "preds": preds}


def real_case(path):
    z = np.load(path)
    preds, _ = bc.to_sahi_predictions(
        z["boxes"], z["scores"], z["class_ids"], z["tile_counts"], z["tile_offsets"], tuple(z["full_shape"])
    )
    arr = bc.predictions_to_array(preds)
    return {"set": "real", "name": Path(path).stem, "requested_n": int(arr.shape[0]), "n": int(arr.shape[0]),
            "ambiguous_dropped": 0, "arr": arr, "preds": preds}


# ------------------------------------------------------------------ equivalence before timing


def check_case(case, adapter):
    """Abort-worthy mismatch check (Requirement 5.6). Returns a report dict."""
    import fastpipo as fpp
    from sahi.postprocess.backends import set_postprocess_backend

    arr, preds = case["arr"], case["preds"]
    set_postprocess_backend("numba")
    r = fpp.sahi.greedy_nmm(arr, threshold=THRESHOLD, metric=METRIC)
    rep = bc.equivalence_report(arr, preds, r.keep, r.groups.indptr, r.groups.indices, r.boxes,
                                r.scores, r.class_ids, METRIC, THRESHOLD, False, "numba")

    # the adapter returns objects: compare against SAHI's merged output
    out = adapter(list(preds))
    ref_boxes, ref_scores, ref_classes = bc.sahi_merged_from_predictions(preds, METRIC, THRESHOLD, False)
    groups = bc.sahi_groups(arr, METRIC, THRESHOLD, False)
    flagged = bc.phase2_ambiguous_keepers(arr, groups, METRIC, THRESHOLD)
    ok = np.array([k not in flagged for k in groups], dtype=bool)
    boxes = np.array([p.bbox.to_xyxy() for p in out], dtype=np.float64).reshape(-1, 4)
    scores = np.array([p.score.value for p in out], dtype=np.float64)
    ids = np.array([p.category.id for p in out], dtype=np.int64)
    rep["adapter_ok"] = bool(
        boxes.shape == ref_boxes.shape and np.array_equal(ids, ref_classes)
        and np.array_equal(scores, ref_scores) and np.array_equal(boxes, ref_boxes)
    )  # bit-exact on every keeper (v0.1)
    set_postprocess_backend("auto")
    if not (rep["ok"] and rep["adapter_ok"]) and not rep["explained"]:
        raise RuntimeError(f"equivalence check failed for {case['name']}: {rep}")
    return rep


# ------------------------------------------------------------------ variants


def build_variants(case, with_gpu):
    import fastpipo as fpp
    from fastpipo.sahi import FastGreedyNMMPostprocess
    from sahi.postprocess.combine import GreedyNMMPostprocess, batched_greedy_nmm

    arr, preds = case["arr"], case["preds"]

    def sahi_post():
        return GreedyNMMPostprocess(match_threshold=THRESHOLD, match_metric=METRIC.upper(), class_agnostic=False)

    adapter = FastGreedyNMMPostprocess(match_threshold=THRESHOLD, match_metric=METRIC.upper(), class_agnostic=False)
    sahi_posts = {b: sahi_post() for b in ("numba", "numpy", "auto")}

    variants = {
        "sahi_numba_kernel": bc.use_backend("numba", lambda: batched_greedy_nmm(arr, METRIC.upper(), THRESHOLD)),
        "fpp_array": lambda: fpp.sahi.greedy_nmm(arr, threshold=THRESHOLD, metric=METRIC),
        "sahi_numba_full": bc.use_backend("numba", lambda lst: sahi_posts["numba"](lst)),
        "sahi_numpy_full": bc.use_backend("numpy", lambda lst: sahi_posts["numpy"](lst)),
        "sahi_auto_full": bc.use_backend("auto", lambda lst: sahi_posts["auto"](lst)),
        "fpp_adapter": lambda lst: adapter(lst),
        "fpp_array_iou": lambda: fpp.sahi.greedy_nmm(arr, threshold=THRESHOLD, metric="iou"),
    }
    setups = {n: (lambda: (list(preds),)) for n in (*SAHI_FULL, "fpp_adapter")}

    # torchvision batched_nms: a different algorithm (IoU NMS), reference point only
    import torch
    from torchvision.ops import batched_nms

    boxes_t = torch.from_numpy(np.ascontiguousarray(arr[:, :4]))
    scores_t = torch.from_numpy(np.ascontiguousarray(arr[:, 4]))
    idx_t = torch.from_numpy(arr[:, 5].astype(np.int64))
    variants["ref_tv_nms_cpu"] = lambda: batched_nms(boxes_t, scores_t, idx_t, 0.5)
    sync_names = ()
    if with_gpu and torch.cuda.is_available():
        bg, sg, ig = boxes_t.cuda(), scores_t.cuda(), idx_t.cuda()
        variants["ref_tv_nms_gpu_resident"] = lambda: batched_nms(bg, sg, ig, 0.5)
        variants["ref_tv_nms_gpu_with_transfer"] = lambda: batched_nms(boxes_t.cuda(), scores_t.cuda(), idx_t.cuda(), 0.5).cpu()
        sync_names = ("ref_tv_nms_gpu_resident", "ref_tv_nms_gpu_with_transfer", "sahi_auto_full")
    return variants, setups, sync_names, adapter


def run_case(case, warmup, repeats, with_gpu):
    variants, setups, sync_names, adapter = build_variants(case, with_gpu)
    result = {"set": case["set"], "name": case["name"], "n": case["n"], "requested_n": case["requested_n"],
              "ambiguous_dropped": case["ambiguous_dropped"], "infeasible": {}}

    # feasibility guard on the SAHI variants (first call is untimed)
    for name in ("sahi_numba_kernel", *SAHI_FULL):
        ok, secs, why = bc.guarded_warmup(variants[name], setups[name]() if name in setups else ())
        if not ok:
            result["infeasible"][name] = {"seconds": secs, "reason": why}
            del variants[name]
    if "sahi_numba_full" in result["infeasible"]:
        result["baseline_infeasible"] = True
    else:
        result["equivalence"] = check_case(case, adapter)

    samples = bc.interleaved(variants, warmup, repeats, setups, sync_names, bc.cuda_sync)
    result["variants"] = {k: bc.summarize(v) for k, v in samples.items()}
    result["ratios"] = ratios(result["variants"])
    return result


def ratios(v):
    """Ratio of medians, SAHI numba over each FastPiPo variant (> 1 means FastPiPo is faster)."""
    out = {}

    def r(a, b):
        return v[a]["median_ms"] / v[b]["median_ms"] if a in v and b in v else None

    out["level1_kernel_vs_fpp_array"] = r("sahi_numba_kernel", "fpp_array")
    out["level2_adapter"] = r("sahi_numba_full", "fpp_adapter")
    out["level2_array"] = r("sahi_numba_full", "fpp_array")
    out["level2_adapter_vs_auto"] = r("sahi_auto_full", "fpp_adapter")
    out["level2_adapter_vs_numpy"] = r("sahi_numpy_full", "fpp_adapter")
    return out


# ------------------------------------------------------------------ other methods

METHOD_METRIC = {"nms": "iou", "nmm": "ios"}  # supervision runs both: nms with iou, nmm with ios
SLOW_CALL_S = 0.2


def method_case(kind, builder_args, args):
    """A case for ``kind`` in {nms, nmm, supervision}: the metric decides ambiguity dropping."""
    if builder_args[0] == "real":
        case = real_case(builder_args[1])
        if kind == "supervision":
            from benchmarks.harness import synthetic as datasets

            case["arr"] = datasets.distinct_scores(case["arr"], seed=2)
        return case
    metric = "iou" if kind in ("nms", "supervision") else "ios"
    # one array serves both supervision methods; drop ambiguity for the stricter union (iou and ios)
    case = synthetic_case(builder_args[1], builder_args[2], metric=metric,
                          semantics="supervision" if kind == "supervision" else "sahi")
    return case


def _same_list(a, b):
    return list(a) == list(b)


def check_nms(case, adapter_cls):
    import fastpipo as fpp
    from sahi.postprocess.backends import set_postprocess_backend

    arr, preds = case["arr"], case["preds"]
    set_postprocess_backend("numba")
    ref_keep = bc.sahi_groups(arr, "iou", THRESHOLD, False, "nms")
    ours = fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou")
    split = int(bc.ambiguous_pairs(arr, "iou", THRESHOLD, False, near=False).shape[0])
    rep = {"keep_equal": _same_list(ours, ref_keep), "split_pairs": split}
    out = adapter_cls(match_threshold=THRESHOLD, match_metric="IOU", class_agnostic=False)(list(preds))
    ref_out = bc.sahi_post("nms", preds, "iou", THRESHOLD, False)
    rep["adapter_equal"] = len(out) == len(ref_out) and all(a is b for a, b in zip(out, ref_out))
    # class-agnostic: FastPiPo and powerboxes against SAHI
    ref_ag = bc.sahi_groups(arr, "iou", THRESHOLD, True, "nms")
    rep["agnostic_keep_equal"] = _same_list(fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou", class_agnostic=True), ref_ag)
    try:
        import powerboxes

        pb = powerboxes.rtree_nms(arr[:, :4].astype(np.float64), arr[:, 4].astype(np.float64), THRESHOLD, 0.0)
        rep["powerboxes_kept_set_equal"] = set(pb.tolist()) == set(ref_ag)
        rep["powerboxes_kept_diff"] = len(set(pb.tolist()) ^ set(ref_ag))
    except ImportError:
        rep["powerboxes_kept_set_equal"] = None
    set_postprocess_backend("auto")
    rep["ok"] = bool(rep["keep_equal"] and rep["adapter_equal"] and rep["agnostic_keep_equal"])
    rep["explained"] = (not rep["ok"]) and split > 0
    if not (rep["ok"] or rep["explained"]):
        raise RuntimeError(f"NMS equivalence check failed for {case['name']}: {rep}")
    return rep


def check_nmm(case, adapter_cls):
    import fastpipo as fpp
    from sahi.postprocess.backends import set_postprocess_backend

    arr, preds = case["arr"], case["preds"]
    set_postprocess_backend("numba")
    groups = bc.sahi_groups(arr, "ios", THRESHOLD, False, "nmm")
    r = fpp.sahi.nmm(arr, threshold=THRESHOLD, metric="ios")
    split = int(bc.ambiguous_pairs(arr, "ios", THRESHOLD, False, near=False).shape[0])
    members_equal = list(r.keep) == list(groups) and all(
        list(r.groups.indices[r.groups.indptr[t] : r.groups.indptr[t + 1]]) == [k, *groups[k]]
        for t, k in enumerate(groups)
    )
    out = adapter_cls(match_threshold=THRESHOLD, match_metric="IOS", class_agnostic=False)(list(preds))
    ref_boxes, ref_scores, ref_classes = bc.sahi_merged_from_predictions(preds, "ios", THRESHOLD, False, "nmm")
    flagged = bc.phase2_ambiguous_keepers(arr, groups, "ios", THRESHOLD)
    ok = np.array([k not in flagged for k in groups], dtype=bool)
    boxes = np.array([p.bbox.to_xyxy() for p in out], dtype=np.float64).reshape(-1, 4)
    scores = np.array([p.score.value for p in out], dtype=np.float64)
    adapter_ok = bool(boxes.shape == ref_boxes.shape and np.array_equal(scores, ref_scores)
                      and np.array_equal(boxes, ref_boxes))  # bit-exact on every keeper
    set_postprocess_backend("auto")
    rep = {"members_equal": bool(members_equal), "adapter_ok": adapter_ok, "split_pairs": split}
    rep["ok"] = bool(members_equal and adapter_ok)
    rep["explained"] = (not rep["ok"]) and split > 0
    if not (rep["ok"] or rep["explained"]):
        raise RuntimeError(f"NMM equivalence check failed for {case['name']}: {rep}")
    return rep


def detections_of(arr):
    import supervision as sv

    return sv.Detections(xyxy=arr[:, :4].copy(), confidence=arr[:, 4].copy(), class_id=arr[:, 5].astype(np.int64))


def check_supervision(case):
    import fastpipo.supervision as fsv

    det = detections_of(case["arr"])
    rep = {}
    for name, ref_metric in (("with_nms", "iou"), ("with_nmm", "ios")):
        expected = bc.sv_with("nms" if name == "with_nms" else "greedy_nmm", det, ref_metric, THRESHOLD, False)
        got = getattr(fsv, name)(det, THRESHOLD, False, ref_metric.upper())
        rep[name] = bool(len(expected) == len(got) and np.array_equal(expected.xyxy, got.xyxy)
                         and np.array_equal(expected.confidence, got.confidence)
                         and np.array_equal(expected.class_id, got.class_id))
    rep["ok"] = all(rep.values())
    if not rep["ok"]:
        raise RuntimeError(f"supervision equivalence check failed for {case['name']}: {rep}")
    return rep


def method_variants(kind, case, with_gpu):
    """(variants, setups, sync_names, reference names) for one method and case."""
    import fastpipo as fpp
    import fastpipo.supervision as fsv
    from fastpipo.sahi import FastNMMPostprocess, FastNMSPostprocess
    from sahi.postprocess.combine import NMMPostprocess, NMSPostprocess, batched_nmm, batched_nms, nms

    arr, preds = case["arr"], case["preds"]
    variants, setups, sync_names = {}, {}, ()
    if kind == "nms":
        sahi_post = NMSPostprocess(match_threshold=THRESHOLD, match_metric="IOU", class_agnostic=False)
        adapter = FastNMSPostprocess(match_threshold=THRESHOLD, match_metric="IOU", class_agnostic=False)
        variants.update({
            "sahi_numba_kernel": bc.use_backend("numba", lambda: batched_nms(arr, "IOU", THRESHOLD)),
            "fpp_array": lambda: fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou"),
            "sahi_numba_full": bc.use_backend("numba", lambda lst: sahi_post(lst)),
            "fpp_adapter": lambda lst: adapter(lst),
            "sahi_numba_agnostic_kernel": bc.use_backend("numba", lambda: nms(arr, "IOU", THRESHOLD)),
            "fpp_array_agnostic": lambda: fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou", class_agnostic=True),
        })
        setups = {n: (lambda: (list(preds),)) for n in ("sahi_numba_full", "fpp_adapter")}
        try:
            import powerboxes

            b64 = np.ascontiguousarray(arr[:, :4], dtype=np.float64)
            s64 = np.ascontiguousarray(arr[:, 4], dtype=np.float64)
            variants["ref_powerboxes_rtree_nms_agnostic"] = lambda: powerboxes.rtree_nms(b64, s64, THRESHOLD, 0.0)
        except ImportError:
            pass
        import torch
        from torchvision.ops import batched_nms as tv_batched_nms

        bt = torch.from_numpy(np.ascontiguousarray(arr[:, :4]))
        st = torch.from_numpy(np.ascontiguousarray(arr[:, 4]))
        it = torch.from_numpy(arr[:, 5].astype(np.int64))
        variants["ref_tv_batched_nms_cpu"] = lambda: tv_batched_nms(bt, st, it, THRESHOLD)
        if with_gpu and torch.cuda.is_available():
            bg, sg, ig = bt.cuda(), st.cuda(), it.cuda()
            variants["ref_tv_batched_nms_gpu_resident"] = lambda: tv_batched_nms(bg, sg, ig, THRESHOLD)
            sync_names = ("ref_tv_batched_nms_gpu_resident",)
        return variants, setups, sync_names
    if kind == "nmm":
        sahi_post = NMMPostprocess(match_threshold=THRESHOLD, match_metric="IOS", class_agnostic=False)
        adapter = FastNMMPostprocess(match_threshold=THRESHOLD, match_metric="IOS", class_agnostic=False)
        variants.update({
            "sahi_numba_kernel": bc.use_backend("numba", lambda: batched_nmm(arr, "IOS", THRESHOLD)),
            "fpp_array": lambda: fpp.sahi.nmm(arr, threshold=THRESHOLD, metric="ios"),
            "sahi_numba_full": bc.use_backend("numba", lambda lst: sahi_post(lst)),
            "fpp_adapter": lambda lst: adapter(lst),
        })
        setups = {n: (lambda: (list(preds),)) for n in ("sahi_numba_full", "fpp_adapter")}
        return variants, setups, sync_names
    det = detections_of(arr)
    variants.update({
        "sv_with_nms": lambda: det.with_nms(THRESHOLD, False, "IOU"),
        "fpp_with_nms": lambda: fsv.with_nms(det, THRESHOLD, False, "IOU"),
        "sv_with_nmm": lambda: det.with_nmm(THRESHOLD, False, "IOS"),
        "fpp_with_nmm": lambda: fsv.with_nmm(det, THRESHOLD, False, "IOS"),
    })
    return variants, setups, sync_names


def method_ratios(kind, v):
    def r(a, b):
        return v[a]["median_ms"] / v[b]["median_ms"] if a in v and b in v else None

    if kind == "supervision":
        return {"with_nms": r("sv_with_nms", "fpp_with_nms"), "with_nmm": r("sv_with_nmm", "fpp_with_nmm")}
    out = {"level1_kernel": r("sahi_numba_kernel", "fpp_array"), "level2_adapter": r("sahi_numba_full", "fpp_adapter"),
           "level2_array": r("sahi_numba_full", "fpp_array")}
    if kind == "nms":
        out["agnostic_vs_sahi_kernel"] = r("sahi_numba_agnostic_kernel", "fpp_array_agnostic")
        out["agnostic_vs_powerboxes"] = r("ref_powerboxes_rtree_nms_agnostic", "fpp_array_agnostic")
        out["aware_vs_tv_cpu"] = r("ref_tv_batched_nms_cpu", "fpp_array")
    return out


def run_method_case(kind, case, warmup, repeats, with_gpu):
    variants, setups, sync_names = method_variants(kind, case, with_gpu)
    result = {"kind": kind, "set": case["set"], "name": case["name"], "n": case["n"],
              "requested_n": case["requested_n"], "ambiguous_dropped": case["ambiguous_dropped"],
              "infeasible": {}, "repeats": {}}
    reference_names = [n for n in variants if n.startswith("sahi_") or n.startswith("sv_")]
    slow = 0.0
    for name in reference_names:
        ok, secs, why = bc.guarded_warmup(variants[name], setups[name]() if name in setups else ())
        slow = max(slow, secs)
        if not ok:
            result["infeasible"][name] = {"seconds": secs, "reason": why}
            del variants[name]
    ref_key = {"nms": "sahi_numba_full", "nmm": "sahi_numba_full", "supervision": "sv_with_nmm"}[kind]
    if ref_key in result["infeasible"]:
        result["baseline_infeasible"] = True
    else:
        if kind == "nms":
            result["equivalence"] = check_nms(case, __import__("fastpipo.sahi", fromlist=["x"]).FastNMSPostprocess)
        elif kind == "nmm":
            result["equivalence"] = check_nmm(case, __import__("fastpipo.sahi", fromlist=["x"]).FastNMMPostprocess)
        else:
            result["equivalence"] = check_supervision(case)
    reps = repeats if slow < SLOW_CALL_S else (7 if slow < 2.0 else 3)
    warm = warmup if slow < SLOW_CALL_S else 1
    result["repeats"] = {"warmup": warm, "repeats": reps, "slowest_reference_call_s": slow}
    samples = bc.interleaved(variants, warm, reps, setups, sync_names, bc.cuda_sync)
    result["variants"] = {k: bc.summarize(v) for k, v in samples.items()}
    result["ratios"] = method_ratios(kind, result["variants"])
    return result


# ------------------------------------------------------------------ gate


def gate_threshold(result):
    """Level 2 gate rule (Requirement 6.5). Returns the required ratio, or None if not gated."""
    if result["set"] in ("real", "seam") and result["n"] >= 1000:
        return 2.0
    if result["set"] == "clustered":
        return 1.0
    return None


def verdict(ratio, threshold):
    if ratio >= threshold:
        return "pass"
    if ratio >= 0.95 * threshold:
        return "within noise"
    return "fail"


# ------------------------------------------------------------------ main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=[*SYNTHETIC, "real"])
    p.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES))
    p.add_argument("--work-dir", default="/tmp/fastpipo-day2")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--no-gpu", action="store_true", help="skip the GPU torchvision variants")
    p.add_argument("--methods", nargs="+", default=["greedy_nmm"],
                   choices=["greedy_nmm", "nms", "nmm", "supervision"],
                   help="greedy_nmm is the day 2 benchmark with its gate; the others are described above")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    report = bc.start_report({
        "metric": METRIC, "threshold": THRESHOLD, "class_aware": True, "warmup": args.warmup,
        "repeats": args.repeats, "sets": args.sets, "sizes": args.sizes,
        "baseline": "SAHI numba backend, single-threaded; FastPiPo single-threaded",
        "reference_rows": "ref_tv_* are torchvision batched_nms (IoU 0.5): a different algorithm (NMS)",
    })
    # Cases are built lazily, one at a time. Keeping every case's ObjectPrediction list alive
    # makes Python's full garbage collections slow enough to add 100+ ms spikes to the
    # adapter's timings (found in the first run; see results/spike_day2/README.md).
    builders = []
    for s in args.sets:
        if s == "real":
            builders += [lambda p=p: real_case(p) for p in sorted(Path(args.work_dir).glob("real_*.npz"))]
        else:
            builders += [lambda s=s, n=n: synthetic_case(s, n) for n in args.sizes]

    # (set, name, size) specs for the method cases, built lazily like the greedy ones
    specs = []
    for s_ in args.sets:
        if s_ == "real":
            specs += [("real", p) for p in sorted(Path(args.work_dir).glob("real_*.npz"))]
        else:
            specs += [("synthetic", s_, n) for n in args.sizes]
    report["method_results"] = {}
    for kind in [m for m in args.methods if m != "greedy_nmm"]:
        report["method_results"][kind] = []
        for spec in specs:
            case = method_case(kind, spec, args)
            gc.collect()
            res = run_method_case(kind, case, args.warmup, args.repeats, not args.no_gpu)
            report["method_results"][kind].append(res)
            print(f"{kind:<12} {res['name']:<30} N={res['n']:<6}",
                  {k: round(x, 2) for k, x in res["ratios"].items() if x},
                  "INFEASIBLE" if res["infeasible"] else "", flush=True)
            bc.write_report(report, args.out)
            del case, res
            gc.collect()
    if "greedy_nmm" not in args.methods:
        builders = []

    for build in builders:
        case = build()
        gc.collect()
        res = run_case(case, args.warmup, args.repeats, not args.no_gpu)
        thr = gate_threshold(res)
        if thr is not None and not res.get("baseline_infeasible"):
            ratio = res["ratios"]["level2_adapter"]
            if 0.95 * thr <= ratio < thr:  # noise band: rerun once, keep both
                again = run_case(case, args.warmup, args.repeats, not args.no_gpu)
                res = {**again, "first_run": {k: res[k] for k in ("variants", "ratios")}}
                ratio = res["ratios"]["level2_adapter"]
            res["gate"] = {"required": thr, "ratio": ratio, "verdict": verdict(ratio, thr)}
        report["results"].append(res)
        v = res.get("variants", {})
        print(f"{res['name']:<34} N={res['n']:<6}", {k: round(x, 2) for k, x in res["ratios"].items() if x},
              res.get("gate", {}).get("verdict", ""), "INFEASIBLE" if res["infeasible"] else "", flush=True)
        bc.write_report(report, args.out)
        del case, res
        gc.collect()
    bc.write_report(report, args.out)


if __name__ == "__main__":
    main()
