"""HBB merging against SAHI: greedy NMM and NMS, kernel and full postprocess, synthetic and real box sets; and
supervision's box filters (``Detections.with_nms`` and ``with_nmm``) on synthetic sets (v0.25).

Ported from ``bench_postprocess.py`` (the spike day 2 and v0.1 benchmarks). Baseline: SAHI (the release pinned in ``requirements-bench.txt``) with the numba backend,
warmed up; the numpy backend and "vs auto" (torchvision on a GPU machine) are separate labeled variants. powerboxes is the
NMS baseline; torchvision ``batched_nms`` is a different algorithm and only a reference point. SAHI numba is
single-threaded; FastPiPo is timed at 1 thread and at a second thread count (v0.21). Every FastPiPo result is
compared with SAHI before it is timed.

Levels: the kernel benchmarks time the grouping step only; the postprocess benchmarks time the whole call SAHI makes
(``GreedyNMMPostprocess`` / ``NMSPostprocess`` on a list of ``ObjectPrediction``) against FastPiPo's drop-in and its array
function. The ``real`` sets are raw outputs of a VisDrone-fine-tuned model captured on a GPU (``visdrone-captures``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmarks.harness.registry import Case, Context, benchmark
from benchmarks.harness.timing import guarded_warmup, use_backend



class _References:
    """``benchmarks.harness.references`` imports SAHI; load it when a benchmark runs, not when the registry is listed."""

    def __getattr__(self, name):
        from benchmarks.harness import references

        return getattr(references, name)


bc = _References()
THRESHOLD = 0.5
SYNTHETIC = ("uniform", "seam", "clustered", "mixed_scale")
FULL_SIZES = (500, 1000, 2000, 5000, 20000)
SLOW_CALL_S = 0.2

_COMMON = {"sets": SYNTHETIC, "sizes": FULL_SIZES, "warmup": 3, "repeats": 30}
_QUICK = {"sets": ("uniform", "seam"), "sizes": (500, 2000, 5000), "warmup": 2, "repeats": 10}
_SMOKE = {"sets": ("uniform",), "sizes": (200,)}


# ------------------------------------------------------------------ box sets


def synthetic_case(set_name, n, metric, seed=1):
    from benchmarks.harness import synthetic

    arr = getattr(synthetic, set_name)(n, seed=seed)
    arr, dropped = bc.drop_ambiguous(arr, metric, THRESHOLD, False, semantics="sahi")
    return {"set": set_name, "name": f"{set_name}_{n}", "requested_n": n, "n": int(arr.shape[0]),
            "ambiguous_dropped": int(dropped), "arr": arr, "preds": bc.to_object_predictions(arr)}


def real_case(path):
    z = np.load(path)
    preds, _ = bc.to_sahi_predictions(
        z["boxes"], z["scores"], z["class_ids"], z["tile_counts"], z["tile_offsets"], tuple(z["full_shape"])
    )
    arr = bc.predictions_to_array(preds)
    return {"set": "real", "name": Path(path).stem, "requested_n": int(arr.shape[0]), "n": int(arr.shape[0]),
            "ambiguous_dropped": 0, "arr": arr, "preds": preds}


def _synthetic_cases(ctx: Context, metric):
    for set_name in ctx.params["sets"]:
        for n in ctx.params["sizes"]:
            yield synthetic_case(set_name, n, metric)


def _real_cases(ctx: Context):
    for path in sorted(Path(ctx.data("visdrone-captures")).glob("real_*.npz")):
        yield real_case(path)


def _torch():
    try:
        import torch
        import torchvision  # noqa: F401

        return torch
    except ImportError:
        return None


# ------------------------------------------------------------------ equivalence before timing


def _greedy_check(case, adapter):
    """FastPiPo against SAHI's greedy NMM (keepers, members, classes, scores bit-exact, boxes) and the drop-in class."""
    import fastpipo as fpp
    from sahi.postprocess.backends import set_postprocess_backend

    arr, preds = case["arr"], case["preds"]
    set_postprocess_backend("numba")
    try:
        r = fpp.sahi.greedy_nmm(arr, threshold=THRESHOLD, metric="ios", semantics=fpp.sahi.installed_semantics())
        rep = bc.equivalence_report(arr, preds, r.keep, r.groups.indptr, r.groups.indices, r.boxes, r.scores,
                                    r.class_ids, "ios", THRESHOLD, False, "numba")
        out = adapter(list(preds))
        ref_boxes, ref_scores, ref_classes = bc.sahi_merged_from_predictions(preds, "ios", THRESHOLD, False)
        boxes = np.array([p.bbox.to_xyxy() for p in out], dtype=np.float64).reshape(-1, 4)
        scores = np.array([p.score.value for p in out], dtype=np.float64)
        ids = np.array([p.category.id for p in out], dtype=np.int64)
        rep["adapter_ok"] = bool(boxes.shape == ref_boxes.shape and np.array_equal(ids, ref_classes)
                                 and np.array_equal(scores, ref_scores) and np.array_equal(boxes, ref_boxes))
    finally:
        set_postprocess_backend("auto")
    return _outcome(case, rep, rep["ok"] and rep["adapter_ok"], rep["explained"], rep["split_pairs"])


def _same(a, b):
    return list(a) == list(b)


def _nms_check(case, adapter_cls):
    import fastpipo as fpp
    from sahi.postprocess.backends import set_postprocess_backend

    arr, preds = case["arr"], case["preds"]
    set_postprocess_backend("numba")
    try:
        ref_keep = bc.sahi_groups(arr, "iou", THRESHOLD, False, "nms")
        ours = fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou")
        split = int(bc.ambiguous_pairs(arr, "iou", THRESHOLD, False, near=False).shape[0])
        rep = {"keep_equal": _same(ours, ref_keep), "split_pairs": split}
        out = adapter_cls(match_threshold=THRESHOLD, match_metric="IOU", class_agnostic=False)(list(preds))
        ref_out = bc.sahi_post("nms", preds, "iou", THRESHOLD, False)
        rep["adapter_equal"] = len(out) == len(ref_out) and all(a is b for a, b in zip(out, ref_out))
        ref_ag = bc.sahi_groups(arr, "iou", THRESHOLD, True, "nms")
        rep["agnostic_keep_equal"] = _same(fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou", class_agnostic=True),
                                           ref_ag)
        try:
            import powerboxes

            kept = powerboxes.rtree_nms(arr[:, :4].astype(np.float64), arr[:, 4].astype(np.float64), THRESHOLD, 0.0)
            rep["powerboxes_kept_diff"] = len(set(kept.tolist()) ^ set(ref_ag))
        except ImportError:
            rep["powerboxes_kept_diff"] = None
    finally:
        set_postprocess_backend("auto")
    ok = bool(rep["keep_equal"] and rep["adapter_equal"] and rep["agnostic_keep_equal"])
    return _outcome(case, rep, ok, (not ok) and split > 0, split)


def _outcome(case, rep, ok, explained, split):
    if ok:
        return "equal"
    if explained:
        return f"ambiguous:{split}"
    raise AssertionError(f"{case['name']}: FastPiPo and SAHI disagree: {rep}")


# ------------------------------------------------------------------ variants


def _tv_rows(variants, sync_names, arr, device, kernel_name):
    """torchvision ``batched_nms`` on the same boxes: a different algorithm (NMS), a reference point only."""
    torch = _torch()
    if torch is None:
        return sync_names
    from torchvision.ops import batched_nms

    bt = torch.from_numpy(np.ascontiguousarray(arr[:, :4]))
    st = torch.from_numpy(np.ascontiguousarray(arr[:, 4]))
    it = torch.from_numpy(arr[:, 5].astype(np.int64))
    variants[f"ref_tv_{kernel_name}_cpu"] = lambda: batched_nms(bt, st, it, THRESHOLD)
    if device.startswith("cuda") and torch.cuda.is_available():
        bg, sg, ig = bt.cuda(), st.cuda(), it.cuda()
        variants[f"ref_tv_{kernel_name}_gpu_resident"] = lambda: batched_nms(bg, sg, ig, THRESHOLD)
        sync_names = (*sync_names, f"ref_tv_{kernel_name}_gpu_resident")
    return sync_names


def _guard(variants, setups, names):
    """Warm every SAHI reference once, untimed; drop those whose first call is too slow (the old protocol)."""
    infeasible, slowest = {}, 0.0
    for name in names:
        ok, secs, why = guarded_warmup(variants[name], setups[name]() if name in setups else ())
        slowest = max(slowest, secs)
        if not ok:
            infeasible[name] = {"seconds": secs, "reason": why}
            del variants[name]
    return infeasible, slowest


def greedy_kernel_case(case, ctx):
    import fastpipo as fpp
    from sahi.postprocess.combine import batched_greedy_nmm

    arr, rule = case["arr"], fpp.sahi.installed_semantics()
    variants = {
        "sahi_numba_kernel": use_backend("numba", lambda: batched_greedy_nmm(arr, "IOS", THRESHOLD)),
        "fpp_array": lambda: fpp.sahi.greedy_nmm(arr, threshold=THRESHOLD, metric="ios", semantics=rule),
    }
    infeasible, _ = _guard(variants, {}, ["sahi_numba_kernel"])
    from fastpipo.sahi import FastGreedyNMMPostprocess

    adapter = FastGreedyNMMPostprocess(match_threshold=THRESHOLD, match_metric="IOS", class_agnostic=False)
    check = (lambda: "baseline_infeasible") if infeasible else (lambda: _greedy_check(case, adapter))
    return Case(case["name"], _config(case), variants, check=check, extra=lambda: {"infeasible": infeasible},
                pairs={"fpp_array": "sahi_numba_kernel"})


def greedy_postprocess_case(case, ctx):
    import fastpipo as fpp
    from fastpipo.sahi import FastGreedyNMMPostprocess
    from sahi.postprocess.combine import GreedyNMMPostprocess

    arr, preds, rule = case["arr"], case["preds"], fpp.sahi.installed_semantics()
    adapter = FastGreedyNMMPostprocess(match_threshold=THRESHOLD, match_metric="IOS", class_agnostic=False)
    posts = {b: GreedyNMMPostprocess(match_threshold=THRESHOLD, match_metric="IOS", class_agnostic=False)
             for b in ("numba", "numpy", "auto")}
    variants = {
        "sahi_numba_full": use_backend("numba", lambda lst: posts["numba"](lst)),
        "sahi_numpy_full": use_backend("numpy", lambda lst: posts["numpy"](lst)),
        "fpp_adapter": lambda lst: adapter(lst),
        "fpp_array": lambda: fpp.sahi.greedy_nmm(arr, threshold=THRESHOLD, metric="ios", semantics=rule),
    }
    sync_names = ()
    if _torch() is not None:  # "vs auto" is torchvision on a GPU machine: a separate, labeled variant
        variants["sahi_auto_full"] = use_backend("auto", lambda lst: posts["auto"](lst))
        if ctx.device.startswith("cuda"):
            sync_names = ("sahi_auto_full",)
    lst_setup = lambda: (list(preds),)  # noqa: E731
    setups = {n: lst_setup for n in ("sahi_numba_full", "sahi_numpy_full", "sahi_auto_full", "fpp_adapter")
              if n in variants}
    infeasible, _ = _guard(variants, setups, [n for n in variants if n.startswith("sahi_")])
    check = (lambda: "baseline_infeasible") if "sahi_numba_full" in infeasible else (lambda: _greedy_check(case, adapter))
    return Case(case["name"], _config(case), variants, setups={k: v for k, v in setups.items() if k in variants},
                check=check, sync_names=sync_names, extra=lambda: {"infeasible": infeasible},
                pairs={"fpp_adapter": ["sahi_numba_full", "sahi_numpy_full"], "fpp_array": "sahi_numba_full"})


def nms_kernel_case(case, ctx):
    import fastpipo as fpp
    from fastpipo.sahi import FastNMSPostprocess
    from sahi.postprocess.combine import batched_nms, nms

    arr = case["arr"]
    variants = {
        "sahi_numba_kernel": use_backend("numba", lambda: batched_nms(arr, "IOU", THRESHOLD)),
        "fpp_array": lambda: fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou"),
        "sahi_numba_agnostic_kernel": use_backend("numba", lambda: nms(arr, "IOU", THRESHOLD)),
        "fpp_array_agnostic": lambda: fpp.sahi.nms(arr, threshold=THRESHOLD, metric="iou", class_agnostic=True),
    }
    try:
        import powerboxes

        b64 = np.ascontiguousarray(arr[:, :4], dtype=np.float64)
        s64 = np.ascontiguousarray(arr[:, 4], dtype=np.float64)
        variants["ref_powerboxes_rtree_nms_agnostic"] = lambda: powerboxes.rtree_nms(b64, s64, THRESHOLD, 0.0)
    except ImportError:
        pass
    sync_names = _tv_rows(variants, (), arr, ctx.device, "batched_nms")
    infeasible, slowest = _guard(variants, {}, [n for n in variants if n.startswith("sahi_")])
    check = (lambda: "baseline_infeasible") if "sahi_numba_kernel" in infeasible else (lambda: _nms_check(case, FastNMSPostprocess))
    return _slow_aware(Case(case["name"], _config(case), variants, check=check, sync_names=sync_names,
                            extra=lambda: {"infeasible": infeasible, "slowest_reference_call_s": slowest},
                            pairs={"fpp_array": "sahi_numba_kernel",
                                   "fpp_array_agnostic": ["sahi_numba_agnostic_kernel", "ref_powerboxes_rtree_nms_agnostic"]}),
                       slowest, ctx)


def nms_postprocess_case(case, ctx):
    from fastpipo.sahi import FastNMSPostprocess
    from sahi.postprocess.combine import NMSPostprocess

    preds = case["preds"]
    sahi_post = NMSPostprocess(match_threshold=THRESHOLD, match_metric="IOU", class_agnostic=False)
    adapter = FastNMSPostprocess(match_threshold=THRESHOLD, match_metric="IOU", class_agnostic=False)
    variants = {"sahi_numba_full": use_backend("numba", lambda lst: sahi_post(lst)), "fpp_adapter": lambda lst: adapter(lst)}
    setups = {n: (lambda: (list(preds),)) for n in variants}
    infeasible, slowest = _guard(variants, setups, ["sahi_numba_full"])
    check = (lambda: "baseline_infeasible") if infeasible else (lambda: _nms_check(case, FastNMSPostprocess))
    return _slow_aware(Case(case["name"], _config(case), variants, setups={k: v for k, v in setups.items() if k in variants},
                            check=check, extra=lambda: {"infeasible": infeasible, "slowest_reference_call_s": slowest},
                            pairs={"fpp_adapter": "sahi_numba_full"}),
                       slowest, ctx)


def _slow_aware(case, slowest, ctx):
    """A slow reference call gets fewer repeats (the NMS protocol of the original script)."""
    if slowest >= SLOW_CALL_S and not ctx.smoke:
        case.repeats = 7 if slowest < 2.0 else 3
        case.warmup = 1
    return case


def _config(case):
    return {k: case[k] for k in ("set", "requested_n", "n", "ambiguous_dropped")}


def _register(name, level, make_case, metric, *, synthetic):
    needs = ("cpu",) if synthetic else ("gpu", "visdrone-captures")
    suites = ("quick",) if synthetic else ()
    kw = dict(params=_COMMON, quick_params=_QUICK, smoke_params=_SMOKE) if synthetic else dict(
        params={"warmup": 3, "repeats": 30}, smoke_params={})

    @benchmark(name=name, level=level, needs=needs, suites=suites, notes=NOTES[(name.split(".")[1])] + _THREADS_NOTE,
               **kw)
    def run(ctx):
        cases = _synthetic_cases(ctx, metric) if synthetic else _real_cases(ctx)
        for case in cases:
            yield make_case(case, ctx)

    return run


_THREADS_NOTE = (" From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a "
                 "multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread "
                 "row (docs/guide/threads.md, 'The first call after a pause').")

NOTES = {
    "greedy_nmm_kernel": "Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware.",
    "greedy_nmm_postprocess": ("The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in "
                               "class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' "
                               "(torchvision on a GPU machine), a separate labeled number. Synthetic sets are not "
                               "evidence about real data. The drop-in's time above the array function is the Python "
                               "object traffic of SAHI's list API: three attribute reads per input prediction and the "
                               "new ObjectPrediction objects of the merged boxes."),
    "nms_kernel": ("NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and "
                   "powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference "
                   "point only. powerboxes comes closest on the smallest sets."),
    "nms_postprocess": "The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware.",
}

_register("merge.greedy_nmm_kernel.synthetic", "kernel", greedy_kernel_case, "ios", synthetic=True)
_register("merge.greedy_nmm_postprocess.synthetic", "postprocess", greedy_postprocess_case, "ios", synthetic=True)
_register("merge.nms_kernel.synthetic", "kernel", nms_kernel_case, "iou", synthetic=True)
_register("merge.nms_postprocess.synthetic", "postprocess", nms_postprocess_case, "iou", synthetic=True)
_register("merge.greedy_nmm_kernel.real", "kernel", greedy_kernel_case, "ios", synthetic=False)
_register("merge.greedy_nmm_postprocess.real", "postprocess", greedy_postprocess_case, "ios", synthetic=False)
_register("merge.nms_kernel.real", "kernel", nms_kernel_case, "iou", synthetic=False)
_register("merge.nms_postprocess.real", "postprocess", nms_postprocess_case, "iou", synthetic=False)


# ------------------------------------------------------------------ supervision's box filters (v0.25)


@benchmark(
    name="merge.supervision_filters.synthetic", level="postprocess", suites=("quick",), params=_COMMON, quick_params=_QUICK,
    smoke_params=_SMOKE,
    notes=("Detections.with_nms (IoU 0.5) and with_nmm (IoS 0.5) of the installed supervision against fastpipo.supervision, on "
           "boxes, class-aware. supervision 0.34 made both much faster than 0.33: a change of the reference shows here "
           "without a GPU. Synthetic sets are not evidence about real data." + _THREADS_NOTE),
)
def supervision_filters(ctx: Context):
    import supervision as sv

    import fastpipo.supervision as fsv
    from benchmarks.harness import synthetic

    def check(boxes, calls):
        for method, args in calls.items():
            want, got = getattr(boxes, method)(*args), getattr(fsv, method)(boxes, *args)
            for name in ("xyxy", "confidence", "class_id"):
                a, b = getattr(want, name), getattr(got, name)
                if a.dtype != b.dtype or not np.array_equal(a, b):
                    raise AssertionError(f"{method} on {len(boxes)} boxes differs from supervision in {name}")
        return "equal"

    for set_name in ctx.params["sets"]:
        for n in ctx.params["sizes"]:
            arr = synthetic.distinct_scores(getattr(synthetic, set_name)(n, seed=1), seed=2)
            boxes = sv.Detections(xyxy=arr[:, :4].astype(np.float32), confidence=arr[:, 4].astype(np.float32),
                                  class_id=arr[:, 5].astype(np.int64))
            nms, nmm = (THRESHOLD, False, sv.OverlapMetric.IOU), (THRESHOLD, False, sv.OverlapMetric.IOS)
            variants = {
                "supervision_nms": lambda d=boxes, a=nms: d.with_nms(*a),
                "fastpipo_nms": lambda d=boxes, a=nms: fsv.with_nms(d, *a),
                "supervision_nmm": lambda d=boxes, a=nmm: d.with_nmm(*a),
                "fastpipo_nmm": lambda d=boxes, a=nmm: fsv.with_nmm(d, *a),
            }
            infeasible, slowest = _guard(variants, {}, ["supervision_nms", "supervision_nmm"])
            yield _slow_aware(Case(f"{set_name}_{n}", {"set": set_name, "n": len(boxes)}, variants,
                                   check=lambda d=boxes: check(d, {"with_nms": nms, "with_nmm": nmm}),
                                   extra=lambda bad=infeasible: {"infeasible": bad},
                                   pairs={"fastpipo_nms": "supervision_nms", "fastpipo_nmm": "supervision_nmm"}),
                              slowest, ctx)
