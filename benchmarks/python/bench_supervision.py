"""How much of supervision's tiled inference is merging? (supervision 0.32.3 InferenceSlicer)

Runs ``InferenceSlicer`` with the same Ultralytics model object, imgsz, conf and device as the
SAHI benchmarks, slice 512 and overlap 102 px, for the default NMS filter and for NMM (IoS),
at batch sizes 1 and 8. The slicer's concatenation and filter steps are timed by wrapping the
instance's own methods. ``fpp.greedy_nmm`` is timed on the boxes that enter the filter and is
labeled as different semantics (SAHI greedy NMM).

``--with-fastpipo`` (v0.1) adds, for every combination, the same slicer with
``overlap_filter=NONE`` followed by ``fastpipo.supervision.with_nms`` / ``with_nmm`` with the same
threshold and metric (variant ``<combo>_fpp``). Before timing, the outputs are compared with the
slicer's own filter: equal boxes, confidences and class ids. When the model reports equal
confidences inside a class, supervision's unstable tie order can legitimately differ from
FastPiPo's; such cases are reported with the number of tied pairs instead of aborting.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as bc  # noqa: E402

COMBOS = {  # name -> (overlap filter, overlap metric, batch size)
    "nms_iou_b1": ("NON_MAX_SUPPRESSION", "IOU", 1),
    "nms_iou_b8": ("NON_MAX_SUPPRESSION", "IOU", 8),
    "nmm_ios_b1": ("NON_MAX_MERGE", "IOS", 1),
    "nmm_ios_b8": ("NON_MAX_MERGE", "IOS", 8),
}


def make_slicer(yolo, args, combo, side, overlap_filter=None):
    import supervision as sv

    filt, metric, batch = COMBOS[combo]
    filt = overlap_filter or filt

    def infer(images):
        kwargs = {"conf": args.conf, "device": args.device, "verbose": False}
        if args.image_size:
            kwargs["imgsz"] = args.image_size
        t0 = time.perf_counter()
        results = yolo(images, **kwargs)
        bc.cuda_sync()
        side["callback"] += (time.perf_counter() - t0) * 1e3
        return [sv.Detections.from_ultralytics(r) for r in results]

    if batch == 1:
        def callback(image):
            return infer([image])[0]
    else:
        def callback(images):
            return infer(list(images))

    slicer = sv.InferenceSlicer(
        callback=callback, slice_wh=(args.slice_size, args.slice_size),
        overlap_wh=(int(args.overlap * args.slice_size),) * 2,
        overlap_filter=getattr(sv.OverlapFilter, filt), iou_threshold=0.5,
        overlap_metric=getattr(sv.OverlapMetric, metric), thread_workers=1, batch_size=batch,
    )
    merge_orig, filter_orig = slicer._merge_slice_detections, slicer._apply_overlap_filter

    def merge(*a, **k):
        t0 = time.perf_counter()
        out = merge_orig(*a, **k)
        side["concat"] += (time.perf_counter() - t0) * 1e3
        side["merged"] = out[0]
        return out

    def apply_filter(merged):
        t0 = time.perf_counter()
        out = filter_orig(merged)
        side["filter"] += (time.perf_counter() - t0) * 1e3
        side["n_in"], side["n_out"] = len(merged), len(out)
        return out

    slicer._merge_slice_detections = merge
    slicer._apply_overlap_filter = apply_filter
    return slicer


def _tied_pairs(det):
    """Pairs of detections with equal confidence and class (supervision orders them unstably)."""
    key = np.stack([det.confidence.astype(np.float64), det.class_id.astype(np.float64)], axis=1)
    _, counts = np.unique(key, axis=0, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


def _compare(ref, got, merged_input):
    same = (len(ref) == len(got) and np.array_equal(ref.xyxy, got.xyxy) and ref.xyxy.dtype == got.xyxy.dtype
            and np.array_equal(ref.confidence, got.confidence) and np.array_equal(ref.class_id, got.class_id))
    rep = {"equal": bool(same), "boxes_ref": len(ref), "boxes_fpp": len(got),
           "tied_pairs_in_input": _tied_pairs(merged_input)}
    if not same and rep["tied_pairs_in_input"] == 0:
        raise RuntimeError(f"fastpipo.supervision differs from InferenceSlicer without ties: {rep}")
    return rep


def samples_ratio(samples, a, b):
    return float(np.median(samples[a]) / np.median(samples[b]))


def run_image(path, model, args):
    import fastpipo as fpp

    image_rgb = bc.load_image(path)
    image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])  # supervision/Ultralytics expect BGR ndarrays
    yolo = model.model
    side = {}
    slicers = {name: make_slicer(yolo, args, name, side) for name in COMBOS}
    names = list(COMBOS)
    fpp_fns = {}
    if args.with_fastpipo:
        import fastpipo.supervision as fsv

        for name, (filt, metric, _) in COMBOS.items():
            slicers[name + "_fpp"] = make_slicer(yolo, args, name, side, overlap_filter="NONE")
            fn = fsv.with_nms if filt == "NON_MAX_SUPPRESSION" else fsv.with_nmm
            fpp_fns[name + "_fpp"] = (lambda f, m: lambda det: f(det, threshold=0.5, overlap_metric=m))(fn, metric)
            names.append(name + "_fpp")
    per = {name: {"callback": [], "concat": [], "filter": [], "n_in": None, "n_out": None, "merged": None, "out": None}
           for name in names}

    def runner(name):
        def run():
            side.update(callback=0.0, concat=0.0, filter=0.0)
            det = slicers[name](image_bgr)
            if name in fpp_fns:
                t0 = time.perf_counter()
                n_in = len(det)
                det = fpp_fns[name](det)
                side["filter"] = (time.perf_counter() - t0) * 1e3
                side["n_in"], side["n_out"] = n_in, len(det)
            for k in ("callback", "concat", "filter"):
                per[name][k].append(side[k])
            per[name]["n_in"], per[name]["n_out"], per[name]["merged"] = side["n_in"], side["n_out"], side["merged"]
            per[name]["out"] = det
        return run

    equivalence = {}
    if fpp_fns:
        for name in COMBOS:
            runner(name)()
            runner(name + "_fpp")()
            equivalence[name] = _compare(per[name]["out"], per[name + "_fpp"]["out"], per[name]["merged"])
            for k in (name, name + "_fpp"):
                for f in ("callback", "concat", "filter"):
                    per[k][f].clear()

    samples = bc.interleaved({n: runner(n) for n in names}, args.warmup, args.repeats,
                             sync_names=tuple(names), sync=bc.cuda_sync)
    out = {"image": Path(path).stem, "variants": {}}
    if equivalence:
        out["equivalence"] = equivalence
        out["ratios"] = {name: samples_ratio(samples, name, name + "_fpp") for name in COMBOS}
    for name in names:
        s = bc.summarize(samples[name])
        keep = slice(args.warmup, None)  # side lists include warm-up calls
        filt = float(np.median(per[name]["filter"][keep]))
        concat = float(np.median(per[name]["concat"][keep]))
        cb = float(np.median(per[name]["callback"][keep]))
        total = s["median_ms"]
        out["variants"][name] = {
            **s, "callback_median_ms": cb, "concat_median_ms": concat, "filter_median_ms": filt,
            "filter_share": filt / total, "zero_cost_filter_ceiling": total / (total - filt),
            "boxes_into_filter": per[name]["n_in"], "boxes_out": per[name]["n_out"],
        }

    # fpp.greedy_nmm on the boxes entering the filter (different semantics: SAHI greedy NMM)
    merged = per["nms_iou_b8"]["merged"]
    boxes = np.ascontiguousarray(merged.xyxy, dtype=np.float32)
    scores = np.ascontiguousarray(merged.confidence, dtype=np.float32)
    classes = merged.class_id.astype(np.int64)
    t = bc.interleaved({"fpp_greedy_nmm_ios": lambda: fpp.greedy_nmm(boxes, scores, classes, threshold=0.5, metric="ios")},
                       args.warmup, args.repeats)
    out["fpp_reference"] = {"label": "different semantics (SAHI greedy NMM, not supervision NMS/NMM)",
                            "boxes": int(boxes.shape[0]), **bc.summarize(t["fpp_greedy_nmm_ios"])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--image-size", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.1)
    p.add_argument("--slice-size", type=int, default=512)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--with-fastpipo", action="store_true", help="add the fastpipo.supervision variants")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = bc.load_model(args.model, args.device, args.conf, args.image_size)
    report = bc.start_report({
        "supervision_version": __import__("supervision").__version__, "model": Path(args.model).name,
        "imgsz": args.image_size, "conf": args.conf, "slice_wh": [args.slice_size] * 2,
        "overlap_wh": [int(args.overlap * args.slice_size)] * 2, "thread_workers": 1,
        "note": "supervision runs no full-image pass and tiles slightly differently from SAHI; box counts are not comparable to SAHI's",
        "combos": {k: {"overlap_filter": v[0], "overlap_metric": v[1], "batch_size": v[2]} for k, v in COMBOS.items()},
    })
    for path in args.images:
        res = run_image(path, model, args)
        report["results"].append(res)
        print(res["image"], {k: (round(v["median_ms"], 1), f"filter {100 * v['filter_share']:.1f}%", v["boxes_into_filter"])
                              for k, v in res["variants"].items()},
              "fpp", round(res["fpp_reference"]["median_ms"], 2), res.get("ratios", ""), res.get("equivalence", ""),
              flush=True)
        bc.write_report(report, args.out)


if __name__ == "__main__":
    main()
