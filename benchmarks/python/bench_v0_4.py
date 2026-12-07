"""v0.4 benchmarks: soft-NMS, weighted box fusion and the ensemble-boxes drop-in, three levels.

References: ensemble-boxes 1.0.11 (numba warmed up with one untimed call) and supervision 0.32.3. Every
FastPiPo result is compared with the reference before it is timed (bit for bit; a result whose scores tie is
compared as a set of rows, because both references order ties with an unstable sort).

1. kernel: the cores. ``kernel_eb_soft`` / ``kernel_eb_nms`` / ``kernel_sv_soft`` have a reference kernel
   (``cpu_soft_nms_float``, ``nms_float_fast``, supervision's IoU matrix plus decay). The WBF and NMW
   kernels (``kernel_fpp_wbf_eb``, ``kernel_fpp_wbf_sv``, ``kernel_fpp_nmw``) cannot be separated from the
   reference's Python, which is the level 2 number.
2. full postprocess: every ``fastpipo.ensemble_boxes`` function against ``ensemble_boxes``, and the array
   functions and ``with_soft_nms`` of ``fastpipo.supervision`` against supervision, on synthetic
   ``ensemble_lists`` (3 models) and on ``clustered`` boxes (split across 3 models for ensemble-boxes), for
   500 to 20,000 boxes. A reference call that takes more than 60 s, or needs more memory than is free, is
   skipped for that size.
3. end to end, on the densest VisDrone val images (``--top``), conf 0.1, GPU:
   a. test-time augmentation: the original, a horizontal flip and a 1.25x resize with a VisDrone-trained
      model, fused with ``fastpipo.ensemble_boxes.weighted_boxes_fusion`` against ``ensemble_boxes``;
      ``tta_infer`` is the inference alone.
   b. ``InferenceSlicer(overlap_filter=NONE)`` followed by supervision's or FastPiPo's soft-NMS / WBF;
      ``slicer_none`` is the slicer alone, ``fpp_tiles_wbf`` is the array-native path (tile loop plus
      ``merge_tiles(method="wbf")``, no ``Detections``).

Median and p95 in ms; the variants of one case are timed interleaved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
import fastpipo.supervision as fsv  # noqa: E402
from bench_common import cuda_sync, guarded_warmup, interleaved, start_report, summarize, write_report  # noqa: E402
from benchmarks.datasets import synthetic  # noqa: E402
from fastpipo import _core  # noqa: E402
from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402
from fastpipo._fusion import _F32_DIVISION  # noqa: E402
from fastpipo._soft_nms import _eb_soft_arrays  # noqa: E402

IMAGE_WH = (4000.0, 3000.0)
LIMIT_S = 60.0


# ------------------------------------------------------------------ comparison


def _canonical(result):
    boxes, scores, labels = (np.asarray(x) for x in result)
    if len(scores) == 0:
        return boxes, scores, labels
    order = np.lexsort((labels, boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], -scores))
    return boxes[order], scores[order], labels[order]


def same(ref, got):
    """Bit-identical tuples, or identical as sets of rows when the scores tie."""

    def eq(a, b):
        return all(
            np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b)
        )

    if len(ref) != len(got):
        return False
    return eq(ref, got) or eq(_canonical(ref), _canonical(got))


def check(name, ref, got, checks):
    ok = same(ref, got)
    checks[name] = {"equal": ok}
    if not ok:
        raise RuntimeError(f"{name}: FastPiPo differs from the reference")


# ------------------------------------------------------------------ synthetic inputs


def ensemble_input(n):
    return synthetic.ensemble_lists(max(n // 3, 1), 3, seed=0)


def clustered_input(n):
    arr = synthetic.distinct_scores(synthetic.clustered(n, seed=1), seed=2)
    boxes = np.clip(arr[:, :4] / np.array(IMAGE_WH * 2, dtype=np.float32), 0.0, 1.0)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    arr, boxes = arr[keep], boxes[keep]
    parts = [np.arange(len(arr))[k::3] for k in range(3)]
    return (
        [boxes[p].astype(np.float64) for p in parts],
        [arr[p, 4].astype(np.float64) for p in parts],
        [arr[p, 5].astype(np.int64) for p in parts],
    )


def flat(lists):
    boxes, scores, labels = lists
    ids = np.repeat(np.arange(len(boxes)), [len(b) for b in boxes])
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(labels), ids


def repeats_for(seconds, requested):
    return requested if seconds < 1.0 else (max(3, requested // 2) if seconds < 10.0 else 3)


# ------------------------------------------------------------------ level 1 and 2


def kernels(lists, n):
    """Kernel variants on the ensemble input; returns (variants, checks)."""
    from ensemble_boxes.ensemble_boxes_nms import cpu_soft_nms_float, nms_float_fast

    b, s, c, ids = flat(lists)
    codes = np.unique(c, return_inverse=True)[1].reshape(-1).astype(np.int64)
    uniq = np.unique(c)
    order = np.lexsort((np.arange(len(b)), b[:, 3], b[:, 2], b[:, 1], b[:, 0], -s, codes))
    w_eff, s_eff = np.ones(len(b)), np.ascontiguousarray(s)
    labels = [np.flatnonzero(c == u) for u in uniq]

    def ref_soft():
        return [cpu_soft_nms_float(b[i].copy(), s[i].copy(), Nt=0.5, sigma=0.5, thresh=0.001, method=2) for i in labels]

    def ref_nms():
        return [nms_float_fast(b[i], s[i], thresh=0.5) for i in labels]

    # SV soft-NMS kernel inputs
    from supervision.detection.utils.iou_and_nms import (
        OverlapMetric,
        _soft_nms_decay_from_iou_matrix,
        box_iou_batch,
    )

    arr = np.hstack([b, s[:, None], codes[:, None]]).astype(np.float32)
    sort_index = np.flip(arr[:, 4].argsort())
    sorted_boxes, sorted_categories = arr[sort_index, :4], arr[sort_index, 5]
    rank = np.empty(len(arr), dtype=np.int64)
    rank[sort_index] = np.arange(len(arr))
    b32 = np.ascontiguousarray(arr[:, :4])

    def sv_soft():
        ious = box_iou_batch(sorted_boxes, sorted_boxes, OverlapMetric.IOU)
        return _soft_nms_decay_from_iou_matrix(ious, sorted_categories, arr[sort_index, 4], 0.5)

    def fpp_sv_soft():
        pairs = _core.sv_pairs_f32(b32, codes, 0)
        return _core.sv_decay_sum(*pairs, rank)

    b64 = np.ascontiguousarray(b)
    s64 = np.ascontiguousarray(s)
    variants = {
        "kernel_ref_eb_soft": ref_soft,
        "kernel_fpp_eb_soft": lambda: _eb_soft_arrays(b64, s64, codes, "gaussian", 0.5, 0.5, 0.001),
        "kernel_ref_eb_nms": ref_nms,
        "kernel_fpp_eb_nms": lambda: _core.eb_nms_f64(b64, s64, codes, 0.5),
        "kernel_sv_soft": sv_soft,
        "kernel_fpp_sv_soft": fpp_sv_soft,
        "kernel_fpp_wbf_eb": lambda: _core.eb_fuse(b64, s_eff, w_eff, codes, order, 0.55, 0, False, _F32_DIVISION),
        "kernel_fpp_nmw": lambda: _core.eb_fuse(b64, s_eff, w_eff, codes, order, 0.55, 1, False, _F32_DIVISION),
        "kernel_fpp_wbf_sv": lambda: _core.sv_wbf(b64, s64, codes, 0, 0.5),
    }
    return variants


def sv_arrays(n):
    arr = synthetic.distinct_scores(synthetic.clustered(n, seed=1), seed=2)
    return arr


def bench_size(dataset, n, args, report):
    import ensemble_boxes as eb
    import supervision as sv
    from supervision.detection.utils.iou_and_nms import box_soft_non_max_suppression, box_weighted_box_fusion

    lists = ensemble_input(n) if dataset == "ensemble_lists" else clustered_input(n)
    raw_boxes = int(sum(len(x) for x in lists[0]))
    row = {"level": "kernel+postprocess", "dataset": dataset, "boxes": raw_boxes, "variants": {}, "agreement": {},
           "skipped": {}}

    # ---- kernels
    try:
        kvars = kernels(lists, n)
        for name in ("kernel_ref_eb_soft", "kernel_ref_eb_nms"):
            ok, seconds, why = guarded_warmup(kvars[name], limit_s=LIMIT_S)
            if not ok:
                row["skipped"][name] = why
                kvars.pop(name)
                kvars.pop(name.replace("ref", "fpp"), None)
        if kvars:
            samples = interleaved(kvars, 1, args.repeats if raw_boxes <= 5000 else 3)
            row["variants"].update({k: summarize(v) for k, v in samples.items()})
    except MemoryError:
        row["skipped"]["kernels"] = "MemoryError"

    # ---- ensemble-boxes drop-in
    b, s, l = lists
    eb_cases = {
        "wbf": ("weighted_boxes_fusion", {"iou_thr": 0.55}),
        "nmw": ("non_maximum_weighted", {"iou_thr": 0.55}),
        "soft_nms": ("soft_nms", {"method": 2, "iou_thr": 0.5, "sigma": 0.5, "thresh": 0.001}),
        "nms": ("nms", {"iou_thr": 0.5}),
    }
    if raw_boxes <= 5000:
        eb_cases["wbf_experimental"] = ("weighted_boxes_fusion_experimental", {"iou_thr": 0.55})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, (fname, kwargs) in eb_cases.items():
            ref_fn, got_fn = getattr(eb, fname), getattr(fpp_eb, fname)
            try:
                t0 = time.perf_counter()
                ref = ref_fn(b, s, l, **kwargs)
                seconds = time.perf_counter() - t0
                if seconds > LIMIT_S:
                    row["skipped"][f"post_ref_{label}"] = f"reference took {seconds:.0f} s (> {LIMIT_S:.0f} s)"
                    continue
            except MemoryError:
                row["skipped"][f"post_ref_{label}"] = "MemoryError"
                continue
            got = got_fn(b, s, l, **kwargs)
            check(f"post_{label}", ref, got, row["agreement"])
            samples = interleaved(
                {f"post_ref_{label}": lambda: ref_fn(b, s, l, **kwargs), f"post_fpp_{label}": lambda: got_fn(b, s, l, **kwargs)},
                0, repeats_for(seconds, args.repeats),
            )
            row["variants"].update({k: summarize(v) for k, v in samples.items()})

        # ---- supervision array functions and with_soft_nms
        arr = sv_arrays(n) if dataset == "clustered" else None
        if arr is None:
            bb, ss, ll, _ = flat(lists)
            arr = np.hstack([bb * np.array(IMAGE_WH * 2), ss[:, None], ll[:, None]]).astype(np.float32)
            arr[:, 4] = synthetic.distinct_scores(arr)[:, 4]
        det = sv.Detections(xyxy=arr[:, :4].copy(), confidence=arr[:, 4].copy(), class_id=arr[:, 5].astype(np.int64))
        for label, ref_fn, got_fn in (
            ("sv_soft_array", lambda: box_soft_non_max_suppression(arr), lambda: fsv.box_soft_non_max_suppression(arr)),
            ("sv_with_soft_nms", lambda: det.with_soft_nms(), lambda: fsv.with_soft_nms(det)),
            ("sv_wbf_array", lambda: box_weighted_box_fusion(arr, 0.5), lambda: fsv.box_weighted_box_fusion(arr, 0.5)),
        ):
            free_gb = _available_gb()
            if "soft" in label and len(arr) ** 2 * 8 * 8 / 1e9 > free_gb * 0.6:
                row["skipped"][f"post_ref_{label}"] = f"dense IoU matrix needs ~{len(arr) ** 2 * 64 / 1e9:.0f} GB"
                continue
            t0 = time.perf_counter()
            ref = ref_fn()
            seconds = time.perf_counter() - t0
            if seconds > LIMIT_S:
                row["skipped"][f"post_ref_{label}"] = f"reference took {seconds:.0f} s (> {LIMIT_S:.0f} s)"
                continue
            got = got_fn()
            if isinstance(ref, np.ndarray):
                ok = ref.dtype == got.dtype and np.array_equal(ref, got)
            else:
                ok = same((ref.xyxy, ref.confidence, ref.class_id), (got.xyxy, got.confidence, got.class_id))
            row["agreement"][f"post_{label}"] = {"equal": bool(ok)}
            if not ok:
                raise RuntimeError(f"{label}: FastPiPo differs from supervision")
            samples = interleaved({f"post_ref_{label}": ref_fn, f"post_fpp_{label}": got_fn}, 0, repeats_for(seconds, args.repeats))
            row["variants"].update({k: summarize(v) for k, v in samples.items()})
    return row


def _available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


# ------------------------------------------------------------------ level 3


def rank_val_images(model, folder, work, args):
    """Raw box count of the original pass for every val image, cached in ``work`` (outside the repository)."""
    import cv2

    work.mkdir(parents=True, exist_ok=True)
    cache = work / f"val_counts_maxdet{args.max_det}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    counts = {}
    for i, f in enumerate(sorted(Path(folder).glob("*.jpg"))):
        image = cv2.imread(str(f))
        r = model.predict(image, imgsz=args.imgsz, conf=args.conf, max_det=args.max_det, verbose=False)[0]
        counts[f.stem] = {"raw_boxes": int(len(r.boxes)), "shape_hw": list(image.shape[:2])}
        if i % 100 == 0:
            print(f"ranking {i} {f.stem} {counts[f.stem]}", flush=True)
    cache.write_text(json.dumps(counts, indent=1))
    return counts


def tta_lists(model, image, args):
    """Normalized boxes, scores and labels of the original, a horizontal flip and a 1.25x resize."""
    import cv2

    h, w = image.shape[:2]
    images = [image, np.ascontiguousarray(image[:, ::-1]), cv2.resize(image, (int(w * 1.25), int(h * 1.25)))]
    boxes, scores, labels = [], [], []
    for k, im in enumerate(images):
        r = model.predict(im, imgsz=args.imgsz, conf=args.conf, max_det=args.max_det, verbose=False)[0]
        xyxyn = r.boxes.xyxyn.cpu().numpy().astype(np.float32)
        if k == 1:
            xyxyn = np.stack([1.0 - xyxyn[:, 2], xyxyn[:, 1], 1.0 - xyxyn[:, 0], xyxyn[:, 3]], axis=1)
        boxes.append(xyxyn)
        scores.append(r.boxes.conf.cpu().numpy().astype(np.float32))
        labels.append(r.boxes.cls.cpu().numpy().astype(np.int64))
    return boxes, scores, labels


def make_slicer(model, args, sv):
    def callback(images):
        results = model.predict(list(images), imgsz=args.slice_imgsz, conf=args.conf, max_det=args.max_det, verbose=False)
        return [sv.Detections.from_ultralytics(r) for r in results]

    return sv.InferenceSlicer(
        callback=callback, slice_wh=(args.tile, args.tile), overlap_wh=(int(0.2 * args.tile),) * 2,
        overlap_filter=sv.OverlapFilter.NONE, thread_workers=1, batch_size=args.batch,
    )


def merge_raw(raw, **kw):
    """`fpp.merge_tiles` on the tuple `tiles_arrays` returns."""
    boxes, scores, classes, counts, offsets = raw
    return fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offsets, **kw)


def tiles_arrays(model, image, args):
    """Array-native tiled inference: raw boxes in tile coordinates, scores, classes, tile counts, offsets."""
    tiles = fpp.tile_grid(image.shape[:2], args.tile, overlap_px=int(0.2 * args.tile), semantics="supervision")
    crops = fpp.crop_tiles(image, tiles)
    boxes, scores, classes, counts = [], [], [], []
    for start in range(0, len(crops), args.batch):
        for r in model.predict(crops[start : start + args.batch], imgsz=args.slice_imgsz, conf=args.conf, max_det=args.max_det, verbose=False):
            boxes.append(r.boxes.xyxy.cpu().numpy().astype(np.float32))
            scores.append(r.boxes.conf.cpu().numpy().astype(np.float32))
            classes.append(r.boxes.cls.cpu().numpy().astype(np.int64))
            counts.append(len(scores[-1]))
    return (np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes),
            np.asarray(counts, dtype=np.int64), np.asarray(tiles.offsets, dtype=np.int64))


def bench_images(args, report):
    import cv2
    import ensemble_boxes as eb
    import supervision as sv
    from supervision.detection.utils.iou_and_nms import box_weighted_box_fusion
    from ultralytics import YOLO

    model = YOLO(args.model)
    work = Path(args.work)
    counts = rank_val_images(model, args.val, work, args)
    top = sorted(counts, key=lambda k: -counts[k]["raw_boxes"])[: args.top]
    report["val_images"] = len(counts)
    report["val_ranking_top"] = {k: counts[k] for k in top}
    slicer = make_slicer(model, args, sv)

    for name in top:
        image = cv2.imread(str(Path(args.val) / f"{name}.jpg"))
        lists = tta_lists(model, image, args)
        tta_boxes = int(sum(len(x) for x in lists[0]))
        row = {"level": "end-to-end", "image": name, "shape_hw": list(image.shape[:2]), "tta_boxes": tta_boxes,
               "agreement": {}, "variants": {}}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = eb.weighted_boxes_fusion(*lists, iou_thr=0.55, skip_box_thr=0.1)
            got = fpp_eb.weighted_boxes_fusion(*lists, iou_thr=0.55, skip_box_thr=0.1)
            check("tta_wbf", ref, got, row["agreement"])
            variants = {
                "tta_infer": lambda: tta_lists(model, image, args),
                "tta_ref_wbf": lambda: eb.weighted_boxes_fusion(*tta_lists(model, image, args), iou_thr=0.55, skip_box_thr=0.1),
                "tta_fpp_wbf": lambda: fpp_eb.weighted_boxes_fusion(*tta_lists(model, image, args), iou_thr=0.55, skip_box_thr=0.1),
            }
            samples = interleaved(variants, 1, args.e2e_repeats, sync_names=tuple(variants), sync=cuda_sync)
            row["variants"].update({k: summarize(v) for k, v in samples.items()})
            # post-processing alone on the same lists, for scale
            post = {
                "tta_post_ref_wbf": lambda: eb.weighted_boxes_fusion(*lists, iou_thr=0.55, skip_box_thr=0.1),
                "tta_post_fpp_wbf": lambda: fpp_eb.weighted_boxes_fusion(*lists, iou_thr=0.55, skip_box_thr=0.1),
            }
            samples = interleaved(post, 1, args.repeats)
            row["variants"].update({k: summarize(v) for k, v in samples.items()})

        plain = slicer(image)
        row["slicer_boxes"] = len(plain)
        preds = np.column_stack([plain.xyxy, plain.confidence, plain.class_id])
        t_boxes, t_scores, t_classes, t_counts, t_offsets = tiles_arrays(model, image, args)
        merged = fpp.merge_tiles(t_boxes, t_scores, t_classes, tile_counts=t_counts, tiles=t_offsets, method="wbf", semantics="supervision", threshold=0.5)
        row["agreement"]["slicer_soft"] = {"equal": bool(np.array_equal(
            plain.with_soft_nms().confidence, fsv.with_soft_nms(plain).confidence))}
        expected_wbf = box_weighted_box_fusion(preds, iou_threshold=0.5)
        got_wbf = fsv.box_weighted_box_fusion(preds, iou_threshold=0.5)
        row["agreement"]["slicer_wbf"] = {"equal": bool(np.array_equal(expected_wbf, got_wbf))}
        row["agreement"]["tiles_wbf_boxes"] = {"equal": bool(len(merged.scores) == len(expected_wbf)),
                                               "fused": int(len(merged.scores))}
        if not all(a["equal"] for a in row["agreement"].values()):
            raise RuntimeError(f"{name}: disagreement {row['agreement']}")
        variants = {
            "slicer_none": lambda: slicer(image),
            "slicer_sv_soft": lambda: slicer(image).with_soft_nms(),
            "slicer_fpp_soft": lambda: fsv.with_soft_nms(slicer(image)),
            "slicer_sv_wbf": lambda: box_weighted_box_fusion(
                np.column_stack([(d := slicer(image)).xyxy, d.confidence, d.class_id]), iou_threshold=0.5),
            "slicer_fpp_wbf": lambda: fsv.box_weighted_box_fusion(
                np.column_stack([(d := slicer(image)).xyxy, d.confidence, d.class_id]), iou_threshold=0.5),
            "fpp_tiles_wbf": lambda: merge_raw(tiles_arrays(model, image, args), method="wbf",
                                                semantics="supervision", threshold=0.5),
        }
        samples = interleaved(variants, 1, args.e2e_repeats, sync_names=tuple(variants), sync=cuda_sync)
        row["variants"].update({k: summarize(v) for k, v in samples.items()})
        report["results"].append(row)
        med = {k: round(v["median_ms"], 1) for k, v in row["variants"].items()}
        print(f"{name} tta_boxes {tta_boxes} slicer_boxes {len(plain)} {med}", flush=True)
        write_report(report, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 5000, 20000])
    ap.add_argument("--repeats", type=int, default=11)
    ap.add_argument("--e2e-repeats", type=int, default=7)
    ap.add_argument("--val", default=str(Path.home() / "datasets/VisDrone2019-DET-val/images"))
    ap.add_argument("--model", default=str(Path.home() / "datasets/models/visdrone-yolo26n.pt"))
    ap.add_argument("--work", default=str(Path.home() / "datasets/work_v0.4"))
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280, help="inference size of the TTA passes and the ranking")
    ap.add_argument("--slice-imgsz", type=int, default=640)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--max-det", type=int, default=3000, help="Ultralytics keeps 300 boxes per call by default")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--out", default="benchmarks/results/v0.4/v0_4.json")
    args = ap.parse_args()

    report = start_report(
        {k: v for k, v in vars(args).items() if k not in ("val", "model", "work")}
        | {"model": Path(args.model).name, "references": "ensemble-boxes 1.0.11, supervision 0.32.3",
           "numpy_division_rule_float32": _F32_DIVISION}
    )
    if not args.skip_synthetic:
        for dataset in ("ensemble_lists", "clustered"):
            for n in args.sizes:
                row = bench_size(dataset, n, args, report)
                report["results"].append(row)
                med = {k: round(v["median_ms"], 2) for k, v in row["variants"].items() if k.startswith("post_")}
                print(f"{dataset} {n}: {med} skipped={row['skipped']}", flush=True)
                write_report(report, args.out)
    if not args.skip_e2e:
        bench_images(args, report)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
