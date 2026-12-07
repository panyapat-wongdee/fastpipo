"""v0.5 benchmarks: rotated and quadrangle WBF (ensemble-boxes drop-in) and oriented soft-NMS, three levels.

References: ensemble-boxes 1.0.11 (``weighted_boxes_fusion_rotated`` / ``_quadrangle``, pure Python) and supervision
0.32.3 (``oriented_box_soft_non_max_suppression``). Every FastPiPo result is compared with the reference before it is
timed (bit for bit; a result whose scores tie is compared as a set of rows, because the references order ties with an
unstable sort).

1. kernel: the oriented soft-NMS core (``_core.sv_obb_pairs`` plus ``sv_decay_sum_f64``) against supervision's
   oriented IoU matrix plus decay. The fusion loops cannot be separated from the reference's Python; their level 2
   number comes with a breakdown of the time between NumPy calls (``numpy_join_ms``, the per-join alignment and
   corner calls; ``numpy_batch_ms``, the batched per-input precompute) and the rest (C++ steps and the Python
   loop).
2. full postprocess: ``fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated`` / ``_quadrangle`` against
   ``ensemble_boxes`` on synthetic 3-model lists (1,000 to 10,000 boxes), and ``fastpipo.supervision.with_soft_nms``
   against ``Detections.with_soft_nms`` on synthetic oriented detections. A reference call that takes more than 60 s
   is skipped for that size.
3. end to end, on the densest DOTA-v1.0 validation images (``--top``), conf 0.1, GPU, with ``yolo26n-obb``:
   a. test-time augmentation: the original, a horizontal flip and a 1.25x resize, fused as rotated boxes
      (normalized by ``max(width, height)``) and as quadrangles, with the drop-in against ``ensemble_boxes``;
      ``tta_infer`` is the inference alone.
   b. ``InferenceSlicer(overlap_filter=NONE)`` followed by supervision's or FastPiPo's oriented soft-NMS;
      ``slicer_none`` is the slicer alone, ``fpp_tiles_soft`` is the array-native path (tile loop plus
      ``merge_tiles(method="soft_nms")``, no ``Detections``).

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
from fastpipo import _core, _obb, _oriented_fusion  # noqa: E402
from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402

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

    return len(ref) == len(got) and (eq(ref, got) or eq(_canonical(ref), _canonical(got)))


def check(name, ref, got, checks):
    ok = same(ref, got)
    checks[name] = {"equal": ok}
    if not ok:
        raise RuntimeError(f"{name}: FastPiPo differs from the reference")


def repeats_for(seconds, requested):
    return requested if seconds < 1.0 else (max(3, requested // 2) if seconds < 10.0 else 3)


# ------------------------------------------------------------------ level 1 and 2


def breakdown(function, lists, kwargs):
    """Time split of one FastPiPo call: the NumPy calls between the C++ steps against the rest."""
    parts = {"numpy_join_ms": 0.0, "numpy_batch_ms": 0.0}
    patched = {}

    def timed(name, key):
        original = getattr(_oriented_fusion, name)
        patched[name] = original

        def wrapper(*a, **k):
            t0 = time.perf_counter()
            try:
                return original(*a, **k)
            finally:
                parts[key] += (time.perf_counter() - t0) * 1e3

        setattr(_oriented_fusion, name, wrapper)

    for name, key in (("align_to_reference", "numpy_join_ms"), ("rotated_box_corners", "numpy_join_ms"),
                      ("order_quadrangle", "numpy_join_ms"), ("rotated_corners_rows", "numpy_batch_ms"),
                      ("order_quadrangle_rows", "numpy_batch_ms")):
        timed(name, key)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            function(*lists, **kwargs)
            total = (time.perf_counter() - t0) * 1e3
    finally:
        for name, original in patched.items():
            setattr(_oriented_fusion, name, original)
    parts["total_ms"] = total
    parts["cpp_and_loop_ms"] = total - parts["numpy_join_ms"] - parts["numpy_batch_ms"]
    return parts


def wbf_cases(args, report):
    import ensemble_boxes as eb

    for kind, make, ref_fn, fpp_fn in (
        ("rotated", synthetic.ensemble_rotated_lists, eb.weighted_boxes_fusion_rotated,
         fpp_eb.weighted_boxes_fusion_rotated),
        ("quadrangle", synthetic.ensemble_quad_lists, eb.weighted_boxes_fusion_quadrangle,
         fpp_eb.weighted_boxes_fusion_quadrangle),
    ):
        for total in args.sizes:
            lists = make(max(total // 3, 1), 3, seed=11)
            kwargs = {"iou_thr": 0.55}
            row = {"level": "kernel+postprocess", "function": kind, "boxes": 3 * (total // 3), "agreement": {},
                   "variants": {}, "skipped": {}}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ok, seconds, why = guarded_warmup(lambda: ref_fn(*lists, **kwargs), limit_s=LIMIT_S)
                if not ok:
                    row["skipped"]["reference"] = why
                    report["results"].append(row)
                    continue
                check(kind, ref_fn(*lists, **kwargs), fpp_fn(*lists, **kwargs), row["agreement"])
                variants = {"post_ref": lambda: ref_fn(*lists, **kwargs), "post_fpp": lambda: fpp_fn(*lists, **kwargs)}
                samples = interleaved(variants, 1, repeats_for(seconds, args.repeats))
            row["variants"] = {k: summarize(v) for k, v in samples.items()}
            row["breakdown"] = breakdown(fpp_fn, lists, kwargs)
            report["results"].append(row)
            med = {k: round(v["median_ms"], 1) for k, v in row["variants"].items()}
            print(f"{kind} {row['boxes']} {med} {({k: round(v, 1) for k, v in row['breakdown'].items()})}", flush=True)
            write_report(report, args.out)


def synthetic_detections(n):
    import supervision as sv

    corners, scores, classes = synthetic.obb_clustered(n, seed=3)
    levels = np.round(np.linspace(0.05, 0.999, n) * 65536.0) / 65536.0
    scores = levels[np.random.default_rng(4).permutation(n)].astype(np.float32)
    corners = corners.astype(np.float32)
    return sv.Detections(xyxy=_obb.corner_envelope(corners), confidence=scores, class_id=classes,
                         data={"xyxyxyxy": corners})


def soft_cases(args, report):
    from supervision.detection.utils.iou_and_nms import (
        OverlapMetric,
        _soft_nms_decay_from_iou_matrix,
        oriented_box_iou_batch,
    )

    for n in args.soft_sizes:
        det = synthetic_detections(n)
        corners = det.data["xyxyxyxy"]
        row = {"level": "kernel+postprocess", "function": "oriented_soft_nms", "boxes": n, "agreement": {},
               "variants": {}, "skipped": {}}
        ok, seconds, why = guarded_warmup(lambda: det.with_soft_nms(), limit_s=LIMIT_S)
        if not ok:
            row["skipped"]["reference"] = why
            report["results"].append(row)
            continue
        expected = det.with_soft_nms()
        got = fsv.with_soft_nms(det)
        row["agreement"]["with_soft_nms"] = {"equal": bool(np.array_equal(expected.confidence, got.confidence))}
        if not row["agreement"]["with_soft_nms"]["equal"]:
            raise RuntimeError("with_soft_nms differs from supervision")
        order = np.flip(np.argsort(det.confidence))
        sorted_corners, sorted_scores = corners[order], det.confidence[order].astype(np.float64)
        categories = det.class_id[order].astype(np.float64)
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n, dtype=np.int64)
        classes = det.class_id.astype(np.int64)

        def kernel_ref():
            ious = oriented_box_iou_batch(sorted_corners, sorted_corners, OverlapMetric.IOU)
            return _soft_nms_decay_from_iou_matrix(ious, categories, sorted_scores, 0.5)

        def kernel_fpp():
            pairs = _core.sv_obb_pairs_f32(corners, classes, 0, rank)
            return _core.sv_decay_sum_f64(*pairs[:3], rank)

        variants = {
            "kernel_ref": kernel_ref, "kernel_fpp": kernel_fpp,
            "post_ref": lambda: det.with_soft_nms(), "post_fpp": lambda: fsv.with_soft_nms(det),
        }
        samples = interleaved(variants, 1, repeats_for(seconds, args.repeats))
        row["variants"] = {k: summarize(v) for k, v in samples.items()}
        report["results"].append(row)
        med = {k: round(v["median_ms"], 1) for k, v in row["variants"].items()}
        print(f"oriented_soft_nms {n} {med}", flush=True)
        write_report(report, args.out)


# ------------------------------------------------------------------ level 3


def tta_lists(model, image, args):
    """Rotated lists (``cx, cy, w, h`` normalized by ``max(width, height)``, angle in degrees), quadrangle lists
    (x by width, y by height), scores and labels of the original, a horizontal flip and a 1.25x resize."""
    import cv2

    h, w = image.shape[:2]
    passes = [(image, False), (np.ascontiguousarray(image[:, ::-1]), True),
              (cv2.resize(image, (int(w * 1.25), int(h * 1.25))), False)]
    rotated, quads, scores, labels = [], [], [], []
    for im, flipped in passes:
        ph, pw = im.shape[:2]
        r = model.predict(im, imgsz=args.imgsz, conf=args.conf, max_det=args.max_det, verbose=False)[0]
        xywhr = r.obb.xywhr.cpu().numpy().astype(np.float64)
        pts = r.obb.xyxyxyxy.cpu().numpy().astype(np.float64).reshape(-1, 4, 2)
        angle = np.degrees(xywhr[:, 4])
        cx = xywhr[:, 0]
        if flipped:
            cx, angle = pw - cx, -angle
            pts[..., 0] = pw - pts[..., 0]
        scale = float(max(pw, ph))
        rotated.append(np.column_stack([cx / scale, xywhr[:, 1] / scale, xywhr[:, 2] / scale, xywhr[:, 3] / scale,
                                        angle]).astype(np.float32))
        pts[..., 0] /= pw
        pts[..., 1] /= ph
        quads.append(pts.reshape(-1, 8).astype(np.float32))
        scores.append(r.obb.conf.cpu().numpy().astype(np.float32))
        labels.append(r.obb.cls.cpu().numpy().astype(np.int64))
    return rotated, quads, scores, labels


def merge_raw(raw, **kw):
    """`fpp.merge_tiles` on the tuple `tiles_arrays` returns."""
    boxes, scores, classes, counts, offsets = raw
    return fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offsets, **kw)


def tiles_arrays(model, image, args):
    """Array-native tiled inference: raw corners in tile coordinates, scores, classes, tile counts, offsets."""
    tiles = fpp.tile_grid(image.shape[:2], args.tile, overlap_px=int(0.2 * args.tile), semantics="supervision")
    crops = fpp.crop_tiles(image, tiles)
    corners, scores, classes, counts = [], [], [], []
    for start in range(0, len(crops), args.batch):
        for r in model.predict(crops[start : start + args.batch], imgsz=args.slice_imgsz, conf=args.conf,
                               max_det=args.max_det, verbose=False):
            corners.append(r.obb.xyxyxyxy.cpu().numpy().astype(np.float32).reshape(-1, 4, 2))
            scores.append(r.obb.conf.cpu().numpy().astype(np.float32))
            classes.append(r.obb.cls.cpu().numpy().astype(np.int64))
            counts.append(len(scores[-1]))
    return (np.concatenate(corners), np.concatenate(scores), np.concatenate(classes),
            np.asarray(counts, dtype=np.int64), np.asarray(tiles.offsets, dtype=np.int64))


def make_slicer(model, args, sv):
    def callback(images):
        results = model.predict(list(images), imgsz=args.slice_imgsz, conf=args.conf, max_det=args.max_det,
                                verbose=False)
        return [sv.Detections.from_ultralytics(r) for r in results]

    return sv.InferenceSlicer(
        callback=callback, slice_wh=(args.tile, args.tile), overlap_wh=(int(0.2 * args.tile),) * 2,
        overlap_filter=sv.OverlapFilter.NONE, thread_workers=1, batch_size=args.batch,
    )


def e2e_cases(args, report):
    import cv2
    import ensemble_boxes as eb
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO(args.model)
    counts = json.loads((Path(args.work) / "val_counts.json").read_text())
    top = sorted(counts, key=lambda k: -counts[k]["raw_boxes"])[: args.top]
    report["val_images"] = len(counts)
    report["val_ranking_top"] = {k: counts[k] for k in top}
    slicer = make_slicer(model, args, sv)
    kw = {"iou_thr": 0.55, "skip_box_thr": 0.1}

    for name in top:
        image = cv2.imread(str(Path(args.dota_val) / f"{name}.jpg"))
        rotated, quads, scores, labels = tta_lists(model, image, args)
        tta_boxes = int(sum(len(x) for x in scores))
        row = {"level": "end-to-end", "image": name, "shape_hw": list(image.shape[:2]), "tta_boxes": tta_boxes,
               "agreement": {}, "variants": {}}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check("tta_rotated", eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw),
                  fpp_eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw), row["agreement"])
            check("tta_quadrangle", eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw),
                  fpp_eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw), row["agreement"])

            def infer_then(fn, which):
                def run():
                    lists = tta_lists(model, image, args)
                    return fn(lists[which], lists[2], lists[3], **kw)

                return run

            variants = {
                "tta_infer": lambda: tta_lists(model, image, args),
                "tta_ref_rotated": infer_then(eb.weighted_boxes_fusion_rotated, 0),
                "tta_fpp_rotated": infer_then(fpp_eb.weighted_boxes_fusion_rotated, 0),
                "tta_ref_quadrangle": infer_then(eb.weighted_boxes_fusion_quadrangle, 1),
                "tta_fpp_quadrangle": infer_then(fpp_eb.weighted_boxes_fusion_quadrangle, 1),
            }
            samples = interleaved(variants, 1, args.e2e_repeats, sync_names=tuple(variants), sync=cuda_sync)
            row["variants"].update({k: summarize(v) for k, v in samples.items()})
            post = {
                "tta_post_ref_rotated": lambda: eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw),
                "tta_post_fpp_rotated": lambda: fpp_eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw),
                "tta_post_ref_quadrangle": lambda: eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw),
                "tta_post_fpp_quadrangle": lambda: fpp_eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw),
            }
            samples = interleaved(post, 1, max(3, args.e2e_repeats // 2))
            row["variants"].update({k: summarize(v) for k, v in samples.items()})

        plain = slicer(image)
        row["slicer_boxes"] = len(plain)
        raw = tiles_arrays(model, image, args)
        merged = merge_raw(raw, method="soft_nms", semantics="supervision")
        expected = plain.with_soft_nms()
        row["agreement"]["slicer_soft"] = {"equal": bool(np.array_equal(expected.confidence,
                                                                          fsv.with_soft_nms(plain).confidence))}
        row["agreement"]["tiles_soft"] = {"equal": bool(np.array_equal(merged.scores, expected.confidence))}
        if not all(a["equal"] for a in row["agreement"].values()):
            raise RuntimeError(f"{name}: disagreement {row['agreement']}")
        variants = {
            "slicer_none": lambda: slicer(image),
            "slicer_sv_soft": lambda: slicer(image).with_soft_nms(),
            "slicer_fpp_soft": lambda: fsv.with_soft_nms(slicer(image)),
            "fpp_tiles_soft": lambda: merge_raw(tiles_arrays(model, image, args), method="soft_nms",
                                                semantics="supervision"),
        }
        samples = interleaved(variants, 1, args.e2e_repeats, sync_names=tuple(variants), sync=cuda_sync)
        row["variants"].update({k: summarize(v) for k, v in samples.items()})
        report["results"].append(row)
        med = {k: round(v["median_ms"], 1) for k, v in row["variants"].items()}
        print(f"{name} tta_boxes {tta_boxes} slicer_boxes {len(plain)} {med}", flush=True)
        write_report(report, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 10000])
    ap.add_argument("--soft-sizes", type=int, nargs="+", default=[500, 1000, 3000])
    ap.add_argument("--repeats", type=int, default=11)
    ap.add_argument("--e2e-repeats", type=int, default=7)
    ap.add_argument("--dota-val", default=str(Path.home() / "datasets/DOTAv1/images/val"))
    ap.add_argument("--model", default=str(Path.home() / "datasets/models/yolo26n-obb.pt"))
    ap.add_argument("--work", default=str(Path.home() / "datasets/work_v0.3"))
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--imgsz", type=int, default=1280, help="inference size of the TTA passes")
    ap.add_argument("--slice-imgsz", type=int, default=640)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--max-det", type=int, default=3000, help="Ultralytics keeps 300 boxes per call by default")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--out", default="benchmarks/results/v0.5/v0_5.json")
    args = ap.parse_args()

    report = start_report({k: v for k, v in vars(args).items() if k not in ("dota_val", "work", "model")}
                          | {"model": Path(args.model).name, "dataset": "synthetic; densest DOTA-v1.0 val images"})
    if not args.skip_synthetic:
        wbf_cases(args, report)
        soft_cases(args, report)
    if not args.skip_e2e:
        e2e_cases(args, report)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
