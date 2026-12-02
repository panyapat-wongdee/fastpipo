"""v0.3 OBB benchmarks: FastPiPo vs supervision 0.32.3 on DOTA-domain oriented boxes, three levels.

Model: Ultralytics ``yolo26n-obb`` (DOTA-trained; weights are not committed). Tiles from
``fpp.tile_grid(..., 512, overlap_px=102, semantics="supervision")``, imgsz 640, conf 0.1, batch 8, GPU.
Raw per-tile boxes are shifted to image coordinates as ``InferenceSlicer`` does (float32 corners plus
int64 offsets give float64), threshold 0.5, IoU, class-aware.

Inputs: the DOTA8 images and their mosaics, and the ``--top`` densest images of the DOTA-v1.0
validation split (the model was trained on the train split). The validation pass over every image
caches raw boxes in ``--work`` (outside the repository).

Levels, each timed interleaved (median and p95, ms):

1. kernel: ``fpp.nms`` / ``fpp.greedy_nmm`` core call (groups only) against supervision's
   ``oriented_box_non_max_suppression`` / ``oriented_box_non_max_merge``. ``fpp_merge_groups`` is the NumPy
   corner merge alone (the part of ``greedy_nmm`` that is not in the core).
2. full postprocess: ``fastpipo.supervision.with_nms`` / ``with_nmm`` against ``Detections.with_nms`` / ``with_nmm``.
3. end to end: ``InferenceSlicer(overlap_filter=NONE)`` plus the adapter against ``InferenceSlicer`` with its own
   filter, same callback. ``e2e_none`` is the slicer with no filter (inference plus concatenation).

Before timing, outputs are compared. supervision orders equal scores with an unstable sort, so a difference
is reported with the number of tied pairs instead of aborting, and aborts only when there are no ties.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
import fastpipo.supervision as fsv  # noqa: E402
from bench_common import cuda_sync, interleaved, start_report, summarize, write_report  # noqa: E402
from fastpipo import _core, _obb  # noqa: E402
from fastpipo._api import _METHODS  # noqa: E402
from fastpipo._result import Groups, MergeResult  # noqa: E402
from obb_step0 import build_inputs, load_images  # noqa: E402

THRESHOLD = 0.5


def capture(model, image, args):
    """Raw (unshifted) per-tile oriented boxes of ``image``: corners f32, scores f32, classes, counts, offsets."""
    tiles = fpp.tile_grid(image.shape[:2], args.tile, overlap_px=int(0.2 * args.tile), semantics="supervision")
    crops = fpp.crop_tiles(image, tiles)
    corners, scores, classes, counts = [], [], [], []
    for start in range(0, len(crops), args.batch):
        res = model.predict(crops[start : start + args.batch], imgsz=args.imgsz, conf=args.conf, verbose=False)
        for r in res:
            corners.append(r.obb.xyxyxyxy.cpu().numpy().astype(np.float32).reshape(-1, 4, 2))
            scores.append(r.obb.conf.cpu().numpy().astype(np.float32))
            classes.append(r.obb.cls.cpu().numpy().astype(np.int64))
            counts.append(len(scores[-1]))
    return {
        "corners": np.concatenate(corners),
        "scores": np.concatenate(scores),
        "classes": np.concatenate(classes),
        "counts": np.asarray(counts, dtype=np.int64),
        "offsets": np.asarray(tiles.offsets, dtype=np.int64),
    }


def val_ranking(model, folder, work, args):
    """(name, raw boxes) of every val image, cached in ``work``; returns the list sorted by raw box count."""
    import cv2

    raw_dir = Path(work) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    counts_file = Path(work) / "val_counts.json"
    if counts_file.exists():
        return json.loads(counts_file.read_text())
    counts = {}
    files = sorted(Path(folder).glob("*.jpg"))
    for i, f in enumerate(files):
        image = cv2.imread(str(f))
        raw = capture(model, image, args)
        np.savez(raw_dir / f"{f.stem}.npz", **raw)
        counts[f.stem] = {"raw_boxes": int(len(raw["scores"])), "shape_hw": list(image.shape[:2]),
                          "tiles": int(len(raw["counts"]))}
        if i % 50 == 0:
            print(f"capture {i}/{len(files)} {f.stem} {counts[f.stem]}", flush=True)
    counts_file.write_text(json.dumps(counts, indent=1))
    return counts


def shifted_detections(raw):
    """Detections as InferenceSlicer hands them to the overlap filter (float64 after the int64 shift)."""
    import supervision as sv

    row_off = np.repeat(raw["offsets"], raw["counts"], axis=0)
    corners = raw["corners"] + row_off[:, np.newaxis, :]
    env = _obb.corner_envelope(corners)
    det = sv.Detections(xyxy=env, confidence=raw["scores"], class_id=raw["classes"],
                        data={"xyxyxyxy": corners})
    return det


def tied_pairs(det):
    key = np.stack([det.confidence.astype(np.float64), det.class_id.astype(np.float64)], axis=1)
    _, counts = np.unique(key, axis=0, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


def same_detections(a, b):
    return bool(
        len(a) == len(b)
        and a.xyxy.dtype == b.xyxy.dtype
        and np.array_equal(a.xyxy, b.xyxy)
        and np.array_equal(a.data["xyxyxyxy"], b.data["xyxyxyxy"])
        and np.array_equal(a.confidence, b.confidence)
        and np.array_equal(a.class_id, b.class_id)
    )


def check(name, ref, got, merged_input, checks):
    ok = same_detections(ref, got)
    ties = tied_pairs(merged_input)
    checks[name] = {"equal": ok, "boxes_ref": len(ref), "boxes_fpp": len(got), "tied_pairs_in_input": ties}
    if not ok and ties == 0:
        raise RuntimeError(f"{name}: fastpipo differs from supervision without ties: {checks[name]}")


def core_result(det, method):
    """The core call and its result as ``fpp.greedy_nmm`` builds it (before the NumPy merge)."""
    corners = det.data["xyxyxyxy"]
    scores = det.confidence.astype(corners.dtype)
    ob, os_, oc, keep, indptr, indices, merged = _core.run_obb_f64(
        _METHODS[method], 1, corners, scores, det.class_id, 0, THRESHOLD, False, 0
    )
    return MergeResult(boxes=ob, scores=os_, class_ids=oc, keep=keep,
                       groups=Groups(indptr=indptr, indices=indices, merged=merged.view(np.bool_)))


def make_slicers(model, args):
    import supervision as sv
    from supervision.detection.utils.iou_and_nms import OverlapMetric

    def callback(images):
        results = model.predict(list(images), imgsz=args.imgsz, conf=args.conf, verbose=False)
        return [sv.Detections.from_ultralytics(r) for r in results]

    def slicer(overlap_filter):
        return sv.InferenceSlicer(
            callback=callback, slice_wh=(args.tile, args.tile), overlap_wh=(int(0.2 * args.tile),) * 2,
            overlap_filter=overlap_filter, iou_threshold=THRESHOLD, overlap_metric=OverlapMetric.IOU,
            thread_workers=1, batch_size=args.batch,
        )

    return {name: slicer(getattr(sv.OverlapFilter, f)) for name, f in
            (("none", "NONE"), ("nms", "NON_MAX_SUPPRESSION"), ("nmm", "NON_MAX_MERGE"))}


def bench_input(name, image, raw, slicers, args):
    from supervision.detection.utils.iou_and_nms import (
        OverlapMetric,
        oriented_box_non_max_merge,
        oriented_box_non_max_suppression,
    )

    IOU = OverlapMetric.IOU
    det = shifted_detections(raw)
    n = len(det)
    corners, env = det.data["xyxyxyxy"], det.xyxy
    scores64 = det.confidence.astype(np.float64)
    preds = np.column_stack([env, det.confidence, det.class_id]).astype(np.float64)
    nmm_core = core_result(det, "greedy_nmm")
    checks = {}

    # Level 2 agreement (the golden tests cover this exhaustively; this is a guard on real boxes).
    check("with_nms", det.with_nms(threshold=THRESHOLD, overlap_metric=IOU),
          fsv.with_nms(det, THRESHOLD, False, "IOU"), det, checks)
    check("with_nmm", det.with_nmm(threshold=THRESHOLD, overlap_metric=IOU),
          fsv.with_nmm(det, THRESHOLD, False, "IOU"), det, checks)

    variants = {
        "kernel_sv_nms": lambda: oriented_box_non_max_suppression(preds, corners, THRESHOLD, IOU),
        "kernel_fpp_nms": lambda: _core.run_obb_f64(0, 1, corners, scores64, det.class_id, 0, THRESHOLD, False, 0),
        "kernel_sv_nmm": lambda: oriented_box_non_max_merge(preds, corners, THRESHOLD, IOU),
        "kernel_fpp_nmm": lambda: _core.run_obb_f64(1, 1, corners, scores64, det.class_id, 0, THRESHOLD, False, 0),
        "fpp_merge_groups": lambda: _obb.merge_groups(corners, env, scores64, nmm_core),
        "post_sv_nms": lambda: det.with_nms(threshold=THRESHOLD, overlap_metric=IOU),
        "post_fpp_nms": lambda: fsv.with_nms(det, THRESHOLD, False, "IOU"),
        "post_sv_nmm": lambda: det.with_nmm(threshold=THRESHOLD, overlap_metric=IOU),
        "post_fpp_nmm": lambda: fsv.with_nmm(det, THRESHOLD, False, "IOU"),
    }
    samples = interleaved(variants, 2, args.repeats)
    row = {"image": name, "shape_hw": list(image.shape[:2]), "tiles": int(len(raw["counts"])), "raw_boxes": n,
           "kept_nms": int(len(fsv.with_nms(det, THRESHOLD, False, "IOU"))),
           "kept_nmm": int(len(fsv.with_nmm(det, THRESHOLD, False, "IOU"))),
           "tied_pairs": tied_pairs(det), "agreement": checks,
           "variants": {k: summarize(v) for k, v in samples.items()}}

    if not args.skip_e2e:
        plain_out = slicers["none"](image)
        for fname, fn in (("nms", fsv.with_nms), ("nmm", fsv.with_nmm)):
            check(f"e2e_{fname}", slicers[fname](image), fn(plain_out, THRESHOLD, False, "IOU"), plain_out, checks)
        e2e = {
            "e2e_none": lambda: slicers["none"](image),
            "e2e_sv_nms": lambda: slicers["nms"](image),
            "e2e_fpp_nms": lambda: fsv.with_nms(slicers["none"](image), THRESHOLD, False, "IOU"),
            "e2e_sv_nmm": lambda: slicers["nmm"](image),
            "e2e_fpp_nmm": lambda: fsv.with_nmm(slicers["none"](image), THRESHOLD, False, "IOU"),
        }
        samples = interleaved(e2e, 1, args.e2e_repeats, sync_names=tuple(e2e), sync=cuda_sync)
        row["variants"].update({k: summarize(v) for k, v in samples.items()})
        row["agreement"] = checks
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "datasets/dota8"))
    ap.add_argument("--dota-val", default=str(Path.home() / "datasets/DOTAv1/images/val"))
    ap.add_argument("--work", default=str(Path.home() / "datasets/work_v0.3"))
    ap.add_argument("--model", default=str(Path.home() / "datasets/models/yolo26n-obb.pt"))
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--e2e-repeats", type=int, default=5)
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--out", default="benchmarks/results/v0.3/obb.json")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.model)
    slicers = make_slicers(model, args)
    report = start_report({k: v for k, v in vars(args).items() if k not in ("data", "dota_val", "work", "model")}
                          | {"model": Path(args.model).name, "threshold": THRESHOLD, "metric": "iou",
                             "dataset": "DOTA8 and mosaics; densest DOTA-v1.0 val images"})

    inputs = []
    for name, image in build_inputs(load_images(args.data)):
        capture(model, image, args)  # warm-up
        inputs.append((name, image, capture(model, image, args)))

    counts = val_ranking(model, args.dota_val, args.work, args)
    report["val_ranking_top"] = dict(sorted(counts.items(), key=lambda kv: -kv[1]["raw_boxes"])[: args.top])
    report["val_images"] = len(counts)
    for name in report["val_ranking_top"]:
        raw = dict(np.load(Path(args.work) / "raw" / f"{name}.npz"))
        inputs.append((f"val_{name}", cv2.imread(str(Path(args.dota_val) / f"{name}.jpg")), raw))

    for name, image, raw in inputs:
        row = bench_input(name, image, raw, slicers, args)
        report["results"].append(row)
        med = {k: v["median_ms"] for k, v in row["variants"].items()}
        print(f"{name:28s} boxes {row['raw_boxes']:5d} | " + " ".join(f"{k} {v:.1f}" for k, v in med.items()),
              flush=True)
        write_report(report, args.out)  # keep partial results if a later image fails
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
