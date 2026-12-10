"""Oriented boxes against supervision 0.33: kernel, full postprocess and end to end.

Ported from ``bench_obb.py`` (v0.3). Model: Ultralytics ``yolo26n-obb`` (DOTA-trained, AGPL-3.0 weights downloaded at run
time). Tiles from ``fpp.tile_grid(..., 512, overlap_px=102, semantics="supervision")``, imgsz 640, conf 0.1, batch 8, GPU.
Raw per-tile boxes are shifted to image coordinates as ``InferenceSlicer`` does (float32 corners plus int64 offsets give
float64), threshold 0.5, IoU, class-aware. Inputs: the 8 DOTA8 images, two 2x2 mosaics and one 4x4 mosaic of them, and the
densest images of the DOTA-v1.0 validation split by raw box count (the model was trained on the train split, so
validation is not training data). The dense validation images favor FastPiPo by construction; the DOTA8 rows show the
sparse case. supervision orders equal scores with an unstable sort, so a difference is reported with the number of tied
pairs ("ambiguous") and fails only when there are no ties.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmarks.harness import dota
from benchmarks.harness.registry import Case, Context, benchmark

THRESHOLD = 0.5
NEEDS = ("gpu", "dota-captures")
E2E_NEEDS = ("gpu", "dota-captures", "dota8", "dota-v1", "yolo26n-obb")


# ------------------------------------------------------------------ detections and checks


def shifted_detections(raw):
    """Detections as InferenceSlicer hands them to the overlap filter (float64 after the int64 shift)."""
    import supervision as sv

    from fastpipo import _obb

    row_off = np.repeat(raw["offsets"], raw["counts"], axis=0)
    corners = raw["corners"] + row_off[:, np.newaxis, :]
    return sv.Detections(xyxy=_obb.corner_envelope(corners), confidence=raw["scores"], class_id=raw["classes"],
                         data={"xyxyxyxy": corners})


def tied_pairs(det):
    key = np.stack([det.confidence.astype(np.float64), det.class_id.astype(np.float64)], axis=1)
    _, counts = np.unique(key, axis=0, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


def same_detections(a, b):
    return bool(
        len(a) == len(b) and a.xyxy.dtype == b.xyxy.dtype and np.array_equal(a.xyxy, b.xyxy)
        and np.array_equal(a.data["xyxyxyxy"], b.data["xyxyxyxy"]) and np.array_equal(a.confidence, b.confidence)
        and np.array_equal(a.class_id, b.class_id)
    )


def _agreement(pairs, merged_input):
    """``"equal"`` when every FastPiPo output equals supervision's, ``ambiguous:<n>`` when they differ only where the
    input has n tied pairs, else an ``AssertionError``."""
    ties = tied_pairs(merged_input)
    differing = [name for name, (ref, got) in pairs.items() if not same_detections(ref, got)]
    if not differing:
        return "equal"
    if ties == 0:
        raise AssertionError(f"{', '.join(differing)}: fastpipo differs from supervision without ties")
    return f"ambiguous:{ties}"


def core_result(det, method):
    """The core call and its result as ``fpp.greedy_nmm`` builds it (before the NumPy merge)."""
    from fastpipo import _core
    from fastpipo._api import _METHODS
    from fastpipo._result import MergeResult, with_keeper

    corners = det.data["xyxyxyxy"]
    scores = det.confidence.astype(corners.dtype)
    ob, os_, oc, keep, indptr, indices, merged = _core.run_obb_f64(
        _METHODS[method], 1, corners, scores, det.class_id, 0, THRESHOLD, False, 0
    )
    return MergeResult(boxes=ob, scores=os_, class_ids=oc, keep=keep,
                       groups=with_keeper(keep, indptr, indices, merged.view(np.bool_)))


# ------------------------------------------------------------------ inputs


def _val_ranking(captures: Path):
    counts = json.loads((captures / "val_counts.json").read_text())
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]["raw_boxes"]))


def _inputs(ctx: Context, *, images: bool):
    """``(name, image or None, raw)`` for the DOTA8 inputs and the densest validation images."""
    captures = Path(ctx.data("dota-captures"))
    n_dota8 = ctx.params.get("dota8", 11)
    n_val = ctx.params.get("top", 6)
    cache = dict(dota.build_inputs(dota.dota8_images(ctx.data("dota8")))) if images else {}
    names = [p.stem for p in sorted((captures / "dota8").glob("*.npz"))]
    ordered = [n for n in (*(s for s, _ in dota.dota8_images(ctx.data("dota8"))), "mosaic2x2_0", "mosaic2x2_1",
                           "mosaic4x4") if n in names]
    for name in ordered[:n_dota8]:
        yield name, cache.get(name), dict(np.load(captures / "dota8" / f"{name}.npz"))
    if n_val:
        import cv2

        val = dota.val_dir(ctx.data("dota-v1")) if images else None
        for stem in list(_val_ranking(captures))[:n_val]:
            image = cv2.imread(str(val / f"{stem}.jpg")) if images else None
            yield f"val_{stem}", image, dict(np.load(captures / "val" / f"{stem}.npz"))


def _config(name, raw, det):
    return {"image": name, "tiles": int(len(raw["counts"])), "raw_boxes": len(det), "tied_pairs": tied_pairs(det)}


# ------------------------------------------------------------------ benchmarks

_PARAMS = {"warmup": 2, "repeats": 11}
_SMOKE = {"dota8": 1, "top": 0}


@benchmark(
    name="obb.kernel.dota", level="kernel", needs=NEEDS, params=_PARAMS, smoke_params=_SMOKE,
    notes=("The core call (groups only) against supervision's oriented_box_non_max_suppression / _merge, IoU 0.5, "
           "class-aware. fpp_merge_groups is the NumPy corner merge alone, the part of greedy_nmm that is not in the core "
           "(it must stay in NumPy to be bit-exact with supervision)."),
)
def kernel(ctx: Context):
    import fastpipo.supervision as fsv
    from fastpipo import _core, _obb
    from benchmarks.harness.references import sv_overlap_function
    from supervision import OverlapMetric

    oriented_box_non_max_merge = sv_overlap_function("oriented_box_non_max_merge")
    oriented_box_non_max_suppression = sv_overlap_function("oriented_box_non_max_suppression")

    iou = OverlapMetric.IOU
    for name, _, raw in _inputs(ctx, images=False):
        det = shifted_detections(raw)
        corners, env = det.data["xyxyxyxy"], det.xyxy
        scores64 = det.confidence.astype(np.float64)
        preds = np.column_stack([env, det.confidence, det.class_id]).astype(np.float64)
        nmm_core = core_result(det, "greedy_nmm")
        variants = {
            "kernel_sv_nms": lambda: oriented_box_non_max_suppression(preds, corners, THRESHOLD, iou),
            "kernel_fpp_nms": lambda: _core.run_obb_f64(0, 1, corners, scores64, det.class_id, 0, THRESHOLD, False, 0),
            "kernel_sv_nmm": lambda: oriented_box_non_max_merge(preds, corners, THRESHOLD, iou),
            "kernel_fpp_nmm": lambda: _core.run_obb_f64(1, 1, corners, scores64, det.class_id, 0, THRESHOLD, False, 0),
            "fpp_merge_groups": lambda: _obb.merge_groups(corners, env, scores64, nmm_core),
        }

        def check(det=det):
            return _agreement({"with_nms": (det.with_nms(threshold=THRESHOLD, overlap_metric=iou),
                                            fsv.with_nms(det, THRESHOLD, False, "IOU")),
                               "with_nmm": (det.with_nmm(threshold=THRESHOLD, overlap_metric=iou),
                                            fsv.with_nmm(det, THRESHOLD, False, "IOU"))}, det)

        yield Case(name, _config(name, raw, det), variants, check=check,
                   pairs={"kernel_fpp_nms": "kernel_sv_nms", "kernel_fpp_nmm": "kernel_sv_nmm"})


@benchmark(
    name="obb.postprocess.dota", level="postprocess", needs=NEEDS, params=_PARAMS, smoke_params=_SMOKE,
    notes=("fastpipo.supervision.with_nms / with_nmm against Detections.with_nms / with_nmm on oriented boxes (IoU 0.5). "
           "The corner merge of with_nmm runs in NumPy, so NMM gains less than NMS."),
)
def postprocess(ctx: Context):
    import fastpipo.supervision as fsv
    from supervision import OverlapMetric

    iou = OverlapMetric.IOU
    for name, _, raw in _inputs(ctx, images=False):
        det = shifted_detections(raw)
        variants = {
            "post_sv_nms": lambda: det.with_nms(threshold=THRESHOLD, overlap_metric=iou),
            "post_fpp_nms": lambda: fsv.with_nms(det, THRESHOLD, False, "IOU"),
            "post_sv_nmm": lambda: det.with_nmm(threshold=THRESHOLD, overlap_metric=iou),
            "post_fpp_nmm": lambda: fsv.with_nmm(det, THRESHOLD, False, "IOU"),
        }

        def check(det=det):
            return _agreement({"with_nms": (det.with_nms(threshold=THRESHOLD, overlap_metric=iou),
                                            fsv.with_nms(det, THRESHOLD, False, "IOU")),
                               "with_nmm": (det.with_nmm(threshold=THRESHOLD, overlap_metric=iou),
                                            fsv.with_nmm(det, THRESHOLD, False, "IOU"))}, det)

        yield Case(name, _config(name, raw, det), variants, check=check,
                   pairs={"post_fpp_nms": "post_sv_nms", "post_fpp_nmm": "post_sv_nmm"},
                   extra=lambda det=det: {"kept_nms": len(fsv.with_nms(det, THRESHOLD, False, "IOU")),
                                          "kept_nmm": len(fsv.with_nmm(det, THRESHOLD, False, "IOU"))})


@benchmark(
    name="obb.e2e.dota", level="end_to_end", needs=E2E_NEEDS, params={"warmup": 1, "repeats": 7},
    smoke_params=_SMOKE,
    notes=("InferenceSlicer(overlap_filter=NONE) plus the FastPiPo adapter against InferenceSlicer with its own filter, same "
           "callback; e2e_none is the slicer with no filter (inference plus concatenation). Dense validation images: NMS "
           "7.7x to 37.8x, NMM 4.7x to 11.2x. Images with hundreds of tiles (189 and 363) spend most of the time in "
           "inference: 1.5x to 2.0x. Sparse DOTA8 images: 1.0x to 1.3x. One small model, one threshold."),
)
def e2e(ctx: Context):
    import supervision as sv
    from supervision import OverlapMetric
    from ultralytics import YOLO

    import fastpipo.supervision as fsv

    weights = next(Path(ctx.data("yolo26n-obb")).glob("*.pt"))
    model = YOLO(str(weights))
    tile, imgsz, conf, batch = 512, 640, 0.1, 8

    def callback(images):
        return [sv.Detections.from_ultralytics(r)
                for r in model.predict(list(images), imgsz=imgsz, conf=conf, verbose=False)]

    def slicer(flt):
        return sv.InferenceSlicer(callback=callback, slice_wh=(tile, tile), overlap_wh=(int(0.2 * tile),) * 2,
                                  overlap_filter=getattr(sv.OverlapFilter, flt), iou_threshold=THRESHOLD,
                                  overlap_metric=OverlapMetric.IOU, thread_workers=1, batch_size=batch)

    slicers = {"none": slicer("NONE"), "nms": slicer("NON_MAX_SUPPRESSION"), "nmm": slicer("NON_MAX_MERGE")}
    for name, image, raw in _inputs(ctx, images=True):
        det = shifted_detections(raw)
        variants = {
            "e2e_none": lambda image=image: slicers["none"](image),
            "e2e_sv_nms": lambda image=image: slicers["nms"](image),
            "e2e_fpp_nms": lambda image=image: fsv.with_nms(slicers["none"](image), THRESHOLD, False, "IOU"),
            "e2e_sv_nmm": lambda image=image: slicers["nmm"](image),
            "e2e_fpp_nmm": lambda image=image: fsv.with_nmm(slicers["none"](image), THRESHOLD, False, "IOU"),
        }

        def check(image=image):
            plain = slicers["none"](image)
            return _agreement({"e2e_nms": (slicers["nms"](image), fsv.with_nms(plain, THRESHOLD, False, "IOU")),
                               "e2e_nmm": (slicers["nmm"](image), fsv.with_nmm(plain, THRESHOLD, False, "IOU"))}, plain)

        yield Case(name, _config(name, raw, det), variants, check=check, sync_names=tuple(variants),
                   pairs={"e2e_fpp_nms": "e2e_sv_nms", "e2e_fpp_nmm": "e2e_sv_nmm"})
