"""Rotated and quadrangle weighted box fusion and oriented soft-NMS (ported from ``bench_v0_5.py``).

References: ensemble-boxes 1.0.11 (``weighted_boxes_fusion_rotated`` / ``_quadrangle``, pure Python) and supervision 0.32.3
(``oriented_box_soft_non_max_suppression``). Every FastPiPo result is compared with the reference before it is timed (bit for
bit; tied scores are compared as sets of rows). About half of the remaining FastPiPo time of the fusion functions is NumPy
calls that must stay in NumPy for exactness (``breakdown`` in each case). End to end, with ``yolo26n-obb`` on the densest
DOTA-v1.0 validation images: three-pass TTA fused as rotated boxes and as quadrangles, and ``InferenceSlicer(NONE)`` plus
oriented soft-NMS.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np

from benchmarks.harness import compare, dota, synthetic
from benchmarks.harness.registry import Case, Context, benchmark
from benchmarks.harness.timing import guarded_warmup

_SYNTH = {"sizes": (1000, 3000, 10000), "soft_sizes": (500, 1000, 3000), "repeats": 11, "warmup": 1}
_QUICK = {"sizes": (1000, 3000), "soft_sizes": (500, 1000), "repeats": 5}
_SMOKE = {"sizes": (150,), "soft_sizes": (100,)}
E2E_NEEDS = ("gpu", "dota-captures", "dota-v1", "yolo26n-obb")
_E2E = {"imgsz": 1280, "slice_imgsz": 640, "tile": 512, "batch": 8, "conf": 0.1, "max_det": 3000, "top": 6,
        "warmup": 1, "repeats": 7}


def _skipped(name, config, why):
    return Case(name, config, {}, check=lambda: f"skipped:{why}")


def breakdown(function, lists, kwargs):
    """Time split of one FastPiPo call: the NumPy calls between the C++ steps against the rest."""
    from fastpipo import _oriented_fusion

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


# ------------------------------------------------------------------ rotated and quadrangle WBF


@benchmark(
    name="fusion.oriented.postprocess.wbf", level="postprocess", suites=("quick",), params=_SYNTH, quick_params=_QUICK,
    smoke_params=_SMOKE,
    notes=("fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated / _quadrangle against ensemble-boxes 1.0.11 on synthetic "
           "3-model lists, bit for bit: rotated 9x to 36x and quadrangle 20x to 64x at 1,000 to 10,000 boxes. `breakdown` "
           "splits the FastPiPo time into the NumPy calls that must stay in NumPy for exactness and the rest."),
)
def wbf(ctx: Context):
    import ensemble_boxes as eb

    from fastpipo import ensemble_boxes as fpp_eb

    for kind, make, ref_fn, fpp_fn in (
        ("rotated", synthetic.ensemble_rotated_lists, eb.weighted_boxes_fusion_rotated,
         fpp_eb.weighted_boxes_fusion_rotated),
        ("quadrangle", synthetic.ensemble_quad_lists, eb.weighted_boxes_fusion_quadrangle,
         fpp_eb.weighted_boxes_fusion_quadrangle),
    ):
        for total in ctx.params["sizes"]:
            lists = make(max(total // 3, 1), 3, seed=11)
            kwargs = {"iou_thr": 0.55}
            name, config = f"{kind}/{3 * (total // 3)}", {"function": kind, "boxes": 3 * (total // 3)}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ok, seconds, why = guarded_warmup(lambda: ref_fn(*lists, **kwargs), limit_s=compare.LIMIT_S)
            if not ok:
                yield _skipped(name, config, why)
                continue

            def run(fn, lists=lists, kwargs=kwargs):
                def call():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        return fn(*lists, **kwargs)
                return call

            case = Case(name, config, {"post_ref": run(ref_fn), "post_fpp": run(fpp_fn)},
                        check=lambda run=run, ref_fn=ref_fn, fpp_fn=fpp_fn, kind=kind: compare.must_equal(
                            kind, run(ref_fn)(), run(fpp_fn)()),
                        extra=lambda fpp_fn=fpp_fn, lists=lists, kwargs=kwargs: {"breakdown": breakdown(fpp_fn, lists, kwargs)})
            case.repeats, case.warmup = compare.repeats_for(seconds, ctx.params["repeats"]), 1
            yield case


# ------------------------------------------------------------------ oriented soft-NMS


def synthetic_detections(n):
    import supervision as sv

    from fastpipo import _obb

    corners, scores, classes = synthetic.obb_clustered(n, seed=3)
    levels = np.round(np.linspace(0.05, 0.999, n) * 65536.0) / 65536.0
    scores = levels[np.random.default_rng(4).permutation(n)].astype(np.float32)
    corners = corners.astype(np.float32)
    return sv.Detections(xyxy=_obb.corner_envelope(corners), confidence=scores, class_id=classes,
                         data={"xyxyxyxy": corners})


def _soft_cases(ctx: Context, level: str):
    from supervision.detection.overlap.iou import OverlapMetric, oriented_box_iou_batch
    from supervision.detection.overlap.nms import _soft_nms_decay_from_iou_matrix

    import fastpipo.supervision as fsv
    from fastpipo import _core

    for n in ctx.params["soft_sizes"]:
        det = synthetic_detections(n)
        corners = det.data["xyxyxyxy"]
        ok, seconds, why = guarded_warmup(lambda: det.with_soft_nms(), limit_s=compare.LIMIT_S)
        if not ok:
            yield _skipped(str(n), {"boxes": n}, why)
            continue
        order = np.flip(np.argsort(det.confidence))
        sorted_corners, sorted_scores = corners[order], det.confidence[order].astype(np.float64)
        categories = det.class_id[order].astype(np.float64)
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n, dtype=np.int64)
        classes = det.class_id.astype(np.int64)

        def kernel_ref():
            ious = oriented_box_iou_batch(sorted_corners, sorted_corners, OverlapMetric.IOU)
            return _soft_nms_decay_from_iou_matrix(ious, categories, sorted_scores, 0.5)

        scores64 = np.ascontiguousarray(det.confidence, dtype=np.float64)

        def kernel_fpp():
            # supervision 0.33's rule: oriented pair search, then the re-selecting loop (exp stays in NumPy)
            i, j, value = _core.sv_obb_pairs_f32(corners, classes, 0, rank)
            factor = np.exp(-(value**2) / 0.5)
            return _core.sv_reselect_f64(scores64, rank, i, j, np.ascontiguousarray(factor, dtype=np.float64))

        def check():
            if not np.array_equal(det.with_soft_nms().confidence, fsv.with_soft_nms(det).confidence):
                raise AssertionError("with_soft_nms differs from supervision")
            return "equal"

        variants = ({"kernel_ref": kernel_ref, "kernel_fpp": kernel_fpp} if level == "kernel"
                    else {"post_ref": lambda: det.with_soft_nms(), "post_fpp": lambda: fsv.with_soft_nms(det)})
        case = Case(str(n), {"boxes": n}, variants, check=check)
        case.repeats, case.warmup = compare.repeats_for(seconds, ctx.params["repeats"]), 1
        yield case


@benchmark(
    name="fusion.oriented.kernel.soft_nms", level="kernel", suites=("quick",), params=_SYNTH, quick_params=_QUICK,
    smoke_params=_SMOKE,
    notes="The oriented soft-NMS core (pair search plus decay sum) against supervision's oriented IoU matrix plus decay.",
)
def soft_nms_kernel(ctx: Context):
    return _soft_cases(ctx, "kernel")


@benchmark(
    name="fusion.oriented.postprocess.soft_nms", level="postprocess", suites=("quick",), params=_SYNTH,
    quick_params=_QUICK, smoke_params=_SMOKE,
    notes=("fastpipo.supervision.with_soft_nms on oriented detections against Detections.with_soft_nms: 310x to 690x at 500 "
           "to 3,000 boxes (supervision builds an N x N matrix and loops over pairs in Python)."),
)
def soft_nms_post(ctx: Context):
    return _soft_cases(ctx, "post")


# ------------------------------------------------------------------ end to end


def _tta_lists(model, image, p):
    """Rotated lists (``cx, cy, w, h`` normalized by ``max(width, height)``, angle in degrees), quadrangle lists
    (x by width, y by height), scores and labels of the original, a horizontal flip and a 1.25x resize."""
    import cv2

    h, w = image.shape[:2]
    passes = [(image, False), (np.ascontiguousarray(image[:, ::-1]), True),
              (cv2.resize(image, (int(w * 1.25), int(h * 1.25))), False)]
    rotated, quads, scores, labels = [], [], [], []
    for im, flipped in passes:
        ph, pw = im.shape[:2]
        r = model.predict(im, imgsz=p["imgsz"], conf=p["conf"], max_det=p["max_det"], verbose=False)[0]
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


def _tiles_arrays(model, image, p):
    import fastpipo as fpp

    tiles = fpp.tile_grid(image.shape[:2], p["tile"], overlap_px=int(0.2 * p["tile"]), semantics="supervision")
    crops = fpp.crop_tiles(image, tiles)
    corners, scores, classes, counts = [], [], [], []
    for start in range(0, len(crops), p["batch"]):
        for r in model.predict(crops[start : start + p["batch"]], imgsz=p["slice_imgsz"], conf=p["conf"],
                               max_det=p["max_det"], verbose=False):
            corners.append(r.obb.xyxyxyxy.cpu().numpy().astype(np.float32).reshape(-1, 4, 2))
            scores.append(r.obb.conf.cpu().numpy().astype(np.float32))
            classes.append(r.obb.cls.cpu().numpy().astype(np.int64))
            counts.append(len(scores[-1]))
    return (np.concatenate(corners), np.concatenate(scores), np.concatenate(classes),
            np.asarray(counts, dtype=np.int64), np.asarray(tiles.offsets, dtype=np.int64))


def _top(ctx: Context):
    counts = json.loads((Path(ctx.data("dota-captures")) / "val_counts.json").read_text())
    return sorted(counts, key=lambda k: -counts[k]["raw_boxes"])[: ctx.params["top"]]


def _model(ctx):
    from ultralytics import YOLO

    return YOLO(str(next(Path(ctx.data("yolo26n-obb")).glob("*.pt"))))


@benchmark(
    name="fusion.oriented.e2e.tta", level="end_to_end", needs=E2E_NEEDS, params=_E2E, smoke_params={"top": 1},
    notes=("Three-pass test-time augmentation with yolo26n-obb on the densest DOTA-v1.0 validation images, fused as rotated "
           "boxes and as quadrangles with the drop-in against ensemble-boxes: 1.9x to 4.2x (rotated) and 3.0x to 10.5x "
           "(quadrangle) where the image has thousands of boxes; about 1.0x to 1.1x where whole-image inference finds few "
           "(276 boxes on one large image). Inference is the floor; tta_post_* rows are the fusion alone."),
)
def e2e_tta(ctx: Context):
    import cv2
    import ensemble_boxes as eb

    from fastpipo import ensemble_boxes as fpp_eb

    p = ctx.params
    model = _model(ctx)
    val = dota.val_dir(ctx.data("dota-v1"))
    kw = {"iou_thr": 0.55, "skip_box_thr": 0.1}
    for name in _top(ctx):
        image = cv2.imread(str(val / f"{name}.jpg"))
        rotated, quads, scores, labels = _tta_lists(model, image, p)
        n = int(sum(len(x) for x in scores))

        def infer_then(fn, which):
            def run():
                lists = _tta_lists(model, image, p)
                return fn(lists[which], lists[2], lists[3], **kw)
            return run

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            def check():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    compare.must_equal("tta_rotated", eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw),
                                       fpp_eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw))
                    return compare.must_equal("tta_quadrangle",
                                              eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw),
                                              fpp_eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw))

            variants = {
                "tta_infer": lambda: _tta_lists(model, image, p),
                "tta_ref_rotated": infer_then(eb.weighted_boxes_fusion_rotated, 0),
                "tta_fpp_rotated": infer_then(fpp_eb.weighted_boxes_fusion_rotated, 0),
                "tta_ref_quadrangle": infer_then(eb.weighted_boxes_fusion_quadrangle, 1),
                "tta_fpp_quadrangle": infer_then(fpp_eb.weighted_boxes_fusion_quadrangle, 1),
            }
        yield Case(name, {"image": name, "tta_boxes": n, "shape_hw": list(image.shape[:2])}, variants, check=check,
                   sync_names=tuple(variants),
                   pairs={"tta_fpp_rotated": "tta_ref_rotated", "tta_fpp_quadrangle": "tta_ref_quadrangle"})
        post = {
            "tta_post_ref_rotated": lambda: eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw),
            "tta_post_fpp_rotated": lambda: fpp_eb.weighted_boxes_fusion_rotated(rotated, scores, labels, **kw),
            "tta_post_ref_quadrangle": lambda: eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw),
            "tta_post_fpp_quadrangle": lambda: fpp_eb.weighted_boxes_fusion_quadrangle(quads, scores, labels, **kw),
        }
        yield Case(f"{name}:fusion_only", {"image": name, "tta_boxes": n}, post, check=lambda: "unchecked",
                   repeats=max(1, p["repeats"] // 2),
                   pairs={"tta_post_fpp_rotated": "tta_post_ref_rotated",
                          "tta_post_fpp_quadrangle": "tta_post_ref_quadrangle"})


@benchmark(
    name="fusion.oriented.e2e.slicer", level="end_to_end", needs=E2E_NEEDS, params=_E2E, smoke_params={"top": 1},
    notes=("InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's oriented soft-NMS on the densest "
           "DOTA validation images; slicer_none is the slicer alone and fpp_tiles_soft is the array-native path "
           "(merge_tiles(method='soft_nms'), no Detections). 1.5x to 36x; 1.5x to 2x where the slicer's own inference "
           "takes 0.9 to 1.6 s."),
)
def e2e_slicer(ctx: Context):
    import cv2
    import supervision as sv

    import fastpipo as fpp
    import fastpipo.supervision as fsv

    p = ctx.params
    model = _model(ctx)
    val = dota.val_dir(ctx.data("dota-v1"))

    def callback(images):
        results = model.predict(list(images), imgsz=p["slice_imgsz"], conf=p["conf"], max_det=p["max_det"], verbose=False)
        return [sv.Detections.from_ultralytics(r) for r in results]

    slicer = sv.InferenceSlicer(callback=callback, slice_wh=(p["tile"], p["tile"]),
                                overlap_wh=(int(0.2 * p["tile"]),) * 2, overlap_filter=sv.OverlapFilter.NONE,
                                thread_workers=1, batch_size=p["batch"])

    def merge_raw(raw, **kw):
        corners, scores, classes, counts, offsets = raw
        return fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=offsets, **kw)

    for name in _top(ctx):
        image = cv2.imread(str(val / f"{name}.jpg"))

        def check():
            plain = slicer(image)
            expected = plain.with_soft_nms()
            if not np.array_equal(expected.confidence, fsv.with_soft_nms(plain).confidence):
                raise AssertionError(f"{name}: with_soft_nms differs from supervision")
            merged = merge_raw(_tiles_arrays(model, image, p), method="soft_nms", semantics="supervision")
            if not np.array_equal(merged.scores, expected.confidence):
                raise AssertionError(f"{name}: merge_tiles(method='soft_nms') differs from supervision")
            return "equal"

        variants = {
            "slicer_none": lambda: slicer(image),
            "slicer_sv_soft": lambda: slicer(image).with_soft_nms(),
            "slicer_fpp_soft": lambda: fsv.with_soft_nms(slicer(image)),
            "fpp_tiles_soft": lambda: merge_raw(_tiles_arrays(model, image, p), method="soft_nms", semantics="supervision"),
        }
        yield Case(name, {"image": name, "shape_hw": list(image.shape[:2])}, variants, check=check,
                   sync_names=tuple(variants),
                   pairs={"slicer_fpp_soft": "slicer_sv_soft", "fpp_tiles_soft": "slicer_sv_soft"})
