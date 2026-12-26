"""Soft-NMS, weighted box fusion and the ensemble-boxes drop-in on axis-aligned boxes (ported from ``bench_v0_4.py``).

References: ensemble-boxes 1.0.11 (numba warmed up with one untimed call) and supervision 0.34. Every FastPiPo result is
compared with the reference before it is timed (bit for bit; a result whose scores tie is compared as a set of rows,
because both references order ties with an unstable sort). A reference call that takes more than 60 s, or needs more memory
than is free, is skipped for that size (the case records why). End to end: three-pass test-time augmentation fused with the
drop-in, and ``InferenceSlicer(overlap_filter=NONE)`` followed by supervision's or FastPiPo's soft-NMS / WBF. The end-to-end
gain is small unless boxes are many; the post-processing gain is large because the references are slow Python.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

from benchmarks.harness import compare, synthetic
from benchmarks.harness.registry import Case, Context, benchmark
from benchmarks.harness.timing import guarded_warmup

IMAGE_WH = (4000.0, 3000.0)
DATASETS = ("ensemble_lists", "clustered")
_SYNTH = {"datasets": DATASETS, "sizes": (500, 1000, 2000, 5000, 20000), "repeats": 11, "warmup": 0}
_QUICK = {"datasets": DATASETS, "sizes": (500, 2000), "repeats": 7}
_SMOKE = {"datasets": ("ensemble_lists",), "sizes": (150,)}
E2E_NEEDS = ("gpu", "visdrone-det-val", "visdrone-yolo26n", "visdrone-val-ranking")


# ------------------------------------------------------------------ synthetic inputs


def ensemble_input(n):
    return synthetic.ensemble_lists(max(n // 3, 1), 3, seed=0)


def clustered_input(n):
    arr = synthetic.distinct_scores(synthetic.clustered(n, seed=1), seed=2)
    boxes = np.clip(arr[:, :4] / np.array(IMAGE_WH * 2, dtype=np.float32), 0.0, 1.0)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    arr, boxes = arr[keep], boxes[keep]
    parts = [np.arange(len(arr))[k::3] for k in range(3)]
    return ([boxes[p].astype(np.float64) for p in parts], [arr[p, 4].astype(np.float64) for p in parts],
            [arr[p, 5].astype(np.int64) for p in parts])


def _lists(dataset, n):
    return ensemble_input(n) if dataset == "ensemble_lists" else clustered_input(n)


def flat(lists):
    boxes, scores, labels = lists
    ids = np.repeat(np.arange(len(boxes)), [len(b) for b in boxes])
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(labels), ids


def _grid(ctx):
    for dataset in ctx.params["datasets"]:
        for n in ctx.params["sizes"]:
            yield dataset, n, _lists(dataset, n)


def _skipped(name, config, why):
    return Case(name, config, {}, check=lambda: f"skipped:{why}")


# ------------------------------------------------------------------ level 1: the cores


def kernels(lists):
    """The cores. ``kernel_*_eb_soft`` / ``_eb_nms`` / ``_sv_soft`` have a reference kernel (cpu_soft_nms_float,
    nms_float_fast, supervision's IoU matrix plus decay); the WBF and NMW kernels cannot be separated from the reference's
    Python, which is the postprocess number."""
    from ensemble_boxes.ensemble_boxes_nms import cpu_soft_nms_float, nms_float_fast
    from supervision import OverlapMetric, box_iou_batch
    from supervision.detection.overlap.nms import _soft_nms_decay_from_iou_matrix

    from fastpipo import _core
    from fastpipo._fusion import _F32_DIVISION
    from fastpipo._soft_nms import _eb_soft_arrays

    b, s, c, _ = flat(lists)
    codes = np.unique(c, return_inverse=True)[1].reshape(-1).astype(np.int64)
    uniq = np.unique(c)
    order = np.lexsort((np.arange(len(b)), b[:, 3], b[:, 2], b[:, 1], b[:, 0], -s, codes))
    w_eff, s_eff = np.ones(len(b)), np.ascontiguousarray(s)
    labels = [np.flatnonzero(c == u) for u in uniq]
    arr = np.hstack([b, s[:, None], codes[:, None]]).astype(np.float32)
    sort_index = np.flip(arr[:, 4].argsort())
    sorted_boxes, sorted_categories = arr[sort_index, :4], arr[sort_index, 5]
    rank = np.empty(len(arr), dtype=np.int64)
    rank[sort_index] = np.arange(len(arr))
    b32 = np.ascontiguousarray(arr[:, :4])
    b64, s64 = np.ascontiguousarray(b), np.ascontiguousarray(s)

    def sv_soft():
        ious = box_iou_batch(sorted_boxes, sorted_boxes, OverlapMetric.IOU)
        return _soft_nms_decay_from_iou_matrix(ious, sorted_categories, arr[sort_index, 4], 0.5)

    scores32 = np.ascontiguousarray(arr[:, 4])

    def fpp_sv_soft():
        # supervision's rule since 0.33: pair search, then the re-selecting loop (exp stays in NumPy)
        i, j, value = _core.sv_pairs_f32(b32, codes, 0)
        factor = np.exp(-(value**2) / 0.5)
        return _core.sv_reselect_f32(scores32, rank, i, j, np.ascontiguousarray(factor, dtype=np.float64))

    return {
        "kernel_ref_eb_soft": lambda: [cpu_soft_nms_float(b[i].copy(), s[i].copy(), Nt=0.5, sigma=0.5, thresh=0.001,
                                                          method=2) for i in labels],
        "kernel_fpp_eb_soft": lambda: _eb_soft_arrays(b64, s64, codes, "gaussian", 0.5, 0.5, 0.001),
        "kernel_ref_eb_nms": lambda: [nms_float_fast(b[i], s[i], thresh=0.5) for i in labels],
        "kernel_fpp_eb_nms": lambda: _core.eb_nms_f64(b64, s64, codes, 0.5),
        "kernel_sv_soft": sv_soft,
        "kernel_fpp_sv_soft": fpp_sv_soft,
        "kernel_fpp_wbf_eb": lambda: _core.eb_fuse(b64, s_eff, w_eff, codes, order, 0.55, 0, False, _F32_DIVISION),
        "kernel_fpp_nmw": lambda: _core.eb_fuse(b64, s_eff, w_eff, codes, order, 0.55, 1, False, _F32_DIVISION),
        "kernel_fpp_wbf_sv": lambda: _core.sv_wbf(b64, s64, codes, 0, 0.5),
    }


@benchmark(
    name="fusion.hbb.kernel.synthetic", level="kernel", suites=("quick",), params=_SYNTH, quick_params=_QUICK,
    smoke_params=_SMOKE,
    notes=("The cores of soft-NMS and NMS against the reference kernels (numba cpu_soft_nms_float, nms_float_fast, "
           "supervision's IoU matrix plus decay) on synthetic 3-model lists and clustered boxes. The WBF and NMW kernels "
           "have no separable reference kernel. Synthetic sets are not evidence about real data."
           " On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded "
           "reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause')."),
)
def kernel(ctx: Context):
    for dataset, n, lists in _grid(ctx):
        boxes = int(sum(len(x) for x in lists[0]))
        variants = kernels(lists)
        skipped = {}
        for name in ("kernel_ref_eb_soft", "kernel_ref_eb_nms"):
            ok, _, why = guarded_warmup(variants[name], limit_s=compare.LIMIT_S)
            if not ok:
                skipped[name] = why
                variants.pop(name)
                variants.pop(name.replace("ref", "fpp"), None)
        case = Case(f"{dataset}_{n}", {"dataset": dataset, "boxes": boxes}, variants, check=lambda: "unchecked",
                    extra=lambda skipped=skipped: {"skipped": skipped},
                    pairs={"kernel_fpp_eb_soft": "kernel_ref_eb_soft", "kernel_fpp_eb_nms": "kernel_ref_eb_nms",
                           "kernel_fpp_sv_soft": "kernel_sv_soft"})
        case.repeats = ctx.params["repeats"] if boxes <= 5000 else 3
        case.warmup = 1
        yield case


# ------------------------------------------------------------------ level 2: the drop-in and supervision's functions


def _timed_pair(name, config, ref_fn, got_fn, ctx, *, check, limit_note="reference"):
    """Run the reference once (untimed, checks the limit and gives its duration), compare, build the interleaved pair."""
    t0 = time.perf_counter()
    try:
        ref = ref_fn()
    except MemoryError:
        return _skipped(name, config, "MemoryError")
    seconds = time.perf_counter() - t0
    if seconds > compare.LIMIT_S:
        return _skipped(name, config, f"{limit_note} took {seconds:.0f} s (> {compare.LIMIT_S:.0f} s)")
    case = Case(name, config, {"post_ref": ref_fn, "post_fpp": got_fn}, check=lambda: check(ref, got_fn()))
    case.repeats = compare.repeats_for(seconds, ctx.params["repeats"])
    case.warmup = 0
    return case


@benchmark(
    name="fusion.hbb.postprocess.ensemble_boxes", level="postprocess", suites=("quick",), params=_SYNTH,
    quick_params=_QUICK, smoke_params=_SMOKE,
    notes=("fastpipo.ensemble_boxes (the drop-in, bit for bit) against ensemble-boxes 1.0.11 on synthetic 3-model lists and "
           "clustered boxes split across 3 models. NMW gains most because the "
           "reference is quadratic. NMS is included for completeness (powerboxes is the NMS baseline in the merge suite)."),
)
def postprocess_eb(ctx: Context):
    import ensemble_boxes as eb

    from fastpipo import ensemble_boxes as fpp_eb

    funcs = {
        "wbf": ("weighted_boxes_fusion", {"iou_thr": 0.55}),
        "nmw": ("non_maximum_weighted", {"iou_thr": 0.55}),
        "soft_nms": ("soft_nms", {"method": 2, "iou_thr": 0.5, "sigma": 0.5, "thresh": 0.001}),
        "nms": ("nms", {"iou_thr": 0.5}),
        "wbf_experimental": ("weighted_boxes_fusion_experimental", {"iou_thr": 0.55}),
    }
    for dataset, n, lists in _grid(ctx):
        boxes = int(sum(len(x) for x in lists[0]))
        b, s, lab = lists
        for label, (fname, kwargs) in funcs.items():
            if label == "wbf_experimental" and boxes > 5000:
                continue
            ref_fn, got_fn = getattr(eb, fname), getattr(fpp_eb, fname)

            def run_ref(ref_fn=ref_fn, kwargs=kwargs):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return ref_fn(b, s, lab, **kwargs)

            def run_got(got_fn=got_fn, kwargs=kwargs):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return got_fn(b, s, lab, **kwargs)

            yield _timed_pair(f"{label}/{dataset}_{n}", {"function": label, "dataset": dataset, "boxes": boxes},
                              run_ref, run_got, ctx, check=lambda ref, got, label=label: compare.must_equal(label, ref, got))


@benchmark(
    name="fusion.hbb.postprocess.supervision", level="postprocess", suites=("quick",), params=_SYNTH,
    quick_params={**_QUICK, "sizes": (500, 1000)}, smoke_params=_SMOKE,
    notes=("fastpipo.supervision's soft-NMS and weighted-box-fusion array functions and with_soft_nms against supervision "
           "0.34, bit for bit. supervision's soft-NMS builds an N x N matrix (many seconds at 20,000 boxes); the "
           "reference is skipped where it would need more memory than is free or take more than 60 s."
           " On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded "
           "reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause')."),
)
def postprocess_sv(ctx: Context):
    import supervision as sv
    from benchmarks.harness.references import sv_overlap_function

    box_soft_non_max_suppression = sv_overlap_function("box_soft_non_max_suppression")
    box_weighted_box_fusion = sv_overlap_function("box_weighted_box_fusion")

    import fastpipo.supervision as fsv

    for dataset, n, lists in _grid(ctx):
        boxes = int(sum(len(x) for x in lists[0]))
        if dataset == "clustered":
            arr = synthetic.distinct_scores(synthetic.clustered(n, seed=1), seed=2)
        else:
            bb, ss, ll, _ = flat(lists)
            arr = np.hstack([bb * np.array(IMAGE_WH * 2), ss[:, None], ll[:, None]]).astype(np.float32)
            arr[:, 4] = synthetic.distinct_scores(arr)[:, 4]
        det = sv.Detections(xyxy=arr[:, :4].copy(), confidence=arr[:, 4].copy(), class_id=arr[:, 5].astype(np.int64))
        for label, ref_fn, got_fn in (
            ("sv_soft_array", lambda: box_soft_non_max_suppression(arr), lambda: fsv.box_soft_non_max_suppression(arr)),
            ("sv_with_soft_nms", lambda: det.with_soft_nms(), lambda: fsv.with_soft_nms(det)),
            ("sv_wbf_array", lambda: box_weighted_box_fusion(arr, 0.5), lambda: fsv.box_weighted_box_fusion(arr, 0.5)),
        ):
            name, config = f"{label}/{dataset}_{n}", {"function": label, "dataset": dataset, "boxes": boxes}
            if "soft" in label and len(arr) ** 2 * 64 / 1e9 > compare.available_gb() * 0.6:
                yield _skipped(name, config, f"dense IoU matrix needs ~{len(arr) ** 2 * 64 / 1e9:.0f} GB")
                continue

            def check(ref, got):
                if isinstance(ref, np.ndarray):
                    ok = ref.dtype == got.dtype and np.array_equal(ref, got)
                else:
                    ok = compare.same((ref.xyxy, ref.confidence, ref.class_id), (got.xyxy, got.confidence, got.class_id))
                if not ok:
                    raise AssertionError(f"{label}: FastPiPo differs from supervision")
                return "equal"

            yield _timed_pair(name, config, ref_fn, got_fn, ctx, check=check)


def _fusion_detections(geometry, n):
    """`n` detections of one geometry in clusters, with three sources: what a three-model ensemble hands to WBF."""
    import supervision as sv

    rng = np.random.default_rng(3)
    if geometry == "oriented":
        corners, _, classes = synthetic.obb_clustered(n, seed=1)
        corners = corners.astype(np.float32)
        boxes, extra = np.concatenate([corners.min(1), corners.max(1)], 1), {"data": {"xyxyxyxy": corners}}
    elif geometry == "boxes":
        arr = synthetic.clustered(n, seed=1)
        boxes, classes, extra = arr[:, :4].astype(np.float32), arr[:, 5], {}
    else:
        side = 1024
        centers = rng.uniform(60, side - 60, (max(1, n // 6), 2))[rng.integers(0, max(1, n // 6), n)] + rng.normal(0, 4, (n, 2))
        radii, classes = rng.uniform(18, 26, (n, 2)), rng.integers(0, 3, n)
        yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
        masks = np.stack([((xx - x) / a) ** 2 + ((yy - y) / b) ** 2 <= 1 for (x, y), (a, b) in zip(centers, radii)])
        boxes = np.concatenate([centers - radii, centers + radii], 1).astype(np.float32)
        extra = {"mask": masks if geometry == "dense_masks" else sv.CompactMask.from_dense(masks, boxes, (side, side))}
    scores = ((rng.permutation(n) + 1) / (n + 1)).astype(np.float32)
    return (sv.Detections(xyxy=boxes, confidence=scores, class_id=classes.astype(np.int16), **extra),
            {"num_models": 3, "sources": rng.integers(0, 3, n), "source_weights": [1.0, 0.8, 0.6]})


@benchmark(
    name="fusion.with_fusion.synthetic", level="postprocess", suites=("quick",),
    params={"geometries": {"boxes": (1000, 5000), "oriented": (200, 1000), "dense_masks": (50, 200), "compact_masks": (50, 200)},
            "repeats": 7, "warmup": 0},
    quick_params={"geometries": {"boxes": (1000,), "oriented": (200,), "dense_masks": (50,), "compact_masks": (50,)}, "repeats": 5},
    smoke_params={"geometries": {"boxes": (100,), "oriented": (50,), "dense_masks": (10,), "compact_masks": (10,)}},
    notes=("Detections.with_fusion of the installed supervision (0.34 or later) against fastpipo.supervision.with_fusion, bit for "
           "bit: IoU 0.5, class-aware, with the defaults and with three weighted sources. Masks on a 1024 x 1024 image. "
           "Synthetic scenes are not evidence about real data."),
)
def with_fusion(ctx: Context):
    import fastpipo.supervision as fsv

    def check(ref, got):
        fields = [(d.xyxy, d.confidence, d.class_id, *([] if d.mask is None else [np.asarray(d.mask)]), *d.data.values())
                  for d in (ref, got)]
        if not compare.same(*fields):
            raise AssertionError("with_fusion differs from supervision")
        return "equal"

    for geometry, sizes in ctx.params["geometries"].items():
        for n in sizes:
            detections, sources = _fusion_detections(geometry, n)
            for label, options in (("default", {}), ("sources", sources)):
                yield _timed_pair(f"{label}/{geometry}_{n}", {"options": label, "geometry": geometry, "n": n},
                                  lambda d=detections, o=options: d.with_fusion(0.5, **o),
                                  lambda d=detections, o=options: fsv.with_fusion(d, 0.5, **o), ctx, check=check)


# ------------------------------------------------------------------ level 3: test-time augmentation and the slicer


def _tta_lists(model, image, p):
    """Normalized boxes, scores and labels of the original, a horizontal flip and a resize by 1.25."""
    import cv2

    h, w = image.shape[:2]
    images = [image, np.ascontiguousarray(image[:, ::-1]), cv2.resize(image, (int(w * 1.25), int(h * 1.25)))]
    boxes, scores, labels = [], [], []
    for k, im in enumerate(images):
        r = model.predict(im, imgsz=p["imgsz"], conf=p["conf"], max_det=p["max_det"], verbose=False)[0]
        xyxyn = r.boxes.xyxyn.cpu().numpy().astype(np.float32)
        if k == 1:
            xyxyn = np.stack([1.0 - xyxyn[:, 2], xyxyn[:, 1], 1.0 - xyxyn[:, 0], xyxyn[:, 3]], axis=1)
        boxes.append(xyxyn)
        scores.append(r.boxes.conf.cpu().numpy().astype(np.float32))
        labels.append(r.boxes.cls.cpu().numpy().astype(np.int64))
    return boxes, scores, labels


def _top_images(ctx: Context):
    import json

    counts = json.loads((Path(ctx.data("visdrone-val-ranking")) / "val_counts.json").read_text())
    top = sorted(counts, key=lambda k: -counts[k]["raw_boxes"])[: ctx.params["top"]]
    return counts, top


def _images_dir(ctx):
    from benchmarks.harness.builders import _find_images_dir

    return _find_images_dir(Path(ctx.data("visdrone-det-val")))


_E2E = {"imgsz": 1280, "slice_imgsz": 640, "tile": 640, "batch": 8, "conf": 0.1, "max_det": 3000, "top": 8,
        "warmup": 1, "repeats": 7}


@benchmark(
    name="fusion.hbb.e2e.tta", level="end_to_end", needs=E2E_NEEDS, params=_E2E, smoke_params={"top": 1},
    notes=("Three-pass test-time augmentation (original, horizontal flip, resize by 1.25) with a VisDrone-trained model on the "
           "densest val images, fused with the drop-in against ensemble-boxes; tta_infer is the inference alone and the "
           "tta_post_* rows are the fusion alone. End to end the gain is small unless boxes are many."),
)
def e2e_tta(ctx: Context):
    import cv2
    import ensemble_boxes as eb
    from ultralytics import YOLO

    from fastpipo import ensemble_boxes as fpp_eb

    p = ctx.params
    model = YOLO(str(next(Path(ctx.data("visdrone-yolo26n")).glob("*.pt"))))
    counts, top = _top_images(ctx)
    kw = {"iou_thr": 0.55, "skip_box_thr": 0.1}
    for name in top:
        image = cv2.imread(str(_images_dir(ctx) / f"{name}.jpg"))
        lists = _tta_lists(model, image, p)
        tta_boxes = int(sum(len(x) for x in lists[0]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            variants = {
                "tta_infer": lambda: _tta_lists(model, image, p),
                "tta_ref_wbf": lambda: eb.weighted_boxes_fusion(*_tta_lists(model, image, p), **kw),
                "tta_fpp_wbf": lambda: fpp_eb.weighted_boxes_fusion(*_tta_lists(model, image, p), **kw),
            }
        yield Case(name, {"image": name, "tta_boxes": tta_boxes, "shape_hw": list(image.shape[:2])}, variants,
                   check=lambda lists=lists: compare.must_equal(
                       "tta_wbf", eb.weighted_boxes_fusion(*lists, **kw), fpp_eb.weighted_boxes_fusion(*lists, **kw)),
                   sync_names=tuple(variants), pairs={"tta_fpp_wbf": "tta_ref_wbf"})
        yield Case(f"{name}:fusion_only", {"image": name, "tta_boxes": tta_boxes}, {
            "tta_post_ref_wbf": lambda lists=lists: eb.weighted_boxes_fusion(*lists, **kw),
            "tta_post_fpp_wbf": lambda lists=lists: fpp_eb.weighted_boxes_fusion(*lists, **kw)},
            check=lambda: "unchecked", repeats=p["repeats"] if p["repeats"] > 1 else 1)


def _tiles_arrays(model, image, p):
    import fastpipo as fpp

    tiles = fpp.tile_grid(image.shape[:2], p["tile"], overlap_px=int(0.2 * p["tile"]), semantics="supervision")
    crops = fpp.crop_tiles(image, tiles)
    boxes, scores, classes, counts = [], [], [], []
    for start in range(0, len(crops), p["batch"]):
        for r in model.predict(crops[start : start + p["batch"]], imgsz=p["slice_imgsz"], conf=p["conf"],
                               max_det=p["max_det"], verbose=False):
            boxes.append(r.boxes.xyxy.cpu().numpy().astype(np.float32))
            scores.append(r.boxes.conf.cpu().numpy().astype(np.float32))
            classes.append(r.boxes.cls.cpu().numpy().astype(np.int64))
            counts.append(len(scores[-1]))
    return (np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes), np.asarray(counts, dtype=np.int64),
            np.asarray(tiles.offsets, dtype=np.int64))


@benchmark(
    name="fusion.hbb.e2e.slicer", level="end_to_end", needs=E2E_NEEDS, params=_E2E, smoke_params={"top": 1},
    notes=("InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's soft-NMS / WBF on the densest val "
           "images; slicer_none is the slicer alone and fpp_tiles_wbf is the array-native path (tile loop plus "
           "merge_tiles(method='wbf'), no Detections)."),
)
def e2e_slicer(ctx: Context):
    import cv2
    import supervision as sv
    from benchmarks.harness.references import sv_overlap_function

    box_weighted_box_fusion = sv_overlap_function("box_weighted_box_fusion")
    from ultralytics import YOLO

    import fastpipo as fpp
    import fastpipo.supervision as fsv

    p = ctx.params
    model = YOLO(str(next(Path(ctx.data("visdrone-yolo26n")).glob("*.pt"))))

    def callback(images):
        results = model.predict(list(images), imgsz=p["slice_imgsz"], conf=p["conf"], max_det=p["max_det"],
                                verbose=False)
        return [sv.Detections.from_ultralytics(r) for r in results]

    slicer = sv.InferenceSlicer(callback=callback, slice_wh=(p["tile"], p["tile"]),
                                overlap_wh=(int(0.2 * p["tile"]),) * 2, overlap_filter=sv.OverlapFilter.NONE,
                                thread_workers=1, batch_size=p["batch"])
    counts, top = _top_images(ctx)
    for name in top:
        image = cv2.imread(str(_images_dir(ctx) / f"{name}.jpg"))

        def wbf(det):
            return np.column_stack([det.xyxy, det.confidence, det.class_id])

        def merge_raw(raw, **kw):
            boxes, scores, classes, tcounts, offsets = raw
            return fpp.merge_tiles(boxes, scores, classes, tile_counts=tcounts, tiles=offsets, **kw)

        variants = {
            "slicer_none": lambda: slicer(image),
            "slicer_sv_soft": lambda: slicer(image).with_soft_nms(),
            "slicer_fpp_soft": lambda: fsv.with_soft_nms(slicer(image)),
            "slicer_sv_wbf": lambda: box_weighted_box_fusion(wbf(slicer(image)), iou_threshold=0.5),
            "slicer_fpp_wbf": lambda: fsv.box_weighted_box_fusion(wbf(slicer(image)), iou_threshold=0.5),
            "fpp_tiles_wbf": lambda: merge_raw(_tiles_arrays(model, image, p), method="wbf", semantics="supervision",
                                                threshold=0.5),
        }

        def check():
            plain = slicer(image)
            if not np.array_equal(plain.with_soft_nms().confidence, fsv.with_soft_nms(plain).confidence):
                raise AssertionError(f"{name}: with_soft_nms differs from supervision")
            expected = box_weighted_box_fusion(wbf(plain), iou_threshold=0.5)
            if not np.array_equal(expected, fsv.box_weighted_box_fusion(wbf(plain), iou_threshold=0.5)):
                raise AssertionError(f"{name}: box_weighted_box_fusion differs from supervision")
            merged = merge_raw(_tiles_arrays(model, image, p), method="wbf", semantics="supervision", threshold=0.5)
            if len(merged.scores) != len(expected):
                raise AssertionError(f"{name}: merge_tiles(method='wbf') fused {len(merged.scores)}, expected {len(expected)}")
            return "equal"

        yield Case(name, {"image": name, "shape_hw": list(image.shape[:2])}, variants, check=check,
                   sync_names=tuple(variants),
                   pairs={"slicer_fpp_soft": "slicer_sv_soft", "slicer_fpp_wbf": "slicer_sv_wbf",
                          "fpp_tiles_wbf": "slicer_sv_wbf"})
