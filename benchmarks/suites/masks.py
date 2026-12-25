"""Mask post-processing and decoding (ported from ``bench_masks.py``): crop windows, the SAHI drop-in with masks and
supervision's ``InferenceSlicer`` with a segmentation model.

Speed is a by-product, not the pitch. The rows below are the ones the documentation states, with their limits: the
``resize_masks(output="crop")`` window decode against the dense decode on small masks; the SAHI drop-in with masks (SAHI's
polygon merge dominates); and the supervision slicer end to end with ``compact_masks=True`` (the model dominates). A COCO model on a street scene finds few
boxes, so the end-to-end case undercounts post-processing cost.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmarks.harness.registry import Case, Context, benchmark


def blob_maps(n, size, seed, sigma_frac=0.06):
    """``n`` maps of ``size x size`` logits: one Gaussian bump each (positive inside a disc of about 2.4 sigma)."""
    rng = np.random.default_rng(seed)
    yy = np.arange(size)[:, None]
    xx = np.arange(size)[None, :]
    sigma = sigma_frac * size
    out = np.empty((n, size, size), np.float32)
    for i in range(n):
        cy, cx = rng.uniform(0.15 * size, 0.85 * size, 2)
        out[i] = 3.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)) - 1.5 + rng.normal(0, 0.01, (size, size))
    return out


def blob_masks(n, h, w, seed, scale=0.06):
    """``n`` random ellipses and rectangles of about ``scale * min(h, w)`` clustered around a few centres."""
    rng = np.random.default_rng(seed)
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    m = np.zeros((n, h, w), bool)
    centers = rng.uniform([h * 0.2, w * 0.2], [h * 0.8, w * 0.8], size=(max(1, n // 20), 2))
    r0 = scale * min(h, w)
    for i in range(n):
        cy, cx = centers[rng.integers(len(centers))] + rng.normal(0, r0 * 2.5, 2)
        ry, rx = rng.uniform(0.5, 1.5) * r0, rng.uniform(0.5, 1.5) * r0
        y0, y1 = int(max(cy - ry, 0)), int(min(cy + ry + 1, h))
        x0, x1 = int(max(cx - rx, 0)), int(min(cx + rx + 1, w))
        if y1 <= y0 or x1 <= x0:
            continue
        m[i, y0:y1, x0:x1] = ((yy[y0:y1] - cy) / ry) ** 2 + ((xx[:, x0:x1] - cx) / rx) ** 2 <= 1
    return m


def detections_inputs(n, h, w, seed):
    m = blob_masks(n, h, w, seed)
    boxes = np.zeros((n, 4), np.float32)
    for i in range(n):
        r = np.flatnonzero(m[i].any(axis=1))
        c = np.flatnonzero(m[i].any(axis=0))
        boxes[i] = [c[0], r[0], c[-1], r[-1]] if len(r) else [0, 0, 1, 1]
    scores = ((np.random.default_rng(seed + 1).permutation(n) + 1) / (n + 1)).astype(np.float32)
    classes = np.random.default_rng(seed + 2).integers(0, 3, n)
    return m, boxes, scores, classes


# ------------------------------------------------------------------ crop windows (v0.12)


@benchmark(
    name="masks.window.synthetic", level="kernel", suites=("quick",),
    params={"cases": ((100, 160, (1080, 1920)), (20, 160, (2160, 3840)), (300, 80, (1080, 1920))), "warmup": 1,
            "repeats": 20},
    quick_params={"cases": ((100, 160, (1080, 1920)), (300, 80, (1080, 1920))), "repeats": 10},
    smoke_params={"cases": ((10, 40, (270, 480)),)},
    notes=("resize_masks(output='crop') decodes one window per mask against the dense decode followed by "
           "CropMasks.from_dense (the v0.8 crop path) on small masks (1.6% of the pixels set). The ratio "
           "shrinks as the masks grow, because the dense decode touches the whole image either way."
           " On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded "
           "reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause')."),
)
def window(ctx: Context):
    import fastpipo as fpp

    for n, size, (h, w) in ctx.params["cases"]:
        maps = blob_maps(n, size, n)
        meta = fpp.ImageMeta((h, w), (h, w), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (h, w))
        for mode in ("bilinear", "nearest"):
            def dense(mode=mode):
                return fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode=mode)

            variants = {
                "crop_window": lambda mode=mode: fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode=mode,
                                                                  output="crop"),
                "dense_then_from_dense": lambda dense=dense: fpp.CropMasks.from_dense(dense()),
                "dense_only": dense,
            }
            yield Case(f"{n} maps {size}x{size} -> {h}x{w} {mode}",
                       {"maps": n, "size": size, "shape_hw": [h, w], "mode": mode,
                        "pixels_set_percent": round(100 * float(dense().mean()), 2)}, variants,
                       check=lambda: "unchecked", pairs={"crop_window": "dense_then_from_dense"})


# ------------------------------------------------------------------ SAHI drop-in with masks (v0.8)


@benchmark(
    name="masks.postprocess.sahi_dropin", level="postprocess", suites=("quick",),
    params={"sizes": (40, 120), "warmup": 1, "repeats": 5}, quick_params={"sizes": (40,), "repeats": 3},
    smoke_params={"sizes": (10,)},
    notes=("FastGreedyNMMPostprocess against SAHI's GreedyNMMPostprocess on predictions with masks (640x640, IoS 0.3): little "
           "gain, because SAHI's polygon merge dominates. FastPiPo is not faster here, and this is stated."),
)
def sahi_dropin(ctx: Context):
    import fastpipo as fpp
    from sahi.postprocess.backends import set_postprocess_backend
    from sahi.postprocess.combine import GreedyNMMPostprocess
    from sahi.prediction import ObjectPrediction
    from sahi.utils.cv import get_coco_segmentation_from_bool_mask

    h, w = 640, 640
    for n in ctx.params["sizes"]:
        m, boxes, scores, classes = detections_inputs(n, h, w, 100 + n)
        preds = []
        for i in range(n):
            seg = get_coco_segmentation_from_bool_mask(m[i])
            if seg:
                preds.append(ObjectPrediction(segmentation=seg, category_id=int(classes[i]), category_name="c",
                                              score=float(scores[i]), shift_amount=[0, 0], full_shape=[h, w]))

        def sahi_call(preds=preds):
            set_postprocess_backend("numba")
            return GreedyNMMPostprocess(match_threshold=0.3, match_metric="IOS", class_agnostic=False)(list(preds))

        def fpp_call(preds=preds):
            return fpp.sahi.FastGreedyNMMPostprocess(0.3, "IOS", False)(list(preds))

        def check():
            a, b = sahi_call(), fpp_call()
            if len(a) != len(b):
                raise AssertionError(f"{len(a)} SAHI predictions against {len(b)} from FastPiPo")
            return "equal"

        yield Case(f"{h}x{w} {len(preds)} predictions", {"predictions": len(preds), "shape_hw": [h, w]},
                   {"fastpipo_FastGreedyNMMPostprocess": fpp_call, "sahi_GreedyNMMPostprocess": sahi_call}, check=check)


# ------------------------------------------------------------------ the slicer end to end (v0.8)


@benchmark(
    name="masks.e2e.inference_slicer", level="end_to_end", needs=("gpu", "yolov8m-seg"),
    params={"configs": ((2.0, False), (2.0, True), (3.0, True)), "slice": 320, "overlap": 64, "imgsz": 320, "conf": 0.1,
            "warmup": 2, "repeats": 5},
    smoke_params={"configs": ((1.0, True),)},
    notes=("sv.InferenceSlicer(overlap_filter=NONE) + fastpipo.supervision.with_nmm against the slicer's own NON_MAX_MERGE "
           "filter, YOLOv8m-seg (COCO weights) at imgsz 320, conf 0.1, retina_masks, tiles 320 px with 64 px overlap, on "
           "the bus.jpg image shipped with Ultralytics. With dense masks the merge alone is faster and the whole call a "
           "little; with compact_masks=True supervision merges faster than FastPiPo does and the end-to-end time is about EQUAL "
           "(no gain). A COCO model on a street scene gives only about 100 boxes before merging, so this undercounts "
           "the post-processing cost; none with masks trained for a dense domain was available."),
)
def e2e(ctx: Context):
    import cv2
    import supervision as sv
    import ultralytics
    from supervision import OverlapMetric
    from ultralytics import YOLO

    from fastpipo import supervision as fsv

    p = ctx.params
    model = YOLO(str(next(Path(ctx.data("yolov8m-seg")).glob("*.pt"))))
    bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    for upscale, compact in p["configs"]:
        image = bus if upscale == 1 else cv2.resize(bus, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_LINEAR)
        h, w = image.shape[:2]
        calls = {"n": 0}

        def callback(tile):
            calls["n"] += 1
            r = model(tile, imgsz=p["imgsz"], conf=p["conf"], retina_masks=True, verbose=False, device=ctx.device)[0]
            return sv.Detections.from_ultralytics(r)

        kw = dict(slice_wh=(p["slice"], p["slice"]), overlap_wh=(p["overlap"], p["overlap"]), iou_threshold=0.5,
                  overlap_metric="IOS", compact_masks=compact)
        own = sv.InferenceSlicer(callback, overlap_filter=sv.OverlapFilter.NON_MAX_MERGE, **kw)
        raw = sv.InferenceSlicer(callback, overlap_filter=sv.OverlapFilter.NONE, **kw)
        raw_out = raw(image)
        tiles, boxes_before = calls["n"], len(raw_out)
        variants = {
            "supervision_slicer_own_filter": lambda: own(image),
            "fastpipo_slicer_none_plus_with_nmm": lambda: fsv.with_nmm(raw(image), 0.5, False, "IOS"),
        }

        def check():
            a, b = own(image), fsv.with_nmm(raw(image), 0.5, False, "IOS")
            same = (len(a) == len(b) and np.array_equal(a.xyxy, b.xyxy) and np.array_equal(a.confidence, b.confidence)
                    and np.array_equal(a.class_id, b.class_id))
            if not same:
                raise AssertionError("the slicer's own filter and fastpipo.supervision.with_nmm differ")
            return "equal"

        # The slicer attaches the source image to the metadata, and supervision's NON_MAX_MERGE compares metadata values
        # per merge group (a whole image per comparison); the slicer's own filter runs before the image is attached.
        for key in [k for k, v in raw_out.metadata.items() if isinstance(v, np.ndarray) and v.ndim >= 2]:
            del raw_out.metadata[key]
        post = {
            "postprocess_supervision_with_nmm": lambda: raw_out.with_nmm(0.5, False, OverlapMetric.IOS),
            "postprocess_fastpipo_with_nmm": lambda: fsv.with_nmm(raw_out, 0.5, False, "IOS"),
        }
        name = f"{h}x{w} compact={compact} tiles={tiles} boxes_before_merge={boxes_before}"
        yield Case(name, {"shape_hw": [h, w], "compact_masks": compact, "tiles": tiles,
                          "boxes_before_merge": boxes_before}, variants, check=check, sync_names=tuple(variants))
        yield Case(f"{name}:merge_only", {"compact_masks": compact, "boxes_before_merge": boxes_before}, post,
                   check=lambda: "unchecked")
