"""Tiling and tiled inference end to end: tile cutting, SAHI's ``get_sliced_prediction`` and supervision's ``InferenceSlicer``.

Ported from ``bench_tiling.py`` (v0.2), ``bench_end_to_end.py`` + ``array_native_sliced.py`` (spike day 2) and
``bench_supervision.py`` (v0.1). The end-to-end benchmarks run one model object on the five VisDrone images of the
catalogue (the densest 1360x765 image, the 2x2 mosaic, the median-density image, the densest 1920x1080 image, the 4x4
mosaic); inference is identical in every variant, so differences come from the non-inference work.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from benchmarks.harness import builders, models
from benchmarks.harness.catalogue import VISDRONE_IMAGES
from benchmarks.harness.registry import Case, Context, benchmark
from benchmarks.harness.timing import cuda_sync

E2E_NEEDS = ("gpu", "visdrone-det-val", "visdrone-yolo26n", "visdrone-mosaic-2x2", "visdrone-mosaic-4x4")


def _model(ctx: Context, conf, image_size):
    weights = next(Path(ctx.data("visdrone-yolo26n")).glob("*.pt"))
    return models.load_model(weights, ctx.device, conf, image_size)


def _image(ctx: Context, entry):
    inputs_ = {entry["source"]: ctx.data(entry["source"])}
    return builders.image_path(inputs_, entry)


# ------------------------------------------------------------------ tile cutting (v0.2)


@benchmark(
    name="tiling.tile_grid_crop.synthetic", level="postprocess", suites=("quick",),
    params={"shapes": ("1080x1920", "2160x3840", "4320x7680"), "warmup": 10, "repeats": 200},
    quick_params={"shapes": ("1080x1920", "2160x3840"), "warmup": 3, "repeats": 50},
    smoke_params={"shapes": ("540x960",)},
    notes=("Tile 512, SAHI overlap ratio 0.2, supervision overlap 102 px (the same pixel overlap). Cutting the tiles takes "
           "about 0.1 to 0.3 ms per image: it is not where the time goes. Single-threaded, random uint8 images."),
)
def tile_grid_crop(ctx: Context):
    import fastpipo as fpp
    from sahi.slicing import slice_image
    from supervision.detection.inference.inference_slicer import InferenceSlicer
    from supervision.image.ops import crop_image

    tile = 512
    rng = np.random.default_rng(0)
    for text in ctx.params["shapes"]:
        h, w = (int(v) for v in text.lower().split("x"))
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        shape = image.shape[:2]
        variants = {
            "fastpipo_sahi": lambda: fpp.crop_tiles(image, fpp.tile_grid(shape, tile, overlap_ratio=0.2)),
            "sahi_slice_image": lambda: slice_image(image, slice_height=tile, slice_width=tile,
                                                    overlap_height_ratio=0.2, overlap_width_ratio=0.2).images,
            "fastpipo_supervision": lambda: fpp.crop_tiles(image, fpp.tile_grid(shape, tile, overlap_px=102,
                                                                                semantics="supervision")),
            "supervision_generate_offset_crop": lambda: [
                crop_image(image, xyxy) for xyxy in InferenceSlicer._generate_offset((w, h), (tile, tile), (102, 102))],
        }
        counts = {name: len(fn()) for name, fn in variants.items()}
        yield Case(text, {"shape_hw": [h, w], "tiles": counts}, variants, check=lambda: "unchecked",
                   pairs={"fastpipo_sahi": "sahi_slice_image", "fastpipo_supervision": "supervision_generate_offset_crop"})


# ------------------------------------------------------------------ SAHI end to end (spike day 2)


def _sahi_variants(image, model, kw, batch_size, slice_size, overlap, side):
    import sahi.predict as sp
    from fastpipo.sahi import FastGreedyNMMPostprocess
    from sahi.postprocess.backends import set_postprocess_backend

    from benchmarks.harness.sliced import sliced_merge

    sahi_kw = dict(
        detection_model=model, slice_height=slice_size, slice_width=slice_size, overlap_height_ratio=overlap,
        overlap_width_ratio=overlap, postprocess_type="GREEDYNMM", postprocess_match_metric="IOS",
        postprocess_match_threshold=0.5, postprocess_class_agnostic=False, batch_size=batch_size, verbose=0,
    )

    def sahi_call(backend, key):
        set_postprocess_backend(backend)
        res = sp.get_sliced_prediction(image, **sahi_kw)
        side[key].append(res.durations_in_seconds["postprocess"] * 1e3)
        side[key + "_out"] = len(res.object_prediction_list)

    def sahi_adapter():
        set_postprocess_backend("numba")
        saved = sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"]
        sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = FastGreedyNMMPostprocess
        try:
            res = sp.get_sliced_prediction(image, **sahi_kw)
        finally:
            sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = saved
        side["sahi_adapter_pp"].append(res.durations_in_seconds["postprocess"] * 1e3)
        side["sahi_adapter_out"] = len(res.object_prediction_list)

    def array_native():
        res = sliced_merge(image, model, slice_size=slice_size, overlap=overlap, batch_size=batch_size, threshold=0.5,
                           metric="ios", class_agnostic=False)
        side["array_native_out"] = int(res.keep.shape[0])

    return {
        "sahi_numba": lambda: sahi_call("numba", "sahi_numba_pp"),
        "sahi_adapter": sahi_adapter,
        "array_native": array_native,
        "sahi_auto": lambda: sahi_call("auto", "sahi_auto_pp"),  # "vs auto": torchvision on GPU, a separate labeled number
    }


def _sliced_sahi(ctx: Context, images):
    import sahi.predict as sp
    from sahi.postprocess.backends import set_postprocess_backend

    from benchmarks.harness.sliced import check_image

    p = ctx.params
    model = _model(ctx, p["conf"], p["image_size"])
    kw = dict(slice_size=512, overlap=0.2, batch_size=p["batch_size"])
    for entry in images:
        path = _image(ctx, entry)
        image = models.load_image(path)
        side = {"sahi_numba_pp": [], "sahi_adapter_pp": [], "sahi_auto_pp": []}
        variants = _sahi_variants(image, model, kw, p["batch_size"], 512, 0.2, side)
        saved_table = dict(sp.POSTPROCESS_NAME_TO_CLASS)

        def check():
            rep = check_image(path, model, **kw)
            if (rep["ok"] and rep["all_keepers_bit_exact"]):
                return "equal"
            if rep["explained"]:
                return f"ambiguous:{rep['split_pairs']}"
            raise AssertionError(f"{entry['stem']}: the array-native path differs from SAHI: {rep}")

        def extra(side=side):
            sp.POSTPROCESS_NAME_TO_CLASS.clear()
            sp.POSTPROCESS_NAME_TO_CLASS.update(saved_table)
            set_postprocess_backend("auto")
            warm = int(p.get("warmup", 3))
            pp = {k: float(np.median(v[warm:])) if len(v) > warm else None for k, v in side.items() if k.endswith("_pp")}
            return {"sahi_postprocess_median_ms": pp, "outputs": {k: v for k, v in side.items() if k.endswith("_out")}}

        yield Case(entry["stem"], {"image": entry["stem"], **{k: p[k] for k in ("image_size", "batch_size", "conf")}},
                   variants, check=check, sync_names=tuple(variants), extra=extra,
                   pairs={"sahi_adapter": "sahi_numba", "array_native": ["sahi_numba", "sahi_auto"]})
        set_postprocess_backend("auto")


@benchmark(
    name="tiling.sliced_sahi.imgsz640_bs8", level="end_to_end", needs=E2E_NEEDS,
    params={"image_size": 640, "batch_size": 8, "conf": 0.1, "warmup": 3, "repeats": 20},
    smoke_params={"images": 1},
    notes=("get_sliced_prediction on a VisDrone-fine-tuned model, GPU, imgsz 640, batch 8, conf 0.1, GREEDYNMM / IoS 0.5. "
           "sahi_numba is the baseline; sahi_adapter swaps in FastGreedyNMMPostprocess (the drop-in); array_native skips "
           "ObjectPrediction entirely (one line changed in user code); sahi_auto is SAHI's auto backend (torchvision on "
           "GPU), a separate labeled number. The gain is large only for dense images with fast inference; on the "
           "median-density and 1920x1080 images it is small."),
)
def sliced_sahi_640(ctx: Context):
    n = ctx.params.get("images", len(VISDRONE_IMAGES))
    return _sliced_sahi(ctx, VISDRONE_IMAGES[:n])


@benchmark(
    name="tiling.sliced_sahi.imgsz1280_bs1", level="end_to_end", needs=E2E_NEEDS,
    params={"image_size": 1280, "batch_size": 1, "conf": 0.25, "warmup": 3, "repeats": 20},
    smoke_params={"images": 1},
    notes=("The context configuration of the same benchmark: imgsz 1280, batch 1, conf 0.25, on the densest image and the "
           "2x2 mosaic. Slower inference leaves less to gain: the array-native path is 1.16x to 1.22x here."),
)
def sliced_sahi_1280(ctx: Context):
    n = ctx.params.get("images", 2)
    return _sliced_sahi(ctx, VISDRONE_IMAGES[:2][:n])


# ------------------------------------------------------------------ supervision's InferenceSlicer (v0.1)

COMBOS = {  # name -> (overlap filter, overlap metric, batch size)
    "nms_iou_b1": ("NON_MAX_SUPPRESSION", "IOU", 1),
    "nms_iou_b8": ("NON_MAX_SUPPRESSION", "IOU", 8),
    "nmm_ios_b1": ("NON_MAX_MERGE", "IOS", 1),
    "nmm_ios_b8": ("NON_MAX_MERGE", "IOS", 8),
}


def _make_slicer(yolo, p, device, combo, side, overlap_filter=None):
    import supervision as sv

    filt, metric, batch = COMBOS[combo]
    filt = overlap_filter or filt

    def infer(images):
        t0 = time.perf_counter()
        results = yolo(images, conf=p["conf"], device=device, verbose=False, imgsz=p["image_size"])
        cuda_sync()
        side["callback"] += (time.perf_counter() - t0) * 1e3
        return [sv.Detections.from_ultralytics(r) for r in results]

    callback = (lambda image: infer([image])[0]) if batch == 1 else (lambda images: infer(list(images)))
    slicer = sv.InferenceSlicer(
        callback=callback, slice_wh=(512, 512), overlap_wh=(int(0.2 * 512),) * 2,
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
    key = np.stack([det.confidence.astype(np.float64), det.class_id.astype(np.float64)], axis=1)
    _, counts = np.unique(key, axis=0, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


def _same_detections(ref, got):
    return bool(len(ref) == len(got) and np.array_equal(ref.xyxy, got.xyxy) and ref.xyxy.dtype == got.xyxy.dtype
                and np.array_equal(ref.confidence, got.confidence) and np.array_equal(ref.class_id, got.class_id))


@benchmark(
    name="tiling.inference_slicer.supervision", level="end_to_end", needs=E2E_NEEDS,
    params={"image_size": 640, "conf": 0.1, "warmup": 3, "repeats": 20}, smoke_params={"images": 1},
    notes=("supervision's InferenceSlicer with its own overlap filter (NMS, IoU 0.5; NMM, IoS 0.5; batch 1 and 8) against the "
           "same slicer with overlap_filter=NONE followed by fastpipo.supervision.with_nms / with_nmm. The gain comes from "
           "supervision's filter being slow Python, not from a different core: 1.5x to 4.2x on dense images (8.3x for NMS "
           "on the 4x4 mosaic) and 1.01x to 1.47x on sparse ones. supervision runs no full-image pass and tiles slightly "
           "differently from SAHI, so box counts are not comparable to SAHI's."),
)
def inference_slicer(ctx: Context):
    import fastpipo.supervision as fsv

    p = ctx.params
    model = _model(ctx, p["conf"], p["image_size"])
    yolo = model.model
    n = p.get("images", len(VISDRONE_IMAGES))
    for entry in VISDRONE_IMAGES[:n]:
        image_rgb = models.load_image(_image(ctx, entry))
        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])  # supervision and Ultralytics expect BGR
        side = {}
        slicers, fns, names = {}, {}, []
        for name, (filt, metric, _) in COMBOS.items():
            slicers[name] = _make_slicer(yolo, p, ctx.device, name, side)
            slicers[name + "_fpp"] = _make_slicer(yolo, p, ctx.device, name, side, overlap_filter="NONE")
            fn = fsv.with_nms if filt == "NON_MAX_SUPPRESSION" else fsv.with_nmm
            fns[name + "_fpp"] = (lambda f, m: lambda det: f(det, threshold=0.5, overlap_metric=m))(fn, metric)
            names += [name, name + "_fpp"]
        per = {n_: {"callback": [], "concat": [], "filter": [], "n_in": None, "n_out": None, "merged": None, "out": None}
               for n_ in names}

        def runner(name, per=per, side=side, slicers=slicers, fns=fns, image_bgr=image_bgr):
            def run():
                side.update(callback=0.0, concat=0.0, filter=0.0)
                det = slicers[name](image_bgr)
                if name in fns:
                    t0 = time.perf_counter()
                    n_in = len(det)
                    det = fns[name](det)
                    side["filter"] = (time.perf_counter() - t0) * 1e3
                    side["n_in"], side["n_out"] = n_in, len(det)
                for k in ("callback", "concat", "filter"):
                    per[name][k].append(side[k])
                per[name]["n_in"], per[name]["n_out"], per[name]["merged"] = side["n_in"], side["n_out"], side["merged"]
                per[name]["out"] = det
            return run

        def check(per=per, runner=runner):
            ties = 0
            for name in COMBOS:
                runner(name)()
                runner(name + "_fpp")()
                tied = _tied_pairs(per[name]["merged"])
                if not _same_detections(per[name]["out"], per[name + "_fpp"]["out"]):
                    if tied == 0:
                        raise AssertionError(f"{entry['stem']} / {name}: fastpipo.supervision differs from InferenceSlicer "
                                             f"without ties")
                    ties += tied
                for k in (name, name + "_fpp"):
                    for f in ("callback", "concat", "filter"):
                        per[k][f].clear()
            return f"ambiguous:{ties}" if ties else "equal"

        def extra(per=per, names=names):
            warm = int(p.get("warmup", 3))
            out = {}
            for name in names:
                med = {f: float(np.median(per[name][f][warm:])) if len(per[name][f]) > warm else None
                       for f in ("callback", "concat", "filter")}
                out[name] = {**{f"{k}_median_ms": v for k, v in med.items()},
                             "boxes_into_filter": per[name]["n_in"], "boxes_out": per[name]["n_out"]}
            return out

        yield Case(entry["stem"], {"image": entry["stem"], "image_size": p["image_size"], "conf": p["conf"]},
                   {n_: runner(n_) for n_ in names}, check=check, sync_names=tuple(names), extra=extra,
                   pairs={f"{n_}_fpp": n_ for n_ in COMBOS})
