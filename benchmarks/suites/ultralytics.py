"""Ultralytics-compatible tile merging against ``ultralytics.utils.ops.merge_tiles`` 8.4.222 (ported from
``bench_ultralytics_tiles.py``).

Equality with the reference is the gate (``tests/python/golden/``); this suite records speed and says where it does not
matter. Levels:

- kernel: ``_core.tile_fragments`` against the reference's N x T broadcast expression written in NumPy.
- postprocess: ``fpp.merge_tiles(semantics="ultralytics")`` on arrays and the test shim ``merge_tiles_payloads`` on torch
  payloads, each against ``ops.merge_tiles`` on the same payloads, on synthetic boxes cut by a 3840x2160 / tile 640
  layout. The reference is timed with the torch default thread count and with one thread (FastPiPo is single-threaded).
  The merge is much cheaper in FastPiPo (30x to 65x) on these synthetic scenes where 12 to 14 % of the boxes are cut by a
  window edge, but that only matters if you merge many such rows yourself.
- end to end: ``model.predict(image, tile=640)`` with and without the shim registered, on VisDrone mosaics of 3840x2160 and
  5760x3240 with real detections from a VisDrone-trained model. Ultralytics' own merge takes 2 to 40 ms of a 0.36 to 3.5 s
  ``predict``, so swapping it gives 0.97x to 1.02x end to end: NO GAIN, which is why FastPiPo ships no ``predict`` adapter.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from benchmarks.harness import builders, synthetic
from benchmarks.harness import ultralytics_shim as fpu
from benchmarks.harness.registry import Case, Context, benchmark

SHAPE, TILE = (2160, 3840), 640
_NEEDS = ("cpu",)


def objects_of(name, n):
    arr = getattr(synthetic, name)(n, image_wh=(SHAPE[1], SHAPE[0]), seed=0)
    arr = synthetic.distinct_scores(arr[:, :6], seed=0)
    x1, y1, x2, y2 = (arr[:, i].astype(np.float64) for i in range(4))
    return (x1 + x2) / 2, (y1 + y2) / 2, np.maximum(x2 - x1, 1), np.maximum(y2 - y1, 1), arr[:, 5].astype(np.int64), \
        arr[:, 4].astype(np.float64)


def scene(name, n):
    from benchmarks.harness import ultralytics_payloads as utr
    from ultralytics.data.utils import tile_windows

    windows = tile_windows(SHAPE, TILE, 0.2)
    pls = utr.payloads(np.random.default_rng(0), windows, SHAPE, kind="xyxy", objects=objects_of(name, n),
                       min_visible=0.25)
    return windows, pls, utr.flatten(pls, windows)


def fragments_numpy(ext, own, windows, width, height):
    """The reference's broadcast expression (candidates, then the N x T inside test), in NumPy."""
    f32 = np.float32
    border = np.array([0, 0, width, height], f32)
    own_rows = windows[own]
    cand = (np.concatenate([ext[:, :2] <= own_rows[:, :2] + f32(2), ext[:, 2:] >= own_rows[:, 2:] - f32(2)], 1)
            & (own_rows != border)).any(1)
    out = np.zeros(len(ext), bool)
    if cand.any():
        e = ext[cand, None]
        inside = np.concatenate([windows[:, :2] + f32(2) < e[..., :2], windows[:, 2:] - f32(2) > e[..., 2:]], -1) \
            | (windows == border)
        out[cand] = inside.all(-1).any(1)
    return out


_SYNTH = {"datasets": ("uniform", "clustered"), "sizes": (1000, 5000, 20000), "warmup": 2, "repeats": 10}
_SMOKE = {"datasets": ("uniform",), "sizes": (300,)}


@benchmark(
    name="ultralytics.kernel.synthetic", level="kernel", needs=_NEEDS, params=_SYNTH, smoke_params=_SMOKE,
    notes="The fragment test (which boxes a tile window cut) against the reference's N x T broadcast expression in NumPy.",
)
def kernel(ctx: Context):
    from fastpipo import _core

    for name in ctx.params["datasets"]:
        for n in ctx.params["sizes"]:
            windows, pls, flat = scene(name, n)
            win32 = np.asarray(windows, np.float32)
            own = np.repeat(np.arange(len(windows)), flat["tile_counts"]).astype(np.int64)
            ext = np.ascontiguousarray(flat["boxes"].astype(np.float32) + np.concatenate([win32[own, :2]] * 2, 1))
            width, height = float(SHAPE[1]), float(SHAPE[0])

            def check(ext=ext, own=own, win32=win32):
                if not np.array_equal(_core.tile_fragments(ext, own, win32, width, height),
                                      fragments_numpy(ext, own, win32, SHAPE[1], SHAPE[0])):
                    raise AssertionError("tile_fragments differs from the broadcast expression")
                return "equal"

            yield Case(f"{name} N={len(ext)} T={len(windows)}", {"dataset": name, "rows": len(ext)}, {
                "fastpipo_core_tile_fragments": lambda ext=ext, own=own, win32=win32: _core.tile_fragments(
                    ext, own, win32, width, height),
                "numpy_broadcast": lambda ext=ext, own=own, win32=win32: fragments_numpy(ext, own, win32, SHAPE[1],
                                                                                         SHAPE[0])}, check=check)


@benchmark(
    name="ultralytics.postprocess.synthetic", level="postprocess", needs=_NEEDS,
    params={**_SYNTH, "sizes": (1000, 2000, 5000, 20000)}, smoke_params=_SMOKE,
    notes=("fpp.merge_tiles(semantics='ultralytics') on arrays and the shim on torch payloads against ops.merge_tiles on "
           "the same payloads (torch default threads and one thread). 30x to 65x on synthetic scenes where 12 to 14 % of "
           "the boxes are cut by a window edge (1.6 ms against 94 ms at 1,600 rows); synthetic only, and the merge is "
           "0.1 to 1.3 % of a real predict call."),
)
def postprocess(ctx: Context):
    import torch
    from ultralytics.utils.ops import merge_tiles as reference

    import fastpipo as fpp

    default_threads = torch.get_num_threads()
    try:
        for name in ctx.params["datasets"]:
            for n in ctx.params["sizes"]:
                windows, pls, flat = scene(name, n)
                tiles = fpp.tile_grid(SHAPE, TILE, semantics="ultralytics")
                kw = dict(tile_counts=flat["tile_counts"], tiles=tiles, max_det=300)  # the reference calls below pass 300
                arrays = lambda: fpp.merge_tiles(flat["boxes"], flat["scores"], flat["class_ids"], **kw)  # noqa: E731
                payloads = lambda: fpu.merge_tiles_payloads(pls, windows, SHAPE, 0.7, False, 300)  # noqa: E731
                ref = lambda: reference(pls, windows, SHAPE, 0.7, False, 300)  # noqa: E731

                def check(arrays=arrays, ref=ref, flat=flat):
                    if not np.array_equal(flat["tag"][arrays().keep], ref()["tag"].numpy()):
                        raise AssertionError("fpp.merge_tiles keeps other rows than ultralytics.utils.ops.merge_tiles")
                    return "equal"

                for threads in sorted({1, default_threads}):
                    def pin(fn, threads=threads):
                        def run():
                            torch.set_num_threads(threads)
                            return fn()
                        return run

                    yield Case(f"{name} N={len(flat['boxes'])} T={len(windows)}, torch threads {threads}",
                               {"dataset": name, "rows": int(len(flat["boxes"])), "torch_threads": threads},
                               {"fastpipo_merge_tiles_arrays": arrays, "fastpipo_merge_tiles_payloads": pin(payloads),
                                "ultralytics_ops_merge_tiles": pin(ref)}, check=check,
                               pairs={"fastpipo_merge_tiles_arrays": "ultralytics_ops_merge_tiles",
                                      "fastpipo_merge_tiles_payloads": "ultralytics_ops_merge_tiles"},
                               extra=lambda ref=ref: {"kept": int(len(ref()["tag"]))})
    finally:
        torch.set_num_threads(default_threads)


def densest(images_dir, count):
    """Stems of the ``count`` densest 1920 x 1080 images of the VisDrone validation set (by annotation lines)."""
    from PIL import Image

    ann = Path(images_dir).parent / "annotations"
    ranked = sorted(((sum(1 for _ in open(a)), a.stem) for a in ann.glob("*.txt")), reverse=True)
    out = []
    for _, stem in ranked:
        if Image.open(Path(images_dir) / f"{stem}.jpg").size == (1920, 1080):
            out.append(stem)
        if len(out) == count:
            break
    return out


@benchmark(
    name="ultralytics.e2e.mosaic", level="end_to_end", needs=("cpu", "visdrone-det-val", "visdrone-yolo26n"),
    params={"grids": (2, 3), "conf": 0.1, "warmup": 2, "repeats": 10}, smoke_params={"grids": (2,)},
    notes=("model.predict(mosaic, tile=640) with and without the FastPiPo shim registered, on mosaics of the densest 1920x1080 "
           "VisDrone validation images (2x2 = 3840x2160, 3x3 = 5760x3240), real detections from a VisDrone-trained model, "
           "on --device (run it on a GPU and on the CPU). Ultralytics' own merge takes 2 to 40 ms of a 0.36 to 3.5 s predict: "
           "the swap gives 0.97x to 1.02x end to end. Do not pitch this as faster. fastpipo_merge_ms_mean is the time spent "
           "inside the merge call."),
)
def mosaic(ctx: Context):
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import ops

    p = ctx.params
    model = YOLO(str(next(Path(ctx.data("visdrone-yolo26n")).glob("*.pt"))))
    images = builders._find_images_dir(Path(ctx.data("visdrone-det-val")))
    on_gpu = ctx.device != "cpu" and torch.cuda.is_available()
    sync = torch.cuda.synchronize if on_gpu else None
    stats = {k: {"seconds": 0.0, "rows": 0, "calls": 0} for k in ("fastpipo_registered", "ultralytics")}

    def timed(fn, key):
        def run(predictions, *a, **k):
            if sync:
                sync()
            t = time.perf_counter()
            out = fn(predictions, *a, **k)
            if sync:
                sync()
            st = stats[key]
            st["seconds"] += time.perf_counter() - t
            st["rows"] += sum(len(pr["bboxes"]) for pr in predictions if "bboxes" in pr)
            st["calls"] += 1
            return out
        return run

    reference = ops.merge_tiles
    try:
        for grid in p["grids"]:
            stems = densest(images, grid * grid)
            tiles_img = [cv2.imread(str(images / f"{s}.jpg")) for s in stems]
            img = np.vstack([np.hstack(tiles_img[r * grid : (r + 1) * grid]) for r in range(grid)])
            kw = dict(tile=TILE, conf=p["conf"], verbose=False, device=ctx.device)

            def plain(img=img, kw=kw):
                fpu.unregister()
                ops.merge_tiles = timed(reference, "ultralytics")
                try:
                    return len(model.predict(img, **kw)[0].boxes)
                finally:
                    ops.merge_tiles = reference

            def adapted(img=img, kw=kw):
                fpu.register()
                ops.merge_tiles = timed(fpu.merge_tiles_payloads, "fastpipo_registered")
                try:
                    return len(model.predict(img, **kw)[0].boxes)
                finally:
                    fpu.unregister()

            def check(plain=plain, adapted=adapted):
                n = plain()
                if adapted() != n:
                    raise AssertionError("predict with the shim registered finds other boxes than without")
                for st in stats.values():
                    st.update(seconds=0.0, rows=0, calls=0)
                return "equal"

            def extra(img=img):
                return {**{f"{k}_merge_ms_mean": 1000 * v["seconds"] / max(v["calls"], 1) for k, v in stats.items()},
                        "raw_rows_per_predict": stats["ultralytics"]["rows"] / max(stats["ultralytics"]["calls"], 1)}

            yield Case(f"{grid}x{grid} mosaic {img.shape[1]}x{img.shape[0]} device={ctx.device}",
                       {"grid": grid, "shape_hw": [img.shape[0], img.shape[1]], "device": ctx.device},
                       {"fastpipo_registered": adapted, "ultralytics": plain}, check=check, extra=extra,
                       sync_names=("fastpipo_registered", "ultralytics") if on_gpu else ())
    finally:
        ops.merge_tiles = reference
        fpu.unregister()
