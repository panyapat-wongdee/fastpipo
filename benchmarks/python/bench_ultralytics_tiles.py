"""Timing of the v0.16 Ultralytics tile merge against ``ultralytics.utils.ops.merge_tiles`` (8.4.222).

Record only: v0.16 has no speed gate (equality with the reference is the gate, see tests/python/golden/). Parts:

- kernel (``--part kernel``, level 1): ``_core.tile_fragments`` against the reference's N x T broadcast expression
  written in NumPy.
- merge (``--part merge``, level 2): ``fpp.merge_tiles(semantics="ultralytics")`` on arrays and
  the test shim ``ultralytics_shim.merge_tiles_payloads`` on torch payloads, each against ``ops.merge_tiles`` on the same
  payloads, on synthetic boxes cut by a 3840 x 2160 / tile 640 layout (``uniform`` and ``clustered`` datasets), CPU.
  The reference is timed with the torch default thread count and with one thread (FastPiPo is single-threaded).
- mosaic (``--part mosaic``, level 3 on large images): the densest 1920 x 1080 VisDrone validation images (by annotation
  count) tiled into a ``G x G`` mosaic (``--mosaic-grid 2 3``: 3840 x 2160 and 5760 x 3240), ``predict(tile=640)`` with
  and without ``register()`` on ``--device``; also the seconds spent inside the merge call, and the raw rows it merges.
- e2e (``--part e2e``, level 3): ``model.predict(image, tile=640)`` with and without ``register()`` on VisDrone images
  with a VisDrone-fine-tuned model (``--weights``, never committed), on the device of ``--device``. Inference is the
  same in both runs; the difference is the merge.

Median and p95 in ms; variants interleaved; machine, versions and thread count in the JSON.

    python benchmarks/python/bench_ultralytics_tiles.py --part all --out benchmarks/results/v0.16/ultralytics_tiles.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests" / "python" / "golden"))

import fastpipo as fpp  # noqa: E402
from bench_common import interleaved, start_report, summarize, write_report  # noqa: E402
from benchmarks.harness import synthetic  # noqa: E402
from fastpipo import _core  # noqa: E402
from benchmarks.harness import ultralytics_shim as fpu  # noqa: E402  (the shim moved to tests/python/golden when the adapter left the package)

SHAPE, TILE = (2160, 3840), 640


def row(report, level, name, case, samples, extra=None):
    stats = {k: summarize(v) for k, v in samples.items()}
    entry = {"level": level, "name": name, "case": case, "stats": stats}
    if extra:
        entry["extra"] = extra
    report["results"].append(entry)
    cells = ", ".join(f"{k} {v['median_ms']:.3f} ({v['p95_ms']:.3f})" for k, v in stats.items())
    print(f"[{level}] {name} {case}: {cells}", flush=True)


def objects_of(name, n):
    arr = getattr(synthetic, name)(n, image_wh=(SHAPE[1], SHAPE[0]), seed=0)
    arr = synthetic.distinct_scores(arr[:, :6], seed=0)
    x1, y1, x2, y2 = arr[:, 0].astype(np.float64), arr[:, 1].astype(np.float64), arr[:, 2].astype(np.float64), arr[:, 3].astype(np.float64)
    return (x1 + x2) / 2, (y1 + y2) / 2, np.maximum(x2 - x1, 1), np.maximum(y2 - y1, 1), arr[:, 5].astype(np.int64), arr[:, 4].astype(np.float64)


def scene(name, n):
    from benchmarks.harness import ultralytics_payloads as utr
    from ultralytics.data.utils import tile_windows

    windows = tile_windows(SHAPE, TILE, 0.2)
    pls = utr.payloads(np.random.default_rng(0), windows, SHAPE, kind="xyxy", objects=objects_of(name, n), min_visible=0.25)
    return windows, pls, utr.flatten(pls, windows)


def fragments_numpy(ext, own, windows, width, height):
    """The reference's broadcast expression (candidates, then the N x T inside test), in NumPy."""
    f32 = np.float32
    border = np.array([0, 0, width, height], f32)
    own_rows = windows[own]
    cand = (np.concatenate([ext[:, :2] <= own_rows[:, :2] + f32(2), ext[:, 2:] >= own_rows[:, 2:] - f32(2)], 1) & (own_rows != border)).any(1)
    out = np.zeros(len(ext), bool)
    if cand.any():
        e = ext[cand, None]
        inside = np.concatenate([windows[:, :2] + f32(2) < e[..., :2], windows[:, 2:] - f32(2) > e[..., 2:]], -1) | (windows == border)
        out[cand] = inside.all(-1).any(1)
    return out


def part_kernel(report, args):
    for name in ("uniform", "clustered"):
        for n in (1000, 5000, 20000):
            windows, pls, flat = scene(name, n)
            win32 = np.asarray(windows, np.float32)
            own = np.repeat(np.arange(len(windows)), flat["tile_counts"]).astype(np.int64)
            ext = flat["boxes"].astype(np.float32) + np.concatenate([win32[own, :2]] * 2, 1)
            ext = np.ascontiguousarray(ext)
            assert np.array_equal(_core.tile_fragments(ext, own, win32, float(SHAPE[1]), float(SHAPE[0])),
                                  fragments_numpy(ext, own, win32, SHAPE[1], SHAPE[0]))
            row(report, "kernel", "tile_fragments", f"{name} N={len(ext)} T={len(windows)}",
                interleaved({"fastpipo_core_tile_fragments": lambda: _core.tile_fragments(ext, own, win32, float(SHAPE[1]), float(SHAPE[0])),
                             "numpy_broadcast": lambda: fragments_numpy(ext, own, win32, SHAPE[1], SHAPE[0])},
                            args.warmup, args.repeat))


def part_merge(report, args):
    import torch
    from ultralytics.utils.ops import merge_tiles as reference

    default_threads = torch.get_num_threads()
    for name in ("uniform", "clustered"):
        for n in (1000, 2000, 5000, 20000):
            windows, pls, flat = scene(name, n)
            tiles = fpp.tile_grid(SHAPE, TILE, semantics="ultralytics")
            kw = dict(tile_counts=flat["tile_counts"], tiles=tiles)
            arrays = lambda: fpp.merge_tiles(flat["boxes"], flat["scores"], flat["class_ids"], **kw)  # noqa: E731
            payloads = lambda: fpu.merge_tiles_payloads(pls, windows, SHAPE, 0.7, False, 300)  # noqa: E731
            ref = lambda: reference(pls, windows, SHAPE, 0.7, False, 300)  # noqa: E731
            assert np.array_equal(flat["tag"][arrays().keep], ref()["tag"].numpy())
            for threads in sorted({1, default_threads}):
                torch.set_num_threads(threads)
                case = f"{name} N={len(flat['boxes'])} T={len(windows)}, torch threads {threads}"
                row(report, "merge", "merge_tiles", case,
                    interleaved({"fastpipo_merge_tiles_arrays": arrays, "fastpipo_merge_tiles_payloads": payloads,
                                 "ultralytics_ops_merge_tiles": ref}, args.warmup, args.repeat),
                    extra={"rows": int(len(flat["boxes"])), "kept": int(len(ref()["tag"]))})
            torch.set_num_threads(default_threads)


def part_e2e(report, args):
    import torch
    from ultralytics import YOLO

    model = YOLO(args.weights)
    images = sorted(Path(args.images).glob("*.jpg"))
    chosen = [p for p in images if p.stem in args.image_ids] or images[:3]
    device = args.device
    sync = torch.cuda.synchronize if device != "cpu" and torch.cuda.is_available() else None
    for path in chosen:
        import cv2

        img = cv2.imread(str(path))
        kw = dict(tile=TILE, conf=args.conf, verbose=False, device=device)
        original = fpu.register()
        fpu.unregister()

        def plain():
            fpu.unregister()
            r = model.predict(img, **kw)[0]
            return len(r.boxes)

        def adapted():
            fpu.register()
            try:
                r = model.predict(img, **kw)[0]
            finally:
                fpu.unregister()
            return len(r.boxes)

        n = plain()
        assert adapted() == n
        row(report, "e2e", "predict(tile=640)", f"{path.stem} {img.shape[1]}x{img.shape[0]} boxes={n} device={device}",
            interleaved({"fastpipo_registered": adapted, "ultralytics": plain}, args.warmup, args.repeat,
                        sync_names=("fastpipo_registered", "ultralytics"), sync=sync),
            extra={"boxes": n})
        del original


def densest(images_dir, count):
    """Stems of the ``count`` densest 1920 x 1080 images of the VisDrone validation set (by annotation lines)."""
    from PIL import Image

    ann = Path(images_dir).parent / "annotations"
    ranked = sorted(((sum(1 for _ in open(a)), a.stem) for a in ann.glob("*.txt")), reverse=True)
    out = []
    for n, stem in ranked:
        if Image.open(Path(images_dir) / f"{stem}.jpg").size == (1920, 1080):
            out.append(stem)
        if len(out) == count:
            break
    return out


def part_mosaic(report, args):
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import ops

    model = YOLO(args.weights)
    sync = torch.cuda.synchronize if args.device != "cpu" and torch.cuda.is_available() else None
    stats = {k: {"seconds": 0.0, "rows": 0, "calls": 0} for k in ("fastpipo_registered", "ultralytics")}
    import time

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
            st["rows"] += sum(len(p["bboxes"]) for p in predictions if "bboxes" in p)
            st["calls"] += 1
            return out

        return run

    reference = ops.merge_tiles
    for grid in args.mosaic_grid:
        stems = densest(args.images, grid * grid)
        tiles_img = [cv2.imread(str(Path(args.images) / f"{s}.jpg")) for s in stems]
        img = np.vstack([np.hstack(tiles_img[r * grid : (r + 1) * grid]) for r in range(grid)])
        kw = dict(tile=TILE, conf=args.conf, verbose=False, device=args.device)

        def plain():
            fpu.unregister()
            ops.merge_tiles = timed(reference, "ultralytics")
            try:
                return len(model.predict(img, **kw)[0].boxes)
            finally:
                ops.merge_tiles = reference

        def adapted():
            fpu.register()
            ops.merge_tiles = timed(fpu.merge_tiles_payloads, "fastpipo_registered")
            try:
                return len(model.predict(img, **kw)[0].boxes)
            finally:
                fpu.unregister()

        n = plain()
        assert adapted() == n
        for st in stats.values():
            st.update(seconds=0.0, rows=0, calls=0)
        samples = interleaved({"fastpipo_registered": adapted, "ultralytics": plain}, args.warmup, args.repeat,
                              sync_names=("fastpipo_registered", "ultralytics"), sync=sync)
        row(report, "mosaic", "predict(tile=640)", f"{grid}x{grid} mosaic {img.shape[1]}x{img.shape[0]} boxes={n} device={args.device}",
            samples, extra={"boxes": n, **{f"{k}_merge_ms_mean": 1000 * v["seconds"] / max(v["calls"], 1) for k, v in stats.items()},
                            "raw_rows_per_predict": stats["ultralytics"]["rows"] / max(stats["ultralytics"]["calls"], 1)})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["kernel", "merge", "e2e", "mosaic", "all"], default="all")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--weights", default=str(Path.home() / "datasets/models/visdrone-yolo26n.pt"))
    ap.add_argument("--images", default=str(Path.home() / "datasets/VisDrone2019-DET-val/images"))
    ap.add_argument("--image-ids", nargs="*", default=["0000295_02000_d_0000031"])
    ap.add_argument("--mosaic-grid", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--out", default="benchmarks/results/v0.16/ultralytics_tiles.json")
    args = ap.parse_args()
    report = start_report({"repeat": args.repeat, "warmup": args.warmup, "tile": TILE, "image_shape": SHAPE,
                           "fastpipo_threads": 1, "device": args.device, "conf": args.conf})
    if args.part in ("kernel", "all"):
        part_kernel(report, args)
    if args.part in ("merge", "all"):
        part_merge(report, args)
    if args.part in ("e2e", "all"):
        part_e2e(report, args)
    if args.part in ("mosaic", "all"):
        part_mosaic(report, args)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
