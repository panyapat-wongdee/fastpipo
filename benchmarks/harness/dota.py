"""DOTA inputs of the oriented-box benchmarks: the DOTA8 images and their mosaics, the validation split, and the raw
per-tile oriented boxes of a model on them (ported from ``obb_step0.py`` and ``bench_obb.py``)."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np


def dota8_images(root):
    """``(stem, BGR image)`` of the eight DOTA8 images, sorted by path. ``root`` is the unpacked ``dota8`` input."""
    import cv2

    root = Path(root)
    base = next((b for b in (root, root / "dota8") if (b / "images").is_dir()), None)
    if base is None:
        raise FileNotFoundError(f"no images directory under {root}")
    files = sorted(glob.glob(str(base / "images" / "*" / "*.jpg")))
    return [(Path(f).stem, cv2.imread(f)) for f in files]


def val_dir(root) -> Path:
    """The DOTA-v1.0 validation images of the unpacked ``dota-v1`` input."""
    found = sorted(Path(root).glob("**/images/val"))
    if not found:
        raise FileNotFoundError(f"no images/val directory under {root}")
    return found[0]


def mosaic(images, k):
    rows = [np.concatenate(images[r * k:(r + 1) * k], axis=1) for r in range(k)]
    return np.concatenate(rows, axis=0)


def build_inputs(images):
    """The singles, two 2x2 mosaics of consecutive images and one 4x4 mosaic that repeats them (as in step 0)."""
    imgs = [img for _, img in images]
    m2 = [(f"mosaic2x2_{i}", mosaic(imgs[i * 4:(i + 1) * 4], 2)) for i in range(2)]
    m4 = [("mosaic4x4", mosaic([imgs[i % len(imgs)] for i in range(16)], 4))]
    return list(images) + m2 + m4


def capture(model, image, *, tile=512, imgsz=640, conf=0.1, batch=8):
    """Raw (unshifted) per-tile oriented boxes of ``image``: corners f32, scores f32, classes, counts, offsets."""
    import fastpipo as fpp

    tiles = fpp.tile_grid(image.shape[:2], tile, overlap_px=int(0.2 * tile), semantics="supervision")
    crops = fpp.crop_tiles(image, tiles)
    corners, scores, classes, counts = [], [], [], []
    for start in range(0, len(crops), batch):
        res = model.predict(crops[start : start + batch], imgsz=imgsz, conf=conf, verbose=False)
        for r in res:
            corners.append(r.obb.xyxyxyxy.cpu().numpy().astype(np.float32).reshape(-1, 4, 2))
            scores.append(r.obb.conf.cpu().numpy().astype(np.float32))
            classes.append(r.obb.cls.cpu().numpy().astype(np.int64))
            counts.append(len(scores[-1]))
    return {
        "corners": np.concatenate(corners), "scores": np.concatenate(scores), "classes": np.concatenate(classes),
        "counts": np.asarray(counts, dtype=np.int64), "offsets": np.asarray(tiles.offsets, dtype=np.int64),
    }


def captures(ctx) -> None:
    """Builder of ``dota-captures``: raw boxes of ``yolo26n-obb`` on the DOTA8 inputs and on every validation image.

    Writes ``dota8/<name>.npz`` (the 8 images and 3 mosaics), ``val/<stem>.npz`` and ``val_counts.json`` (raw boxes,
    shape and tiles per validation image). The model was trained on the train split, not on validation.
    """
    from ultralytics import YOLO

    import cv2

    spec = ctx["spec"]
    kw = {k: spec[k] for k in ("tile", "imgsz", "conf", "batch")}
    weights = next(Path(ctx["inputs"][spec["model"]]).glob("*.pt"))
    model = YOLO(str(weights))
    out = Path(ctx["out_dir"])
    (out / "dota8").mkdir()
    (out / "val").mkdir()
    for name, image in build_inputs(dota8_images(ctx["inputs"]["dota8"])):
        capture(model, image, **kw)  # warm-up
        np.savez(out / "dota8" / f"{name}.npz", **capture(model, image, **kw))
    counts = {}
    for f in sorted(val_dir(ctx["inputs"]["dota-v1"]).glob("*.jpg")):
        image = cv2.imread(str(f))
        raw = capture(model, image, **kw)
        np.savez(out / "val" / f"{f.stem}.npz", **raw)
        counts[f.stem] = {"raw_boxes": int(len(raw["scores"])), "shape_hw": list(image.shape[:2]),
                          "tiles": int(len(raw["counts"]))}
    (out / "val_counts.json").write_text(json.dumps(counts, indent=1))
