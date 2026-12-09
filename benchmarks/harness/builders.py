"""Builder functions of the derived catalogue inputs. Each takes
``{"inputs": {id: Path}, "out_dir": Path, "spec": dict, "device": str}`` and writes into ``out_dir``."""

from __future__ import annotations

from pathlib import Path


def _find_images_dir(root: Path) -> Path:
    """The ``images`` directory of an unpacked dataset (VisDrone zips keep it under a named folder)."""
    for candidate in (root / "images", *sorted(root.glob("*/images"))):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"no images directory under {root}")


def mosaic(ctx) -> None:
    """Stitch ``rows * cols`` same-sized images into one grid, row-major (stands in for one large aerial image).

    Every pixel comes from a real image, so detections stay realistic; only the seams are artificial.
    spec: ``source`` (catalogue id), ``images`` (file stems, in grid order), ``rows``, ``cols``, ``out`` (file name).
    """
    from PIL import Image

    spec = ctx["spec"]
    rows, cols, names = spec["rows"], spec["cols"], spec["images"]
    if len(names) != rows * cols:
        raise ValueError(f"a {rows}x{cols} mosaic needs {rows * cols} images, got {len(names)}")
    images_dir = _find_images_dir(Path(ctx["inputs"][spec["source"]]))
    tiles = []
    for name in names:
        path = images_dir / f"{name}.jpg"
        if not path.is_file():
            raise FileNotFoundError(f"{name}: no {path}")
        tiles.append(Image.open(path).convert("RGB"))
    width, height = tiles[0].size
    if any(t.size != (width, height) for t in tiles):
        raise ValueError("all images of a mosaic must have the same size")
    canvas = Image.new("RGB", (width * cols, height * rows))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas.paste(tile, (c * width, r * height))
    canvas.save(Path(ctx["out_dir"]) / spec["out"], quality=95)


def image_path(inputs, entry) -> Path:
    """The image file of ``entry = {"source": id, "stem": name}``: a dataset image, or the ``mosaic.jpg`` of a mosaic."""
    root = Path(inputs[entry["source"]])
    if (root / "mosaic.jpg").is_file():
        return root / "mosaic.jpg"
    path = _find_images_dir(root) / f"{entry['stem']}.jpg"
    if not path.is_file():
        raise FileNotFoundError(f"{entry['stem']}: no {path}")
    return path


def captures(ctx) -> None:
    """Run the model once per image through the array-native sliced pipeline and save its raw per-tile outputs.

    One ``real_<stem>.npz`` per image holds the inputs of ``fpp.merge_tiles`` (boxes, scores, class_ids, tile_counts,
    tile_offsets, full_shape): the ``real`` box sets of the merge benchmarks.
    spec: ``model`` (catalogue id; ``best.pt`` or ``model`` file inside), ``images`` (list of ``{source, stem}``),
    ``conf``, ``image_size``, ``slice_size``, ``overlap``, ``batch_size``.
    """
    import numpy as np

    from . import models
    from .sliced import sliced_merge

    spec = ctx["spec"]
    weights = next(Path(ctx["inputs"][spec["model"]]).glob("*.pt"))
    model = models.load_model(weights, ctx["device"], spec["conf"], spec["image_size"])
    kw = dict(slice_size=spec["slice_size"], overlap=spec["overlap"], batch_size=spec["batch_size"])
    for entry in spec["images"]:
        image = models.load_image(image_path(ctx["inputs"], entry))
        sliced_merge(image, model, **kw)  # warm-up
        _, raw = sliced_merge(image, model, return_raw=True, **kw)
        np.savez(Path(ctx["out_dir"]) / f"real_{entry['stem']}.npz", **{k: np.asarray(v) for k, v in raw.items()})


def val_ranking(ctx) -> None:
    """Raw box count of one whole-image pass for every image of a dataset's validation folder, as ``val_counts.json``.

    spec: ``source`` (dataset id), ``model`` (catalogue id), ``imgsz``, ``conf``, ``max_det``. The densest images are
    the ones the fusion benchmarks use (a model trained for the domain gives realistic box counts).
    """
    import json

    import cv2
    from ultralytics import YOLO

    spec = ctx["spec"]
    model = YOLO(str(next(Path(ctx["inputs"][spec["model"]]).glob("*.pt"))))
    folder = _find_images_dir(Path(ctx["inputs"][spec["source"]]))
    counts = {}
    for f in sorted(folder.glob("*.jpg")):
        image = cv2.imread(str(f))
        r = model.predict(image, imgsz=spec["imgsz"], conf=spec["conf"], max_det=spec["max_det"], verbose=False)[0]
        counts[f.stem] = {"raw_boxes": int(len(r.boxes)), "shape_hw": list(image.shape[:2])}
    (Path(ctx["out_dir"]) / "val_counts.json").write_text(json.dumps(counts, indent=1))
