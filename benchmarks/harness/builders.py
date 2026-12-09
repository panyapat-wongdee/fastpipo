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
