"""Stitch real images into a grid to stand in for one large aerial image.

VisDrone images are at most 1920x1080, while drone stills and satellite crops
used with tiled inference are often 20 MP or more. A 4x4 grid of 1360x765
VisDrone images is 5440x3060 (about 16.6 MP). Detections stay realistic
because every pixel comes from a real image; only the seams between source
images are artificial.

    python make_mosaic.py --rows 4 --cols 4 --out mosaic_4x4.jpg img1.jpg ... img16.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--cols", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    needed = args.rows * args.cols
    if len(args.images) != needed:
        parser.error(f"need exactly {needed} images for a {args.rows}x{args.cols} grid, got {len(args.images)}")

    tiles = [Image.open(p).convert("RGB") for p in args.images]
    width, height = tiles[0].size
    if any(t.size != (width, height) for t in tiles):
        parser.error("all images must have the same size")

    mosaic = Image.new("RGB", (width * args.cols, height * args.rows))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, args.cols)
        mosaic.paste(tile, (c * width, r * height))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mosaic.save(out, quality=95)
    print(f"wrote {out} ({mosaic.width}x{mosaic.height})")


if __name__ == "__main__":
    main()
