"""Capture raw per-tile model outputs for the `real` box sets of levels 1 and 2.

Runs the model once per image through the array-native pipeline and saves, per image,
``real_<stem>.npz`` with the inputs of ``fpp.merge_tiles`` (boxes, scores, class_ids,
tile_counts, tile_offsets, full_shape). Output goes under --out-dir, outside the repository.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--slice-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    import bench_common as bc
    from array_native_sliced import sliced_merge

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = bc.load_model(args.model, args.device, args.conf, args.image_size)
    for path in args.images:
        image = bc.load_image(path)
        sliced_merge(image, model, slice_size=args.slice_size, overlap=args.overlap, batch_size=args.batch_size)  # warm-up
        _, raw = sliced_merge(
            image, model, slice_size=args.slice_size, overlap=args.overlap,
            batch_size=args.batch_size, return_raw=True,
        )
        target = out_dir / f"real_{Path(path).stem}.npz"
        np.savez(target, **{k: np.asarray(v) for k, v in raw.items()})
        print(f"{target.name}: {raw['boxes'].shape[0]} raw boxes, {len(raw['tile_counts'])} tiles", flush=True)


if __name__ == "__main__":
    main()
