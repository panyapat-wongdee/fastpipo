"""v0.3 step 0: is OBB postprocessing in supervision slow enough to be worth a C++ path?

Runs a DOTA-trained OBB model (Ultralytics yolo26n-obb, weights not committed) on tiles of DOTA8
images and 2x2 / 4x4 mosaics of them, collects the raw per-tile oriented boxes shifted to image
coordinates (as InferenceSlicer does), then times, on the same boxes:

- supervision 0.32.3 ``Detections.with_nms`` / ``with_nmm`` on oriented boxes (``data["xyxyxyxy"]``)
- the same calls on the axis-aligned envelopes only (supervision's HBB path), for scale
- FastPiPo greedy NMM / NMS on the envelopes (HBB, supervision semantics), for scale
- model inference per image (batched tiles), for the end-to-end share

No FastPiPo OBB code exists yet; this only measures the reference. Median and p95 in ms.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
from bench_common import cuda_sync, interleaved, start_report, summarize, write_report  # noqa: E402


def load_images(folder):
    import cv2

    files = sorted(glob.glob(str(Path(folder) / "images" / "*" / "*.jpg")))
    return [(Path(f).stem, cv2.imread(f)) for f in files]


def mosaic(images, k):
    rows = [np.concatenate(images[r * k:(r + 1) * k], axis=1) for r in range(k)]
    return np.concatenate(rows, axis=0)


def build_inputs(images):
    single = [(name, img) for name, img in images]
    imgs = [img for _, img in images]
    m2 = [(f"mosaic2x2_{i}", mosaic(imgs[i * 4:(i + 1) * 4], 2)) for i in range(2)]
    m4 = [("mosaic4x4", mosaic([imgs[i % len(imgs)] for i in range(16)], 4))]
    return single + m2 + m4


def predict_tiles(model, image, tile, imgsz, conf, batch):
    tiles = fpp.tile_grid(image.shape[:2], tile, overlap_px=int(0.2 * tile), semantics="supervision")
    crops = fpp.crop_tiles(image, tiles)
    corners, scores, classes = [], [], []
    for start in range(0, len(crops), batch):
        res = model.predict(crops[start:start + batch], imgsz=imgsz, conf=conf, verbose=False)
        for r, (x, y) in zip(res, tiles.offsets[start:start + batch].tolist()):
            c = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            corners.append(c + np.array([x, y], dtype=np.float32))
            scores.append(r.obb.conf.cpu().numpy())
            classes.append(r.obb.cls.cpu().numpy().astype(np.int64))
    return np.concatenate(corners), np.concatenate(scores), np.concatenate(classes), tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(Path.home() / "datasets/dota8"))
    ap.add_argument("--model", default=str(Path.home() / "datasets/models/yolo26n-obb.pt"))
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--out", default="benchmarks/results/v0.3_step0/obb_step0.json")
    args = ap.parse_args()

    import supervision as sv
    from ultralytics import YOLO

    model = YOLO(args.model)
    report = start_report({k: v for k, v in vars(args).items() if k not in ("data", "model")} |
                          {"model": Path(args.model).name, "dataset": "DOTA8 (Ultralytics) and mosaics"})
    for name, image in build_inputs(load_images(args.data)):
        predict_tiles(model, image, args.tile, args.imgsz, args.conf, args.batch)  # warm-up
        corners, scores, classes, tiles = predict_tiles(model, image, args.tile, args.imgsz, args.conf, args.batch)
        n = len(scores)
        env = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)
        obb = sv.Detections(xyxy=env.astype(np.float32), confidence=scores, class_id=classes,
                            data={"xyxyxyxy": corners})
        hbb = sv.Detections(xyxy=env.astype(np.float32), confidence=scores, class_id=classes)

        variants = {
            "infer_tiles": lambda: predict_tiles(model, image, args.tile, args.imgsz, args.conf, args.batch),
            "sv_obb_nms": lambda: obb.with_nms(threshold=0.5),
            "sv_obb_nmm": lambda: obb.with_nmm(threshold=0.5),
            "sv_hbb_nms": lambda: hbb.with_nms(threshold=0.5),
            "sv_hbb_nmm": lambda: hbb.with_nmm(threshold=0.5),
            "fpp_hbb_nms_sv": lambda: fpp.nms(env, scores, classes, threshold=0.5, semantics="supervision").keep,
            "fpp_hbb_greedy_nmm_sv": lambda: fpp.greedy_nmm(env, scores, classes, threshold=0.5,
                                                            semantics="supervision"),
        }
        samples = interleaved(variants, 2, args.repeats, sync_names=("infer_tiles",), sync=cuda_sync)
        row = {"image": name, "shape_hw": list(image.shape[:2]), "tiles": len(tiles), "raw_boxes": n,
               "variants": {k: summarize(v) for k, v in samples.items()}}
        report["results"].append(row)
        med = {k: v["median_ms"] for k, v in row["variants"].items()}
        print(f"{name:28s} {image.shape[0]}x{image.shape[1]} tiles {len(tiles):3d} boxes {n:5d} | "
              + " ".join(f"{k} {v:.1f}" for k, v in med.items()), flush=True)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
