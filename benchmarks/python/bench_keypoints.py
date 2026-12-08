"""Timing of the v0.14 keypoint functions against the reference code, and the tile-seam measurement.

Record only: v0.14 has no speed gate (equality with the reference is the gate, see tests/python/golden/). Parts:

- kernel (``--part kernel``): ``_core.oks_nms_f32`` and ``_core.soft_oks_nms_f32`` against mmpose's ``oks_nms`` and
  ``soft_oks_nms`` (the ``kpts_db`` dict list built outside the timed region); ``_core.heatmap_argmax`` against the torch
  operations it replaces (``F.interpolate(bicubic)`` + ``argmax``) for one ROI of 17 keypoints.
- full call (``--part full``): ``fpp.oks_nms`` / ``fpp.soft_oks_nms`` (with input checks and result arrays) against mmpose;
  ``fpp.decode_keypoint_rcnn`` against ``keypointrcnn_inference`` + ``resize_keypoints`` (torch with ``--threads`` threads);
  ``fastpipo.supervision.key_points_with_nms`` against ``KeyPoints.with_nms``.
- seam (``--part seam``): synthetic people on a 2 x 2 grid of 712 px tiles on a 1280 px image (144 px, 20 % overlap), truncated skeletons at tile borders;
  how many people survive the merge twice or not at all with ``merge_tiles(metric="oks")`` and with box NMS.

Level 3 (a real pose model end to end) is not part of this script: it needs weights that are never committed.
Median and p95 in ms; variants interleaved; machine, versions and thread count in the JSON.

    python benchmarks/python/bench_keypoints.py --part all --out benchmarks/results/v0.14/keypoints.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "python" / "golden"))

import fastpipo as fpp  # noqa: E402
from bench_common import interleaved, start_report, summarize, write_report  # noqa: E402
from fastpipo import _core, _keypoints  # noqa: E402


def row(report, level, name, case, samples, **extra):
    stats = {k: summarize(v) for k, v in samples.items()}
    report["results"].append({"level": level, "name": name, "case": case, "stats": stats, **extra})
    cells = ", ".join(f"{k} {v['median_ms']:.3f} ({v['p95_ms']:.3f})" for k, v in stats.items())
    print(f"[{level}] {name} {case}: {cells}", flush=True)


def skeleton_case(n, k=17, seed=0, group=6):
    """Jittered skeleton clusters (the generator of the OKS goldens): float32 keypoints, float64 scores and areas."""
    import oks_cases

    return oks_cases.cluster_case(n, k, seed, group=group)


def reps(args, n):
    """mmpose is O(N^2) Python: fewer repeats for the large cases."""
    return (args.repeat, args.warmup) if n < 2000 else (args.slow_repeat, 0)


def part_oks(report, args, level):
    import mmpose_reference

    mm = mmpose_reference.load()
    for n in (100, 1000, 5000):
        kpts, scores, areas = skeleton_case(n)
        db = mmpose_reference.to_kpts_db(kpts, scores, areas)
        order = np.ascontiguousarray(np.argsort(scores, kind="stable")[::-1], dtype=np.int64)
        vars_ = np.ascontiguousarray((_keypoints._COCO_SIGMAS * 2) ** 2)
        rep, warm = reps(args, n)
        if level == "kernel":
            variants = {
                "fastpipo_core_oks_nms": lambda: _core.oks_nms_f32(kpts, order, areas, vars_, 0.7, None, False),
                "mmpose_oks_nms": lambda: mm.oks_nms(db, 0.7),
            }
            row(report, "kernel", "oks_nms", f"N={n}, K=17, thr 0.7", interleaved(variants, warm, rep))
            variants = {
                "fastpipo_core_soft_oks_nms": lambda: _core.soft_oks_nms_f32(
                    kpts, order, np.ascontiguousarray(scores), False, areas, vars_, 0.9, 20, None, False
                ),
                "mmpose_soft_oks_nms": lambda: mm.soft_oks_nms(db, 0.9, 20),
            }
            row(report, "kernel", "soft_oks_nms", f"N={n}, K=17, max_dets 20", interleaved(variants, warm, rep))
        else:
            variants = {
                "fastpipo_oks_nms": lambda: fpp.oks_nms(kpts, scores, threshold=0.7, areas=areas),
                "mmpose_oks_nms": lambda: mm.oks_nms(db, 0.7),
            }
            row(report, "full", "oks_nms", f"N={n}, K=17, thr 0.7", interleaved(variants, warm, rep))
            variants = {
                "fastpipo_soft_oks_nms": lambda: fpp.soft_oks_nms(kpts, scores, sigma=0.9, max_det=20, areas=areas),
                "mmpose_soft_oks_nms": lambda: mm.soft_oks_nms(db, 0.9, 20),
            }
            row(report, "full", "soft_oks_nms", f"N={n}, K=17, max_dets 20", interleaved(variants, warm, rep))


def part_heatmaps(report, args, level):
    import torch
    import torch.nn.functional as F
    from torchvision.models.detection import roi_heads, transform

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(1)
    if level == "kernel":
        for side in (50, 200, 600):
            maps = rng.normal(0, 2, (17, 56, 56)).astype(np.float32)
            t = torch.from_numpy(maps)[:, None]

            def torch_path():
                r = F.interpolate(t, size=(side, side), mode="bicubic", align_corners=False)[:, 0]
                pos = r.reshape(17, -1).argmax(dim=1)
                return pos, r.reshape(17, -1).gather(1, pos[:, None])

            variants = {
                "fastpipo_core_heatmap_argmax": lambda: _core.heatmap_argmax(maps, side, side),
                "torch_interpolate_argmax": torch_path,
            }
            row(report, "kernel", "heatmap_argmax", f"17 maps 56x56 -> {side}x{side}", interleaved(variants, args.warmup, args.repeat))
        return
    sizes = [(800, 1066)]
    originals = [(480, 640)]
    for count in (10, 100):
        x1 = rng.uniform(0, 700, count)
        y1 = rng.uniform(0, 500, count)
        boxes = np.stack([x1, y1, x1 + rng.uniform(20, 300, count), y1 + rng.uniform(20, 300, count)], 1).astype(np.float32)
        maps = rng.normal(0, 2, (count, 17, 56, 56)).astype(np.float32)
        det = fpp.DetectionResult(
            boxes=boxes, scores=np.linspace(0.9, 0.1, count).astype(np.float32), class_ids=np.ones(count, np.int64),
            index=np.arange(count, dtype=np.int64),
        )
        tmaps, tboxes = torch.from_numpy(maps), [torch.from_numpy(boxes)]

        def torch_path():
            probs, _ = roi_heads.keypointrcnn_inference(tmaps, tboxes)
            return transform.resize_keypoints(probs[0], list(sizes[0]), list(originals[0]))

        variants = {
            "fastpipo_decode_keypoint_rcnn": lambda: fpp.decode_keypoint_rcnn(maps, [det], sizes, original_sizes=originals),
            "torchvision_keypointrcnn_inference": torch_path,
        }
        row(report, "full", "decode_keypoint_rcnn", f"{count} ROIs, 17 keypoints, torch {args.threads} thread(s)",
            interleaved(variants, args.warmup, args.repeat))


def part_supervision(report, args):
    import supervision as sv

    import fastpipo.supervision as fsv
    from test_adapter_supervision_keypoints import make_key_points

    for n in (100, 1000):
        kp = make_key_points(n=n, seed=2)
        variants = {
            "fastpipo_key_points_with_nms": lambda: fsv.key_points_with_nms(kp, 0.5, False, "IOU"),
            "supervision_with_nms": lambda: kp.with_nms(0.5, False, sv.OverlapMetric.IOU),
        }
        row(report, "full", "key_points_with_nms", f"N={n}, K=17", interleaved(variants, args.warmup, args.repeat))


# ---- seam ----


def seam_scene(rng, people, image=1280, tile=712):
    """People as skeletons (17 joints) on an image; per tile the skeletons a detector would output.

    A person is detected in a tile when at least 60 % of its joints lie inside; joints outside are clamped to the tile
    border (a truncated, partial skeleton) and the score drops with the share of joints cut. Returns tile-coordinate
    arrays and the person id of every row.
    """
    starts = [0, image - tile]  # two tiles per axis overlapping by 2 * tile - image = 144 px (20 % of the tile)
    offsets = [(x, y) for y in starts for x in starts]
    shape = rng.uniform(-1, 1, (people, 17, 2)) * rng.uniform(40, 90, (people, 1, 1))
    centers = rng.uniform(80, image - 80, (people, 1, 2))
    world = centers + shape
    kpts, scores, owner, counts = [], [], [], []
    for ox, oy in offsets:
        rows = 0
        local = world - np.array([ox, oy])
        inside = (local[..., 0] >= 0) & (local[..., 0] < tile) & (local[..., 1] >= 0) & (local[..., 1] < tile)
        share = inside.mean(axis=1)
        for p in np.flatnonzero(share >= 0.6):
            k = np.clip(local[p], 0, tile - 1) + rng.normal(0, 1.5, (17, 2))
            kpts.append(k)
            scores.append(float(share[p] * rng.uniform(0.7, 1.0)))
            owner.append(p)
            rows += 1
        counts.append(rows)
    return (np.array(kpts, np.float32), np.array(scores), np.array(owner), np.array(counts), np.array(offsets), people)


def part_seam(report, args):
    rng = np.random.default_rng(3)
    results = {}
    for people in (100, 400):
        kpts, scores, owner, counts, offsets, _ = seam_scene(rng, people)
        ext = np.concatenate([kpts.min(1), kpts.max(1)], axis=1).astype(np.float32)
        seen = np.bincount(owner, minlength=people)
        case = {"people": people, "detections": int(len(owner)), "people_in_two_or_more_tiles": int((seen >= 2).sum())}

        def tally(keep):
            kept = np.bincount(owner[keep], minlength=people)
            return {"kept_rows": int(len(keep)), "people_kept_twice_or_more": int((kept >= 2).sum()), "people_lost": int(((kept == 0) & (seen > 0)).sum())}

        for name, kw in [
            ("box_nms_iou0.5", dict(method="nms", threshold=0.5)),
            ("box_nms_iou0.3", dict(method="nms", threshold=0.3)),
            ("oks_nms_0.9", dict(method="nms", metric="oks", threshold=0.9, keypoints=kpts)),
            ("oks_nms_0.5", dict(method="nms", metric="oks", threshold=0.5, keypoints=kpts)),
            ("oks_nms_0.3", dict(method="nms", metric="oks", threshold=0.3, keypoints=kpts)),
        ]:
            r = fpp.merge_tiles(ext, scores, tile_counts=counts, tiles=offsets, **kw)
            case[name] = tally(r.keep)
        report["results"].append({"level": "seam", "name": "seam", "case": f"{people} people, 1280x1280, tiles 712, overlap 144 px (20%)", "stats": {}, "tally": case})
        print(f"[seam] {people} people: {case}", flush=True)
        results[people] = case


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["kernel", "full", "seam", "all"], default="all")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--slow-repeat", type=int, default=2, help="repeats for the mmpose cases with N >= 2000")
    ap.add_argument("--threads", type=int, default=1, help="threads for torch")
    ap.add_argument("--out", default="benchmarks/results/v0.14/keypoints.json")
    args = ap.parse_args()
    report = start_report({"repeat": args.repeat, "warmup": args.warmup, "slow_repeat": args.slow_repeat, "threads": args.threads,
                           "note": "record only, no speed claim, synthetic skeletons and heatmaps", "part": args.part})
    if args.part in ("kernel", "all"):
        part_oks(report, args, "kernel")
        part_heatmaps(report, args, "kernel")
    if args.part in ("full", "all"):
        part_oks(report, args, "full")
        part_heatmaps(report, args, "full")
        part_supervision(report, args)
    if args.part in ("seam", "all"):
        part_seam(report, args)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
