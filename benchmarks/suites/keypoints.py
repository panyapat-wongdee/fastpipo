"""What OKS NMS does at a tile seam (ported from the ``seam`` part of ``bench_keypoints.py``).

A count, not a time. People are synthetic skeletons (17 joints) on a 1280x1280 image cut into four 712 px tiles with 144 px
overlap (20 %). A person is detected in a tile when at least 60 % of its joints lie inside; joints outside are clamped to the
tile border (a truncated, partial skeleton) and the score drops with the share of joints cut. The tally says how many people
survive twice or are lost under a box NMS and under OKS NMS at several thresholds. A person cut by a tile border can survive
twice under OKS (partial skeleton), which the documentation points to this count for. Synthetic skeletons are not evidence
about a real pose model.
"""

from __future__ import annotations

import numpy as np

from benchmarks.harness.registry import Case, Context, benchmark


def seam_scene(rng, people, image=1280, tile=712):
    """Tile-coordinate keypoints, scores, the person id of every row, rows per tile and tile offsets."""
    starts = [0, image - tile]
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
            kpts.append(np.clip(local[p], 0, tile - 1) + rng.normal(0, 1.5, (17, 2)))
            scores.append(float(share[p] * rng.uniform(0.7, 1.0)))
            owner.append(p)
            rows += 1
        counts.append(rows)
    return (np.array(kpts, np.float32), np.array(scores), np.array(owner), np.array(counts), np.array(offsets))


@benchmark(
    name="keypoints.seam.synthetic", level="postprocess", suites=("quick",), params={"people": (100, 400)},
    smoke_params={"people": (30,)},
    notes=("Counts, not times: rows kept, people kept twice or more, people lost, for a box NMS and for OKS NMS at several "
           "thresholds, on synthetic skeletons cut by a tile seam."),
)
def seam(ctx: Context):
    import fastpipo as fpp

    rng = np.random.default_rng(3)
    for people in ctx.params["people"]:
        kpts, scores, owner, counts, offsets = seam_scene(rng, people)
        ext = np.concatenate([kpts.min(1), kpts.max(1)], axis=1).astype(np.float32)
        seen = np.bincount(owner, minlength=people)

        def tally(keep, owner=owner, seen=seen, people=people):
            kept = np.bincount(owner[keep], minlength=people)
            return {"kept_rows": int(len(keep)), "people_kept_twice_or_more": int((kept >= 2).sum()),
                    "people_lost": int(((kept == 0) & (seen > 0)).sum())}

        def extra(ext=ext, kpts=kpts, scores=scores, counts=counts, offsets=offsets, tally=tally, seen=seen,
                  people=people, owner=owner):
            out = {"people": people, "detections": int(len(owner)), "people_in_two_or_more_tiles": int((seen >= 2).sum())}
            for name, kw in [
                ("box_nms_iou0.5", dict(method="nms", threshold=0.5)),
                ("box_nms_iou0.3", dict(method="nms", threshold=0.3)),
                ("oks_nms_0.9", dict(method="nms", metric="oks", threshold=0.9, keypoints=kpts)),
                ("oks_nms_0.5", dict(method="nms", metric="oks", threshold=0.5, keypoints=kpts)),
                ("oks_nms_0.3", dict(method="nms", metric="oks", threshold=0.3, keypoints=kpts)),
            ]:
                out[name] = tally(fpp.merge_tiles(ext, scores, tile_counts=counts, tiles=offsets, **kw).keep)
            return out

        yield Case(f"{people} people, 1280x1280, tiles 712, overlap 144 px (20%)", {"people": people}, {},
                   check=lambda: "unchecked", extra=extra)
