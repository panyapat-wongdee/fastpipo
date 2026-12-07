"""Timing of mask post-processing: FastPiPo against supervision, Ultralytics, torchvision, torch and SAHI.

Record only: v0.8 has no speed gate. Three levels are reported separately:

- kernel (``--part kernel``): mask NMS and the transitive grouping of NMM on pre-built crops against
  supervision's ``mask_non_max_suppression`` / ``mask_non_max_merge`` (dense and ``CompactMask``); the decoders
  against Ultralytics ``process_mask_native``, torchvision ``paste_masks_in_image`` and torch ``interpolate`` + argmax,
  all on CPU with ``--threads`` threads.
- full call (``--part full``): ``fastpipo.supervision.with_nms`` / ``with_nmm`` / ``with_soft_nms`` against supervision's
  own methods on masked ``Detections``; ``FastGreedyNMMPostprocess`` against SAHI's ``GreedyNMMPostprocess`` on
  predictions with masks.
- end to end (``--part e2e``): ``sv.InferenceSlicer(overlap_filter=NONE)`` + ``fastpipo.supervision.with_nmm`` against
  the slicer's own filter, with a segmentation model on a GPU (``--weights``; never committed).

- v0.12 parts: ``--part iou`` (``fpp.box_iou`` and ``fpp.mask_iou`` against supervision's ``box_iou_batch``,
  ``oriented_box_iou_batch`` and ``mask_iou_batch`` on dense masks and ``CompactMask``), ``--part modes`` (the nearest
  modes of ``resize_masks`` against torch ``interpolate(mode="nearest")`` and ``cv2.resize``) and ``--part window``
  (``resize_masks(output="crop")`` decoding one window per mask against the dense decode followed by
  ``CropMasks.from_dense``, which is the v0.8 crop path).

Median and p95 in ms; variants interleaved; machine, versions and thread count in the JSON.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
from bench_common import interleaved, start_report, summarize, write_report  # noqa: E402
from fastpipo import _core  # noqa: E402
from fastpipo import _mask_merge  # noqa: E402


def blob_masks(n, h, w, seed, scale=0.06):
    """`n` random ellipses and rectangles of about `scale * min(h, w)` clustered around a few centres."""
    rng = np.random.default_rng(seed)
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    m = np.zeros((n, h, w), bool)
    centers = rng.uniform([h * 0.2, w * 0.2], [h * 0.8, w * 0.8], size=(max(1, n // 20), 2))
    r0 = scale * min(h, w)
    for i in range(n):
        cy, cx = centers[rng.integers(len(centers))] + rng.normal(0, r0 * 2.5, 2)
        ry, rx = rng.uniform(0.5, 1.5) * r0, rng.uniform(0.5, 1.5) * r0
        y0, y1 = int(max(cy - ry, 0)), int(min(cy + ry + 1, h))
        x0, x1 = int(max(cx - rx, 0)), int(min(cx + rx + 1, w))
        if y1 <= y0 or x1 <= x0:
            continue
        sub = ((yy[y0:y1] - cy) / ry) ** 2 + ((xx[:, x0:x1] - cx) / rx) ** 2 <= 1
        m[i, y0:y1, x0:x1] = sub
    return m


def detections_inputs(n, h, w, seed):
    m = blob_masks(n, h, w, seed)
    boxes = np.zeros((n, 4), np.float32)
    for i in range(n):
        r = np.flatnonzero(m[i].any(axis=1))
        c = np.flatnonzero(m[i].any(axis=0))
        boxes[i] = [c[0], r[0], c[-1], r[-1]] if len(r) else [0, 0, 1, 1]
    scores = ((np.random.default_rng(seed + 1).permutation(n) + 1) / (n + 1)).astype(np.float32)
    classes = np.random.default_rng(seed + 2).integers(0, 3, n)
    return m, boxes, scores, classes


def row(report, level, name, case, samples, **extra):
    stats = {k: summarize(v) for k, v in samples.items()}
    report["results"].append({"level": level, "name": name, "case": case, "stats": stats, **extra})
    cells = ", ".join(f"{k} {v['median_ms']:.2f} ({v['p95_ms']:.2f})" for k, v in stats.items())
    print(f"[{level}] {name} {case}: {cells}", flush=True)


def part_kernel_merge(report, args):
    import supervision as sv
    from supervision.detection.compact_mask import CompactMask
    from supervision.detection.utils import iou_and_nms as ian

    for (h, w), counts in (((1080, 1920), (100, 500)), ((2160, 3840), (100,))):
        for n in counts:
            dense, boxes, scores, classes = detections_inputs(n, h, w, n)
            crops = fpp.CropMasks.from_dense(dense)
            compact = CompactMask.from_dense(dense, boxes, (h, w))
            pred = np.hstack([boxes, scores[:, None], classes[:, None]])
            order = np.lexsort((boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], -scores))
            rank = np.empty(n, np.int64)
            rank[order] = np.arange(n)
            cls64 = classes.astype(np.int64)
            ca = _mask_merge._crop_args(crops)
            variants = {
                "nms_fastpipo_crops": lambda: fpp.nms(boxes, scores, cls64, masks=crops, threshold=0.5, metric="iou").keep,
                "nms_supervision_dense": lambda: ian.mask_non_max_suppression(pred, dense, 0.5, overlap_metric=ian.OverlapMetric.IOU),
                "nms_supervision_compact": lambda: ian.mask_non_max_suppression(pred, compact, 0.5, overlap_metric=ian.OverlapMetric.IOU),
                "nmm_groups_fastpipo": lambda: _core.mask_nmm(*ca, rank, cls64, 0, 0.3),
                "nmm_groups_supervision_dense": lambda: ian.mask_non_max_merge(pred, dense, 0.3, overlap_metric=ian.OverlapMetric.IOU),
                "nmm_groups_supervision_compact": lambda: ian.mask_non_max_merge(pred, compact, 0.3, overlap_metric=ian.OverlapMetric.IOU),
            }
            # supervision's dense path takes minutes per call beyond 100 masks at 1080p: measured up to ~1 GB of masks only
            if n * h * w * 4 > 1e9:
                for k in [k for k in variants if k.endswith("dense")]:
                    del variants[k]
            samples = interleaved(variants, args.warmup, args.repeat)
            row(report, "kernel", "mask_merge", f"{h}x{w} n={n}", samples)


def part_kernel_decoders(report, args):
    import torch
    import torch.nn.functional as F
    from torchvision.models.detection.roi_heads import paste_masks_in_image
    from ultralytics.utils import ops

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(0)
    # YOLO-seg: 32 prototypes at 160x160 (input 640), 20 detections, 1080p image
    pre = fpp.Preprocessor(resize=fpp.Letterbox(640), normalize="unit", input_order="rgb", output_order="rgb")
    _, metas = pre([np.zeros((1080, 1920, 3), np.uint8)])
    meta = metas[0]
    protos = rng.normal(size=(32, 160, 160)).astype(np.float32)
    coef = rng.normal(size=(20, 32)).astype(np.float32)
    boxes = np.stack([rng.uniform(0, 1000, 20), rng.uniform(0, 500, 20), rng.uniform(1000, 1900, 20), rng.uniform(500, 1070, 20)], 1).astype(np.float32)
    tp, tc, tb = torch.from_numpy(protos), torch.from_numpy(coef), torch.from_numpy(boxes)
    variants = {
        "fastpipo_dense": lambda: fpp.masks_from_prototypes(protos, coef, boxes, meta),
        "fastpipo_crop": lambda: fpp.masks_from_prototypes(protos, coef, boxes, meta, output="crop"),
        "ultralytics_process_mask_native": lambda: ops.process_mask_native(tp, tc, tb, (1080, 1920)),
    }
    row(report, "kernel", "masks_from_prototypes", "20 masks, 160x160 protos, 1080x1920", interleaved(variants, args.warmup, args.repeat))

    masks = rng.random((100, 28, 28)).astype(np.float32)
    pb = np.stack([rng.uniform(0, 1500, 100), rng.uniform(0, 800, 100), rng.uniform(1500, 1900, 100), rng.uniform(800, 1070, 100)], 1).astype(np.float32)
    tm, tbx = torch.from_numpy(masks)[:, None], torch.from_numpy(pb)
    variants = {
        "fastpipo_dense": lambda: fpp.paste_masks(masks, pb, (1080, 1920), threshold=0.5),
        "fastpipo_crop": lambda: fpp.paste_masks(masks, pb, (1080, 1920), threshold=0.5, output="crop"),
        "torchvision_paste_masks_in_image_gt": lambda: paste_masks_in_image(tm, tbx, (1080, 1920), 1) > 0.5,
    }
    row(report, "kernel", "paste_masks", "100 masks 28x28, 1080x1920", interleaved(variants, args.warmup, args.repeat))

    logits = rng.normal(size=(19, 270, 480)).astype(np.float32)
    tl = torch.from_numpy(logits)[None]
    smeta = fpp.ImageMeta((1080, 1920), (1080, 1920), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (270, 480))
    smeta = fpp.ImageMeta((1080, 1920), (270, 480), (0.25, 0.25), (0, 0), (0, 0, 0, 0), (0, 0), (270, 480))
    variants = {
        "fastpipo": lambda: fpp.semantic_masks(logits, smeta),
        "torch_interpolate_argmax": lambda: F.interpolate(tl, size=(1080, 1920), mode="bilinear", align_corners=False)[0].argmax(0),
    }
    row(report, "kernel", "semantic_masks", "19 classes 270x480 -> 1080x1920", interleaved(variants, args.warmup, max(5, args.repeat // 4)))


def part_full(report, args):
    import supervision as sv
    from supervision.detection.compact_mask import CompactMask
    from supervision.detection.utils.iou_and_nms import OverlapMetric

    from fastpipo import supervision as fsv

    om = OverlapMetric.IOU
    for (h, w), n in (((1080, 1920), 100), ((1080, 1920), 300)):
        dense, boxes, scores, classes = detections_inputs(n, h, w, n)
        for kind in ("dense", "compact"):
            mask = dense if kind == "dense" else CompactMask.from_dense(dense, boxes, (h, w))
            det = sv.Detections(xyxy=boxes, mask=mask, confidence=scores, class_id=classes)
            variants = {
                "with_nms_fastpipo": lambda: fsv.with_nms(det, 0.5, False, "IOU"),
                "with_nms_supervision": lambda: det.with_nms(0.5, False, om),
                "with_nmm_fastpipo": lambda: fsv.with_nmm(det, 0.3, False, "IOU"),
                "with_nmm_supervision": lambda: det.with_nmm(0.3, False, om),
                "with_soft_nms_fastpipo": lambda: fsv.with_soft_nms(det, 0.5, False),
                "with_soft_nms_supervision": lambda: det.with_soft_nms(0.5, False),
            }
            if kind == "dense" and n * h * w * 4 > 1e9:
                variants = {k: v for k, v in variants.items() if "supervision" not in k}
            samples = interleaved(variants, max(1, args.warmup // 2), max(5, args.repeat // 4))
            row(report, "full", "supervision_adapter", f"{h}x{w} n={n} {kind}", samples)

    # SAHI drop-in with masks
    from sahi.postprocess.backends import set_postprocess_backend
    from sahi.postprocess.combine import GreedyNMMPostprocess
    from sahi.prediction import ObjectPrediction
    from sahi.utils.cv import get_coco_segmentation_from_bool_mask

    set_postprocess_backend("numba")
    h, w = 640, 640
    for n in (40, 120):
        m, boxes, scores, classes = detections_inputs(n, h, w, 100 + n)

        def make():
            out = []
            for i in range(n):
                seg = get_coco_segmentation_from_bool_mask(m[i])
                if seg:
                    out.append(ObjectPrediction(segmentation=seg, category_id=int(classes[i]), category_name="c",
                                                score=float(scores[i]), shift_amount=[0, 0], full_shape=[h, w]))
            return out

        preds = make()
        variants = {
            "fastpipo_FastGreedyNMMPostprocess": lambda: fpp.sahi.FastGreedyNMMPostprocess(0.3, "IOS", False)(list(preds)),
            "sahi_GreedyNMMPostprocess": lambda: GreedyNMMPostprocess(match_threshold=0.3, match_metric="IOS", class_agnostic=False)(list(preds)),
        }
        row(report, "full", "sahi_dropin_masks", f"{h}x{w} {len(preds)} predictions", interleaved(variants, 1, max(3, args.repeat // 10)))


def clustered_crops(n, h, w, seed, region):
    """`n` discs of radius 20 to 60 px with centres inside `region` (y0, y1, x0, x1), as crops (no dense array)."""
    from fastpipo._decode import _concat_crops

    rng = np.random.default_rng(seed)
    y0, y1, x0, x1 = region
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    parts = []
    for start in range(0, n, 100):  # chunks of 100 dense masks, so the dense array never gets large
        m = np.zeros((min(100, n - start), h, w), bool)
        for i in range(len(m)):
            cy, cx = rng.uniform(y0, y1), rng.uniform(x0, x1)
            r = rng.uniform(20, 60)
            a, b, c, d = max(int(cy - r), 0), int(cy + r) + 1, max(int(cx - r), 0), int(cx + r) + 1
            m[i, a:b, c:d] = ((yy[a:b] - cy) ** 2 + (xx[:, c:d] - cx) ** 2) <= r * r
        parts.append(fpp.CropMasks.from_dense(m))
    return _concat_crops(parts, (h, w))


def part_scale(report, args):
    """NMS and the NMM grouping on 500 to 5,000 masks: spread over the image and packed into one 300x300 region."""
    import time

    h, w = 1080, 1920
    for label, region in (("spread", (60, h - 60, 60, w - 60)), ("one 300x300 region", (400, 700, 800, 1100))):
        for n in (500, 2000, 5000):
            crops = clustered_crops(n, h, w, n, region)
            scores = ((np.random.default_rng(1).permutation(n) + 1) / (n + 1)).astype(np.float32)
            boxes = crops.tight_boxes().astype(np.float32)
            order = np.lexsort((boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], -scores))
            rank = np.empty(n, np.int64)
            rank[order] = np.arange(n)
            ca = _mask_merge._crop_args(crops)
            variants = {
                "nms_iou0.5": lambda: fpp.nms(boxes, scores, None, masks=crops, threshold=0.5, metric="iou").keep,
                "nmm_groups_thr0.3": lambda: _core.mask_nmm(*ca, rank, None, 0, 0.3),
                "nmm_groups_thr0.9": lambda: _core.mask_nmm(*ca, rank, None, 0, 0.9),
            }
            row(report, "scale", "mask_merge_scaling", f"{h}x{w} {label} n={n}", interleaved(variants, 1, max(3, args.repeat // 4)))


def part_e2e(report, args):
    import cv2
    import supervision as sv
    import torch
    from ultralytics import YOLO

    from fastpipo import supervision as fsv

    model = YOLO(args.weights)
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"cannot read {args.image}")
    scale = args.upscale
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = image.shape[:2]
    calls = {"n": 0, "boxes": 0}

    def callback(tile):
        calls["n"] += 1
        r = model(tile, imgsz=args.imgsz, conf=args.conf, retina_masks=True, verbose=False, device=args.device)[0]
        det = sv.Detections.from_ultralytics(r)
        calls["boxes"] += len(det)
        return det

    kw = dict(slice_wh=(args.slice, args.slice), overlap_wh=(args.overlap, args.overlap), iou_threshold=0.5,
              overlap_metric="IOS", compact_masks=args.compact)
    own = sv.InferenceSlicer(callback, overlap_filter=sv.OverlapFilter.NON_MAX_MERGE, **kw)
    raw = sv.InferenceSlicer(callback, overlap_filter=sv.OverlapFilter.NONE, **kw)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    raw_out = raw(image)
    calls_per_run = calls["n"]
    boxes_before = len(raw_out)
    variants = {
        "supervision_slicer_own_filter": lambda: own(image),
        "fastpipo_slicer_none_plus_with_nmm": lambda: fsv.with_nmm(raw(image), 0.5, False, "IOS"),
    }
    samples = interleaved(variants, 1, args.repeat, sync_names=tuple(variants), sync=sync)
    # post-processing alone on the raw slicer output
    # The slicer attaches the source image to the metadata, and supervision's NON_MAX_MERGE compares metadata values per
    # merge group (a whole image per comparison); the slicer's own filter runs before the image is attached. Remove it so
    # that the post-processing rows compare the merge itself.
    for key in [k for k, v in raw_out.metadata.items() if isinstance(v, np.ndarray) and v.ndim >= 2]:
        del raw_out.metadata[key]
    post = {
        "postprocess_supervision_with_nmm": lambda: raw_out.with_nmm(0.5, False, sv.detection.utils.iou_and_nms.OverlapMetric.IOS),
        "postprocess_fastpipo_with_nmm": lambda: fsv.with_nmm(raw_out, 0.5, False, "IOS"),
    }
    post_samples = interleaved(post, 1, args.repeat)
    row(report, "e2e", "inference_slicer", f"{h}x{w} tiles={calls_per_run} boxes_before_merge={boxes_before}",
        {**samples, **post_samples}, tiles=calls_per_run, boxes_before_merge=boxes_before,
        model=Path(args.weights).name, imgsz=args.imgsz, conf=args.conf, compact_masks=args.compact)


def blob_maps(n, size, seed, sigma_frac=0.06):
    """`n` maps of `size x size` logits: one Gaussian bump each (positive inside a disc of about 2.4 sigma)."""
    rng = np.random.default_rng(seed)
    yy = np.arange(size)[:, None]
    xx = np.arange(size)[None, :]
    sigma = sigma_frac * size
    out = np.empty((n, size, size), np.float32)
    for i in range(n):
        cy, cx = rng.uniform(0.15 * size, 0.85 * size, 2)
        out[i] = 3.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)) - 1.5 + rng.normal(0, 0.01, (size, size))
    return out


def part_iou(report, args):
    import supervision as sv
    from supervision.detection.compact_mask import CompactMask
    from supervision.detection.utils import iou_and_nms as ian

    from benchmarks.datasets import synthetic
    from fastpipo import supervision as fsv

    om = ian.OverlapMetric.IOU
    rng = np.random.default_rng(0)
    for n in (1000, 5000):
        xy = rng.uniform(0, 4000, (n, 2))
        wh = rng.uniform(20, 200, (n, 2))
        a = np.concatenate([xy, xy + wh], 1).astype(np.float32)
        xy = rng.uniform(0, 4000, (n, 2))
        b = np.concatenate([xy, xy + rng.uniform(20, 200, (n, 2))], 1).astype(np.float32)
        variants = {
            "fastpipo_box_iou": lambda: fpp.box_iou(a, b),
            "supervision_box_iou_batch": lambda: ian.box_iou_batch(a, b, om),
        }
        row(report, "kernel", "box_iou", f"HBB float32 N=M={n}", interleaved(variants, args.warmup, args.repeat))
    for n in (1000, 2000):
        corners, _, _ = synthetic.obb_clustered(n, seed=1)
        a = np.ascontiguousarray(corners.astype(np.float32))
        b = np.ascontiguousarray((corners[::-1] + 2.0).astype(np.float32))
        variants = {
            "fastpipo_box_iou": lambda: fpp.box_iou(a, b),
            "supervision_oriented_box_iou_batch": lambda: ian.oriented_box_iou_batch(a, b, om),
        }
        row(report, "kernel", "box_iou", f"OBB float32 N=M={n}", interleaved(variants, 1, max(3, args.repeat // 4)))
    h, w = 1080, 1920
    for n in (100, 500):
        dense, boxes, _, _ = detections_inputs(n, h, w, n)
        dense2, boxes2, _, _ = detections_inputs(n, h, w, n + 1)
        ca, cb = fpp.CropMasks.from_dense(dense), fpp.CropMasks.from_dense(dense2)
        ka, kb = CompactMask.from_dense(dense, boxes, (h, w)), CompactMask.from_dense(dense2, boxes2, (h, w))
        variants = {
            "fastpipo_mask_iou_crops": lambda: fpp.mask_iou(ca, cb),
            "supervision_mask_iou_batch_compact": lambda: ian.mask_iou_batch(ka, kb, om),
        }
        if n * h * w * 4 <= 1e9:  # supervision's dense matmul needs gigabytes beyond that
            variants["supervision_mask_iou_batch_dense"] = lambda: ian.mask_iou_batch(dense, dense2, om)
            variants["fastpipo_mask_iou_dense_input"] = lambda: fpp.mask_iou(dense, dense2)
        row(report, "kernel", "mask_iou", f"{h}x{w} N=M={n}", interleaved(variants, 1, max(3, args.repeat // 4)))


def part_modes(report, args):
    import cv2
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    maps = blob_maps(100, 160, 0)
    tm = torch.from_numpy(maps)[None]
    meta = fpp.ImageMeta((1080, 1920), (1080, 1920), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (1080, 1920))
    variants = {
        "fastpipo_bilinear": lambda: fpp.resize_masks(maps, meta, threshold=0.0, chain="direct"),
        "fastpipo_nearest": lambda: fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode="nearest"),
        "fastpipo_nearest_cv2": lambda: fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode="nearest_cv2"),
        "torch_bilinear_gt": lambda: F.interpolate(tm, size=(1080, 1920), mode="bilinear", align_corners=False)[0] > 0,
        "torch_nearest_gt": lambda: F.interpolate(tm, size=(1080, 1920), mode="nearest")[0] > 0,
        "cv2_nearest_gt": lambda: np.stack([cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST) for m in maps]) > 0,
    }
    row(report, "kernel", "resize_modes", "100 maps 160x160 -> 1080x1920, dense", interleaved(variants, args.warmup, max(5, args.repeat // 2)))
    logits = np.random.default_rng(1).normal(size=(19, 270, 480)).astype(np.float32)
    tl = torch.from_numpy(logits)[None]
    smeta = fpp.ImageMeta((1080, 1920), (270, 480), (0.25, 0.25), (0, 0), (0, 0, 0, 0), (0, 0), (270, 480))
    variants = {
        "fastpipo_semantic_bilinear": lambda: fpp.semantic_masks(logits, smeta),
        "fastpipo_semantic_nearest": lambda: fpp.semantic_masks(logits, smeta, mode="nearest"),
        "torch_nearest_argmax": lambda: F.interpolate(tl, size=(1080, 1920), mode="nearest")[0].argmax(0),
    }
    row(report, "kernel", "semantic_modes", "19 classes 270x480 -> 1080x1920", interleaved(variants, 1, max(5, args.repeat // 4)))


def part_window(report, args):
    for n, size, (h, w) in ((100, 160, (1080, 1920)), (20, 160, (2160, 3840)), (300, 80, (1080, 1920))):
        maps = blob_maps(n, size, n)
        meta = fpp.ImageMeta((h, w), (h, w), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (h, w))
        for mode in ("bilinear", "nearest"):
            variants = {
                "crop_window": lambda: fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode=mode, output="crop"),
                "dense_then_from_dense": lambda: fpp.CropMasks.from_dense(fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode=mode)),
                "dense_only": lambda: fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode=mode),
            }
            dense = fpp.resize_masks(maps, meta, threshold=0.0, chain="direct", mode=mode)
            fraction = float(dense.mean())
            row(report, "kernel", "crop_window", f"{n} maps {size}x{size} -> {h}x{w} {mode}, {100 * fraction:.2f}% of pixels set",
                interleaved(variants, 1, max(3, args.repeat // 4)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["kernel", "full", "scale", "e2e", "iou", "modes", "window", "all"], default="all")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1, help="threads for torch (decoders)")
    ap.add_argument("--weights", help="segmentation weights for --part e2e (kept outside the repository)")
    ap.add_argument("--image", help="image for --part e2e")
    ap.add_argument("--upscale", type=float, default=1.0)
    ap.add_argument("--slice", type=int, default=320)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--compact", action="store_true", help="InferenceSlicer(compact_masks=True)")
    ap.add_argument("--out", default="benchmarks/results/v0.12/masks.json")
    args = ap.parse_args()
    report = start_report({"repeat": args.repeat, "warmup": args.warmup, "threads": args.threads,
                           "note": "record only, no speed claim", "part": args.part})
    if args.part in ("kernel", "all"):
        part_kernel_merge(report, args)
        part_kernel_decoders(report, args)
    if args.part in ("full", "all"):
        part_full(report, args)
    if args.part in ("scale", "all"):
        part_scale(report, args)
    if args.part in ("iou", "all"):
        part_iou(report, args)
    if args.part in ("modes", "all"):
        part_modes(report, args)
    if args.part in ("window", "all"):
        part_window(report, args)
    if args.part in ("e2e", "all"):
        if not args.weights or not args.image:
            raise SystemExit("--part e2e needs --weights and --image")
        part_e2e(report, args)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
