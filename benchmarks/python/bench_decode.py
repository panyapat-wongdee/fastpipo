"""Timing of the v0.13 decoders against the reference post-processing functions, on the same raw arrays.

Record only: v0.13 has no speed gate (equality with the reference is the gate, see tests/python/golden/). Speed is a
by-product. Two levels are reported separately:

- kernel (``--part kernel``): the C++ score scans and torchvision's NMS against the torch operations they replace
  (``amax``/``max`` and thresholds on a ``(C, A)`` YOLO block; ``sigmoid`` + threshold + ``topk`` on a RetinaNet
  level; ``torchvision.ops.nms``), torch on CPU with ``--threads`` threads.
- full call (``--part full``): every decoder against its reference function (Ultralytics ``non_max_suppression``,
  transformers ``post_process_object_detection``, torchvision ``postprocess_detections``) on the same generated raw
  tensors. The reference gets torch tensors built outside the timed region; FastPiPo gets the NumPy arrays.

Level 3 (a real model per family end to end) is not part of this script: it needs weights that are never committed.
Median and p95 in ms; variants interleaved; machine, versions and thread count in the JSON. Synthetic raw tensors only:
the numbers say how the decoders scale with the raw size and the candidate count, not what a real model gives.

    python benchmarks/python/bench_decode.py --part all --out benchmarks/results/v0.13/decode.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
from bench_common import interleaved, start_report, summarize, write_report  # noqa: E402
from fastpipo import _core  # noqa: E402


def row(report, level, name, case, samples, **extra):
    stats = {k: summarize(v) for k, v in samples.items()}
    report["results"].append({"level": level, "name": name, "case": case, "stats": stats, **extra})
    cells = ", ".join(f"{k} {v['median_ms']:.3f} ({v['p95_ms']:.3f})" for k, v in stats.items())
    print(f"[{level}] {name} {case}: {cells}", flush=True)


def yolo_pred(rng, nc, anchors, hot, extra=0):
    n_clusters = max(anchors // 60, 5)
    centers = rng.random((n_clusters, 2)) * [600, 440] + 20
    which = rng.integers(0, n_clusters, anchors)
    xy = centers[which] + rng.normal(0, 6, (anchors, 2))
    wh = rng.random((anchors, 2)) * 70 + 8
    scores = rng.random((anchors, nc)) ** 6 * 0.2
    strong = rng.random(anchors) < hot
    pick = rng.integers(0, nc, anchors)
    scores[np.arange(anchors), pick] = np.where(strong, rng.random(anchors) * 0.75 + 0.25, 0.1)
    pred = np.concatenate([xy, wh, scores, rng.normal(0, 1, (anchors, extra))], 1).astype(np.float32)
    return np.ascontiguousarray(pred.T[None])


def part_kernel(report, args):
    import torch
    import torchvision

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(0)
    for anchors in (8400, 33600):
        pred = yolo_pred(rng, 80, anchors, 0.03)
        img = pred[0]
        t = torch.from_numpy(pred)

        def torch_scan():
            xc = t[:, 4:84].amax(1) > 0.25
            x = t.transpose(-1, -2)[0][xc[0]]
            conf, j = x[:, 4:84].max(1, keepdim=True)
            return conf, j

        variants = {
            "fastpipo_scan_best_class": lambda: _core.scan_channel_major(img, 0.25, 80, False),
            "fastpipo_scan_multi_label": lambda: _core.scan_channel_major(img, 0.25, 80, True),
            "torch_amax_transpose_max": torch_scan,
        }
        row(report, "kernel", "yolo_score_scan", f"(84, {anchors}) float32", interleaved(variants, args.warmup, args.repeat))

    for n in (2000, 10000):
        xy = rng.random((n, 2)).astype(np.float32) * 1000
        boxes = np.concatenate([xy, xy + rng.random((n, 2)).astype(np.float32) * 60 + 5], 1).astype(np.float32)
        scores = rng.random(n).astype(np.float32)
        tb, ts = torch.from_numpy(boxes), torch.from_numpy(scores)
        variants = {
            "fastpipo_tv_nms": lambda: _core.tv_nms_f32(boxes, scores, 0.5),
            "torchvision_nms": lambda: torchvision.ops.nms(tb, ts, 0.5),
        }
        row(report, "kernel", "nms_rule", f"{n} boxes", interleaved(variants, args.warmup, args.repeat))

    for anchors in (30000, 120000):
        logits = (rng.normal(-6.0, 1.5, (anchors, 91))).astype(np.float32)
        tl = torch.from_numpy(logits)

        def torch_level():
            s = torch.sigmoid(tl).flatten()
            keep = s > 0.05
            s = s[keep]
            idx = torch.where(keep)[0]
            return s.topk(min(1000, idx.numel()))

        variants = {
            "fastpipo_scan_topk_sigmoid": lambda: _core.scan_topk(logits, None, 1, 0.05, 1000),
            "torch_sigmoid_threshold_topk": torch_level,
        }
        row(report, "kernel", "sigmoid_topk_level", f"({anchors}, 91)", interleaved(variants, args.warmup, args.repeat))


def part_full(report, args):
    import torch
    import torchvision
    import transformers
    from torchvision.models.detection import anchor_utils
    from torchvision.models.detection.image_list import ImageList
    from ultralytics.utils import nms as ul_nms

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(1)
    report["config"]["libs"] = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                                "transformers": transformers.__version__}

    # YOLO
    for anchors, hot in ((8400, 0.01), (8400, 0.08), (33600, 0.01)):
        pred = yolo_pred(rng, 80, anchors, hot, extra=0)
        t = torch.from_numpy(pred)
        n_cand = int((pred[0, 4:84].max(0) > 0.25).sum())
        for opts, ref_kw, tag in (({}, {}, "default"), ({"multi_label": True}, {"multi_label": True}, "multi_label")):
            variants = {
                "fastpipo_decode_yolo": lambda o=opts: fpp.decode_yolo(pred, num_classes=80, **o),
                "ultralytics_non_max_suppression": lambda k=ref_kw: ul_nms.non_max_suppression(t, nc=80, **k),
            }
            row(report, "full", "decode_yolo", f"(84, {anchors}) {tag}, {n_cand} candidates",
                interleaved(variants, args.warmup, args.repeat))
    obb = yolo_pred(rng, 15, 3000, 0.05, extra=1)
    obb[0, 4 + 15] = rng.random(3000) * 1.2 - 0.3
    tobb = torch.from_numpy(obb)
    variants = {
        "fastpipo_decode_yolo_obb": lambda: fpp.decode_yolo(obb, num_classes=15, rotated=True),
        "ultralytics_non_max_suppression_obb": lambda: ul_nms.non_max_suppression(tobb, nc=15, rotated=True),
    }
    row(report, "full", "decode_yolo_obb", "(20, 3000)", interleaved(variants, args.warmup, args.repeat))

    # DETR family
    logits = rng.normal(-1, 2.5, (1, 300, 92)).astype(np.float32)
    boxes = np.concatenate([rng.random((1, 300, 2)) * 0.8 + 0.1, rng.random((1, 300, 2)) * 0.3 + 0.05], 2).astype(np.float32)
    out = SimpleNamespace(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes))
    proc = transformers.DetrImageProcessor()
    variants = {
        "fastpipo_decode_detr": lambda: fpp.decode_detr(logits, boxes, target_sizes=[(480, 640)]),
        "transformers_DetrImageProcessor": lambda: proc.post_process_object_detection(out, 0.5, [(480, 640)]),
    }
    row(report, "full", "decode_detr", "300 queries, 92 logits", interleaved(variants, args.warmup, args.repeat))
    logits = rng.normal(-1, 2.5, (1, 300, 80)).astype(np.float32)
    out = SimpleNamespace(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes))
    rt = transformers.RTDetrImageProcessor()
    variants = {
        "fastpipo_decode_detr_topk": lambda: fpp.decode_detr_topk(logits, boxes, target_sizes=[(480, 640)]),
        "transformers_RTDetrImageProcessor": lambda: rt.post_process_object_detection(out, 0.5, [(480, 640)]),
    }
    row(report, "full", "decode_detr_topk", "300 queries, 80 classes", interleaved(variants, args.warmup, args.repeat))

    # torchvision
    kw = {"weights": None, "weights_backbone": None}
    retina = torchvision.models.detection.retinanet_resnet50_fpn(**kw).eval()
    fcos = torchvision.models.detection.fcos_resnet50_fpn(**kw).eval()
    ssd = torchvision.models.detection.ssd300_vgg16(**kw).eval()
    faster = torchvision.models.detection.fasterrcnn_resnet50_fpn(**kw).eval()
    padded = (800, 1088)
    feats = [(-(-padded[0] // s), -(-padded[1] // s)) for s in (8, 16, 32, 64, 128)]
    maps = [torch.zeros(1, 4, h, w) for h, w in feats]
    il = ImageList(torch.zeros(1, 3, *padded), [padded])
    gen = anchor_utils.AnchorGenerator(
        tuple((x, int(x * 2 ** (1.0 / 3)), int(x * 2 ** (2.0 / 3))) for x in (32, 64, 128, 256, 512)), ((0.5, 1.0, 2.0),) * 5)
    anchors = gen(il, maps)[0]
    level_sizes = [h * w * 9 for h, w in feats]
    n = sum(level_sizes)
    cls = rng.normal(-6.0, 1.5, (1, n, 91)).astype(np.float32)  # about 2% of the scores above 0.05
    reg = rng.normal(0, 0.18, (1, n, 4)).astype(np.float32)
    split_c = list(torch.from_numpy(cls).split(level_sizes, 1))
    split_r = list(torch.from_numpy(reg).split(level_sizes, 1))
    split_a = [list(anchors.split(level_sizes, 0))]
    variants = {
        "fastpipo_decode_retinanet": lambda: fpp.decode_retinanet(cls, reg, anchors.numpy(), level_sizes, [padded]),
        "torchvision_postprocess_detections": lambda: retina.postprocess_detections(
            {"cls_logits": split_c, "bbox_regression": split_r}, split_a, [padded]),
    }
    found = sum(len(r.scores) for r in fpp.decode_retinanet(cls, reg, anchors.numpy(), level_sizes, [padded], max_det=10**6))
    row(report, "full", "decode_retinanet", f"800x1088, {n} anchors x 91 classes, {found} after NMS (uncapped)",
        interleaved(variants, args.warmup, args.repeat))

    gen = anchor_utils.AnchorGenerator(((8,), (16,), (32,), (64,), (128,)), ((1.0,),) * 5)
    anchors = gen(il, maps)[0]
    level_sizes = [h * w for h, w in feats]
    n = sum(level_sizes)
    cls = rng.normal(-4.5, 1.4, (1, n, 91)).astype(np.float32)
    ctr = rng.normal(0, 1.2, (1, n, 1)).astype(np.float32)
    reg = (rng.random((1, n, 4)) * 3 + 0.3).astype(np.float32)
    head = {"cls_logits": list(torch.from_numpy(cls).split(level_sizes, 1)),
            "bbox_regression": list(torch.from_numpy(reg).split(level_sizes, 1)),
            "bbox_ctrness": list(torch.from_numpy(ctr).split(level_sizes, 1))}
    split_a = [list(anchors.split(level_sizes, 0))]
    variants = {
        "fastpipo_decode_fcos": lambda: fpp.decode_fcos(cls, reg, ctr, anchors.numpy(), level_sizes, [padded]),
        "torchvision_postprocess_detections": lambda: fcos.postprocess_detections(head, split_a, [padded]),
    }
    row(report, "full", "decode_fcos", f"800x1088, {n} anchors x 91 classes", interleaved(variants, args.warmup, args.repeat))

    boxes_ssd = fpp.ssd_default_boxes((300, 300), [(38, 38), (19, 19), (10, 10), (5, 5), (3, 3), (1, 1)],
                                      [[2], [2, 3], [2, 3], [2, 3], [2], [2]],
                                      scales=[0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05], steps=[8, 16, 32, 64, 100, 300])
    n = boxes_ssd.shape[0]
    cls = rng.normal(-1.0, 1.5, (1, n, 91)).astype(np.float32)
    cls[..., 0] += 5.0  # a background logit above the object classes, as a trained SSD gives
    reg = rng.normal(0, 0.5, (1, n, 4)).astype(np.float32)
    head = {"bbox_regression": torch.from_numpy(reg), "cls_logits": torch.from_numpy(cls)}
    tb = [torch.from_numpy(boxes_ssd)]
    variants = {
        "fastpipo_decode_ssd": lambda: fpp.decode_ssd(cls, reg, boxes_ssd, [(300, 300)]),
        "torchvision_postprocess_detections": lambda: ssd.postprocess_detections(head, tb, [(300, 300)]),
    }
    row(report, "full", "decode_ssd", f"300x300, {n} anchors x 91 classes", interleaved(variants, args.warmup, args.repeat))

    for count in (300, 1000):
        xy = rng.random((count, 2), dtype=np.float32) * 400
        props = np.concatenate([xy, xy + rng.random((count, 2), dtype=np.float32) * 160 + 12], 1).astype(np.float32)
        lg = rng.normal(-1, 2.4, (count, 91)).astype(np.float32)
        rg = rng.normal(0, 0.8, (count, 364)).astype(np.float32)
        tp = [torch.from_numpy(props)]
        tl, tr = torch.from_numpy(lg), torch.from_numpy(rg)
        variants = {
            "fastpipo_decode_faster_rcnn": lambda: fpp.decode_faster_rcnn(lg, rg, [props], [(600, 800)]),
            "torchvision_postprocess_detections": lambda: faster.roi_heads.postprocess_detections(tl, tr, tp, [(600, 800)]),
        }
        row(report, "full", "decode_faster_rcnn", f"{count} proposals x 91 classes", interleaved(variants, args.warmup, args.repeat))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["kernel", "full", "all"], default="all")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1, help="threads for torch")
    ap.add_argument("--out", default="benchmarks/results/v0.13/decode.json")
    args = ap.parse_args()
    report = start_report({"repeat": args.repeat, "warmup": args.warmup, "threads": args.threads,
                           "note": "record only, no speed claim, synthetic raw tensors", "part": args.part})
    if args.part in ("kernel", "all"):
        part_kernel(report, args)
    if args.part in ("full", "all"):
        part_full(report, args)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
