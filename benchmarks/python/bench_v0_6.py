"""v0.6 benchmarks: 3D and 1D weighted box fusion (ensemble-boxes drop-in and native API), three levels.

Reference: ensemble-boxes 1.0.11 (``weighted_boxes_fusion_3d`` with its numba IoU, ``weighted_boxes_fusion_1d``).
Every FastPiPo result is compared with the reference before it is timed (bit for bit; a result whose scores tie is
compared as a set of rows, because the references order ties with an unstable sort).

1. kernel: the clustering of one label (the reference's ``find_matching_box`` / ``find_matching_line_segment_quickly``
   loop with ``get_weighted_box``, on the reference's own prefiltered rows) against the C++ call ``_core.eb_fuse_nd``
   on the same rows (no Python pre- or post-processing).
2. full postprocess: ``fastpipo.ensemble_boxes.weighted_boxes_fusion_3d`` / ``_1d`` and the native
   ``fpp.weighted_boxes_fusion`` on ``(N, 2, 3)`` / ``(N, 2)`` against ``ensemble_boxes`` on synthetic 3-model lists
   (1,000 to 10,000 boxes). A reference call that takes more than 60 s is skipped for that size.
3. end to end, with public models (see ``e2e_3d`` and ``e2e_1d``):
   a. 3D: MONAI ``lung_nodule_ct_detection`` on LUNA16 fold-0 validation scans with flip test-time augmentation.
   b. 1D: ActionFormer (THUMOS14, I3D features), its pre-NMS candidates fused.

Median and p95 in ms; the variants of one case are timed interleaved.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
from bench_common import guarded_warmup, interleaved, start_report, summarize, write_report  # noqa: E402
from benchmarks.datasets import synthetic  # noqa: E402
from fastpipo import _core  # noqa: E402
from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402
from fastpipo._fusion import _F32_DIVISION  # noqa: E402

LIMIT_S = 60.0
THR = 0.55


# ------------------------------------------------------------------ comparison


def _canonical(result):
    boxes, scores, labels = (np.asarray(x) for x in result)
    if len(scores) == 0:
        return boxes, scores, labels
    flat = boxes.reshape(len(boxes), -1)
    order = np.lexsort((labels,) + tuple(flat[:, k] for k in reversed(range(flat.shape[1]))) + (-scores,))
    return boxes[order], scores[order], labels[order]


def same(ref, got, shape=None):
    """Bit-identical tuples (values and dtypes), or identical as sets of rows when the scores tie."""
    if shape is not None:
        got = (np.asarray(got[0]).reshape(shape), got[1], got[2])

    def eq(a, b):
        return all(
            np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b)
        )

    return len(ref) == len(got) and (eq(ref, got) or eq(_canonical(ref), _canonical(got)))


def check(name, ref, got, checks, shape=None):
    ok = same(ref, got, shape)
    checks[name] = {"equal": ok}
    if not ok:
        raise RuntimeError(f"{name}: FastPiPo differs from the reference")


def repeats_for(seconds, requested):
    return requested if seconds < 1.0 else (max(3, requested // 2) if seconds < 10.0 else 3)


# ------------------------------------------------------------------ data


def make_lists(kind, total):
    make = synthetic.ensemble_3d_lists if kind == "3d" else synthetic.ensemble_1d_lists
    return make(max(total // 3, 1), 3, seed=11)


def native_arrays(kind, lists):
    """The same input as flat arrays for ``fpp.weighted_boxes_fusion``: boxes, scores, labels, model ids."""
    b, s, l = lists
    boxes = np.concatenate(b)
    if kind == "3d":
        boxes = boxes.reshape(-1, 2, 3)
    models = np.concatenate([np.full(len(x), t, dtype=np.int64) for t, x in enumerate(b)])
    return boxes, np.concatenate(s), np.concatenate(l), models


def break_ties(lists):
    """Copy of `(boxes_list, scores_list, labels_list)` with distinct float64 scores: `1e-10 * index` is added, far below
    the spacing of fp16 scores, so no distinct pair changes its order and ties get the input order."""
    scores, offset = [], 0
    for s in lists[1]:
        scores.append(np.asarray(s, dtype=np.float64) + (offset + np.arange(len(s))) * 1e-10)
        offset += len(s)
    return lists[0], scores, lists[2]


def agree(name, run_ref, run_got, lists, checks):
    """Record whether FastPiPo agrees with the reference on `lists`: bit for bit on the real scores, or, when the real
    scores tie, bit for bit on a copy with the ties broken (see `break_ties`). Real model scores tie (the 3D detector
    runs under fp16 autocast), and the references sort ties unstably, so the tied case can fuse differently; that is
    the documented difference, not a defect. `run_ref` and `run_got` take the lists."""

    def compare(data):
        ref, got = run_ref(data), run_got(data)
        if hasattr(got, "scores"):  # native: values only, the reference may return float32 rows
            k = len(got.scores)
            ref = tuple(np.asarray(x, dtype=np.float64) for x in ref)
            ref = (ref[0].reshape(len(ref[1]), -1), ref[1], np.zeros(len(ref[1])))
            got = (got.boxes.reshape(k, -1), got.scores, np.zeros(k))
        return same(ref, got)

    if compare(lists):
        checks[name] = {"equal": True}
        return
    scores = np.concatenate([np.asarray(s) for s in lists[1]])
    ties = int(len(scores) - len(np.unique(scores)))
    if ties and compare(break_ties(lists)):
        checks[name] = {"equal": True, "exact_on_real_scores": False, "tied_scores": ties,
                        "checked_on": "scores with ties broken by 1e-10 * index"}
        return
    checks[name] = {"equal": False}
    raise RuntimeError(f"{name}: FastPiPo differs from the reference")


def native_input(kind, boxes, scores, labels, models):
    """What a native caller does to get the drop-in's input: clamp to [0, 1] and drop zero-size boxes (the native call
    uses its input as given, the drop-in's prefilter does both). `boxes` is `(n, 2 * dim)` as the reference takes it."""
    boxes = np.clip(boxes, 0.0, 1.0)
    if kind == "3d":
        size = (boxes[:, 3] - boxes[:, 0]) * (boxes[:, 4] - boxes[:, 1]) * (boxes[:, 5] - boxes[:, 2])
    else:
        size = boxes[:, 1] - boxes[:, 0]
    keep = size != 0.0
    boxes = boxes[keep]
    if kind == "3d":
        boxes = boxes.reshape(-1, 2, 3)
    return boxes, scores[keep], None if labels is None else labels[keep], models[keep]


# ------------------------------------------------------------------ level 1 and 2


def kernel_inputs(kind, lists):
    """The reference's prefiltered rows of its largest label, sorted as the reference sorts them."""
    import ensemble_boxes.ensemble_boxes_wbf_1d as m1
    import ensemble_boxes.ensemble_boxes_wbf_3d as m3

    weights = np.ones(len(lists[0]))
    if kind == "3d":
        by_label = m3.prefilter_boxes(*lists, weights, 0.0)
    else:
        by_label = m1.prefilter_line_segments(*lists, weights, 0.0)
    label = max(by_label, key=lambda k: len(by_label[k]))
    return by_label[label]


def ref_cluster(kind, rows):
    import ensemble_boxes.ensemble_boxes_wbf_1d as m1
    import ensemble_boxes.ensemble_boxes_wbf_3d as m3

    new_boxes, weighted = [], ([] if kind == "3d" else np.empty((0, 6)))
    for j in range(len(rows)):
        if kind == "3d":
            index, _ = m3.find_matching_box(weighted, rows[j], THR)
        else:
            index, _ = m1.find_matching_line_segment_quickly(weighted, rows[j], THR)
        if index != -1:
            new_boxes[index].append(rows[j])
            weighted[index] = (m3 if kind == "3d" else m1).get_weighted_box(new_boxes[index], "avg")
        else:
            new_boxes.append([rows[j].copy()])
            if kind == "3d":
                weighted.append(rows[j].copy())
            else:
                weighted = np.vstack((weighted, rows[j].copy()))
    return len(new_boxes)


def fpp_cluster(kind, rows):
    n = len(rows)
    coords = np.ascontiguousarray(rows[:, 2:] if kind == "3d" else rows[:, 4:])
    scores = np.ascontiguousarray(rows[:, 1])
    weights = np.ascontiguousarray(rows[:, 2] if kind == "1d" else np.ones(n))
    labels = np.zeros(n, dtype=np.int64)
    order = np.arange(n, dtype=np.int64)
    out = _core.eb_fuse_nd(3 if kind == "3d" else 1, coords, scores, weights, labels, order, THR, False,
                           _F32_DIVISION, 0)
    return len(out[1])


def fusion_cases(args, report):
    import ensemble_boxes as eb

    for kind in args.kinds:
        ref_fn = eb.weighted_boxes_fusion_3d if kind == "3d" else eb.weighted_boxes_fusion_1d
        fpp_fn = fpp_eb.weighted_boxes_fusion_3d if kind == "3d" else fpp_eb.weighted_boxes_fusion_1d
        box_shape = (-1, 6) if kind == "3d" else (-1, 2)
        for total in args.sizes:
            lists = make_lists(kind, total)
            n = sum(len(x) for x in lists[0])
            kwargs = {"iou_thr": THR}
            row = {"level": "kernel+postprocess", "function": f"wbf_{kind}", "boxes": n, "agreement": {},
                   "variants": {}, "skipped": {}}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ok, seconds, why = guarded_warmup(lambda: ref_fn(*lists, **kwargs), limit_s=LIMIT_S)
                if not ok:
                    row["skipped"]["reference"] = why
                    report["results"].append(row)
                    continue
                reference = ref_fn(*lists, **kwargs)
                check(f"dropin_{kind}", reference, fpp_fn(*lists, **kwargs), row["agreement"])
                boxes, scores, labels, models = native_arrays(kind, lists)

                def native():
                    return fpp.weighted_boxes_fusion(boxes, scores, labels, iou_threshold=THR, model_ids=models)

                result = native()
                got = (result.boxes.reshape(box_shape), result.scores, result.class_ids.astype(np.float64))
                # the native result is float64 where the reference may return float32 rows: compare the values
                ref64 = tuple(np.asarray(x, dtype=np.float64) for x in reference)
                check(f"native_{kind}", ref64, got, row["agreement"])
                rows = kernel_inputs(kind, lists)
                if ref_cluster(kind, rows) != fpp_cluster(kind, rows):
                    raise RuntimeError(f"{kind}: kernel cluster counts differ")
                row["agreement"][f"kernel_{kind}"] = {"equal": True}
                variants = {
                    "kernel_ref": lambda: ref_cluster(kind, rows),
                    "kernel_fpp": lambda: fpp_cluster(kind, rows),
                    "post_ref": lambda: ref_fn(*lists, **kwargs),
                    "post_fpp": lambda: fpp_fn(*lists, **kwargs),
                    "post_native": native,
                }
                samples = interleaved(variants, 1, repeats_for(seconds, args.repeats))
            row["variants"] = {k: summarize(v) for k, v in samples.items()}
            report["results"].append(row)
            med = {k: round(v["median_ms"], 1) for k, v in row["variants"].items()}
            print(f"wbf_{kind} {n} {med}", flush=True)
            write_report(report, args.out)


# ------------------------------------------------------------------ level 3 (added with the model runs)


def load_luna_detector(args):
    """The bundle's detector, its checkpoint and its preprocessing (raw LUNA16 mhd input), built from inference.json."""
    import torch
    from monai.bundle import ConfigParser

    bundle = Path(args.monai_bundle)
    parser = ConfigParser()
    parser.read_config(str(bundle / "configs" / "inference.json"))
    parser.update({
        "bundle_root": str(bundle),
        "whether_raw_luna16": True,
        "dataset_dir": str(args.luna_dir),
        "data_list_file_path": str(Path(args.luna_split) / "mhd_original" / "dataset_fold0.json"),
    })
    network = parser.get_parsed_content("network")
    state = torch.load(bundle / "models" / "model.pt", map_location="cpu", weights_only=False)
    network.load_state_dict(state["model"] if "model" in state else state)
    detector = parser.get_parsed_content("detector")
    parser.get_parsed_content("detector_ops")
    detector.eval()
    return parser, detector, parser.get_parsed_content("preprocessing"), parser.get_parsed_content("test_datalist")


def luna_pass_boxes(detector, volume, axes):
    """Boxes of one pass on `volume` flipped along `axes`, mapped back to the unflipped voxel frame and normalized by
    the volume size. Returns (n, 6) float32 `x1, y1, z1, x2, y2, z2` and (n,) float32 scores."""
    import torch

    shape = np.array(volume.shape[1:], dtype=np.float64)
    image = torch.flip(volume, [a + 1 for a in axes]) if axes else volume
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = detector([image])[0]
    boxes = out["box"].float().cpu().numpy().astype(np.float64)
    scores = out["label_scores"].float().cpu().numpy().astype(np.float32)
    for a in axes:  # the box [lo, hi] along a flipped axis was [S - hi, S - lo]
        lo, hi = boxes[:, a].copy(), boxes[:, 3 + a].copy()
        boxes[:, a], boxes[:, 3 + a] = shape[a] - hi, shape[a] - lo
    boxes = boxes / np.concatenate([shape, shape])
    return boxes.astype(np.float32), scores


LUNA_PASSES = [(), (0,), (1,), (2,)]  # the original and a flip along x, y and z


def luna_tta(detector, volume):
    lists = [luna_pass_boxes(detector, volume, axes) for axes in LUNA_PASSES]
    boxes = [b for b, _ in lists]
    scores = [s for _, s in lists]
    labels = [np.zeros(len(s), dtype=np.int64) for s in scores]
    return boxes, scores, labels


LUNA_CONFIGS = {"bundle_default": 0.02, "dense_0.001": 0.001}  # score_thresh of the detector's box selector


def set_luna_selector(detector, score_thresh):
    """The bundle's `detector_ops` box selector with another `score_thresh` (the other values are the bundle's)."""
    detector.set_box_selector_parameters(
        score_thresh=score_thresh, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
    )


def luna_rank(args, detector, preprocessing, datalist):
    """Raw TTA box count of every fold-0 validation scan for both selector settings (one set of passes at the lower
    threshold; the boxes of the default setting are those with a score of at least 0.02), cached."""
    import json

    cache = Path(args.work) / "luna_rank_fold0.json"
    if cache.exists():
        return json.loads(cache.read_text())
    set_luna_selector(detector, min(LUNA_CONFIGS.values()))
    counts = {}
    for item in datalist:
        name = Path(item["image"]).name
        volume = preprocessing({"image": item["image"]})["image"].to("cuda")
        _, scores, _ = luna_tta(detector, volume)
        counts[name] = {key: int(sum((s >= thr).sum() for s in scores)) for key, thr in LUNA_CONFIGS.items()}
        print("rank", name, counts[name], flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(counts, indent=1))
    return counts


def e2e_3d(args, report):
    import ensemble_boxes as eb
    import torch

    parser, detector, preprocessing, datalist = load_luna_detector(args)
    counts = luna_rank(args, detector, preprocessing, datalist)
    by_name = {Path(item["image"]).name: item for item in datalist}
    report["luna_scans"] = len(counts)
    report["luna_ranking_top"] = {}
    for config, score_thresh in LUNA_CONFIGS.items():
        top = sorted(counts, key=lambda k: (-counts[k][config], -counts[k]["bundle_default"], k))[: args.top]
        if args.scan:
            top = [k for k in counts if k.endswith(args.scan + ".mhd")]
        report["luna_ranking_top"][config] = {k: counts[k][config] for k in top}
        set_luna_selector(detector, score_thresh)
        kw = {"iou_thr": args.luna_iou, "skip_box_thr": score_thresh}
        for name in top:
            volume = preprocessing({"image": by_name[name]["image"]})["image"].to("cuda")
            lists = luna_tta(detector, volume)
            n = int(sum(len(s) for s in lists[1]))

            def native(lists=lists):
                models = np.concatenate([np.full(len(s), t, dtype=np.int64) for t, s in enumerate(lists[1])])
                boxes, scores, _, models = native_input("3d", np.concatenate(lists[0]), np.concatenate(lists[1]), None,
                                                        models)
                return fpp.weighted_boxes_fusion(boxes, scores, None, iou_threshold=args.luna_iou, model_ids=models)

            row = {"level": "end-to-end", "kind": "3d", "config": config, "case": f"{config}: {name[-12:-4]}",
                   "scan": name, "boxes": n, "shape": list(volume.shape[1:]), "agreement": {}, "variants": {}}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores_in = np.concatenate(lists[1])
                agree("dropin_3d", lambda d: eb.weighted_boxes_fusion_3d(*d, **kw),
                      lambda d: fpp_eb.weighted_boxes_fusion_3d(*d, **kw), lists, row["agreement"])
                agree("native_3d", lambda d: eb.weighted_boxes_fusion_3d(*d, **kw), lambda d: native(d), lists,
                      row["agreement"])
                row["tied_scores"] = int(len(scores_in) - len(np.unique(scores_in)))

                def timed(fusion):
                    def run():
                        tta = luna_tta(detector, volume)
                        torch.cuda.synchronize()
                        return fusion(tta) if fusion else None

                    return run

                variants = {
                    "infer": timed(None),
                    "e2e_ref": timed(lambda tta: eb.weighted_boxes_fusion_3d(*tta, **kw)),
                    "e2e_dropin": timed(lambda tta: fpp_eb.weighted_boxes_fusion_3d(*tta, **kw)),
                    "e2e_native": timed(lambda tta: native(tta)),
                }
                samples = interleaved(variants, 1, args.e2e_repeats)
                row["variants"].update({k: summarize(v) for k, v in samples.items()})
                post = {
                    "post_ref": lambda: eb.weighted_boxes_fusion_3d(*lists, **kw),
                    "post_dropin": lambda: fpp_eb.weighted_boxes_fusion_3d(*lists, **kw),
                    "post_native": native,
                }
                samples = interleaved(post, 1, max(5, args.e2e_repeats))
                row["variants"].update({k: summarize(v) for k, v in samples.items()})
            report["results"].append(row)
            med = {k: round(v["median_ms"], 1) for k, v in row["variants"].items()}
            print(f"{config} {name[-12:-4]} boxes {n} {med}", flush=True)
            write_report(report, args.out)


def load_actionformer(args):
    """ActionFormer (THUMOS14, I3D) from its clone, with the pre-NMS candidates as the model output
    (`nms_method: none`), the checkpoint of the authors and the test split."""
    import torch
    import torch.nn as nn

    clone = Path(args.actionformer)
    sys.path.insert(0, str(clone))
    sys.path.insert(0, str(clone / "libs" / "utils"))  # the compiled nms_1d_cpu extension
    cwd = Path.cwd()
    import os

    os.chdir(clone)  # the config holds paths relative to the clone
    try:
        from libs.core import load_config
        from libs.datasets import make_data_loader, make_dataset
        from libs.modeling import make_meta_arch

        cfg = load_config(str(clone / "configs" / "thumos_i3d.yaml"))
        cfg["model"]["test_cfg"]["nms_method"] = "none"
        dataset = make_dataset(cfg["dataset_name"], False, cfg["val_split"], **cfg["dataset"])
        loader = make_data_loader(dataset, False, None, 1, 1)
        model = nn.DataParallel(make_meta_arch(cfg["model_name"], **cfg["model"]), device_ids=cfg["devices"])
        ckpt = torch.load(Path(args.thumos_ckpt), map_location="cuda:0", weights_only=False)
        model.load_state_dict(ckpt["state_dict_ema"])
        model.eval()
        videos = list(loader)
    finally:
        os.chdir(cwd)
    return cfg, model, videos


def af_candidates(model, video):
    """Pre-NMS candidates of one video: segments normalized by the duration, scores, labels (one model)."""
    import torch

    with torch.no_grad():
        out = model(video)[0]
    duration = float(video[0]["duration"])
    segs = out["segments"].numpy().astype(np.float64) / duration
    return [segs.astype(np.float32)], [out["scores"].numpy().astype(np.float32)], [out["labels"].numpy()]


def e2e_1d(args, report):
    import ensemble_boxes as eb
    import torch

    cfg, model, videos = load_actionformer(args)
    counts = {}
    for video in videos:
        counts[video[0]["video_id"]] = int(len(af_candidates(model, video)[1][0]))
    report["thumos_videos"] = len(counts)
    top = sorted(counts, key=lambda k: (-counts[k], k))[: args.top]
    report["thumos_ranking_top"] = {k: counts[k] for k in top}
    by_id = {v[0]["video_id"]: v for v in videos}
    test_cfg = cfg["model"]["test_cfg"]
    kw = {"iou_thr": args.af_iou, "skip_box_thr": float(test_cfg["min_score"])}
    sys.path.insert(0, str(Path(args.actionformer)))
    from libs.utils import batched_nms

    for vid in top:
        video = by_id[vid]
        lists = af_candidates(model, video)
        n = len(lists[1][0])

        def native(lists=lists):
            boxes, scores, labels, _ = native_input("1d", lists[0][0], lists[1][0], lists[2][0],
                                                    np.zeros(len(lists[1][0]), dtype=np.int64))
            return fpp.weighted_boxes_fusion(boxes, scores, labels, iou_threshold=args.af_iou)

        def soft_nms(lists=lists):
            segs = torch.from_numpy(lists[0][0] * float(video[0]["duration"]))
            return batched_nms(segs, torch.from_numpy(lists[1][0]), torch.from_numpy(lists[2][0]), 0.1,
                               test_cfg["min_score"], test_cfg["max_seg_num"], use_soft_nms=True, multiclass=True,
                               sigma=0.5, voting_thresh=test_cfg["voting_thresh"])

        row = {"level": "end-to-end", "kind": "1d", "case": vid, "boxes": n, "agreement": {}, "variants": {}}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok, seconds, why = guarded_warmup(lambda: eb.weighted_boxes_fusion_1d(*lists, **kw), limit_s=LIMIT_S)
            if not ok:
                row["skipped"] = why
                report["results"].append(row)
                continue
            scores_in = lists[1][0]
            agree("dropin_1d", lambda d: eb.weighted_boxes_fusion_1d(*d, **kw),
                  lambda d: fpp_eb.weighted_boxes_fusion_1d(*d, **kw), lists, row["agreement"])
            agree("native_1d", lambda d: eb.weighted_boxes_fusion_1d(*d, **kw), lambda d: native(d), lists,
                  row["agreement"])
            row["tied_scores"] = int(len(scores_in) - len(np.unique(scores_in)))

            def timed(fusion):
                def run():
                    cand = af_candidates(model, video)
                    torch.cuda.synchronize()
                    return fusion(cand) if fusion else None

                return run

            variants = {
                "infer": timed(None),
                "e2e_ref": timed(lambda c: eb.weighted_boxes_fusion_1d(*c, **kw)),
                "e2e_dropin": timed(lambda c: fpp_eb.weighted_boxes_fusion_1d(*c, **kw)),
                "e2e_native": timed(lambda c: native(c)),
            }
            samples = interleaved(variants, 1, repeats_for(seconds, args.e2e_repeats))
            row["variants"].update({k: summarize(v) for k, v in samples.items()})
            post = {
                "post_ref": lambda: eb.weighted_boxes_fusion_1d(*lists, **kw),
                "post_dropin": lambda: fpp_eb.weighted_boxes_fusion_1d(*lists, **kw),
                "post_native": native,
                "post_actionformer_soft_nms": soft_nms,  # a different algorithm, for scale only
            }
            samples = interleaved(post, 1, repeats_for(seconds, max(5, args.e2e_repeats)))
            row["variants"].update({k: summarize(v) for k, v in samples.items()})
        report["results"].append(row)
        med = {k: round(v["median_ms"], 1) for k, v in row["variants"].items()}
        print(f"{vid} candidates {n} {med}", flush=True)
        write_report(report, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 10000])
    ap.add_argument("--repeats", type=int, default=11)
    ap.add_argument("--e2e-repeats", type=int, default=7)
    ap.add_argument("--only", choices=["3d", "1d"], help="run one dimension only")
    ap.add_argument("--top", type=int, default=6, help="densest scans or videos for level 3")
    ap.add_argument("--work", default=str(Path.home() / "datasets/work_v0.6"), help="cache directory of level 3")
    ap.add_argument("--monai-bundle", default=str(Path.home() / "datasets/models/monai/lung_nodule_ct_detection"))
    ap.add_argument("--luna-dir", default=str(Path.home() / "datasets/luna16/fold0_val"))
    ap.add_argument("--luna-split", default=str(Path.home() / "datasets/luna16/split/LUNA16_datasplit"))
    ap.add_argument("--scan", help="only the LUNA16 scans whose name ends with this suffix")
    ap.add_argument("--luna-iou", type=float, default=0.3, help="iou_thr of the 3D fusion")
    ap.add_argument("--actionformer", default=str(Path.home() / "datasets/work_v0.6/actionformer_release"))
    ap.add_argument("--thumos-ckpt", default=str(Path.home() / "datasets/thumos14/pretrained/thumos_i3d_reproduce/epoch_034.pth.tar"))
    ap.add_argument("--af-iou", type=float, default=0.5, help="iou_thr of the 1D fusion")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--out", default="benchmarks/results/v0.6/v0_6.json")
    args = ap.parse_args()
    args.kinds = [args.only] if args.only else ["3d", "1d"]

    report = start_report({k: v for k, v in vars(args).items()} | {"dataset": "synthetic; public models for level 3"})
    if not args.skip_synthetic:
        fusion_cases(args, report)
    if not args.skip_e2e:
        if "3d" in args.kinds:
            e2e_3d(args, report)
        if "1d" in args.kinds:
            e2e_1d(args, report)
    print("wrote", write_report(report, args.out))


if __name__ == "__main__":
    main()
