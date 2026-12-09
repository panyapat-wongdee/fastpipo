"""3D and 1D weighted box fusion (ported from ``bench_v0_6.py``): the ensemble-boxes drop-in and the native API.

Reference: ensemble-boxes 1.0.11 (``weighted_boxes_fusion_3d`` with its numba IoU, ``weighted_boxes_fusion_1d``). Every
FastPiPo result is compared with the reference before it is timed (bit for bit; model scores tie, the 3D detector's fp16
scores do, so a tied case is compared on a copy with the ties broken: "ambiguous"). End to end with public models:
ActionFormer on THUMOS14 (1D: the fusion replaces its NMS, inference takes 48 to 63 ms) and the MONAI lung nodule
detector on LUNA16 with flip TTA (3D: inference takes 8 to 35 s and the fusion 5 to 21 ms, so there is no measurable
gain, which the result states).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from benchmarks.harness import compare, nd_models, synthetic
from benchmarks.harness.registry import Case, Context, benchmark
from benchmarks.harness.timing import guarded_warmup

THR = 0.55
_SYNTH = {"kinds": ("3d", "1d"), "sizes": (1000, 3000, 10000), "repeats": 11, "warmup": 1}
_QUICK = {"sizes": (1000, 3000), "repeats": 5}
_SMOKE = {"sizes": (150,)}


def _skipped(name, config, why):
    return Case(name, config, {}, check=lambda: f"skipped:{why}")


def make_lists(kind, total):
    make = synthetic.ensemble_3d_lists if kind == "3d" else synthetic.ensemble_1d_lists
    return make(max(total // 3, 1), 3, seed=11)


def native_arrays(kind, lists):
    """The same input as flat arrays for ``fpp.weighted_boxes_fusion``: boxes, scores, labels, model ids."""
    b, s, label = lists
    boxes = np.concatenate(b)
    if kind == "3d":
        boxes = boxes.reshape(-1, 2, 3)
    models_ = np.concatenate([np.full(len(x), t, dtype=np.int64) for t, x in enumerate(b)])
    return boxes, np.concatenate(s), np.concatenate(label), models_


def native_input(kind, boxes, scores, labels, models_):
    """What a native caller does to get the drop-in's input: clamp to [0, 1] and drop zero-size boxes (the native call
    uses its input as given, the drop-in's prefilter does both). ``boxes`` is ``(n, 2 * dim)``."""
    boxes = np.clip(boxes, 0.0, 1.0)
    if kind == "3d":
        size = (boxes[:, 3] - boxes[:, 0]) * (boxes[:, 4] - boxes[:, 1]) * (boxes[:, 5] - boxes[:, 2])
    else:
        size = boxes[:, 1] - boxes[:, 0]
    keep = size != 0.0
    boxes = boxes[keep]
    if kind == "3d":
        boxes = boxes.reshape(-1, 2, 3)
    return boxes, scores[keep], None if labels is None else labels[keep], models_[keep]


def _fns(kind):
    import ensemble_boxes as eb

    from fastpipo import ensemble_boxes as fpp_eb

    return ((eb.weighted_boxes_fusion_3d, fpp_eb.weighted_boxes_fusion_3d) if kind == "3d"
            else (eb.weighted_boxes_fusion_1d, fpp_eb.weighted_boxes_fusion_1d))


# ------------------------------------------------------------------ level 1: the clustering loop


def kernel_inputs(kind, lists):
    """The reference's prefiltered rows of its largest label, sorted as the reference sorts them."""
    import ensemble_boxes.ensemble_boxes_wbf_1d as m1
    import ensemble_boxes.ensemble_boxes_wbf_3d as m3

    weights = np.ones(len(lists[0]))
    by_label = (m3.prefilter_boxes(*lists, weights, 0.0) if kind == "3d"
                else m1.prefilter_line_segments(*lists, weights, 0.0))
    return by_label[max(by_label, key=lambda k: len(by_label[k]))]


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
    from fastpipo import _core
    from fastpipo._fusion import _F32_DIVISION

    n = len(rows)
    coords = np.ascontiguousarray(rows[:, 2:] if kind == "3d" else rows[:, 4:])
    scores = np.ascontiguousarray(rows[:, 1])
    weights = np.ascontiguousarray(rows[:, 2] if kind == "1d" else np.ones(n))
    out = _core.eb_fuse_nd(3 if kind == "3d" else 1, coords, scores, weights, np.zeros(n, dtype=np.int64),
                           np.arange(n, dtype=np.int64), THR, False, _F32_DIVISION, 0)
    return len(out[1])


def _grid(ctx):
    for kind in ctx.params["kinds"]:
        for total in ctx.params["sizes"]:
            lists = make_lists(kind, total)
            yield kind, f"{kind}/{sum(len(x) for x in lists[0])}", lists


@benchmark(
    name="fusion.nd.kernel.wbf", level="kernel", suites=("quick",), params=_SYNTH, quick_params=_QUICK, smoke_params=_SMOKE,
    notes=("The clustering of the largest label: the reference's find_matching_box / find_matching_line_segment_quickly loop "
           "with get_weighted_box, on the reference's own prefiltered rows, against one C++ call. Cluster counts must agree."),
)
def kernel(ctx: Context):
    for kind, name, lists in _grid(ctx):
        rows = kernel_inputs(kind, lists)

        def check(kind=kind, rows=rows):
            if ref_cluster(kind, rows) != fpp_cluster(kind, rows):
                raise AssertionError(f"{kind}: kernel cluster counts differ")
            return "equal"

        yield Case(name, {"kind": kind, "boxes": sum(len(x) for x in lists[0])},
                   {"kernel_ref": lambda kind=kind, rows=rows: ref_cluster(kind, rows),
                    "kernel_fpp": lambda kind=kind, rows=rows: fpp_cluster(kind, rows)}, check=check)


# ------------------------------------------------------------------ level 2


@benchmark(
    name="fusion.nd.postprocess.wbf", level="postprocess", suites=("quick",), params=_SYNTH, quick_params=_QUICK,
    smoke_params=_SMOKE,
    notes=("weighted_boxes_fusion_3d / _1d of the drop-in and the native fpp.weighted_boxes_fusion against ensemble-boxes "
           "1.0.11 on synthetic 3-model lists: 20x to 246x (3D) and 31x to 193x (1D) for the drop-in; the native call is "
           "25x to 212x and 41x to 185x. The native call uses FastPiPo's tie rule and can fuse tied boxes differently."),
)
def postprocess(ctx: Context):
    import fastpipo as fpp

    for kind, name, lists in _grid(ctx):
        ref_fn, fpp_fn = _fns(kind)
        kwargs = {"iou_thr": THR}
        config = {"kind": kind, "boxes": sum(len(x) for x in lists[0])}
        box_shape = (-1, 6) if kind == "3d" else (-1, 2)
        boxes, scores, labels, models_ = native_arrays(kind, lists)

        def native():
            return fpp.weighted_boxes_fusion(boxes, scores, labels, threshold=THR, model_ids=models_)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok, seconds, why = guarded_warmup(lambda: ref_fn(*lists, **kwargs), limit_s=compare.LIMIT_S)
        if not ok:
            yield _skipped(name, config, why)
            continue

        def quiet(fn):
            def call():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return fn(*lists, **kwargs)
            return call

        def check(quiet_ref=quiet(ref_fn), quiet_got=quiet(fpp_fn), native=native, box_shape=box_shape):
            reference = quiet_ref()
            compare.must_equal("dropin", reference, quiet_got())
            result = native()
            got = (result.boxes.reshape(box_shape), result.scores, result.class_ids.astype(np.float64))
            compare.must_equal("native", tuple(np.asarray(x, dtype=np.float64) for x in reference), got)
            return "equal"

        case = Case(name, config, {"post_ref": quiet(ref_fn), "post_fpp": quiet(fpp_fn), "post_native": native},
                    check=check, pairs={"post_fpp": "post_ref", "post_native": "post_ref"})
        case.repeats, case.warmup = compare.repeats_for(seconds, ctx.params["repeats"]), 1
        yield case


# ------------------------------------------------------------------ level 3: public models


@benchmark(
    name="fusion.nd.e2e.thumos14", level="end_to_end", needs=("gpu", "actionformer", "thumos14-i3d-features",
                                                              "thumos14-actionformer-checkpoint"),
    params={"top": 6, "warmup": 1, "repeats": 7, "af_iou": 0.5}, smoke_params={"top": 1},
    notes=("ActionFormer on THUMOS14 (I3D features), the pre-NMS candidates (about 12,000 per video) fused with "
           "weighted_boxes_fusion_1d instead of its NMS: 7.9x to 9.4x faster than the ensemble-boxes route end to end "
           "because inference takes 48 to 63 ms (the fusion alone is 44x to 52x). post_actionformer_soft_nms is a "
           "different algorithm, for scale only."),
)
def e2e_1d(ctx: Context):
    import ensemble_boxes as eb
    import torch

    import fastpipo as fpp
    from fastpipo import ensemble_boxes as fpp_eb

    p = ctx.params
    clone = Path(ctx.data("actionformer")) / "repo"
    ckpt = nd_models.prepare_actionformer(clone, ctx.data("thumos14-i3d-features"),
                                          ctx.data("thumos14-actionformer-checkpoint"))
    cfg, model, videos = nd_models.load_actionformer(clone, ckpt)
    counts = {v[0]["video_id"]: int(len(nd_models.af_candidates(model, v)[1][0])) for v in videos}
    top = sorted(counts, key=lambda k: (-counts[k], k))[: p["top"]]
    by_id = {v[0]["video_id"]: v for v in videos}
    test_cfg = cfg["model"]["test_cfg"]
    kw = {"iou_thr": p["af_iou"], "skip_box_thr": float(test_cfg["min_score"])}
    import sys

    sys.path.insert(0, str(clone))
    from libs.utils import batched_nms

    for vid in top:
        video = by_id[vid]
        lists = nd_models.af_candidates(model, video)
        n = len(lists[1][0])

        def native(lists=lists):
            b, s, label, _ = native_input("1d", lists[0][0], lists[1][0], lists[2][0],
                                          np.zeros(len(lists[1][0]), dtype=np.int64))
            return fpp.weighted_boxes_fusion(b, s, label, threshold=p["af_iou"])

        def soft_nms(lists=lists, video=video):
            segs = torch.from_numpy(lists[0][0] * float(video[0]["duration"]))
            return batched_nms(segs, torch.from_numpy(lists[1][0]), torch.from_numpy(lists[2][0]), 0.1,
                               test_cfg["min_score"], test_cfg["max_seg_num"], use_soft_nms=True, multiclass=True,
                               sigma=0.5, voting_thresh=test_cfg["voting_thresh"])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok, seconds, why = guarded_warmup(lambda: eb.weighted_boxes_fusion_1d(*lists, **kw), limit_s=compare.LIMIT_S)
        if not ok:
            yield _skipped(vid, {"video": vid, "candidates": n}, why)
            continue

        def timed(fusion, video=video):
            def run():
                cand = nd_models.af_candidates(model, video)
                torch.cuda.synchronize()
                return fusion(cand) if fusion else None
            return run

        def check(lists=lists, native=native):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a = compare.agree("dropin_1d", lambda d: eb.weighted_boxes_fusion_1d(*d, **kw),
                                  lambda d: fpp_eb.weighted_boxes_fusion_1d(*d, **kw), lists)
                b = compare.agree("native_1d", lambda d: eb.weighted_boxes_fusion_1d(*d, **kw), lambda d: native(), lists)
            return a if a == b else (a if a != "equal" else b)

        variants = {
            "infer": timed(None),
            "e2e_ref": timed(lambda c: eb.weighted_boxes_fusion_1d(*c, **kw)),
            "e2e_dropin": timed(lambda c: fpp_eb.weighted_boxes_fusion_1d(*c, **kw)),
            "e2e_native": timed(lambda c: native()),
        }
        yield Case(vid, {"video": vid, "candidates": n}, variants, check=check,
                   repeats=compare.repeats_for(seconds, p["repeats"]),
                   pairs={"e2e_dropin": "e2e_ref", "e2e_native": "e2e_ref"})
        yield Case(f"{vid}:fusion_only", {"video": vid, "candidates": n}, {
            "post_ref": lambda lists=lists: eb.weighted_boxes_fusion_1d(*lists, **kw),
            "post_dropin": lambda lists=lists: fpp_eb.weighted_boxes_fusion_1d(*lists, **kw),
            "post_native": native, "post_actionformer_soft_nms": soft_nms},
            check=lambda: "unchecked", repeats=compare.repeats_for(seconds, max(5, p["repeats"])),
            pairs={"post_dropin": "post_ref", "post_native": "post_ref"})


@benchmark(
    name="fusion.nd.e2e.luna16", level="end_to_end",
    needs=("gpu", "monai-lung-nodule-bundle", "luna16-fold0-val", "luna16-datasplit", "luna16-ranking"),
    params={"top": 3, "warmup": 1, "repeats": 3, "luna_iou": 0.3}, smoke_params={"top": 1},
    notes=("MONAI lung_nodule_ct_detection (3D RetinaNet) on LUNA16 fold-0 validation scans with flip test-time augmentation "
           "(the original and flips along x, y, z), fused with weighted_boxes_fusion_3d: NO MEASURABLE GAIN with the "
           "bundle's setting (112 to 292 boxes; the fusion is 5 to 21 ms of 8 to 34 s of inference). With a dense setting "
           "(score threshold 0.001, 1,200 boxes) the reference's fusion takes 358 to 442 ms, at most a few percent of the "
           "end-to-end time. The detector's fp16 scores tie."),
)
def e2e_3d(ctx: Context):
    import ensemble_boxes as eb
    import torch

    import fastpipo as fpp
    from fastpipo import ensemble_boxes as fpp_eb

    p = ctx.params
    bundle = Path(ctx.data("monai-lung-nodule-bundle")) / "lung_nodule_ct_detection"
    _, detector, preprocessing, datalist = nd_models.load_luna_detector(
        bundle, ctx.data("luna16-fold0-val"), nd_models.split_dir(ctx.data("luna16-datasplit")))
    counts = json.loads((Path(ctx.data("luna16-ranking")) / "luna_rank_fold0.json").read_text())
    by_name = {Path(item["image"]).name: item for item in datalist}
    for config, score_thresh in nd_models.LUNA_CONFIGS.items():
        top = sorted(counts, key=lambda k: (-counts[k][config], -counts[k]["bundle_default"], k))[: p["top"]]
        nd_models.set_luna_selector(detector, score_thresh)
        kw = {"iou_thr": p["luna_iou"], "skip_box_thr": score_thresh}
        for name in top:
            volume = preprocessing({"image": by_name[name]["image"]})["image"].to("cuda")
            lists = nd_models.luna_tta(detector, volume)
            n = int(sum(len(s) for s in lists[1]))

            def native(tta, kw=kw):
                ids = np.concatenate([np.full(len(s), t, dtype=np.int64) for t, s in enumerate(tta[1])])
                b, s, _, ids = native_input("3d", np.concatenate(tta[0]), np.concatenate(tta[1]), None, ids)
                return fpp.weighted_boxes_fusion(b, s, None, threshold=p["luna_iou"], model_ids=ids)

            def timed(fusion, volume=volume):
                def run():
                    tta = nd_models.luna_tta(detector, volume)
                    torch.cuda.synchronize()
                    return fusion(tta) if fusion else None
                return run

            def check(lists=lists, kw=kw, native=native):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    a = compare.agree("dropin_3d", lambda d: eb.weighted_boxes_fusion_3d(*d, **kw),
                                      lambda d: fpp_eb.weighted_boxes_fusion_3d(*d, **kw), lists)
                    b = compare.agree("native_3d", lambda d: eb.weighted_boxes_fusion_3d(*d, **kw), native, lists)
                return a if a != "equal" else b

            variants = {
                "infer": timed(None),
                "e2e_ref": timed(lambda tta, kw=kw: eb.weighted_boxes_fusion_3d(*tta, **kw)),
                "e2e_dropin": timed(lambda tta, kw=kw: fpp_eb.weighted_boxes_fusion_3d(*tta, **kw)),
                "e2e_native": timed(lambda tta: native(tta)),
            }
            label = f"{config}: {name[-12:-4]}"
            yield Case(label, {"config": config, "scan": name, "boxes": n, "shape": list(volume.shape[1:])}, variants,
                       check=check, pairs={"e2e_dropin": "e2e_ref", "e2e_native": "e2e_ref"})
            yield Case(f"{label}:fusion_only", {"config": config, "scan": name, "boxes": n}, {
                "post_ref": lambda lists=lists, kw=kw: eb.weighted_boxes_fusion_3d(*lists, **kw),
                "post_dropin": lambda lists=lists, kw=kw: fpp_eb.weighted_boxes_fusion_3d(*lists, **kw),
                "post_native": lambda lists=lists, native=native: native(lists)},
                check=lambda: "unchecked", repeats=max(5, p["repeats"]),
                pairs={"post_dropin": "post_ref", "post_native": "post_ref"})
