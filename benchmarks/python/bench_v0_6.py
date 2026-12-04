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


def e2e_3d(args, report):
    raise NotImplementedError("level 3a (MONAI on LUNA16) is added in Task 6")


def e2e_1d(args, report):
    raise NotImplementedError("level 3b (ActionFormer on THUMOS14) is added in Task 7")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 10000])
    ap.add_argument("--repeats", type=int, default=11)
    ap.add_argument("--e2e-repeats", type=int, default=7)
    ap.add_argument("--only", choices=["3d", "1d"], help="run one dimension only")
    ap.add_argument("--top", type=int, default=6, help="densest scans or videos for level 3")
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
