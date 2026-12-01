"""Level 3: end-to-end sliced prediction, four variants interleaved on one model object.

  sahi_numba    get_sliced_prediction, SAHI numba backend (the baseline)
  sahi_adapter  same call with FastGreedyNMMPostprocess plugged in (drop-in)
  array_native  array-native pipeline (sliced_merge): no ObjectPrediction
  sahi_auto     get_sliced_prediction, SAHI auto backend ("vs auto": torchvision on GPU)

Inference is identical in all variants (same model object, slices, imgsz, conf, device), so
differences come from the non-inference work. Run with CUDA_VISIBLE_DEVICES set to the GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as bc  # noqa: E402

GATE_RATIO = 1.3
STEP0_CEILING_B = {"0000295_02000_d_0000031": 2.10, "visdrone_mosaic_2x2": 1.61}  # imgsz 640, batch 8, conf 0.1
VARIANTS = ("sahi_numba", "sahi_adapter", "array_native", "sahi_auto")


def build_variants(image, model, args, side):
    import sahi.predict as sp
    from fastpipo.sahi import FastGreedyNMMPostprocess
    from sahi.postprocess.backends import set_postprocess_backend

    from array_native_sliced import sliced_merge

    kw = dict(
        detection_model=model, slice_height=args.slice_size, slice_width=args.slice_size,
        overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
        postprocess_type="GREEDYNMM", postprocess_match_metric="IOS", postprocess_match_threshold=0.5,
        postprocess_class_agnostic=False, batch_size=args.batch_size, verbose=0,
    )

    def sahi_call(backend, key):
        set_postprocess_backend(backend)
        res = sp.get_sliced_prediction(image, **kw)
        side[key].append(res.durations_in_seconds["postprocess"] * 1e3)
        side[key + "_out"] = len(res.object_prediction_list)

    def sahi_numba():
        sahi_call("numba", "sahi_numba_pp")

    def sahi_adapter():
        set_postprocess_backend("numba")
        saved = sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"]
        sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = FastGreedyNMMPostprocess
        try:
            res = sp.get_sliced_prediction(image, **kw)
        finally:
            sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = saved
        side["sahi_adapter_pp"].append(res.durations_in_seconds["postprocess"] * 1e3)
        side["sahi_adapter_out"] = len(res.object_prediction_list)

    def array_native():
        res = sliced_merge(image, model, slice_size=args.slice_size, overlap=args.overlap,
                           batch_size=args.batch_size, threshold=0.5, metric="ios", class_agnostic=False)
        side["array_native_out"] = int(res.keep.shape[0])

    def sahi_auto():
        sahi_call("auto", "sahi_auto_pp")

    return {"sahi_numba": sahi_numba, "sahi_adapter": sahi_adapter, "array_native": array_native, "sahi_auto": sahi_auto}


def run_image(path, model, args):
    import sahi.predict as sp
    from sahi.postprocess.backends import set_postprocess_backend

    from array_native_sliced import StageTimer, sliced_merge

    image = bc.load_image(path)
    stem = Path(path).stem
    attempts = []
    for attempt in range(2):
        side = {"sahi_numba_pp": [], "sahi_adapter_pp": [], "sahi_auto_pp": []}
        variants = build_variants(image, model, args, side)
        saved_table = dict(sp.POSTPROCESS_NAME_TO_CLASS)
        try:
            samples = bc.interleaved(variants, args.warmup, args.repeats, sync_names=VARIANTS, sync=bc.cuda_sync)
        finally:
            sp.POSTPROCESS_NAME_TO_CLASS.clear()
            sp.POSTPROCESS_NAME_TO_CLASS.update(saved_table)
            set_postprocess_backend("auto")
        summ = {k: bc.summarize(v) for k, v in samples.items()}
        med = {k: v["median_ms"] for k, v in summ.items()}
        ratios = {
            "array_native_vs_numba": med["sahi_numba"] / med["array_native"],
            "adapter_vs_numba": med["sahi_numba"] / med["sahi_adapter"],
            "array_native_vs_auto": med["sahi_auto"] / med["array_native"],
            "numba_vs_auto": med["sahi_auto"] / med["sahi_numba"],
        }
        pp = {k: float(np.median(v[args.warmup:])) if len(v) > args.warmup else None for k, v in side.items() if k.endswith("_pp")}
        attempts.append({
            "variants": summ, "ratios": ratios, "samples_ms": samples, "sahi_postprocess_median_ms": pp,
            "outputs": {k: side.get(k) for k in side if k.endswith("_out")},
        })
        noisy = [k for k, v in summ.items() if v["noisy"]]
        band = stem in STEP0_CEILING_B and 0.95 * GATE_RATIO <= ratios["array_native_vs_numba"] < GATE_RATIO
        if attempt == 0 and (noisy or band):  # Requirement 5.3 / 5.4: rerun once, keep both
            print(f"  {stem}: rerun (noisy={noisy}, in noise band={band})", flush=True)
            continue
        break

    # merge share of the array-native path from an instrumented run
    stages = []
    for _ in range(args.breakdown_repeats):
        timer = StageTimer(sync=True)
        sliced_merge(image, model, slice_size=args.slice_size, overlap=args.overlap, batch_size=args.batch_size, timer=timer)
        stages.append({k: v * 1e3 for k, v in timer.totals.items()})
    breakdown = {k: float(np.median([s[k] for s in stages])) for k in stages[0]}

    final = attempts[-1]
    res = {"image": stem, "attempts": attempts, "final": final, "array_native_stage_median_ms": breakdown}
    ratio = final["ratios"]["array_native_vs_numba"]
    if stem in STEP0_CEILING_B and args.gate:
        verdict = "pass" if ratio >= GATE_RATIO else ("within noise" if ratio >= 0.95 * GATE_RATIO else "fail")
        res["gate"] = {"required": GATE_RATIO, "ratio": ratio, "verdict": verdict, "step0_ceiling": STEP0_CEILING_B[stem]}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--slice-size", type=int, default=512)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--breakdown-repeats", type=int, default=5)
    p.add_argument("--gate", action="store_true", help="record the level 3 gate verdict (config A only)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = bc.load_model(args.model, args.device, args.conf, args.image_size)
    report = bc.start_report({
        "model": Path(args.model).name, "device": args.device, "imgsz": args.image_size or model.model.overrides.get("imgsz"),
        "conf": args.conf, "batch_size": args.batch_size, "slice_size": args.slice_size, "overlap": args.overlap,
        "postprocess": "GREEDYNMM / IOS / 0.5 / class-aware", "perform_standard_pred": True,
        "warmup": args.warmup, "repeats": args.repeats, "variants": list(VARIANTS),
        "baseline": "SAHI numba backend; sahi_auto is labeled 'vs auto' and is torchvision on GPU",
    })
    for path in args.images:
        res = run_image(path, model, args)
        report["results"].append(res)
        f = res["final"]
        print(f"{res['image']:<28}", {k: round(v["median_ms"], 1) for k, v in f["variants"].items()},
              {k: round(v, 2) for k, v in f["ratios"].items()}, res.get("gate", {}).get("verdict", ""), flush=True)
        bc.write_report(report, args.out)


if __name__ == "__main__":
    main()
