"""Spike step 0: end-to-end time breakdown of SAHI sliced inference.

Answers the first question of the spike (step 0): what share of
`sahi.predict.get_sliced_prediction` time is postprocessing, and within
postprocessing, how much is the grouping kernel versus Python-side merging.

Run once per device in a separate process, because SAHI's "auto" backend
depends on whether CUDA is visible:

    CUDA_VISIBLE_DEVICES=0  python step0_end_to_end.py --device cuda:0 ...
    CUDA_VISIBLE_DEVICES="" python step0_end_to_end.py --device cpu ...

Timing levels reported per image:
    total        wall time of get_sliced_prediction
    slice        SAHI "slice" duration
    inference    model forward passes (Ultralytics), including the full-image pass
    convert      SAHI converting raw model output to ObjectPrediction
    other        rest of SAHI "prediction" (shifting, filtering, list building)
    postprocess  SAHI "postprocess" duration (GreedyNMMPostprocess.__call__)

Postprocess breakdown, measured on the exact prediction list captured from
the end-to-end run, for each available backend:
    to_numpy     ObjectPredictionList(...).tonumpy()
    kernel       batched_greedy_nmm / greedy_nmm (level 1 in plan section 7.3)
    merge        _apply_merge on ObjectPrediction objects
    full         GreedyNMMPostprocess.__call__ (level 2)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize(values: list[float]) -> dict[str, float]:
    """Return median, p95, and mean in milliseconds."""
    ms = [v * 1000.0 for v in values]
    return {"median_ms": statistics.median(ms), "p95_ms": percentile(ms, 0.95), "mean_ms": statistics.fmean(ms)}


def cpu_model() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor()


def environment_info(args: argparse.Namespace) -> dict:
    import numba
    import numpy as np
    import sahi
    import torch
    import torchvision
    import ultralytics

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "load_average_1m_at_start": os.getloadavg()[0],
        "torch_threads": torch.get_num_threads(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "sahi": sahi.__version__,
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "numba": numba.__version__,
        },
    }
    return info


class Timers:
    """Accumulates time spent in wrapped methods during one sliced prediction."""

    def __init__(self) -> None:
        self.inference = 0.0
        self.convert = 0.0
        self.depth = 0

    def reset(self) -> None:
        self.inference = 0.0
        self.convert = 0.0


def instrument_model(detection_model, timers: Timers, cuda: bool) -> None:
    """Wrap inference and conversion methods on the model instance with timers."""
    import torch

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    def wrap(name: str, attr: str) -> None:
        original = getattr(detection_model, name)

        def wrapped(*a, **kw):
            # Methods call each other (Ultralytics perform_inference calls
            # perform_batch_inference), so only time the outermost call.
            if timers.depth > 0:
                return original(*a, **kw)
            timers.depth += 1
            try:
                sync()
                t0 = time.perf_counter()
                result = original(*a, **kw)
                sync()
                setattr(timers, attr, getattr(timers, attr) + time.perf_counter() - t0)
            finally:
                timers.depth -= 1
            return result

        setattr(detection_model, name, wrapped)

    wrap("perform_inference", "inference")
    wrap("perform_batch_inference", "inference")
    wrap("convert_original_predictions", "convert")


def install_postprocess_capture(store: dict) -> None:
    """Record the prediction list passed to GreedyNMMPostprocess.__call__."""
    from sahi.postprocess import combine

    original_call = combine.GreedyNMMPostprocess.__call__

    def capturing_call(self, object_predictions):
        store["predictions"] = list(object_predictions)
        store["params"] = {
            "match_threshold": self.match_threshold,
            "match_metric": self.match_metric,
            "class_agnostic": self.class_agnostic,
        }
        return original_call(self, object_predictions)

    combine.GreedyNMMPostprocess.__call__ = capturing_call
    store["original_call"] = original_call


def available_backends(cuda: bool) -> list[str]:
    backends = ["numba", "numpy"]
    if cuda:
        backends.append("torchvision")
    return backends


def breakdown_postprocess(predictions, params: dict, backend: str, repeats: int, warmup: int) -> dict:
    """Time each part of GreedyNMMPostprocess.__call__ on a fixed prediction list."""
    from sahi.postprocess import combine
    from sahi.postprocess.backends import resolve_backend, set_postprocess_backend
    from sahi.postprocess.utils import ObjectPredictionList

    set_postprocess_backend(backend)
    resolved = resolve_backend()
    kernel_func = combine.greedy_nmm if params["class_agnostic"] else combine.batched_greedy_nmm
    postprocess = combine.GreedyNMMPostprocess(**params)

    times: dict[str, list[float]] = {"to_numpy": [], "kernel": [], "merge": [], "full": []}
    n_out = None
    for i in range(warmup + repeats):
        preds = copy.deepcopy(predictions)

        t0 = time.perf_counter()
        opl = ObjectPredictionList(preds)
        preds_np = opl.tonumpy()
        t1 = time.perf_counter()
        keep_to_merge = kernel_func(
            preds_np, match_threshold=params["match_threshold"], match_metric=params["match_metric"]
        )
        t2 = time.perf_counter()
        merged = combine._apply_merge(opl, keep_to_merge, params["match_metric"], params["match_threshold"])
        t3 = time.perf_counter()

        preds_full = copy.deepcopy(predictions)
        t4 = time.perf_counter()
        full_out = postprocess(preds_full)
        t5 = time.perf_counter()

        if len(full_out) != len(merged):
            raise RuntimeError("breakdown and full postprocess disagree on output count")
        n_out = len(merged)
        if i >= warmup:
            times["to_numpy"].append(t1 - t0)
            times["kernel"].append(t2 - t1)
            times["merge"].append(t3 - t2)
            times["full"].append(t5 - t4)

    set_postprocess_backend("auto")
    return {
        "backend": resolved,
        "n_out": n_out,
        **{k: summarize(v) for k, v in times.items()},
    }


def run_image(image_path: str, detection_model, timers: Timers, capture: dict, args, cuda: bool) -> dict:
    from sahi.postprocess.backends import resolve_backend, set_postprocess_backend
    from sahi.predict import get_sliced_prediction

    set_postprocess_backend("auto")
    auto_backend = resolve_backend()

    # Decode once, outside the timed region, so file I/O does not skew results.
    from PIL import Image
    import numpy as np

    image = np.asarray(Image.open(image_path).convert("RGB"))

    kwargs = dict(
        detection_model=detection_model,
        slice_height=args.slice_size,
        slice_width=args.slice_size,
        overlap_height_ratio=args.overlap,
        overlap_width_ratio=args.overlap,
        postprocess_type="GREEDYNMM",
        postprocess_match_metric="IOS",
        postprocess_match_threshold=0.5,
        postprocess_class_agnostic=False,
        batch_size=args.batch_size,
        verbose=0,
    )

    for _ in range(args.warmup):
        get_sliced_prediction(image, **kwargs)

    parts: dict[str, list[float]] = {
        k: [] for k in ("total", "slice", "inference", "convert", "other", "postprocess")
    }
    n_slices = None
    n_out = None
    for _ in range(args.repeats):
        timers.reset()
        t0 = time.perf_counter()
        result = get_sliced_prediction(image, **kwargs)
        total = time.perf_counter() - t0
        d = result.durations_in_seconds
        parts["total"].append(total)
        parts["slice"].append(d["slice"])
        parts["inference"].append(timers.inference)
        parts["convert"].append(timers.convert)
        parts["other"].append(d["prediction"] - timers.inference - timers.convert)
        parts["postprocess"].append(d["postprocess"])
        n_out = len(result.object_prediction_list)

    from sahi.slicing import get_slice_bboxes

    n_slices = len(
        get_slice_bboxes(
            image.shape[0],
            image.shape[1],
            slice_height=args.slice_size,
            slice_width=args.slice_size,
            overlap_height_ratio=args.overlap,
            overlap_width_ratio=args.overlap,
        )
    )

    # Shares use means so the parts add up to the total (medians of parts do not).
    means = {k: statistics.fmean(v) for k, v in parts.items()}
    share = {k: means[k] / means["total"] for k in parts if k != "total"}

    predictions = capture["predictions"]
    params = capture["params"]
    breakdown = [
        breakdown_postprocess(predictions, params, b, args.postprocess_repeats, args.postprocess_warmup)
        for b in available_backends(cuda)
    ]

    return {
        "image": Path(image_path).name,
        "image_size_wh": [int(image.shape[1]), int(image.shape[0])],
        "n_slices": n_slices,
        "n_boxes_into_postprocess": len(predictions),
        "n_boxes_out": n_out,
        "auto_backend": auto_backend,
        "end_to_end": {k: summarize(v) for k, v in parts.items()},
        "share_of_total_mean": share,
        "postprocess_breakdown": breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--model", required=True, help="Path to Ultralytics weights, e.g. yolo26n.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--slice-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--postprocess-warmup", type=int, default=3)
    parser.add_argument("--postprocess-repeats", type=int, default=30)
    parser.add_argument("--cpu-threads", type=int, default=8, help="torch threads for inference")
    parser.add_argument(
        "--image-size", type=int, default=None, help="inference size; default uses the checkpoint's training imgsz"
    )
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    if args.conf < 0.1:
        parser.error("conf < 0.1 makes SAHI switch GREEDYNMM to NMS; this script measures GREEDYNMM")

    import torch

    torch.set_num_threads(args.cpu_threads)
    cuda = args.device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA device requested but CUDA is not available")

    from sahi import AutoDetectionModel

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.model,
        confidence_threshold=args.conf,
        device=args.device,
        image_size=args.image_size,
    )
    effective_imgsz = args.image_size or detection_model.model.overrides.get("imgsz")
    timers = Timers()
    instrument_model(detection_model, timers, cuda)
    capture: dict = {}
    install_postprocess_capture(capture)

    report = {
        "environment": environment_info(args),
        "config": {
            "model": Path(args.model).name,
            "inference_imgsz": effective_imgsz,
            "conf": args.conf,
            "slice_size": args.slice_size,
            "overlap": args.overlap,
            "batch_size": args.batch_size,
            "perform_standard_pred": True,
            "postprocess": "GREEDYNMM / IOS / 0.5 / class-aware",
            "warmup": args.warmup,
            "repeats": args.repeats,
            "postprocess_repeats": args.postprocess_repeats,
        },
        "results": [],
    }
    for image_path in args.images:
        res = run_image(image_path, detection_model, timers, capture, args, cuda)
        report["results"].append(res)
        e2e = res["end_to_end"]
        print(
            f"{res['image']}: total {e2e['total']['median_ms']:.1f} ms, "
            f"postprocess {e2e['postprocess']['median_ms']:.2f} ms "
            f"({100 * res['share_of_total_mean']['postprocess']:.1f}%), "
            f"N in/out {res['n_boxes_into_postprocess']}/{res['n_boxes_out']}, auto={res['auto_backend']}",
            flush=True,
        )

    report["environment"]["load_average_1m_at_end"] = os.getloadavg()[0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
