"""Array-native sliced prediction: raw model outputs -> merged full-image arrays, no Python objects.

Mirrors ``sahi.predict.get_sliced_prediction`` (same slicing, model call, standard full-image
prediction) but skips ``convert_original_predictions``, ``ObjectPrediction`` and the SAHI
postprocess. Per-tile outputs stay on the device, are concatenated there, copied to the host
once, and merged by ``fpp.merge_tiles``.

Usage:
    python array_native_sliced.py --model M.pt --check IMG...        # equivalence with SAHI
    python array_native_sliced.py --model M.pt --breakdown IMG...    # per-stage timing
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


class StageTimer:
    """Accumulates wall time per stage. With ``sync`` it synchronizes CUDA around each stage."""

    def __init__(self, sync=True):
        self.sync = sync
        self.totals: dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name):
        if self.sync:
            from bench_common import cuda_sync

            cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                from bench_common import cuda_sync

                cuda_sync()
            self.totals[name] = self.totals.get(name, 0.0) + time.perf_counter() - t0


def sliced_merge(
    image,
    model,
    *,
    slice_size=512,
    overlap=0.2,
    batch_size=1,
    threshold=0.5,
    metric="ios",
    class_agnostic=False,
    standard_pred=True,
    return_raw=False,
    timer=None,
):
    """Sliced inference plus array-native merge. Returns a ``GreedyNmmResult``.

    ``image`` is an RGB ``ndarray``. With ``return_raw=True`` returns ``(result, raw)`` where
    ``raw`` holds ``boxes``, ``scores``, ``class_ids``, ``tile_counts``, ``tile_offsets`` and
    ``full_shape`` (the inputs of ``fpp.merge_tiles``). ``timer`` is an optional ``StageTimer``.
    """
    import torch

    import fastpipo as fpp
    from sahi.slicing import slice_image
    from sahi.utils.cv import read_image_as_pil

    timer = timer or StageTimer(sync=False)

    with timer.stage("slice"):
        sliced = slice_image(
            image=image,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            auto_slice_resolution=True,
        )
        n_slices = len(sliced)
        full_shape = (sliced.original_image_height, sliced.original_image_width)
        slice_images = sliced.images  # these properties rebuild lists on each access
        starting_pixels = sliced.starting_pixels

    tensors = []
    counts = []
    offsets = []
    with timer.stage("inference"):
        for start in range(0, n_slices, batch_size):
            batch = slice_images[start : start + batch_size]
            model.perform_batch_inference([np.ascontiguousarray(img) for img in batch])
            for t, px in zip(model._original_predictions, starting_pixels[start : start + batch_size]):
                tensors.append(t)
                counts.append(t.shape[0])
                offsets.append(list(px))
        if n_slices > 1 and standard_pred:
            # what get_prediction does for the full image
            source = sliced.original_image if sliced.original_image is not None else image
            arr = read_image_as_pil(source, return_arr=True)
            model.perform_inference(np.ascontiguousarray(arr))
            t = model._original_predictions[0]
            tensors.append(t)
            counts.append(t.shape[0])
            offsets.append([0, 0])

    with timer.stage("concat_transfer"):
        assert all(t.dtype == torch.float32 and t.shape[1] == 6 for t in tensors), "unexpected output layout"
        raw = torch.cat(tensors).cpu().numpy()

    with timer.stage("merge"):
        boxes = np.ascontiguousarray(raw[:, :4])
        scores = np.ascontiguousarray(raw[:, 4])
        class_ids = raw[:, 5].astype(np.int64)
        tile_counts = np.asarray(counts, dtype=np.int64)
        tile_offsets = np.asarray(offsets, dtype=np.int64)
        result = fpp.merge_tiles(
            boxes, scores, class_ids, tile_counts, tile_offsets,
            full_shape=full_shape, threshold=threshold, metric=metric, class_agnostic=class_agnostic,
        )
    if not return_raw:
        return result
    return result, {
        "boxes": boxes, "scores": scores, "class_ids": class_ids,
        "tile_counts": tile_counts, "tile_offsets": tile_offsets, "full_shape": full_shape,
    }


# ------------------------------------------------------------------ equivalence check


def sahi_input_length(image, model, args):
    """Number of predictions ``get_sliced_prediction`` hands to its postprocess (one SAHI run)."""
    import sahi.predict as sp

    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            pass

        def __call__(self, preds):
            seen["n"] = len(preds)
            return preds

    saved = sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"]
    sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = Recorder
    try:
        sp.get_sliced_prediction(
            image, model, slice_height=args.slice_size, slice_width=args.slice_size,
            overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
            postprocess_type="GREEDYNMM", postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5, postprocess_class_agnostic=False,
            batch_size=args.batch_size, verbose=0,
        )
    finally:
        sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = saved
    return seen.get("n", 0)


def check_image(path, model, args):
    import bench_common as bc
    from sahi.postprocess.backends import set_postprocess_backend

    image = bc.load_image(path)
    result, raw = sliced_merge(
        image, model, slice_size=args.slice_size, overlap=args.overlap, batch_size=args.batch_size,
        threshold=0.5, metric="ios", class_agnostic=False, return_raw=True,
    )
    preds, kept = bc.to_sahi_predictions(
        raw["boxes"], raw["scores"], raw["class_ids"], raw["tile_counts"], raw["tile_offsets"], raw["full_shape"]
    )
    arr = bc.predictions_to_array(preds)
    keep, indices = bc.rows_to_array_index(kept, result.keep, result.groups.indices)
    set_postprocess_backend("numba")
    rep = bc.equivalence_report(
        arr, preds, keep, result.groups.indptr, indices, result.boxes, result.scores, result.class_ids,
        "ios", 0.5, False, "numba",
    )
    set_postprocess_backend("auto")
    n_sahi = sahi_input_length(image, model, args)
    rep.update(
        image=Path(path).name, raw_rows=int(raw["boxes"].shape[0]), predictions_after_filter=len(preds),
        sahi_postprocess_input=n_sahi, count_matches_sahi_run=(n_sahi == len(preds)),
        tiles=int(len(raw["tile_counts"])),
    )
    return rep


def breakdown_image(path, model, args):
    import bench_common as bc

    image = bc.load_image(path)
    for _ in range(args.warmup):
        sliced_merge(image, model, slice_size=args.slice_size, overlap=args.overlap, batch_size=args.batch_size)
    runs = []
    for _ in range(args.repeats):
        timer = StageTimer(sync=True)
        t0 = time.perf_counter()
        sliced_merge(image, model, slice_size=args.slice_size, overlap=args.overlap,
                     batch_size=args.batch_size, timer=timer)
        total = time.perf_counter() - t0
        runs.append({**{k: v * 1e3 for k, v in timer.totals.items()}, "total": total * 1e3})
    keys = runs[0].keys()
    return {"image": Path(path).name, **{k: float(np.median([r[k] for r in runs])) for k in keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--slice-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", nargs="+", metavar="IMAGE")
    mode.add_argument("--breakdown", nargs="+", metavar="IMAGE")
    parser.add_argument("--out", default=None, help="write the JSON report here")
    args = parser.parse_args()

    import bench_common as bc

    model = bc.load_model(args.model, args.device, args.conf, args.image_size)
    if args.check:
        reports = [check_image(p, model, args) for p in args.check]
        # merge_tiles gets SAHI's float64 values, so every keeper must also be bit-exact.
        bad = [r for r in reports if (not r["ok"] or not r["all_keepers_bit_exact"]) and not r["explained"]]
        payload = {"mode": "check", "reports": reports}
    else:
        reports = [breakdown_image(p, model, args) for p in args.breakdown]
        bad = []
        payload = {"mode": "breakdown", "reports": reports}
    text = json.dumps(payload, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    for r in reports:
        if r.get("count_matches_sahi_run") is False:
            print(f"warning: {r['image']}: raw row count differs from SAHI's postprocess input "
                  f"({r['predictions_after_filter']} vs {r['sahi_postprocess_input']}); GPU nondeterminism?",
                  file=sys.stderr)
    if bad:
        print(f"MISMATCH on {[r['image'] for r in bad]}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
