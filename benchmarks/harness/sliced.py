"""Array-native sliced prediction: raw model outputs -> merged full-image arrays, no Python objects.

Mirrors ``sahi.predict.get_sliced_prediction`` (same slicing, model call, standard full-image prediction) but skips
``convert_original_predictions``, ``ObjectPrediction`` and the SAHI postprocess. Per-tile outputs stay on the device,
are concatenated there, copied to the host once, and merged by ``fpp.merge_tiles``. Ported from
``array_native_sliced.py`` (the stage breakdown and its command line were not ported).
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np


class StageTimer:
    """Accumulates wall time per stage. With ``sync`` it synchronizes CUDA around each stage."""

    def __init__(self, sync=True):
        self.sync = sync
        self.totals: dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name):
        if self.sync:
            from .timing import cuda_sync

            cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                from .timing import cuda_sync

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
    """Sliced inference plus array-native merge. Returns a ``MergeResult``.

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
        result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=tile_counts, tiles=tile_offsets, image_shape=full_shape, threshold=threshold, metric=metric, class_agnostic=class_agnostic,
                                 semantics=fpp.sahi.installed_semantics())
    if not return_raw:
        return result
    return result, {
        "boxes": boxes, "scores": scores, "class_ids": class_ids,
        "tile_counts": tile_counts, "tile_offsets": tile_offsets, "full_shape": full_shape,
    }


# ------------------------------------------------------------------ equivalence check


def sahi_input_length(image, model, *, slice_size=512, overlap=0.2, batch_size=8):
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
            image, model, slice_height=slice_size, slice_width=slice_size,
            overlap_height_ratio=overlap, overlap_width_ratio=overlap,
            postprocess_type="GREEDYNMM", postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5, postprocess_class_agnostic=False,
            batch_size=batch_size, verbose=0,
        )
    finally:
        sp.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] = saved
    return seen.get("n", 0)


def check_image(path, model, *, slice_size=512, overlap=0.2, batch_size=8):
    from . import models
    from . import references as bc
    from sahi.postprocess.backends import set_postprocess_backend

    image = models.load_image(path)
    result, raw = sliced_merge(
        image, model, slice_size=slice_size, overlap=overlap, batch_size=batch_size,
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
    n_sahi = sahi_input_length(image, model, slice_size=slice_size, overlap=overlap, batch_size=batch_size)
    rep.update(
        image=Path(path).name, raw_rows=int(raw["boxes"].shape[0]), predictions_after_filter=len(preds),
        sahi_postprocess_input=n_sahi, count_matches_sahi_run=(n_sahi == len(preds)),
        tiles=int(len(raw["tile_counts"])),
    )
    return rep
