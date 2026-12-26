"""Test-only shim: Ultralytics' tiled predict and val through FastPiPo's merge (``model.predict(tile=...)``).

This was ``fastpipo.ultralytics`` until it was removed from the package (decision log, 9 Dec 2026): on real
detections Ultralytics' own merge costs a few milliseconds of a predict call, so swapping it gains nothing. It stays
here because the goldens use it to prove that ``fpp.merge_tiles(semantics="ultralytics")`` and ``fpp.merge_tile_maps``
equal Ultralytics through the real ``predict``, ``val``, ``Results.merge_tiles`` and ``_loose`` paths.

``register()`` replaces ``ultralytics.utils.ops.merge_tiles`` with :func:`merge_tiles_payloads`, which returns what
Ultralytics 8.4.222, 8.4.231 and 8.4.254 return (same keys, dtypes and devices; xyxy results bit for bit) but decides on NumPy arrays
with FastPiPo's kernels. torch and ultralytics are imported inside the functions that need them. Ultralytics is
AGPL-3.0; this module is written from its behavior and contains none of its code.
"""

from __future__ import annotations

import importlib
import logging
import math
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from fastpipo._ultra_tiles import merge as _merge
from fastpipo._ultra_tiles import merge_tile_maps as _merge_tile_maps

__all__ = ["merge_tiles_payloads", "register", "unregister"]

#: The Ultralytics versions whose payload format and merge rules this adapter was written against and tested with.
SUPPORTED_VERSIONS = ("8.4.222", "8.4.231", "8.4.254", "8.4.259")

_log = logging.getLogger("fastpipo")
_original: Callable[..., Any] | None = None


def register() -> Callable[..., Any]:
    """Make Ultralytics' tiled predict and val use FastPiPo's merge; return the function it replaced.

    A second call changes nothing and returns the same original. A warning is logged when the installed Ultralytics
    is not one of ``SUPPORTED_VERSIONS``: the payload format is internal to Ultralytics and may differ in other versions.
    """
    global _original
    ultralytics = importlib.import_module("ultralytics")
    ops: Any = importlib.import_module("ultralytics.utils.ops")
    if _original is not None:
        if ops.merge_tiles is merge_tiles_payloads:
            return _original
        _original = None  # something restored (or replaced) the function by hand: start again
    version = getattr(ultralytics, "__version__", None)
    if version not in SUPPORTED_VERSIONS:
        _log.warning(
            "the Ultralytics shim was written for ultralytics %s, found %s: the tile payload format is internal "
            "to Ultralytics and may differ",
            " or ".join(SUPPORTED_VERSIONS),
            version,
        )
    _original = ops.merge_tiles
    ops.merge_tiles = merge_tiles_payloads
    return _original


def unregister(original: Callable[..., Any] | None = None) -> None:
    """Restore ``ultralytics.utils.ops.merge_tiles``: ``original`` (what :func:`register` returned) or the saved one.

    Without a registration and without ``original`` this does nothing.
    """
    global _original
    target = original if original is not None else _original
    if target is None:
        return
    ops: Any = importlib.import_module("ultralytics.utils.ops")
    ops.merge_tiles = target
    _original = None


def _windows_array(windows: Sequence[Sequence[int]]) -> np.ndarray:
    return np.asarray([[int(v) for v in w] for w in windows], dtype=np.int64).reshape(-1, 4)


def _merge_maps(predictions: list[dict], windows: Sequence, shape: tuple[int, int]) -> dict:
    import torch

    key = next(iter(predictions[0]))
    first = predictions[0][key]
    maps = [p[key].detach().cpu().numpy() for p in predictions]
    out = _merge_tile_maps(maps, _windows_array(windows), mode="center" if key == "semantic_mask" else "blend",
                           image_shape=shape)
    return {key: torch.from_numpy(np.ascontiguousarray(out)).to(first.device)}


def _clip_rois(rois: Any, shape: tuple[int, int]) -> Any:
    """Clip ``(n, 6)`` rois ``x1, y1, x2, y2, ...`` to ``[0, W] x [0, H]`` (a copy)."""
    out = rois.clone()
    out[:, [0, 2]] = out[:, [0, 2]].clamp(0, shape[1])
    out[:, [1, 3]] = out[:, [1, 3]].clamp(0, shape[0])
    return out


def _merge_masks(predictions: list[dict], windows: Sequence, shape: tuple[int, int], keep: Any) -> tuple:
    """Box-local masks ``(rois, masks, (h, w))`` of the kept rows in the full-image frame, as Ultralytics returns them.

    The stride ``r`` is the window's larger side over the mask frame's larger side, rounded; each window's first
    sampled pixel is ``(v - r // 2 + r - 1) // r``; a dense ``(n, h, w)`` stack is box-local with every box spanning
    its window. Mask pixels are never copied.
    """
    import torch

    parts = [(p["masks"], w) for p, w in zip(predictions, windows) if "masks" in p]
    template, (x1, y1, x2, y2) = parts[0]
    frame = template[2] if isinstance(template, tuple) else template.shape[-2:]
    r = round(max(x2 - x1, y2 - y1) / max(frame))
    h, w = math.ceil(shape[0] / r), math.ceil(shape[1] / r)
    rois: list = []
    masks: list = []
    for m, window in parts:
        if not isinstance(m, tuple):
            rows = [[0, 0, m.shape[2], m.shape[1], 0, j] for j in range(len(m))]
            m = (torch.tensor(rows, dtype=torch.long, device=m.device).view(-1, 6), [m])
        ox, oy = ((v - r // 2 + r - 1) // r for v in window[:2])
        rois.append(m[0] + m[0].new_tensor([ox, oy, ox, oy, len(masks), 0]))
        masks += m[1]
    return _clip_rois(torch.cat(rois)[keep], (h, w)), masks, (h, w)


def _merge_boxes(predictions: list[dict], windows: Sequence, shape: tuple[int, int], iou: float, agnostic: bool,
                 max_det: int) -> dict:
    import torch

    first = predictions[0]
    device = first["bboxes"].device
    boxes = torch.cat([p["bboxes"] for p in predictions]).float()
    skip = {"bboxes", "masks", "keypoints"}
    output = {k: torch.cat([p[k] for p in predictions]) for k in first if k not in skip}
    # the class offset in the dtype of `cls` (float16 payloads round, and overflow to inf, as in the reference)
    classes = output["cls"][:, None] * (0 if agnostic else 2 * max(shape) + 1)
    counts = [len(p["bboxes"]) for p in predictions]
    kernel = None
    if device.type != "cpu" and "torchvision" in sys.modules:
        # as nms_boxes does for device tensors: torchvision's kernel on the payload's device (the CUDA kernel is not the CPU one)
        import torchvision

        def kernel(candidates: np.ndarray, conf: np.ndarray, threshold: float) -> np.ndarray:
            kept = torchvision.ops.nms(torch.from_numpy(candidates).to(device), torch.from_numpy(conf).to(device), threshold)
            return kept.cpu().numpy()

    result = _merge(
        boxes.detach().cpu().numpy(), output["conf"].float().detach().cpu().numpy(), None,
        tile_counts=counts, tiles=_windows_array(windows), image_shape=shape, threshold=iou,
        class_agnostic=agnostic, max_det=max(max_det, 1),
        _offsets=classes[:, 0].float().detach().cpu().numpy(), _nms_kernel=kernel,
    )
    rows = 0 if max_det == 0 else result.keep.shape[0]  # `[:0]` of the reference: nothing is kept
    keep = torch.from_numpy(result.keep[:rows]).to(device)
    out: dict[str, Any] = {"bboxes": torch.from_numpy(result.boxes[:rows]).to(device)}
    out.update({k: v[keep] for k, v in output.items()})
    if "keypoints" in first:
        origin = torch.tensor(_windows_array(windows)[:, :2], dtype=torch.float32)
        rows = torch.repeat_interleave(origin, torch.tensor(counts), dim=0).to(device)
        keypoints = torch.cat([p["keypoints"] for p in predictions])[keep].clone()
        keypoints[..., :2] += rows[keep, None]
        out["keypoints"] = keypoints
    if any("masks" in p for p in predictions):
        out["masks"] = _merge_masks(predictions, windows, shape, keep)
    return out


def _fallback(reason: str, predictions, windows, shape, iou, agnostic, max_det):
    """What Ultralytics does with inputs FastPiPo's kernels do not take: call the function ``register()`` replaced."""
    if _original is None:
        raise ValueError(f"{reason}; FastPiPo does not merge these inputs (register() first to fall back to Ultralytics)")
    return _original(predictions, windows, shape, iou, agnostic, max_det)


def merge_tiles_payloads(
    predictions: list[dict],
    windows: list[tuple],
    shape: tuple[int, int],
    iou: float,
    agnostic: bool,
    max_det: int,
) -> dict:
    """Drop-in for ``ultralytics.utils.ops.merge_tiles(predictions, windows, shape, iou, agnostic, max_det)``.

    ``predictions`` is one payload dict per window (task postprocessing already done, window coordinates):
    ``bboxes`` xyxy or xywhr with ``conf`` and ``cls``, optionally ``keypoints``, ``masks`` (dense or box-local
    ``(rois, masks, shape)``) and extra columns such as ``feats``; or one ``probs``, ``semantic_mask`` or ``depth``
    tensor. Returns the merged payload with the keys, dtypes and device the reference returns. NMS runs on the CPU
    (torchvision's CPU kernel is reproduced; for tensors on another device the adapter calls torchvision's kernel on that device, as Ultralytics does). xywhr decisions use NumPy's ``cos``, ``sin`` and ``exp``, so a pair
    within 1e-5 of the threshold can differ from torch's.
    """
    import torch

    first = predictions[0]
    if len(windows) == 1 and tuple(windows[0]) == (0, 0, shape[1], shape[0]):
        return first
    if "probs" in first:
        return {"probs": torch.stack([p["probs"] for p in predictions]).mean(0)}
    args = (predictions, windows, shape, iou, agnostic, max_det)
    if "bboxes" not in first:
        try:
            return _merge_maps(predictions, windows, shape)
        except TypeError as err:  # dtypes NumPy has no equivalent for (bfloat16 depth maps)
            return _fallback(str(err), *args)
    finite = all(bool(torch.isfinite(p["bboxes"]).all() and torch.isfinite(p["conf"]).all()) for p in predictions)
    if not finite:
        return _fallback("boxes or scores contain NaN or inf", *args)
    if max_det < 0:
        return _fallback("max_det is negative", *args)
    return _merge_boxes(predictions, windows, shape, iou, agnostic, max_det)
