"""Decoders for raw detector outputs: Ultralytics YOLO (HBB, end-to-end) and shared input helpers.

The score scans and NMS run in C++; the NumPy parts work on the rows that pass the threshold and follow the
reference's float32 operation order (docs/semantics.md, "v0.13 decoding rules").
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._checks import check_bool, check_int, check_threshold
from ._meta import BatchMeta, ImageMeta
from ._result import DetectionResult

_log = logging.getLogger("fastpipo")


def _prepare_raw(values: Any, name: str, ndim: int, hint: str = "") -> np.ndarray:
    """A float32 C-contiguous array of `ndim` dimensions with finite values.

    float32 contiguous input is used as is. Other numeric dtypes are converted to float32 and non-contiguous input
    is copied, each with a debug-level log message. NaN or inf raises ``ValueError``.
    """
    arr = np.asarray(values)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a numeric array, got dtype {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got shape {arr.shape}{hint}")
    if arr.dtype != np.float32:
        _log.debug("%s: converting dtype %s to float32", name, arr.dtype)
        arr = arr.astype(np.float32)
    if not arr.flags["C_CONTIGUOUS"]:
        _log.debug("%s: copying non-contiguous input to a contiguous array", name)
        arr = np.ascontiguousarray(arr)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf")
    return arr


def _check_classes(classes: npt.ArrayLike | None) -> np.ndarray | None:
    if classes is None:
        return None
    arr = np.asarray(classes)
    if arr.ndim != 1:
        raise ValueError(f"classes must be a 1-D sequence of class ids, got shape {arr.shape}")
    if arr.dtype.kind == "f":
        if not np.all(arr == np.round(arr)):
            raise ValueError("classes must be integer-valued")
    elif arr.dtype.kind not in "iu":
        raise TypeError(f"classes must be integers, got dtype {arr.dtype}")
    return arr.astype(np.int64)


def _empty(boxes_cols: int, extra_cols: int | None) -> DetectionResult:
    return DetectionResult(
        boxes=np.zeros((0, boxes_cols), np.float32),
        scores=np.zeros(0, np.float32),
        class_ids=np.zeros(0, np.int64),
        index=np.zeros(0, np.int64),
        extra=None if extra_cols is None else np.zeros((0, extra_cols), np.float32),
    )


def _map_xywhr(boxes: np.ndarray, meta: ImageMeta) -> np.ndarray:
    """xywhr boxes to the original image as Ultralytics' ``scale_boxes(xywh=True)``: subtract the pad from the
    center, divide x and w by the x scale and y and h by the y scale; the angle is unchanged and nothing is clipped."""
    ox, oy = (np.float32(v) for v in meta._offsets())
    sx, sy = (np.float32(v) for v in meta.scale)
    out = boxes.copy()
    out[:, 0] = (boxes[:, 0] - ox) / sx
    out[:, 1] = (boxes[:, 1] - oy) / sy
    out[:, 2] = boxes[:, 2] / sx
    out[:, 3] = boxes[:, 3] / sy
    return out


def _map_boxes(
    results: list[DetectionResult], meta: ImageMeta | BatchMeta | None, rotated: bool = False
) -> list[DetectionResult]:
    """`results` with boxes mapped to the original image: ``meta.to_original(clip=True)`` for HBB boxes, the
    ``scale_boxes(xywh=True)`` rule for xywhr boxes (`rotated`)."""
    if meta is None:
        return results
    if isinstance(meta, ImageMeta):
        metas: Sequence[ImageMeta] = [meta]
    elif isinstance(meta, BatchMeta):
        metas = list(meta)
    else:
        raise TypeError(f"meta must be an ImageMeta or a BatchMeta, got {type(meta).__name__}")
    if len(metas) != len(results):
        raise ValueError(f"meta describes {len(metas)} image(s), the batch has {len(results)}")
    out = []
    for r, m in zip(results, metas):
        if r.boxes.shape[0] == 0:
            boxes = r.boxes
        elif rotated:
            boxes = _map_xywhr(r.boxes, m)
        else:
            boxes = m.to_original(r.boxes, clip=True).astype(np.float32, copy=False)
        out.append(dataclasses.replace(r, boxes=boxes))
    return out


_EPS = np.float32(1e-7)


def _covariance(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian covariance terms ``a, b, c`` of xywhr boxes, each ``(N, 1)`` (Ultralytics' operation order)."""
    a = boxes[:, 2:3] * boxes[:, 2:3] / np.float32(12)
    b = boxes[:, 3:4] * boxes[:, 3:4] / np.float32(12)
    angle = boxes[:, 4:5]
    cos, sin = np.cos(angle), np.sin(angle)
    cos2, sin2 = cos * cos, sin * sin
    return a * cos2 + b * sin2, a * sin2 + b * cos2, (a - b) * cos * sin


def _probiou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Probabilistic IoU of every pair of xywhr boxes, ``(N, M)`` float32, as ``batch_probiou`` computes it
    (float32 operations in the reference's order; ``cos``, ``sin``, ``exp`` and ``log`` are NumPy's)."""
    x1, y1 = a[:, 0:1], a[:, 1:2]
    x2, y2 = b[:, 0][None], b[:, 1][None]
    a1, b1, c1 = _covariance(a)
    a2, b2, c2 = (v[:, 0][None] for v in _covariance(b))
    sa, sb, sc = a1 + a2, b1 + b2, c1 + c2
    det = sa * sb - sc * sc
    denom = det + _EPS
    t1 = ((sa * ((y1 - y2) * (y1 - y2)) + sb * ((x1 - x2) * (x1 - x2))) / denom) * np.float32(0.25)
    t2 = ((sc * (x2 - x1) * (y1 - y2)) / denom) * np.float32(0.5)
    g1 = np.maximum(a1 * b1 - c1 * c1, np.float32(0))
    g2 = np.maximum(a2 * b2 - c2 * c2, np.float32(0))
    t3 = np.log(det / (np.float32(4) * np.sqrt(g1 * g2) + _EPS) + _EPS) * np.float32(0.5)
    bd = np.clip(t1 + t2 + t3, _EPS, np.float32(100))
    hd = np.sqrt(np.float32(1) - np.exp(-bd) + _EPS)
    return np.float32(1) - hd


def _fast_nms(boxes: np.ndarray, scores: np.ndarray, threshold: float, block: int = 256) -> np.ndarray:
    """Ultralytics' ``TorchNMS.fast_nms`` with ``batch_probiou`` on xywhr boxes: input indices in score-descending
    order (ties by input index) of the boxes that no higher-scored box overlaps with probiou ``>`` threshold.

    A box is dropped by any earlier box, suppressed or not, so every pair is evaluated; rows are processed in blocks
    to keep the memory at ``block * N`` floats.
    """
    n = boxes.shape[0]
    order = np.argsort(-scores, kind="stable")
    sorted_boxes = np.ascontiguousarray(boxes[order])
    dropped = np.zeros(n, np.bool_)
    cols = np.arange(n)
    for start in range(0, n, block):
        stop = min(start + block, n)
        ious = _probiou(sorted_boxes[start:stop], sorted_boxes)
        later = cols[None, :] > np.arange(start, stop)[:, None]
        dropped |= ((ious > np.float32(threshold)) & later).any(0)
    return order[~dropped]


def decode_yolo(
    prediction: npt.ArrayLike,
    *,
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    classes: npt.ArrayLike | None = None,
    class_agnostic: bool = False,
    multi_label: bool = False,
    max_det: int = 300,
    num_classes: int | None = None,
    max_nms: int = 30000,
    max_wh: int = 7680,
    rotated: bool = False,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode a raw Ultralytics YOLO head output into detections, one ``DetectionResult`` per image.

    ``prediction`` is ``(B, 4 + nc + E, A)``: rows 0-3 are center x, center y, width and height, then ``nc`` class
    scores (already sigmoid-activated, as the exported model emits them), then ``E`` extra channels (32 mask
    coefficients for ``-seg``, ``nk * 3`` values for ``-pose``) that come back in ``DetectionResult.extra``. One image
    is ``x[None]``. ``num_classes=None`` means ``nc = C - 4``.

    The result equals ``ultralytics.utils.nms.non_max_suppression`` (8.4.222) on the same tensor: candidates
    with a score ``> score_threshold``, ``xywh -> xyxy``, the best class (or every class above the threshold with
    ``multi_label=True``), the ``classes`` filter, the ``max_nms`` cut by score, class-aware NMS through the
    ``class * max_wh`` offset with torchvision's rule (suppress when IoU ``> iou_threshold``), and ``max_det``.
    Parameter names: ``conf_thres -> score_threshold``, ``iou_thres -> iou_threshold``, ``agnostic ->
    class_agnostic``, ``nc -> num_classes``. Not reproduced: ``max_time_img`` (a machine-dependent time limit).

    ``rotated=True`` decodes YOLO-OBB ``(B, 4 + nc + 1, A)`` (last channel the angle); ``boxes`` are then ``(K, 5)``
    xywhr. ``meta=`` (``ImageMeta`` for one image, ``BatchMeta`` for a batch) maps boxes to the original image with
    ``meta.to_original(clip=True)``; ``extra`` is not mapped.

    Inputs: NumPy arrays or anything ``np.asarray`` accepts. float32 C-contiguous is used as is; other dtypes are
    converted to float32 and non-contiguous input is copied (debug-level log). NaN or inf raises ``ValueError``.
    Score ties at a cut are ordered by ascending anchor index, where torch's order is not defined.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    iou_threshold = check_threshold(iou_threshold, "iou_threshold")
    class_agnostic = check_bool(class_agnostic, "class_agnostic")
    multi_label = check_bool(multi_label, "multi_label")
    rotated = check_bool(rotated, "rotated")
    max_det = check_int(max_det, "max_det", 1)
    max_nms = check_int(max_nms, "max_nms", 1)
    max_wh = check_int(max_wh, "max_wh", 1)
    class_filter = _check_classes(classes)
    if num_classes is not None:
        num_classes = check_int(num_classes, "num_classes", 1)
    pred = _prepare_raw(prediction, "prediction", 3, " (pass a single image as x[None])")
    channels = pred.shape[1]
    tail = 1 if rotated else 0  # the angle channel of YOLO-OBB comes after the class scores
    if channels < 5 + tail:
        what = "4 box channels, at least 1 class and the angle" if rotated else "4 box channels plus at least 1 class"
        raise ValueError(f"prediction has {channels} channels; expected {what}" + (" for rotated=True" if rotated else ""))
    nc = channels - 4 - tail if num_classes is None else num_classes
    if nc > channels - 4 - tail:
        raise ValueError(f"num_classes={nc} needs at least {4 + nc + tail} channels, prediction has {channels}")
    extra_cols = 0 if rotated else channels - 4 - nc
    two = np.float32(2)
    offset_scale = np.float32(0 if class_agnostic else max_wh)

    results = []
    for img in pred:
        anchor, cls, score = _core.scan_channel_major(img, score_threshold, nc, multi_label)
        if class_filter is not None:
            keep = np.isin(cls, class_filter)
            anchor, cls, score = anchor[keep], cls[keep], score[keep]
        if anchor.shape[0] == 0:
            results.append(_empty(5 if rotated else 4, extra_cols if extra_cols else None))
            continue
        if anchor.shape[0] > max_nms:
            top = np.argsort(-score, kind="stable")[:max_nms]
            anchor, cls, score = anchor[top], cls[top], score[top]
        xywh = np.ascontiguousarray(img[:4, anchor].T)
        if rotated:
            boxes = np.ascontiguousarray(np.concatenate([xywh, img[4 + nc, anchor][:, None]], 1))
            shifted = boxes.copy()
            shifted[:, :2] += (cls.astype(np.float32) * offset_scale)[:, None]
            kept = _fast_nms(shifted, score, iou_threshold)[:max_det]
            results.append(
                DetectionResult(
                    boxes=np.ascontiguousarray(boxes[kept]),
                    scores=np.ascontiguousarray(score[kept]),
                    class_ids=cls[kept],
                    index=anchor[kept],
                    extra=None,
                )
            )
            continue
        xy, half = xywh[:, :2], xywh[:, 2:] / two
        xyxy = np.empty_like(xywh)
        xyxy[:, :2] = xy - half
        xyxy[:, 2:] = xy + half
        shifted = xyxy + (cls.astype(np.float32) * offset_scale)[:, None]
        kept = _core.tv_nms_f32(np.ascontiguousarray(shifted), score, iou_threshold)[0][:max_det]
        anchor = anchor[kept]
        results.append(
            DetectionResult(
                boxes=np.ascontiguousarray(xyxy[kept]),
                scores=np.ascontiguousarray(score[kept]),
                class_ids=cls[kept],
                index=anchor,
                extra=np.ascontiguousarray(img[4 + nc :, anchor].T) if extra_cols else None,
            )
        )
    return _map_boxes(results, meta, rotated)


def decode_end2end(
    prediction: npt.ArrayLike,
    *,
    score_threshold: float = 0.25,
    classes: npt.ArrayLike | None = None,
    max_det: int = 300,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode an end-to-end detector output ``(B, N, 6 + E)`` (YOLO26, YOLOv10): ``x1, y1, x2, y2, score, class``.

    Rows with a score ``> score_threshold`` (and a class in ``classes``) are kept in model order, the first
    ``max_det`` of them, as ``non_max_suppression``'s end-to-end branch does. Columns after the sixth come back in
    ``extra``. ``meta=`` as in ``decode_yolo``. Parameter names: ``conf_thres -> score_threshold``.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    max_det = check_int(max_det, "max_det", 1)
    class_filter = _check_classes(classes)
    pred = _prepare_raw(prediction, "prediction", 3, " (pass a single image as x[None])")
    if pred.shape[2] < 6:
        raise ValueError(f"prediction has {pred.shape[2]} columns; expected at least 6 (x1, y1, x2, y2, score, class)")
    extra_cols = pred.shape[2] - 6
    results = []
    for img in pred:
        mask = img[:, 4] > np.float32(score_threshold)
        if class_filter is not None:
            mask &= np.isin(img[:, 5], class_filter)
        idx = np.flatnonzero(mask)[:max_det].astype(np.int64)
        rows = img[idx]
        results.append(
            DetectionResult(
                boxes=np.ascontiguousarray(rows[:, :4]),
                scores=np.ascontiguousarray(rows[:, 4]),
                class_ids=rows[:, 5].astype(np.int64),
                index=idx,
                extra=np.ascontiguousarray(rows[:, 6:]) if extra_cols else None,
            )
        )
    return _map_boxes(results, meta)
