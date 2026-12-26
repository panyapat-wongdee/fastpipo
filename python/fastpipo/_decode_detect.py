"""Decoders for raw detector outputs: Ultralytics YOLO (HBB, end-to-end) and shared input helpers.

The score scans and NMS run in C++; the NumPy parts work on the rows that pass the threshold and follow the
reference's float32 operation order (docs/semantics.md, "v0.13 decoding rules").
"""

from __future__ import annotations

import dataclasses
import logging
import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _types
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._checks import check_bool, check_int, check_real, check_real_type, check_threshold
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
    converting, copying = arr.dtype != np.float32, not arr.flags["C_CONTIGUOUS"]
    if converting or copying:
        what = " and ".join(
            ([f"converting dtype {arr.dtype} to float32"] if converting else [])
            + (["copying non-contiguous input to a contiguous array"] if copying else [])
        )
        _log.debug("%s: %s", name, what)
        arr = np.ascontiguousarray(arr, dtype=np.float32)  # one pass for both
    if not _core.all_finite(arr):
        raise ValueError(f"{name} contains NaN or inf")
    return arr


def _check_classes(classes: npt.ArrayLike | None) -> np.ndarray | None:
    if classes is None:
        return None
    arr = np.asarray(classes)
    if arr.ndim != 1:
        raise ValueError(f"classes must be a 1-D sequence of class ids, got shape {arr.shape}")
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.round(arr)):
            raise ValueError("classes must be finite and integer-valued")
    elif arr.dtype.kind not in "iu":
        raise TypeError(f"classes must be integers, got dtype {arr.dtype}")
    if arr.size and (
        (arr.dtype.kind == "f" and (arr.min() < -(2.0**63) or arr.max() >= 2.0**63))
        or (arr.dtype == np.uint64 and arr.max() > np.iinfo(np.int64).max)
    ):
        raise ValueError("classes must fit in int64")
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


def _check_keypoint_shape(value: Any, extra_cols: int, rotated: bool = False) -> tuple[int, int] | None:
    """`(K, D)` of `keypoint_shape=`: two integers, D 2 or 3, and `K * D` extra channels available."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(f"keypoint_shape must be a pair (K, D), got {value!r}")
    k = check_int(value[0], "keypoint_shape[0]", 1)
    d = check_int(value[1], "keypoint_shape[1]", 1)
    if rotated:
        raise ValueError("keypoint_shape= is not supported with rotated=True")
    if d not in (2, 3):
        raise ValueError(f"keypoint_shape D must be 2 (x, y) or 3 (x, y, confidence), got {d}")
    if k * d > extra_cols:
        raise ValueError(f"keypoint_shape={(k, d)} needs {k * d} extra channels, prediction has {extra_cols}")
    return k, d


def _split_keypoints(results: list[DetectionResult], shape: tuple[int, int] | None) -> list[DetectionResult]:
    """Move the last `K * D` extra channels of every result into `keypoints` `(n, K, D)`."""
    if shape is None:
        return results
    k, d = shape
    out = []
    for r in results:
        extra = r.extra
        assert extra is not None  # _check_keypoint_shape guarantees K * D <= E
        n, e = extra.shape
        keypoints = np.ascontiguousarray(extra[:, e - k * d :]).reshape(n, k, d)
        rest = np.ascontiguousarray(extra[:, : e - k * d]) if e > k * d else None
        out.append(dataclasses.replace(r, extra=rest, keypoints=keypoints))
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
        if r.keypoints is not None and r.keypoints.shape[0]:
            out.append(dataclasses.replace(r, boxes=boxes, keypoints=m.points_to_original(r.keypoints, clip=True)))
        else:
            out.append(dataclasses.replace(r, boxes=boxes))
    return out


_EPS = np.float32(1e-7)
_MAX_COUNT = 2**62  # nanobind takes int64: a count above the candidates is the same as one at this bound


def _covariance(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian covariance terms ``a, b, c`` of xywhr boxes, each ``(N, 1)`` (Ultralytics' operation order)."""
    a = boxes[:, 2:3] * boxes[:, 2:3] / np.float32(12)
    b = boxes[:, 3:4] * boxes[:, 3:4] / np.float32(12)
    angle = boxes[:, 4:5]
    cos, sin = np.cos(angle), np.sin(angle)
    cos2, sin2 = cos * cos, sin * sin
    return a * cos2 + b * sin2, a * sin2 + b * cos2, (a - b) * cos * sin


def _probiou_terms(x1, y1, cov1, x2, y2, cov2) -> np.ndarray:
    """Probabilistic IoU of boxes given by center and covariance, element by element after broadcasting."""
    (a1, b1, c1), (a2, b2, c2) = cov1, cov2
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


def _probiou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Probabilistic IoU of every pair of xywhr boxes, ``(N, M)`` float32, as ``batch_probiou`` computes it
    (float32 operations in the reference's order; ``cos``, ``sin``, ``exp`` and ``log`` are NumPy's)."""
    return _probiou_terms(
        a[:, 0:1], a[:, 1:2], _covariance(a),
        b[:, 0][None], b[:, 1][None], [v[:, 0][None] for v in _covariance(b)],
    )


def _probiou_reach(boxes: np.ndarray, threshold: float) -> tuple[np.ndarray, float] | None:
    """``(size, reach)`` such that a pair with ``distance**2 > reach * (size_i + size_j)`` between its centers has a
    probiou below ``threshold``, or None when the threshold gives no useful bound.

    probiou is ``1 - sqrt(1 - exp(-bd))`` with ``bd >= distance**2 / (4 * L)``, where ``L``, the largest eigenvalue of the
    summed covariances, is at most ``(w1**2 + h1**2 + w2**2 + h2**2) / 12``. The 5% margin covers the float32 rounding of
    boxes with ordinary sides; for the others (under a pixel, over 10,000, or more than 20 times longer than wide) the
    formula cancels too many digits, and their infinite size makes them near everything.
    """
    if not 0.01 <= threshold <= 0.95:
        return None
    bd = -math.log(1.0 - (1.0 - threshold) ** 2) * 1.05 + 1e-3
    sides = np.abs(boxes[:, 2:4].astype(np.float64))
    short, long = sides.min(1), sides.max(1)
    ordinary = (short >= 1.0) & (long <= 1e4) & (long <= 20.0 * short)
    return np.where(ordinary, short * short + long * long, np.inf), bd / 3.0


def _fast_nms(
    boxes: np.ndarray, scores: np.ndarray, threshold: float, limit: int | None = None, block: int = 128
) -> np.ndarray:
    """Ultralytics' ``TorchNMS.fast_nms`` with ``batch_probiou`` on xywhr boxes: input indices in score-descending
    order (ties by input index) of the boxes that no higher-scored box overlaps with probiou ``>`` threshold.

    A box is dropped by any earlier box, suppressed or not, so a box's fate depends only on the boxes before it.
    Columns are processed in blocks against all earlier rows, and the scan stops once `limit` survivors are known
    (the first `limit` survivors are what a ``max_det`` cut keeps). Pairs too far apart to reach the threshold are not
    computed. Memory is ``N * block`` floats.
    """
    n = boxes.shape[0]
    order = np.argsort(-scores, kind="stable")
    sorted_boxes = np.ascontiguousarray(boxes[order])
    thr = np.float32(threshold)
    bound = _probiou_reach(sorted_boxes, float(threshold))
    if bound is not None:
        size, reach = bound
        x, y = sorted_boxes[:, 0], sorted_boxes[:, 1]
        x64, y64 = x.astype(np.float64), y.astype(np.float64)
        cov = [v[:, 0] for v in _covariance(sorted_boxes)]
    survivors: list[np.ndarray] = []
    found = 0
    for start in range(0, n, block):
        stop = min(start + block, n)
        near = None
        if bound is not None:
            near = _core.near_pairs(x64, y64, size, start, stop, reach, stop * (stop - start) // 4)
        if near is not None:
            i, j = near
            ious = _probiou_terms(x[i], y[i], [v[i] for v in cov], x[j], y[j], [v[j] for v in cov])
            alive = np.ones(stop - start, np.bool_)
            alive[j[ious > thr] - start] = False
        else:
            bound = None  # most boxes are near each other: compute every pair from here on
            # element [i, j] is probiou(box i, box j) for i < stop, as batch_probiou(boxes, boxes)[i, j]
            ious = _probiou(sorted_boxes[:stop], sorted_boxes[start:stop])
            earlier = np.arange(stop)[:, None] < np.arange(start, stop)[None, :]
            alive = ~((ious > thr) & earlier).any(0)
        survivors.append(order[start:stop][alive])
        found += int(alive.sum())
        if limit is not None and found >= limit:
            break
    kept = np.concatenate(survivors) if survivors else np.zeros(0, np.int64)
    return kept if limit is None else kept[:limit]


def decode_yolo(
    prediction: npt.ArrayLike,
    *,
    score_threshold: _types.Real = 0.25,
    iou_threshold: _types.Real = 0.5,
    classes: npt.ArrayLike | None = None,
    class_agnostic: bool = False,
    multi_label: bool = False,
    max_det: int = 1000,
    num_classes: int | None = None,
    max_nms: int = 30000,
    max_wh: int = 7680,
    rotated: bool = False,
    meta: ImageMeta | BatchMeta | None = None,
    keypoint_shape: tuple[int, int] | None = None,
) -> list[DetectionResult]:
    """Decode a raw Ultralytics YOLO head output into detections, one ``DetectionResult`` per image.

    ``prediction`` is ``(B, 4 + nc + E, A)``: rows 0-3 are center x, center y, width and height, then ``nc`` class
    scores (already sigmoid-activated, as the exported model emits them), then ``E`` extra channels (32 mask
    coefficients for ``-seg``, ``nk * 3`` values for ``-pose``) that come back in ``DetectionResult.extra``. One image
    is ``x[None]``. ``num_classes=None`` means ``nc = C - 4``.

    The result equals ``ultralytics.utils.nms.non_max_suppression`` (8.4.222 to 8.4.259) on the same tensor: candidates
    with a score ``> score_threshold``, ``xywh -> xyxy``, the best class (or every class above the threshold with
    ``multi_label=True``), the ``classes`` filter, the ``max_nms`` cut by score, class-aware NMS through the
    ``class * max_wh`` offset with torchvision's rule (suppress when IoU ``> iou_threshold``), and ``max_det``.
    Parameter names: ``conf_thres -> score_threshold``, ``iou_thres -> iou_threshold``, ``agnostic ->
    class_agnostic``, ``nc -> num_classes``. Not reproduced: ``max_time_img`` (a machine-dependent time limit).

    ``rotated=True`` decodes YOLO-OBB ``(B, 4 + nc + 1, A)`` (last channel the angle); ``boxes`` are then ``(K, 5)``
    xywhr and channels between the classes and the angle, if any, come back in ``extra``. The rotated NMS compares a
    candidate with the higher-scored ones near it (probiou), so its worst case grows with the square of the number of
    candidates (one dense cluster where few boxes survive: 0.15 s for 3,000 candidates, 1.1 s for 8,000, 17 s for the
    default ``max_nms=30000``). The scan stops at the first ``max_det`` survivors, which is milliseconds when the
    boxes are spread out; a lower ``max_nms`` bounds the worst case. ``meta=`` (``ImageMeta`` for one image, ``BatchMeta`` for a batch) maps boxes to the original image with
    ``meta.to_original(clip=True)``; ``extra`` is not mapped.

    ``keypoint_shape=(K, D)`` (YOLO-pose, ``D`` 2 or 3, not with ``rotated=True``; with ``num_classes=None`` the classes
    are the channels left after the ``K * D`` keypoint channels) moves the last ``K * D`` extra
    channels into ``DetectionResult.keypoints`` ``(n, K, D)`` float32, as ``PosePredictor`` reshapes them;
    ``extra`` keeps the channels before them (None when none are left). With ``meta=`` the keypoints are mapped
    like ``ops.scale_coords``: ``ImageMeta.points_to_original(clip=True)``, the third column untouched.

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
    if num_classes is None and keypoint_shape is not None and not rotated:
        # YOLO-pose: the classes are what remains after the keypoint channels (nc = 1 for the COCO models)
        pair = _check_keypoint_shape(keypoint_shape, channels)
        assert pair is not None
        nc = channels - 4 - pair[0] * pair[1]
        if nc < 1:
            raise ValueError(f"keypoint_shape={pair} leaves no class channel in a prediction with {channels} channels")
        if nc != 1:
            warnings.warn(
                f"keypoint_shape={pair} leaves {nc} class channels in a prediction with {channels} channels; pass "
                "num_classes= if that is intended (most pose models have one class), or fix keypoint_shape",
                UserWarning,
                stacklevel=2,
            )
    else:
        nc = channels - 4 - tail if num_classes is None else num_classes
    if nc > channels - 4 - tail:
        raise ValueError(f"num_classes={nc} needs at least {4 + nc + tail} channels, prediction has {channels}")
    extra_cols = channels - 4 - nc - tail  # rotated: the channels between the classes and the angle
    keypoint_shape = _check_keypoint_shape(keypoint_shape, extra_cols, rotated)
    two = np.float32(2)
    offset_scale = np.float32(0 if class_agnostic else max_wh)

    results: list = []
    pending: list = []  # axis-aligned images waiting for their NMS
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
            boxes = np.ascontiguousarray(np.concatenate([xywh, img[-1, anchor][:, None]], 1))  # the angle is last
            shifted = boxes.copy()
            shifted[:, :2] += (cls.astype(np.float32) * offset_scale)[:, None]
            kept = _fast_nms(shifted, score, iou_threshold, max_det)
            results.append(
                DetectionResult(
                    boxes=np.ascontiguousarray(boxes[kept]),
                    scores=np.ascontiguousarray(score[kept]),
                    class_ids=cls[kept],
                    index=anchor[kept],
                    extra=np.ascontiguousarray(img[4 + nc : channels - 1, anchor[kept]].T) if extra_cols else None,
                )
            )
            continue
        xy, half = xywh[:, :2], xywh[:, 2:] / two
        xyxy = np.empty_like(xywh)
        xyxy[:, :2] = xy - half
        xyxy[:, 2:] = xy + half
        shifted = np.ascontiguousarray(xyxy + (cls.astype(np.float32) * offset_scale)[:, None])
        results.append(None)  # filled after the NMS of every image (v0.21: images on the thread pool)
        pending.append((len(results) - 1, img, xyxy, shifted, score, cls, anchor))
    if pending:
        kept_all = _core.tv_nms_many_f32([p[3] for p in pending], [p[4] for p in pending], iou_threshold)
        for (slot, img, xyxy, _, score, cls, anchor), kept in zip(pending, kept_all):
            kept = kept[:max_det]
            anchor = anchor[kept]
            results[slot] = DetectionResult(
                boxes=np.ascontiguousarray(xyxy[kept]),
                scores=np.ascontiguousarray(score[kept]),
                class_ids=cls[kept],
                index=anchor,
                extra=np.ascontiguousarray(img[4 + nc :, anchor].T) if extra_cols else None,
            )
    return _map_boxes(_split_keypoints(results, keypoint_shape), meta, rotated)


def decode_end2end(
    prediction: npt.ArrayLike,
    *,
    score_threshold: _types.Real = 0.25,
    classes: npt.ArrayLike | None = None,
    max_det: int = 1000,
    meta: ImageMeta | BatchMeta | None = None,
    keypoint_shape: tuple[int, int] | None = None,
) -> list[DetectionResult]:
    """Decode an end-to-end detector output ``(B, N, 6 + E)`` (YOLO26, YOLOv10): ``x1, y1, x2, y2, score, class``.

    Rows with a score ``> score_threshold`` (and a class in ``classes``) are kept in model order, the first
    ``max_det`` of them, as ``non_max_suppression``'s end-to-end branch does. Columns after the sixth come back in
    ``extra``. ``meta=`` and ``keypoint_shape=`` (an end-to-end pose model, ``(B, 300, 6 + K * D)``) as in
    ``decode_yolo``. Parameter names: ``conf_thres -> score_threshold``.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    max_det = check_int(max_det, "max_det", 1)
    class_filter = _check_classes(classes)
    pred = _prepare_raw(prediction, "prediction", 3, " (pass a single image as x[None])")
    if pred.shape[2] < 6:
        raise ValueError(f"prediction has {pred.shape[2]} columns; expected at least 6 (x1, y1, x2, y2, score, class)")
    extra_cols = pred.shape[2] - 6
    keypoint_shape = _check_keypoint_shape(keypoint_shape, extra_cols)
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
    return _map_boxes(_split_keypoints(results, keypoint_shape), meta)


def _softmax(x: np.ndarray, largest: np.ndarray | None = None) -> np.ndarray:
    """Softmax over the last axis; `largest` is ``x.max(-1, keepdims=True)`` when the caller has it."""
    e = np.exp(x - (x.max(-1, keepdims=True) if largest is None else largest))
    return e / e.sum(-1, keepdims=True)


def _softmax_above(x: np.ndarray, threshold: float, counted: slice) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, _softmax(x)[rows])`` for `x` ``(n, classes)``, without the rows where no `counted` class can have a
    probability ``> threshold`` (most rows of a detector are background). `counted` leaves out one class.

    A probability is ``exp(d) / sum`` with ``d`` the distance to the largest logit and a sum of at least ``exp(0) = 1``,
    so it is at most ``exp(d)``; the margin is far above the rounding of ``d`` and ``exp``."""
    everything = np.arange(len(x), dtype=np.int64)
    if len(x) == 0 or not np.float32(threshold) > 0:
        return everything, _softmax(x)
    best = x[:, counted].max(-1)
    largest = np.maximum(best, x[:, 0] if counted.start == 1 else x[:, -1])
    rows = np.flatnonzero(best - largest >= math.log(threshold) - 1e-3).astype(np.int64)
    if 4 * len(rows) > 3 * len(x):  # the copy would cost more than the skipped rows
        return everything, _softmax(x, largest[:, None])
    return rows, _softmax(x[rows], largest[rows, None])


def _detr_inputs(logits, boxes, target_sizes, meta, min_channels):
    """Validated ``(logits, boxes, scale)`` of a DETR-family output; `scale` is ``(B, 4)`` or None."""
    lg = _prepare_raw(logits, "logits", 3, " (pass a single image as x[None])")
    bx = _prepare_raw(boxes, "boxes", 3, " (pass a single image as x[None])")
    if bx.shape[2] != 4:
        raise ValueError(f"boxes must have shape (B, Q, 4) cxcywh, got {bx.shape}")
    if lg.shape[:2] != bx.shape[:2]:
        raise ValueError(f"logits {lg.shape} and boxes {bx.shape} must have the same number of queries and images")
    if lg.shape[2] < min_channels:
        raise ValueError(f"logits has {lg.shape[2]} classes; expected at least {min_channels}")
    scale = None
    if target_sizes is not None:
        ts = np.asarray(target_sizes)
        if ts.dtype.kind not in "iuf":
            raise TypeError(f"target_sizes must be numeric (height, width) pairs, got dtype {ts.dtype}")
        if ts.shape != (lg.shape[0], 2):
            raise ValueError(f"target_sizes must have shape ({lg.shape[0]}, 2) of (height, width), got {ts.shape}")
        if not np.all(np.isfinite(ts)) or not np.all(ts > 0):
            raise ValueError("target_sizes must be finite and positive")
        ts = ts.astype(np.float32)
        scale = np.stack([ts[:, 1], ts[:, 0], ts[:, 1], ts[:, 0]], 1)
    elif meta is not None:
        raise ValueError("meta= needs target_sizes=: normalized boxes cannot be mapped to the original image")
    return lg, bx, scale


def _center_to_corners(boxes: np.ndarray, scale: np.ndarray | None) -> np.ndarray:
    """cxcywh to xyxy as transformers' ``center_to_corners_format`` (``c - 0.5 * size``), then times ``scale``."""
    half = np.float32(0.5)
    out = np.empty_like(boxes)
    out[..., 0] = boxes[..., 0] - half * boxes[..., 2]
    out[..., 1] = boxes[..., 1] - half * boxes[..., 3]
    out[..., 2] = boxes[..., 0] + half * boxes[..., 2]
    out[..., 3] = boxes[..., 1] + half * boxes[..., 3]
    return out if scale is None else out * scale[:, None, :]


def decode_detr(
    logits: npt.ArrayLike,
    boxes: npt.ArrayLike,
    *,
    score_threshold: _types.Real = 0.5,
    target_sizes: npt.ArrayLike | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode a DETR output (softmax classes, the last one is "no object") into detections.

    ``logits`` is ``(B, Q, C + 1)`` and ``boxes`` ``(B, Q, 4)`` normalized cxcywh, as the model emits them. Equal to
    transformers' ``DetrImageProcessor.post_process_object_detection`` (5.26.0): softmax over the last axis, the
    best of the first ``C`` classes, ``cxcywh -> xyxy``, boxes times ``(w, h, w, h)`` of ``target_sizes``
    (``(B, 2)`` of ``(height, width)``; without it the boxes stay normalized), and the queries with a score
    ``> score_threshold`` in query order. ``index`` is the query. ``meta=`` (needs ``target_sizes``) maps the
    boxes to the original image with ``meta.to_original(clip=True)``. Parameter names: ``threshold ->
    score_threshold``.

    Scores come from a float32 softmax in NumPy and agree with torch's within 8 ulp (docs/semantics.md); boxes are
    bit-exact. Inputs as in ``decode_yolo``.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    lg, bx, scale = _detr_inputs(logits, boxes, target_sizes, meta, 2)
    corners = _center_to_corners(bx, scale)
    results = []
    for i in range(lg.shape[0]):
        rows, prob = _softmax_above(lg[i], score_threshold, slice(0, -1))
        prob = prob[:, :-1]
        labels = prob.argmax(-1)
        scores = prob[np.arange(len(rows)), labels]
        passed = scores > np.float32(score_threshold)
        idx = rows[passed]
        results.append(
            DetectionResult(
                boxes=np.ascontiguousarray(corners[i][idx]),
                scores=np.ascontiguousarray(scores[passed]),
                class_ids=labels[passed].astype(np.int64),
                index=idx,
            )
        )
    return _map_boxes(results, meta)


def decode_detr_topk(
    logits: npt.ArrayLike,
    boxes: npt.ArrayLike,
    *,
    score_threshold: _types.Real = 0.5,
    top_k: int | None = None,
    target_sizes: npt.ArrayLike | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode a sigmoid DETR output (RT-DETR, RT-DETRv2, D-FINE, Deformable DETR, Conditional DETR).

    ``logits`` is ``(B, Q, C)`` and ``boxes`` ``(B, Q, 4)`` normalized cxcywh. Sigmoid over the logits, the
    ``top_k`` largest scores over the flattened ``Q * C`` (a query can appear with several classes), then the rows
    with a score ``> score_threshold``, in score-descending order. ``top_k=None`` means ``Q``
    (``RTDetrImageProcessor``); Deformable and Conditional DETR processors use 100. ``top_k`` above ``Q * C``
    is capped. Label ``flat % C``, ``index`` the query ``flat // C``. ``target_sizes`` and ``meta`` as in
    ``decode_detr``. Equal to transformers 5.26.0 to 5.27.1 ``post_process_object_detection`` of those
    processors; ties at the cut follow ascending flat index, where torch's ``topk`` order is not defined. Scores agree
    with torch within 4 ulp.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    if top_k is not None:
        top_k = check_int(top_k, "top_k", 1)
    lg, bx, scale = _detr_inputs(logits, boxes, target_sizes, meta, 1)
    queries, classes = lg.shape[1], lg.shape[2]
    k = queries if top_k is None else min(top_k, _MAX_COUNT)  # a larger k keeps every candidate
    corners = _center_to_corners(bx, scale)
    results = []
    for i in range(lg.shape[0]):
        flat, score = _core.scan_topk(lg[i], None, 1, score_threshold, k)
        query = flat // classes
        results.append(
            DetectionResult(
                boxes=np.ascontiguousarray(corners[i][query]),
                scores=score,
                class_ids=flat % classes,
                index=query,
            )
        )
    return _map_boxes(results, meta)


def _rtmo_ratios(ratio: Any, batch: int) -> list[float] | None:
    """`None`, or one positive finite float per batch row (a single number applies to every row)."""
    if ratio is None:
        return None
    if isinstance(ratio, np.ndarray) and ratio.ndim == 0:
        ratio = ratio.item()
    if isinstance(ratio, (list, tuple, np.ndarray)):
        values = [check_real_type(r, "ratio") for r in ratio]
        if len(values) != batch:
            raise ValueError(f"ratio has {len(values)} values for a batch of {batch}")
    else:
        values = [check_real_type(ratio, "ratio")] * batch
    for r in values:
        if not np.isfinite(r) or r <= 0:
            raise ValueError(f"ratio must be a positive finite number, got {r!r}")
    return values


def decode_rtmo(
    det_outputs: npt.ArrayLike,
    pose_outputs: npt.ArrayLike,
    *,
    threshold: _types.Real = 0.45,
    score_threshold: _types.Real = 0.7,
    ratio: npt.ArrayLike | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode the outputs of an RTMO model (rtmlib 0.0.16 ``RTMO.postprocess``), one ``DetectionResult`` per image.

    ``det_outputs`` is ``(B, N, 5)`` (x1, y1, x2, y2, score) and ``pose_outputs`` ``(B, N, K, 3)`` (x, y, keypoint
    score), as the ONNX model emits them; float64 is converted to float32. Boxes and keypoint coordinates are divided by
    ``ratio`` (a float, or one per image; ``None`` means 1), the rows with ``score > score_threshold`` are kept, and
    rtmlib's NMS runs on them: areas count one pixel more in each extent and a row is kept when its overlap is
    ``<= threshold`` (float32 arithmetic). Rows are visited by score descending, equal scores by descending row index
    (a stable ``argsort`` reversed; rtmlib's ``argsort`` is not stable, so tied scores may order differently).

    ``boxes`` are ``(M, 4)``, ``keypoints`` ``(M, K, 2)`` and ``keypoint_scores`` ``(M, K)`` float32 in rtmlib's
    ``keep`` order, ``index`` the source rows, ``class_ids`` zeros. When no row survives the result has ``M = 0``
    (rtmlib returns one all-zero keypoint row instead). The model outputs are not modified (rtmlib divides
    ``det_outputs`` in place). ``meta=`` (an ``ImageMeta`` for one image or a ``BatchMeta``) maps boxes and keypoints to the
    original image with ``to_original(clip=True)`` / ``points_to_original(clip=True)`` and replaces ``ratio``;
    passing both raises ``TypeError``. Pair ``ratio`` with ``Letterbox(size, center=False, rounding="floor",
    pad_value=114)`` for rtmlib's own preprocessing.
    """
    if ratio is not None and meta is not None:
        raise TypeError("pass either ratio or meta, not both (meta already carries the scale)")
    thr = check_threshold(threshold, "threshold")
    score_thr = check_real(score_threshold, "score_threshold")
    if not np.isfinite(score_thr):
        raise ValueError(f"score_threshold must be finite, got {score_threshold!r}")
    det = _prepare_raw(det_outputs, "det_outputs", 3)
    pose = _prepare_raw(pose_outputs, "pose_outputs", 4)
    if det.shape[2] != 5:
        raise ValueError(f"det_outputs must have shape (B, N, 5), got {det.shape}")
    if pose.shape[3] != 3:
        raise ValueError(f"pose_outputs must have shape (B, N, K, 3), got {pose.shape}")
    if det.shape[:2] != pose.shape[:2]:
        raise ValueError(f"det_outputs {det.shape} and pose_outputs {pose.shape} must agree in B and N")
    batch = det.shape[0]
    ratios = _rtmo_ratios(ratio, batch)
    results = []
    for b in range(batch):
        boxes, scores = det[b, :, :4], det[b, :, 4]
        xy, kscores = pose[b, :, :, :2], pose[b, :, :, 2]
        if ratios is not None:
            boxes = boxes / ratios[b]
            xy = xy / ratios[b]
        valid = np.nonzero(scores > score_thr)[0]
        keep = np.empty(0, np.int64)
        if valid.size:
            vb = np.ascontiguousarray(boxes[valid])
            order = np.ascontiguousarray(np.argsort(scores[valid], kind="stable")[::-1], dtype=np.int64)
            keep = valid[_core.rtmlib_nms_f32(vb, order, float(np.float32(thr)))]
        results.append(
            DetectionResult(
                boxes=np.ascontiguousarray(boxes[keep], dtype=np.float32),
                scores=np.ascontiguousarray(scores[keep]),
                class_ids=np.zeros(keep.shape[0], dtype=np.int64),
                index=keep.astype(np.int64),
                keypoints=np.ascontiguousarray(xy[keep], dtype=np.float32),
                keypoint_scores=np.ascontiguousarray(kscores[keep]),
            )
        )
    return _map_boxes(results, meta)
