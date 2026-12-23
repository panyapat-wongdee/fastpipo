"""Decoders for torchvision detection heads: Faster R-CNN (box stage), RetinaNet, FCOS and SSD.

Each decoder reproduces the model's ``postprocess_detections`` (torchvision 0.26.0) from the head outputs as NumPy
arrays. C++ does the per-level activation, threshold and top-k scan and the NMS; NumPy does the box coders, clipping
and the softmax on the selected rows, in the reference's float32 operation order (docs/semantics.md, "v0.13 decoding
rules"). The RPN stage of Faster R-CNN is not reproduced: the caller passes the proposals.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _types
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import tv_batched_nms
from ._checks import check_int, check_threshold
from ._decode_detect import _MAX_COUNT, _empty, _map_boxes, _prepare_raw
from ._meta import BatchMeta, ImageMeta
from ._result import DetectionResult

_BBOX_XFORM_CLIP = np.float32(math.log(1000.0 / 16))
_HALF = np.float32(0.5)
_SIGMOID = 1


def _check_image_sizes(image_sizes: Any, count: int, name: str = "image_sizes") -> list[tuple[int, int]]:
    try:
        sizes = list(image_sizes)
    except TypeError:
        raise ValueError(f"{name} must be a sequence of (height, width), one per image") from None
    if len(sizes) != count:
        raise ValueError(f"{name} has {len(sizes)} entries but the batch has {count} images")
    out = []
    for i, s in enumerate(sizes):
        if not isinstance(s, (tuple, list, np.ndarray)) or len(s) != 2:
            raise ValueError(f"{name}[{i}] must be a pair of (height, width), got {s!r}")
        out.append((check_int(s[0], f"{name}[{i}][0]", 1), check_int(s[1], f"{name}[{i}][1]", 1)))
    return out


def _check_output_frame(original_sizes: Any, meta: ImageMeta | BatchMeta | None, count: int):
    if original_sizes is not None and meta is not None:
        raise ValueError("pass either original_sizes= or meta=, not both")
    return None if original_sizes is None else _check_image_sizes(original_sizes, count, "original_sizes")


def _resize_boxes(boxes: np.ndarray, new: tuple[int, int], orig: tuple[int, int]) -> np.ndarray:
    """torchvision's ``resize_boxes(boxes, orig, new)``: the ratios are ``float32(new) / float32(orig)`` per axis.

    The decoders map from the model input (``orig``) back to the original image (``new``).
    """
    ratio_h = np.float32(new[0]) / np.float32(orig[0])
    ratio_w = np.float32(new[1]) / np.float32(orig[1])
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] * ratio_w
    out[:, 1] = boxes[:, 1] * ratio_h
    out[:, 2] = boxes[:, 2] * ratio_w
    out[:, 3] = boxes[:, 3] * ratio_h
    return out


def _to_output_frame(results, image_sizes, original_sizes, meta):
    if original_sizes is not None:
        return [
            r if r.boxes.shape[0] == 0 else dataclasses.replace(r, boxes=_resize_boxes(r.boxes, o, s))
            for r, s, o in zip(results, image_sizes, original_sizes)
        ]
    return _map_boxes(results, meta)


def _box_decode(rel: np.ndarray, anchors: np.ndarray, weights: tuple[float, float, float, float]) -> np.ndarray:
    """``BoxCoder.decode_single`` for ``(K, 4)`` offsets and anchors (float32, the reference's operation order)."""
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    ctr_x = anchors[:, 0] + _HALF * widths
    ctr_y = anchors[:, 1] + _HALF * heights
    wx, wy, ww, wh = (np.float32(w) for w in weights)
    dx, dy = rel[:, 0] / wx, rel[:, 1] / wy
    dw = np.minimum(rel[:, 2] / ww, _BBOX_XFORM_CLIP)
    dh = np.minimum(rel[:, 3] / wh, _BBOX_XFORM_CLIP)
    pred_ctr_x = dx * widths + ctr_x
    pred_ctr_y = dy * heights + ctr_y
    pred_w = np.exp(dw) * widths
    pred_h = np.exp(dh) * heights
    c_w, c_h = _HALF * pred_w, _HALF * pred_h
    return np.stack([pred_ctr_x - c_w, pred_ctr_y - c_h, pred_ctr_x + c_w, pred_ctr_y + c_h], axis=1)


def _linear_decode(rel: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """``BoxLinearCoder(normalize_by_size=True).decode``: distances from the anchor center to the four edges."""
    ctr_x = _HALF * (anchors[:, 0] + anchors[:, 2])
    ctr_y = _HALF * (anchors[:, 1] + anchors[:, 3])
    w = anchors[:, 2] - anchors[:, 0]
    h = anchors[:, 3] - anchors[:, 1]
    size = np.stack([w, h, w, h], axis=1)
    scaled = rel * size
    return np.stack([ctr_x - scaled[:, 0], ctr_y - scaled[:, 1], ctr_x + scaled[:, 2], ctr_y + scaled[:, 3]], axis=1)


def _clip(boxes: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``clip_boxes_to_image``: x to [0, width], y to [0, height]."""
    h, w = size
    out = np.empty_like(boxes)
    out[:, 0::2] = np.clip(boxes[:, 0::2], np.float32(0), np.float32(w))
    out[:, 1::2] = np.clip(boxes[:, 1::2], np.float32(0), np.float32(h))
    return out


def _remove_small(boxes: np.ndarray, min_size: float) -> np.ndarray:
    """Indices of boxes whose width and height are both ``>= min_size`` (``remove_small_boxes``)."""
    ms = np.float32(min_size)
    return np.flatnonzero(((boxes[:, 2] - boxes[:, 0]) >= ms) & ((boxes[:, 3] - boxes[:, 1]) >= ms))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _finish(boxes, scores, labels, index, iou_threshold, max_det) -> DetectionResult:
    """Batched NMS (torchvision's rule), the first `max_det` rows, as a ``DetectionResult``."""
    if boxes.shape[0] == 0:
        return _empty(4, None)
    keep = tv_batched_nms(
        np.ascontiguousarray(boxes), np.ascontiguousarray(scores), np.ascontiguousarray(labels), iou_threshold
    )[:max_det]
    return DetectionResult(
        boxes=np.ascontiguousarray(boxes[keep]),
        scores=np.ascontiguousarray(scores[keep]),
        class_ids=labels[keep].astype(np.int64),
        index=index[keep].astype(np.int64),
    )


def _anchors_per_image(anchors: Any, batch: int, n: int) -> list[np.ndarray]:
    """One ``(N, 4)`` float32 array per image from a shared ``(N, 4)`` array, ``(B, N, 4)`` or a list of ``(N, 4)``."""
    if isinstance(anchors, (list, tuple)) and len(anchors) == batch and not np.isscalar(anchors[0]) and (
        np.ndim(anchors[0]) == 2
    ):
        per = [_prepare_raw(a, f"anchors[{i}]", 2) for i, a in enumerate(anchors)]
    else:
        arr = _prepare_raw(anchors, "anchors", 3 if np.ndim(anchors) == 3 else 2)
        per = [arr] * batch if arr.ndim == 2 else [arr[i] for i in range(arr.shape[0])]
    if len(per) != batch or any(a.shape != (n, 4) for a in per):
        raise ValueError(f"anchors must be ({n}, 4) for all images or a list of {batch} such arrays")
    return per


def _level_bounds(level_sizes: Any, n: int) -> list[tuple[int, int]]:
    try:
        sizes = [check_int(s, "level_sizes entry", 1) for s in level_sizes]
    except TypeError as exc:
        if "level_sizes entry" in str(exc):
            raise
        raise ValueError("level_sizes must be a sequence with the number of anchors of each level") from None
    if sum(sizes) != n:
        raise ValueError(f"level_sizes sums to {sum(sizes)} but the head outputs have {n} anchors")
    ends = np.cumsum(sizes)
    return [(int(e - s), int(e)) for e, s in zip(ends, sizes)]


def _dense_head(cls_logits, bbox_regression, anchors, level_sizes, image_sizes, extra=None, extra_name=""):
    """Validated arrays of a RetinaNet or FCOS head: ``(logits, reg, ctr, anchors_per_image, bounds, sizes)``."""
    logits = _prepare_raw(cls_logits, "cls_logits", 3, " (B, anchors, classes)")
    if logits.shape[2] < 1:
        raise ValueError("cls_logits needs at least 1 class")
    batch, n = logits.shape[0], logits.shape[1]
    reg = _prepare_raw(bbox_regression, "bbox_regression", 3)
    if reg.shape != (batch, n, 4):
        raise ValueError(f"bbox_regression must have shape {(batch, n, 4)} like cls_logits, got {reg.shape}")
    ctr = None
    if extra is not None:
        ctr = _prepare_raw(extra, extra_name, 3)
        if ctr.shape != (batch, n, 1):
            raise ValueError(f"{extra_name} must have shape {(batch, n, 1)}, got {ctr.shape}")
    per_anchors = _anchors_per_image(anchors, batch, n)
    bounds = _level_bounds(level_sizes, n)
    sizes = _check_image_sizes(image_sizes, batch)
    return logits, reg, ctr, per_anchors, bounds, sizes


def _dense_decode(
    logits, reg, ctr, per_anchors, bounds, sizes, *, activation, score_threshold, iou_threshold, max_det,
    topk_candidates, decode,
) -> list[DetectionResult]:
    classes = logits.shape[2]
    results = []
    for b in range(logits.shape[0]):
        boxes, scores, labels, rows = [], [], [], []
        for start, end in bounds:
            aux = None if ctr is None else np.ascontiguousarray(ctr[b, start:end, 0])
            flat, score = _core.scan_topk(
                np.ascontiguousarray(logits[b, start:end]), aux, activation, score_threshold, topk_candidates
            )
            if flat.shape[0] == 0:
                continue
            anchor = flat // classes + start
            decoded = decode(np.ascontiguousarray(reg[b][anchor]), np.ascontiguousarray(per_anchors[b][anchor]))
            boxes.append(_clip(decoded, sizes[b]))
            scores.append(score)
            labels.append(flat % classes)
            rows.append(anchor)
        if not boxes:
            results.append(_empty(4, None))
            continue
        results.append(
            _finish(
                np.concatenate(boxes), np.concatenate(scores), np.concatenate(labels), np.concatenate(rows),
                iou_threshold, max_det,
            )
        )
    return results


def decode_retinanet(
    cls_logits: npt.ArrayLike,
    bbox_regression: npt.ArrayLike,
    anchors: Any,
    level_sizes: Sequence[int],
    image_sizes: Sequence[Sequence[int]],
    *,
    score_threshold: _types.Real = 0.05,
    iou_threshold: _types.Real = 0.5,
    max_det: int = 300,
    topk_candidates: int = 1000,
    original_sizes: Sequence[Sequence[int]] | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode the head outputs of torchvision's RetinaNet (``RetinaNet.postprocess_detections``).

    ``cls_logits`` is ``(B, N, C)`` and ``bbox_regression`` ``(B, N, 4)``, the per-level head outputs concatenated
    along the anchor axis (``N = sum(level_sizes)``, one entry per FPN level, as ``RetinaNet`` splits them).
    ``anchors`` is the ``(N, 4)`` xyxy anchors of the padded batch (``fpp.grid_anchors``), shared by every image, or one
    ``(N, 4)`` array per image. ``image_sizes`` is the ``(height, width)`` of each image after the model's resize
    (used for clipping). Per level: sigmoid, scores ``> score_threshold``, the ``topk_candidates`` best; then the
    ``BoxCoder`` ``(1, 1, 1, 1)`` decode, clipping, class-aware NMS (suppress when IoU ``> iou_threshold``) and
    ``max_det``. ``index`` is the anchor row. ``original_sizes=`` maps boxes back as ``resize_boxes``; ``meta=`` as
    in ``decode_yolo``; not both. Defaults are the ``retinanet_resnet50_fpn`` ones. Parameter names:
    ``score_thresh -> score_threshold``, ``nms_thresh -> iou_threshold``, ``detections_per_img -> max_det``.
    Scores agree with torch within 4 ulp, boxes within 2 ulp (``exp``).

    Tied scores (INT8 or fp16 heads): torch's ``topk`` and the sort inside ``batched_nms`` order ties in an undefined way;
    FastPiPo orders them by ascending index, so the result has the same number of rows and score sequence as the reference
    but can contain other tied rows at a cut.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    iou_threshold = check_threshold(iou_threshold, "iou_threshold")
    max_det = check_int(max_det, "max_det", 1)
    topk_candidates = min(check_int(topk_candidates, "topk_candidates", 1), _MAX_COUNT)
    originals = _check_output_frame(original_sizes, meta, np.shape(cls_logits)[0] if np.ndim(cls_logits) else 0)
    logits, reg, _, per_anchors, bounds, sizes = _dense_head(
        cls_logits, bbox_regression, anchors, level_sizes, image_sizes
    )
    results = _dense_decode(
        logits, reg, None, per_anchors, bounds, sizes, activation=_SIGMOID, score_threshold=score_threshold,
        iou_threshold=iou_threshold, max_det=max_det, topk_candidates=topk_candidates,
        decode=lambda rel, anc: _box_decode(rel, anc, (1.0, 1.0, 1.0, 1.0)),
    )
    return _to_output_frame(results, sizes, originals, meta)


def decode_fcos(
    cls_logits: npt.ArrayLike,
    bbox_regression: npt.ArrayLike,
    bbox_ctrness: npt.ArrayLike,
    anchors: Any,
    level_sizes: Sequence[int],
    image_sizes: Sequence[Sequence[int]],
    *,
    score_threshold: _types.Real = 0.2,
    iou_threshold: _types.Real = 0.6,
    max_det: int = 100,
    topk_candidates: int = 1000,
    original_sizes: Sequence[Sequence[int]] | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode the head outputs of torchvision's FCOS (``FCOS.postprocess_detections``).

    As ``decode_retinanet``, plus ``bbox_ctrness`` ``(B, N, 1)``. The score is ``sqrt(sigmoid(cls) *
    sigmoid(ctrness))``; boxes come from ``BoxLinearCoder(normalize_by_size=True)`` (distances from the anchor center,
    scaled by the anchor size; bit-exact). Defaults are the ``fcos_resnet50_fpn`` ones. Scores agree with torch
    within 8 ulp.

    Tied scores (INT8 or fp16 heads): torch's ``topk`` and the sort inside ``batched_nms`` order ties in an undefined way;
    FastPiPo orders them by ascending index, so the result has the same number of rows and score sequence as the reference
    but can contain other tied rows at a cut.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    iou_threshold = check_threshold(iou_threshold, "iou_threshold")
    max_det = check_int(max_det, "max_det", 1)
    topk_candidates = min(check_int(topk_candidates, "topk_candidates", 1), _MAX_COUNT)
    originals = _check_output_frame(original_sizes, meta, np.shape(cls_logits)[0] if np.ndim(cls_logits) else 0)
    logits, reg, ctr, per_anchors, bounds, sizes = _dense_head(
        cls_logits, bbox_regression, anchors, level_sizes, image_sizes, bbox_ctrness, "bbox_ctrness"
    )
    results = _dense_decode(
        logits, reg, ctr, per_anchors, bounds, sizes, activation=2, score_threshold=score_threshold,
        iou_threshold=iou_threshold, max_det=max_det, topk_candidates=topk_candidates, decode=_linear_decode,
    )
    return _to_output_frame(results, sizes, originals, meta)


def decode_ssd(
    cls_logits: npt.ArrayLike,
    bbox_regression: npt.ArrayLike,
    default_boxes: Any,
    image_sizes: Sequence[Sequence[int]],
    *,
    score_threshold: _types.Real = 0.01,
    iou_threshold: _types.Real = 0.45,
    max_det: int = 200,
    topk_candidates: int = 400,
    original_sizes: Sequence[Sequence[int]] | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode the head outputs of torchvision's SSD (``SSD.postprocess_detections``).

    ``cls_logits`` is ``(B, A, C)`` with class 0 the background, ``bbox_regression`` ``(B, A, 4)``, ``default_boxes``
    the ``(A, 4)`` xyxy pixel boxes (``fpp.ssd_default_boxes``) shared by all images or one per image. Softmax over
    the classes, then per class ``1 .. C - 1``: scores ``> score_threshold``, the ``topk_candidates`` best; the
    ``BoxCoder`` ``(10, 10, 5, 5)`` decode, clipping, class-aware NMS and ``max_det``. ``index`` is the anchor row.
    Defaults are those of ``ssd300_vgg16``. ``ssdlite320_mobilenet_v3_large`` overrides them with
    ``score_threshold=0.001``, ``iou_threshold=0.55``, ``max_det=300`` and ``topk_candidates=300``. Scores agree
    with torch within 8 ulp, boxes within 2 ulp.

    Tied scores (INT8 or fp16 heads): torch's ``topk`` and the sort inside ``batched_nms`` order ties in an undefined way;
    FastPiPo orders them by ascending index, so the result has the same number of rows and score sequence as the reference
    but can contain other tied rows at a cut.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    iou_threshold = check_threshold(iou_threshold, "iou_threshold")
    max_det = check_int(max_det, "max_det", 1)
    topk_candidates = min(check_int(topk_candidates, "topk_candidates", 1), _MAX_COUNT)
    logits = _prepare_raw(cls_logits, "cls_logits", 3, " (B, anchors, classes)")
    batch, n, classes = logits.shape
    if classes < 2:
        raise ValueError(f"cls_logits has {classes} classes; expected at least 2 (background and one class)")
    reg = _prepare_raw(bbox_regression, "bbox_regression", 3)
    if reg.shape != (batch, n, 4):
        raise ValueError(f"bbox_regression must have shape {(batch, n, 4)} like cls_logits, got {reg.shape}")
    try:
        per_anchors = _anchors_per_image(default_boxes, batch, n)
    except ValueError as exc:
        raise ValueError(str(exc).replace("anchors", "default_boxes")) from None
    originals = _check_output_frame(original_sizes, meta, batch)
    sizes = _check_image_sizes(image_sizes, batch)
    results = []
    for b in range(batch):
        prob = _softmax(logits[b])
        boxes, scores, labels, rows = [], [], [], []
        for label in range(1, classes):
            flat, score = _core.scan_topk(
                np.ascontiguousarray(prob[:, label])[None, :], None, 0, score_threshold, topk_candidates
            )
            if flat.shape[0] == 0:
                continue
            decoded = _box_decode(
                np.ascontiguousarray(reg[b][flat]), np.ascontiguousarray(per_anchors[b][flat]), (10.0, 10.0, 5.0, 5.0)
            )
            boxes.append(_clip(decoded, sizes[b]))
            scores.append(score)
            labels.append(np.full(flat.shape[0], label, np.int64))
            rows.append(flat)
        if not boxes:
            results.append(_empty(4, None))
            continue
        results.append(
            _finish(
                np.concatenate(boxes), np.concatenate(scores), np.concatenate(labels), np.concatenate(rows),
                iou_threshold, max_det,
            )
        )
    return _to_output_frame(results, sizes, originals, meta)


def _prepare_heatmaps(logits: Any, rows: int) -> np.ndarray:
    arr = _prepare_raw(logits, "keypoint_logits", 4, " (sum of detections, keypoints, height, width)")
    if arr.shape[0] != rows:
        raise ValueError(f"keypoint_logits has {arr.shape[0]} rows but the detections hold {rows} boxes")
    if arr.shape[1] == 0 or arr.shape[2] == 0 or arr.shape[3] == 0:
        raise ValueError(f"keypoint_logits must not have an empty keypoint or spatial axis, got {arr.shape}")
    return arr


_MAX_ROI_CELLS = 2**26  # far above any real ROI (600 x 600); torch needs the memory of the whole upsampled map


def _roi_keypoints(maps: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``heatmaps_to_keypoints`` for one ROI: `maps` `(nk, H, W)`, `box` xyxy float32 -> `(nk, 3)` and `(nk,)`."""
    one = np.float32(1)
    width = np.maximum(box[2] - box[0], one)
    height = np.maximum(box[3] - box[1], one)
    roi_w, roi_h = int(np.ceil(width)), int(np.ceil(height))
    limit = _MAX_ROI_CELLS
    if roi_w > limit or roi_h > limit or roi_w * roi_h > limit or maps.shape[1] * roi_w > limit:
        raise ValueError(
            f"the upsampled ROI must have 1 to 2**26 cells (and at most 2**26 in the width pass), got {roi_h} x {roi_w}"
            f" for the box {box.tolist()}"
        )
    pos, value = _core.heatmap_argmax(maps, roi_h, roi_w)
    x_int, y_int = pos % roi_w, pos // roi_w
    half = np.float32(0.5)
    x = (x_int.astype(np.float32) + half) * (width / np.float32(roi_w)) + box[0]
    y = (y_int.astype(np.float32) + half) * (height / np.float32(roi_h)) + box[1]
    return np.stack([x, y, np.ones_like(x)], axis=1), value


def _resize_points(points: np.ndarray, new: tuple[int, int], orig: tuple[int, int]) -> np.ndarray:
    """torchvision's ``resize_keypoints``: x times ``float32(new_w) / float32(orig_w)``, y likewise."""
    out = points.copy()
    out[..., 0] = points[..., 0] * (np.float32(new[1]) / np.float32(orig[1]))
    out[..., 1] = points[..., 1] * (np.float32(new[0]) / np.float32(orig[0]))
    return out


def decode_keypoint_rcnn(
    keypoint_logits: npt.ArrayLike,
    detections: Sequence[DetectionResult],
    image_sizes: Sequence[Sequence[int]],
    *,
    original_sizes: Sequence[Sequence[int]] | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode the keypoint stage of torchvision's Keypoint R-CNN (``keypointrcnn_inference``).

    ``keypoint_logits`` is ``(sum K_i, nk, H, W)``, the ``KeypointRCNNPredictor`` output (already upsampled to 56 x 56
    by the model) for the boxes of ``detections``, rows split per image by the number of boxes of each entry.
    ``detections`` are the results of :func:`decode_faster_rcnn` called without ``original_sizes`` and ``meta`` (boxes in
    the model-input frame; a plain box list is not accepted: the box stage produces them). ``image_sizes`` are the
    ``(height, width)`` of each image after the model's resize, as for the box decoders.

    Per ROI as ``heatmaps_to_keypoints``: width and height clamped to at least 1 and rounded up, the map upsampled
    bicubically (``align_corners=False``) to that size, the argmax of each keypoint's map, ``x = (x_int + 0.5) *
    (width / ceil(width)) + x1`` (likewise y), visibility 1. The upsampling is fused with the argmax in C++ and
    reproduces torch's CPU kernel bit for bit on x86-64 builds (docs/semantics.md). A ROI above 2**26 cells raises.

    Returns copies of ``detections`` with ``keypoints`` ``(K_i, nk, 3)`` float32 (x, y, 1) and ``keypoint_scores``
    ``(K_i, nk)`` float32 (the upsampled map value at the argmax). ``original_sizes=`` maps boxes and keypoints back
    with ``resize_boxes`` and ``resize_keypoints`` (ratios ``float32(new) / float32(orig)``); ``meta=`` maps both
    like ``decode_yolo(meta=)`` (boxes ``to_original(clip=True)``, keypoints ``points_to_original(clip=True)``); passing
    both raises.
    """
    if isinstance(detections, (str, bytes)) or not isinstance(detections, Sequence):
        raise TypeError("detections must be a sequence of DetectionResult, one per image")
    for i, d in enumerate(detections):
        if not isinstance(d, DetectionResult):
            raise TypeError(f"detections[{i}] must be a DetectionResult, got {type(d).__name__}")
        if d.boxes.ndim != 2 or d.boxes.shape[1] != 4:
            raise ValueError(f"detections[{i}].boxes must have shape (K, 4), got {d.boxes.shape} (oriented boxes are not supported)")
        if not np.all(np.isfinite(d.boxes)):
            raise ValueError(f"detections[{i}].boxes contain NaN or inf")
    originals = _check_output_frame(original_sizes, meta, len(detections))
    sizes = _check_image_sizes(image_sizes, len(detections))
    maps = _prepare_heatmaps(keypoint_logits, sum(d.boxes.shape[0] for d in detections))
    nk = maps.shape[1]
    results = []
    start = 0
    for d in detections:
        n = d.boxes.shape[0]
        points = np.zeros((n, nk, 3), np.float32)
        scores = np.zeros((n, nk), np.float32)
        boxes = np.ascontiguousarray(d.boxes, dtype=np.float32)
        for j in range(n):
            points[j], scores[j] = _roi_keypoints(maps[start + j], boxes[j])
        start += n
        results.append(dataclasses.replace(d, keypoints=points, keypoint_scores=scores))
    if originals is not None:
        return [
            dataclasses.replace(
                r,
                boxes=r.boxes if r.boxes.shape[0] == 0 else _resize_boxes(r.boxes, o, s),
                keypoints=_resize_points(r.keypoints, o, s) if r.keypoints is not None else None,
            )
            for r, s, o in zip(results, sizes, originals)
        ]
    return _map_boxes(results, meta)


def decode_faster_rcnn(
    class_logits: npt.ArrayLike,
    box_regression: npt.ArrayLike,
    proposals: Sequence[npt.ArrayLike],
    image_sizes: Sequence[Sequence[int]],
    *,
    score_threshold: _types.Real = 0.05,
    iou_threshold: _types.Real = 0.5,
    max_det: int = 100,
    original_sizes: Sequence[Sequence[int]] | None = None,
    meta: ImageMeta | BatchMeta | None = None,
) -> list[DetectionResult]:
    """Decode the box stage of torchvision's Faster R-CNN (``RoIHeads.postprocess_detections``).

    ``class_logits`` is ``(sum R_i, C)`` with class 0 the background, ``box_regression`` ``(sum R_i, 4 * C)`` with
    each class's ``dx, dy, dw, dh`` together, ``proposals`` a list of ``(R_i, 4)`` xyxy arrays (the RPN output, one per
    image; an image may have none) and ``image_sizes`` the ``(height, width)`` of each image after the model's resize.
    Softmax, the ``BoxCoder`` ``(10, 10, 5, 5)`` decode of every class, clipping, background dropped, scores ``>
    score_threshold``, boxes smaller than 0.01 removed, class-aware NMS and ``max_det``. ``index`` is the row within
    ``proposals[i]``. The RPN stage is not reproduced. Mask R-CNN and Keypoint R-CNN box stages are the same.
    ``original_sizes=`` and ``meta=`` as in ``decode_retinanet``. Scores agree with torch within 8 ulp, boxes within
    2 ulp.

    Tied scores (INT8 or fp16 heads): torch's ``topk`` and the sort inside ``batched_nms`` order ties in an undefined way;
    FastPiPo orders them by ascending index, so the result has the same number of rows and score sequence as the reference
    but can contain other tied rows at a cut.
    """
    score_threshold = check_threshold(score_threshold, "score_threshold")
    iou_threshold = check_threshold(iou_threshold, "iou_threshold")
    max_det = check_int(max_det, "max_det", 1)
    logits = _prepare_raw(class_logits, "class_logits", 2, " (sum of proposals, classes)")
    rows, classes = logits.shape
    if classes < 2:
        raise ValueError(f"class_logits has {classes} classes; expected at least 2 (background and one class)")
    reg = _prepare_raw(box_regression, "box_regression", 2)
    if reg.shape != (rows, 4 * classes):
        raise ValueError(f"box_regression must have shape {(rows, 4 * classes)} (4 values per class), got {reg.shape}")
    props = [
        _prepare_raw(np.zeros((0, 4), np.float32) if np.size(p) == 0 else p, f"proposals[{i}]", 2)
        for i, p in enumerate(proposals)
    ]
    for i, p in enumerate(props):
        if p.shape[1] != 4:
            raise ValueError(f"proposals[{i}] must have shape (R, 4), got {p.shape}")
    if sum(p.shape[0] for p in props) != rows:
        raise ValueError(
            f"proposals hold {sum(p.shape[0] for p in props)} rows but class_logits has {rows} (one per proposal)"
        )
    originals = _check_output_frame(original_sizes, meta, len(props))
    sizes = _check_image_sizes(image_sizes, len(props))
    prob = _softmax(logits)
    results = []
    start = 0
    for p, size in zip(props, sizes):
        n = p.shape[0]
        scores_all = np.ascontiguousarray(prob[start : start + n, 1:])
        flat = np.flatnonzero(scores_all.reshape(-1) > np.float32(score_threshold))
        prop = flat // (classes - 1)
        cls = flat % (classes - 1) + 1
        score = scores_all.reshape(-1)[flat]
        rel = reg[start : start + n].reshape(n, classes, 4)[prop, cls]
        boxes = _clip(_box_decode(np.ascontiguousarray(rel), np.ascontiguousarray(p[prop]), (10.0, 10.0, 5.0, 5.0)), size)
        keep = _remove_small(boxes, 1e-2)
        results.append(_finish(boxes[keep], score[keep], cls[keep], prop[keep], iou_threshold, max_det))
        start += n
    return _to_output_frame(results, sizes, originals, meta)
