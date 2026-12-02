"""supervision adapter: ``with_nms`` and ``with_nmm`` for ``sv.Detections`` backed by FastPiPo.

Both functions take the same arguments as ``Detections.with_nms`` / ``with_nmm`` and return the
same result (boxes, confidences, class ids, tracker ids, ``data`` columns and metadata of the
winners). Detections that FastPiPo does not handle (masks, integer boxes or corners, odd
dtypes, missing confidence or class ids) are passed to supervision's own method, so behavior and
error messages stay those of supervision. ``supervision`` is imported only when needed.

Typical use with ``InferenceSlicer``::

    slicer = sv.InferenceSlicer(callback, overlap_filter=sv.OverlapFilter.NONE)
    detections = fpp.supervision.with_nmm(slicer(image), threshold=0.5, overlap_metric="IOS")
"""

from __future__ import annotations

import numpy as np

from . import _api

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))


def _metric_name(overlap_metric) -> str:
    return str(getattr(overlap_metric, "value", overlap_metric)).lower()


def _corners(detections):
    """The oriented-box corners of ``detections`` as (N, 4, 2) float32/float64, else None."""
    from supervision.config import ORIENTED_BOX_COORDINATES

    if ORIENTED_BOX_COORDINATES not in detections.data:
        return None
    corners = detections.data[ORIENTED_BOX_COORDINATES]
    if not isinstance(corners, np.ndarray) or corners.dtype not in _FLOATS:
        return None
    if corners.shape != (len(detections), 4, 2):
        return None
    return corners


def _has_obb(detections) -> bool:
    from supervision.config import ORIENTED_BOX_COORDINATES

    return ORIENTED_BOX_COORDINATES in detections.data


def _fast_path(detections, class_agnostic) -> bool:
    """True when FastPiPo can reproduce supervision's result for these detections."""
    if detections.mask is not None:
        return False
    xyxy, conf = detections.xyxy, detections.confidence
    if _has_obb(detections):
        corners = _corners(detections)
        # supervision concatenates merged corners (the corners dtype) with unchanged rows (the xyxy
        # dtype), so both must agree for the output dtypes to match.
        if corners is None or xyxy.dtype != corners.dtype:
            return False
        ref_dtype = corners.dtype
    else:
        ref_dtype = xyxy.dtype
    if xyxy.dtype not in _FLOATS or conf is None or conf.dtype not in _FLOATS:
        return False
    if conf.dtype != ref_dtype and conf.dtype != np.float32:
        return False  # float64 confidences with float32 boxes would be rounded
    if not class_agnostic:
        cid = detections.class_id
        if cid is None or cid.dtype.kind not in "iu":
            return False
    return True


def _delegate(detections, name, threshold, class_agnostic, overlap_metric):
    """Call supervision's own method. Its mask paths need an ``OverlapMetric``, not a string."""
    from supervision.detection.utils.iou_and_nms import OverlapMetric

    return getattr(detections, name)(
        threshold=threshold,
        class_agnostic=class_agnostic,
        overlap_metric=OverlapMetric.from_value(overlap_metric),
    )


def _class_ids(detections, class_agnostic):
    if class_agnostic or detections.class_id is None:
        return None
    return detections.class_id


def with_nms(detections, threshold: float = 0.5, class_agnostic: bool = False, overlap_metric="IOU"):
    """``detections.with_nms(...)`` computed by FastPiPo (supervision semantics)."""
    if len(detections) == 0:
        return detections
    if not _fast_path(detections, class_agnostic):
        return _delegate(detections, "with_nms", threshold, class_agnostic, overlap_metric)
    keep = _api.nms(
        _corners(detections) if _has_obb(detections) else detections.xyxy,
        detections.confidence,
        _class_ids(detections, class_agnostic),
        threshold=threshold,
        metric=_metric_name(overlap_metric),
        class_agnostic=class_agnostic,
        semantics="supervision",
    )
    return detections[keep]


def with_nmm(detections, threshold: float = 0.5, class_agnostic: bool = False, overlap_metric="IOU"):
    """``detections.with_nmm(...)`` computed by FastPiPo (supervision semantics).

    Each group becomes one detection: the union box, the area-weighted confidence, and the class
    id, tracker id and ``data`` of the highest-scoring member.
    """
    if len(detections) == 0:
        return detections
    if not _fast_path(detections, class_agnostic):
        return _delegate(detections, "with_nmm", threshold, class_agnostic, overlap_metric)
    corners = _corners(detections) if _has_obb(detections) else None
    r = _api.greedy_nmm(
        detections.xyxy if corners is None else corners,
        detections.confidence,
        _class_ids(detections, class_agnostic),
        threshold=threshold,
        metric=_metric_name(overlap_metric),
        class_agnostic=class_agnostic,
        semantics="supervision",
        xyxy=None if corners is None else detections.xyxy,
    )
    out = detections[r.keep]  # fancy indexing copies, so the winners' columns are safe to edit
    merged = np.diff(r.groups.indptr) > 0
    if corners is None:
        out.xyxy = r.boxes  # singletons are unchanged; merged groups get promote_types(input, float32)
    else:
        # Oriented boxes: merged rows carry the merged corners and their envelope, singletons are
        # unchanged (the result already holds both, in the corners dtype).
        out.xyxy = r.xyxy
        out.data["xyxyxyxy"] = r.boxes
    if merged.any():
        # supervision gives merged groups float32 confidences and leaves singletons as they are, then
        # concatenates: float32 when every group merged, else the promotion with the input dtype.
        conf_dtype = np.float32 if merged.all() else np.result_type(np.float32, detections.confidence.dtype)
        conf = out.confidence.astype(conf_dtype)
        conf[merged] = r.scores[merged]
        out.confidence = conf
    return out
