"""Keypoint helpers and OKS NMS (rules of mmpose 1.3.2; docs/semantics.md, "v0.14 keypoint rules")."""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt

from . import _types
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import _as_numeric
from ._checks import check_int, check_real, check_real_type, check_threshold
from ._result import Groups, MergeResult, SoftNmsResult, with_keeper

_log = logging.getLogger("fastpipo")

# COCO keypoint sigmas (the 17 body joints), as mmpose's `oks_iou` default.
_COCO_SIGMAS = np.array([0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89]) / 10.0


def _prepare_keypoints(keypoints, name: str = "keypoints", *, strict: bool = True) -> np.ndarray:
    """Validated `(N, K, D)` float32 or float64 C-contiguous keypoints (D = 2 or 3).

    Other dtypes become float32 (debug log), non-contiguous input is copied. An empty list or a `(0,)` array is
    N = 0 (shape `(0, 0, 2)`). `strict=True` (the OKS functions, which read the values) rejects NaN, inf and K = 0;
    `strict=False` (keypoints that are only carried next to boxes) accepts both.
    """
    arr = _as_numeric(keypoints, name)
    if arr.shape == (0,):  # [] or np.array([]): N = 0
        arr = arr.reshape(0, 0, 2)
    if arr.ndim != 3:
        raise ValueError(f"{name} must have shape (N, K, D), got {arr.shape}")
    if strict and arr.shape[1] == 0 and arr.shape[0] > 0:
        raise ValueError(f"{name} must have at least one keypoint per instance (K >= 1)")
    if arr.shape[2] not in (2, 3):
        raise ValueError(f"{name} must have D = 2 (x, y) or D = 3 (x, y, score), got D = {arr.shape[2]}")
    if arr.dtype not in (np.float32, np.float64):
        _log.debug("%s: converting dtype %s to float32", name, arr.dtype)
        arr = arr.astype(np.float32)
    if not arr.flags["C_CONTIGUOUS"]:
        _log.debug("%s: copying non-contiguous input to a contiguous array", name)
        arr = np.ascontiguousarray(arr)
    if strict and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contain NaN or inf")
    return arr


def _extent_boxes(kpts: np.ndarray) -> np.ndarray:
    """`(N, 4)` xyxy extent of the first two columns of every instance, in the keypoint dtype."""
    if kpts.shape[0] == 0 or kpts.shape[1] == 0:
        return np.zeros((0, 4), dtype=kpts.dtype)
    x, y = kpts[..., 0], kpts[..., 1]
    return np.ascontiguousarray(np.stack([x.min(axis=1), y.min(axis=1), x.max(axis=1), y.max(axis=1)], axis=1))


def _fallback_areas(kpts: np.ndarray) -> np.ndarray:
    """`CocoMetric`'s area when none is given: `(max x - min x) * (max y - min y)`, in float64."""
    k = kpts.astype(np.float64, copy=False)
    if k.shape[0] == 0 or k.shape[1] == 0:
        return np.zeros(k.shape[0], dtype=np.float64)
    return (k[..., 0].max(axis=1) - k[..., 0].min(axis=1)) * (k[..., 1].max(axis=1) - k[..., 1].min(axis=1))


def _carried(keypoints, boxes) -> np.ndarray:
    """Validated keypoints to carry next to `boxes` (`keypoints=` of `nms`, `greedy_nmm`, `soft_nms`): one row per box."""
    k = _prepare_keypoints(keypoints, strict=False)
    n = np.shape(boxes)[0] if np.ndim(boxes) else 0
    if k.shape[0] != n:
        raise ValueError(f"keypoints has length {k.shape[0]}, boxes has length {n}")
    return k


def _prepare_real(values, n: int, name: str) -> np.ndarray:
    """`(n,)` finite float32 or float64 contiguous values; other numeric dtypes become float64."""
    arr = _as_numeric(values, name)
    if arr.ndim != 1:
        raise ValueError(f"{name} must have shape (N,), got {arr.shape}")
    if arr.shape[0] != n:
        raise ValueError(f"{name} has length {arr.shape[0]}, keypoints has length {n}")
    if arr.dtype not in (np.float32, np.float64):
        _log.debug("%s: converting dtype %s to float64", name, arr.dtype)
        arr = arr.astype(np.float64)
    arr = np.ascontiguousarray(arr)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contain NaN or inf")
    return arr


def _prepare_vars(sigmas, k: int) -> np.ndarray:
    """`(2 * sigma) ** 2` in float64 for K keypoints."""
    if sigmas is None:
        if k != 17:
            raise ValueError(f"sigmas=None uses the 17 COCO sigmas, but the instances have K = {k} keypoints; pass sigmas")
        sig = _COCO_SIGMAS
    else:
        sig = _as_numeric(sigmas, "sigmas").astype(np.float64)
        if sig.shape != (k,):
            raise ValueError(f"sigmas must have shape ({k},), got {sig.shape}")
        if not np.all(np.isfinite(sig)) or not np.all(sig > 0):
            raise ValueError("sigmas must be positive and finite")
    return np.ascontiguousarray((sig * 2) ** 2)


def _check_visibility(visibility_threshold, d: int) -> float | None:
    if visibility_threshold is None:
        return None
    v = check_real(visibility_threshold, "visibility_threshold")
    if d != 3:
        raise ValueError("visibility_threshold needs keypoints with D = 3 (x, y, score)")
    return v


def _processing_order(scores: np.ndarray) -> np.ndarray:
    """Score descending, ties by descending input index (`scores.argsort()[::-1]` of a stable sort)."""
    return np.ascontiguousarray(np.argsort(scores, kind="stable")[::-1], dtype=np.int64)


def _groups_by_order(keep: np.ndarray, by: np.ndarray, order: np.ndarray) -> Groups:
    """CSR groups: each keeper first, then the instances it suppressed in processing order."""
    k = keep.shape[0]
    n = by.shape[0]
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    sup = np.flatnonzero(by >= 0)
    sup = sup[np.argsort(rank[sup], kind="stable")]
    pos_of = np.full(n, -1, np.int64)
    pos_of[keep] = np.arange(k, dtype=np.int64)
    owner = pos_of[by[sup]]
    members = sup[np.argsort(owner, kind="stable")]
    indptr = np.zeros(k + 1, np.int64)
    np.cumsum(np.bincount(owner, minlength=k), out=indptr[1:])
    return with_keeper(keep, indptr, members.astype(np.int64), np.zeros(members.shape[0], np.bool_))


def oks_nms(
    keypoints: npt.ArrayLike,
    scores: npt.ArrayLike,
    *,
    threshold: _types.Real = 0.9,
    areas: npt.ArrayLike | None = None,
    sigmas: npt.ArrayLike | None = None,
    visibility_threshold: _types.Real | None = None,
) -> MergeResult:
    """OKS NMS of one image's pose instances, equal to mmpose 1.3.2 ``oks_nms``.

    Instances are processed by score descending (ties by descending input index); each kept instance
    removes every later one whose object keypoint similarity with it is above ``threshold`` (OKS
    ``<= threshold`` stays in the queue). The OKS is mmpose's ``oks_iou``, not COCOeval's: scale
    ``(area_a + area_b) / 2``, mean of ``exp(-e)`` over the counted keypoints, stored as float32.

    Args:
        keypoints: ``(N, K, D)``, D = 2 (x, y) or 3 (x, y, score). float32 or float64 is kept; integer keypoints
            become float32 (mmpose would square them as integers: differences appear above 2**24). An empty list is
            N = 0. For per-joint scores as the instance score, pass ``scores = joint_scores.mean(axis=1)``.
        scores: ``(N,)`` instance scores, float32 or float64 kept (other dtypes become float64).
        threshold: OKS threshold in [0, 1], default 0.9 (``CocoMetric``'s ``nms_thr``); compared as float32 (mmpose
            compares in float32 for a Python float; for a ``np.float64`` threshold on NumPy 2 it compares in float64).
        areas: ``(N,)`` instance areas (the box area, as ``CocoMetric`` uses when given). None: the
            extent of the keypoints, ``(max x - min x) * (max y - min y)``.
        sigmas: ``(K,)`` per-keypoint sigmas; None uses the 17 COCO sigmas (K must be 17).
        visibility_threshold: count only keypoint pairs whose third values are both ``>`` this; needs
            D = 3.

    Returns:
        `MergeResult`: ``keep`` in processing order, ``groups`` with the instances each keeper removed,
        ``boxes`` the keypoint extent box of each kept row, ``keypoints`` the kept rows, ``class_ids``
        None. The result has no classes: OKS NMS is class-agnostic.
    """
    threshold = check_threshold(threshold)
    k = _prepare_keypoints(keypoints)
    n = k.shape[0]
    s = _prepare_real(scores, n, "scores")
    a = _prepare_real(areas, n, "areas") if areas is not None else _fallback_areas(k)
    if n == 0:  # nothing to compare: no sigmas to check either (K may be unknown for an empty list)
        return MergeResult(
            boxes=np.zeros((0, 4), k.dtype), scores=s, class_ids=None, keep=np.zeros(0, np.int64),
            groups=Groups(np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.bool_)), keypoints=k,
        )
    v = _prepare_vars(sigmas, k.shape[1])
    vis = _check_visibility(visibility_threshold, k.shape[2])
    order = _processing_order(s)
    fn = _core.oks_nms_f32 if k.dtype == np.float32 else _core.oks_nms_f64
    keep, by = fn(k, order, np.ascontiguousarray(a, dtype=np.float64), v, threshold, vis, a.dtype == np.float32)
    kept = np.ascontiguousarray(k[keep])
    return MergeResult(
        boxes=_extent_boxes(kept),
        scores=np.ascontiguousarray(s[keep]),
        class_ids=None,
        keep=keep,
        groups=_groups_by_order(keep, by, order),
        keypoints=kept,
    )


def soft_oks_nms(
    keypoints: npt.ArrayLike,
    scores: npt.ArrayLike,
    *,
    sigma: _types.Real = 0.9,
    max_det: int | None = 20,
    areas: npt.ArrayLike | None = None,
    sigmas: npt.ArrayLike | None = None,
    visibility_threshold: _types.Real | None = None,
) -> SoftNmsResult:
    """Soft OKS NMS of one image's pose instances, equal to mmpose 1.3.2 ``soft_oks_nms``.

    Each step keeps the highest-scoring instance, multiplies the scores of the others by
    ``exp(-oks ** 2 / sigma)`` (the reference's Gaussian; ``sigma`` is its ``thr``) and re-sorts them.
    The OKS and its arguments are those of `oks_nms`.

    Args:
        keypoints, scores, areas, sigmas, visibility_threshold: as `oks_nms`.
        sigma: Gaussian denominator, default 0.9; used as float32 (the reference divides a float32 array).
        max_det: stop after this many kept instances, default 20 (mmpose's ``max_dets``); None keeps all.

    Returns:
        `SoftNmsResult` with the layout of `soft_nms`: ``keep`` the kept instances in input order, ``scores``
        ``(N,)`` in input order (a kept row holds the rescored value it had when it was kept, a row left in the queue
        by ``max_det`` its last rescored value), ``keypoints`` the ``keep`` rows. ``order`` is ``keep`` in the order
        the instances were kept, which is what mmpose returns.
    """
    sigma = check_real_type(sigma, "sigma")
    sig32 = float(np.float32(sigma))
    if not (np.isfinite(sig32) and sig32 > 0):
        raise ValueError(f"sigma must be positive and finite as a float32, got {sigma!r}")
    limit = -1 if max_det is None else check_int(max_det, "max_det", 1)
    k = _prepare_keypoints(keypoints)
    n = k.shape[0]
    s = _prepare_real(scores, n, "scores")
    a = _prepare_real(areas, n, "areas") if areas is not None else _fallback_areas(k)
    if n == 0:
        return SoftNmsResult(
            scores=s, keep=np.zeros(0, np.int64), keypoints=k, order=np.zeros(0, np.int64)
        )
    v = _prepare_vars(sigmas, k.shape[1])
    vis = _check_visibility(visibility_threshold, k.shape[2])
    order = _processing_order(s)
    fn = _core.soft_oks_nms_f32 if k.dtype == np.float32 else _core.soft_oks_nms_f64
    kept_order, kept, rest, rest_scores = fn(
        k, order, np.ascontiguousarray(s, dtype=np.float64), s.dtype == np.float32,
        np.ascontiguousarray(a, dtype=np.float64), v, sigma, limit, vis, a.dtype == np.float32,
    )
    final = np.empty(n, dtype=s.dtype)
    final[kept_order] = kept
    final[rest] = rest_scores
    keep = np.sort(kept_order)
    return SoftNmsResult(
        scores=final, keep=keep, keypoints=np.ascontiguousarray(k[keep]), order=kept_order
    )
