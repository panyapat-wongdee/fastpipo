"""Public Python API: validation, dtype policy and dispatch to the C++ core."""

from __future__ import annotations

import dataclasses
import logging
import math

import numpy as np
import numpy.typing as npt

from ._masks import CropMasks
from . import _types
from . import _core, _obb  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._checks import check_bool, check_int, check_option, check_real, check_threshold, native_order
from ._result import Groups, MergeResult, permute_rows, with_keeper

_log = logging.getLogger("fastpipo")

_METRICS = {"iou": 0, "ios": 1}
_PAIR_SEARCH = {"auto": 0, "grid": 1, "brute_force": 2}
_METHODS = {"nms": 0, "greedy_nmm": 1, "nmm": 2}
_SEMANTICS = {"sahi": 0, "supervision": 1, "sahi_0_15": 2, "sahi_0_14_1": 3}
_SAHI_SEMANTICS = ("sahi", "sahi_0_15", "sahi_0_14_1")  # the rule of SAHI 0.16.0, 0.14.2 to 0.15.0, and 0.14.1


def _as_numeric(values, name):
    """``np.asarray(values)`` for an integer, unsigned or float array (or a list of numbers), else ``TypeError``.

    Complex, bool, string and object arrays are rejected: they would be converted without a word (complex drops the
    imaginary part, bool becomes 0/1, object fails late). The native API applies this rule; the drop-ins keep the
    reference library's handling of dtypes (see docs/semantics.md).
    """
    arr = np.asarray(values)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a numeric array, got dtype {arr.dtype}")
    return native_order(arr)


def _prepare_boxes(boxes):
    arr = _as_numeric(boxes, "boxes")
    if arr.shape == (0,):  # [] or np.array([]): N = 0
        arr = arr.reshape(0, 4)
    oriented = arr.ndim == 3 and arr.shape[1:] == (4, 2)
    if not oriented and (arr.ndim != 2 or arr.shape[1] != 4):
        hint = ""
        if arr.ndim == 2 and arr.shape[1] == 6:
            hint = " (for SAHI's (N, 6) [x1, y1, x2, y2, score, class_id] array use the fpp.sahi functions)"
        elif arr.ndim == 2 and arr.shape[1] == 8:
            hint = " (for flat corners (N, 8) use corners.reshape(-1, 4, 2))"
        raise ValueError(f"boxes must have shape (N, 4) or (N, 4, 2), got {arr.shape}{hint}")
    if arr.dtype not in (np.float32, np.float64):
        _log.debug("boxes: converting dtype %s to float32", arr.dtype)
        arr = arr.astype(np.float32)
    if not arr.flags["C_CONTIGUOUS"]:
        _log.debug("boxes: copying non-contiguous input to a contiguous array")
        arr = np.ascontiguousarray(arr)
    return arr


def _prepare_scores(scores, n, dtype):
    arr = _as_numeric(scores, "scores")
    if arr.ndim != 1:
        raise ValueError(f"scores must have shape (N,), got {arr.shape}")
    if arr.shape[0] != n:
        raise ValueError(f"scores has length {arr.shape[0]}, boxes has length {n}")
    if arr.dtype != dtype or not arr.flags["C_CONTIGUOUS"]:
        _log.debug("scores: converting to contiguous %s", np.dtype(dtype).name)
        arr = np.ascontiguousarray(arr, dtype=dtype)
    return arr


def _prepare_class_ids(class_ids, n):
    if class_ids is None:
        return None
    arr = np.asarray(class_ids)
    if arr.ndim != 1:
        raise ValueError(f"class_ids must have shape (N,), got {arr.shape}")
    if arr.shape[0] != n:
        raise ValueError(f"class_ids has length {arr.shape[0]}, boxes has length {n}")
    if arr.dtype.kind == "f":
        # min and max are NaN when any value is NaN, so in-range finite bounds prove every value finite; the
        # slow branch only picks the error message.
        lo, hi = (arr.min(), arr.max()) if arr.size else (0.0, 0.0)
        if not (-(2.0**63) <= lo and hi < 2.0**63) or not np.array_equal(arr, np.round(arr)):
            if not np.all(np.isfinite(arr)) or not np.all(arr == np.round(arr)):
                raise ValueError("class_ids must be integer-valued")
            # float64 values at or above 2**63 do not fit int64 (the cast would wrap and merge classes)
            raise ValueError("class_ids must fit in int64")
    elif arr.dtype == np.uint64 and arr.size and arr.max() > np.iinfo(np.int64).max:
        raise ValueError("class_ids must fit in int64")
    elif arr.dtype.kind not in "iu":
        raise ValueError(f"class_ids must be integer or integer-valued float, got {arr.dtype}")
    if arr.dtype != np.int64 or not arr.flags["C_CONTIGUOUS"]:
        _log.debug("class_ids: converting to contiguous int64")
        arr = np.ascontiguousarray(arr, dtype=np.int64)
    return arr


def _nms_order(b, s, c, class_agnostic, keep) -> np.ndarray:
    """Positions that sort kept rows into the `nms` row order (SAHI's ``batched_nms``).

    ``b`` holds each row's xyxy (the envelope for oriented boxes); the keys are score descending,
    class id (class-aware only), x1, y1, x2, y2 and input index.
    """
    keys = [keep, b[:, 3], b[:, 2], b[:, 1], b[:, 0]]
    if not class_agnostic and c is not None:  # without class ids every row is in class 0
        keys.append(c)
    keys.append(-s)
    return np.lexsort(keys).astype(np.int64)


def _nms_reorder(r: MergeResult, class_agnostic) -> MergeResult:
    """`r` with its rows in the `nms` order (supervision's NMS returns input order natively).

    The key is the corner envelope for oriented boxes, whatever ``weight_boxes`` the caller gave.
    """
    env = _obb.corner_envelope(r.boxes) if r.boxes.ndim == 3 else r.boxes
    order = _nms_order(env, r.scores, r.class_ids, class_agnostic, r.keep)
    return permute_rows(r, order)


def _empty_result(dtype, oriented=False) -> MergeResult:
    i64 = np.zeros(0, dtype=np.int64)
    return MergeResult(
        boxes=np.zeros((0, 4, 2) if oriented else (0, 4), dtype=dtype),
        xyxy=np.zeros((0, 4), dtype=dtype) if oriented else None,
        scores=np.zeros(0, dtype=dtype),
        class_ids=i64.copy(),
        keep=i64.copy(),
        groups=Groups(
            indptr=np.zeros(1, dtype=np.int64),
            indices=i64.copy(),
            merged=np.zeros(0, dtype=np.bool_),
        ),
    )


def resolve_metric(metric, function: str, semantics: str) -> int:
    """Metric code for ``metric=None`` or a given name.

    ``None`` is IoU, except for ``greedy_nmm`` and ``nmm`` with SAHI semantics, which merge on IoS as SAHI's
    default does. ``function`` is the public function name; ``semantics`` is already resolved.
    """
    if metric is None:
        ios = function in ("greedy_nmm", "nmm") and semantics in _SAHI_SEMANTICS
        return _METRICS["ios" if ios else "iou"]
    return _METRICS[check_option(metric, "metric", tuple(_METRICS), lower=True)]


def _check_options(semantics, metric, threshold, pair_search="auto", method="greedy_nmm", native=True):
    """Validate shared options. Returns (metric_code, threshold, pair_code).

    The native API (``fpp.*``, ``merge_tiles``) takes real booleans, a threshold in [0, 1] and strings of
    the right type. The drop-ins in ``fastpipo.sahi``, ``fastpipo.supervision`` and
    ``fastpipo.ensemble_boxes`` keep their reference library's handling of truthy values and convert
    with ``bool(...)`` before they call a native function; the SAHI drop-in passes ``native=False``,
    which accepts any finite threshold as SAHI does.
    """
    method = check_option(method, "method", tuple(_METHODS))
    semantics = check_option(semantics, "semantics", tuple(_SEMANTICS))
    if semantics == "supervision" and method == "nmm":
        raise ValueError(
            "semantics='supervision' has no transitive NMM; use greedy_nmm(semantics='supervision')"
        )
    metric_code = resolve_metric(metric, method, semantics)
    pair_code = _PAIR_SEARCH[check_option(pair_search, "pair_search", tuple(_PAIR_SEARCH))]
    if native:
        threshold = check_threshold(threshold)
    else:
        threshold = check_real(threshold, "threshold")
    return metric_code, threshold, pair_code


def _check_finite(b, s):
    if not np.all(np.isfinite(b)):
        raise ValueError("boxes contain NaN or inf")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain NaN or inf")


def _is_oriented(boxes):
    """True for an ``(N, 4, 2)`` array. Other shapes are rejected later by ``_prepare_boxes``."""
    arr = np.asarray(boxes)
    return arr.ndim == 3 and arr.shape[1:] == (4, 2)


def _reject_nd(boxes, name):
    """1D `(N, 2)` and 3D `(N, 2, 3)` boxes have a fusion rule (ensemble-boxes) and nothing else: no reference."""
    arr = np.asarray(boxes)
    if (arr.ndim == 2 and arr.shape[1] == 2) or (arr.ndim == 3 and arr.shape[1:] == (2, 3)):
        raise NotImplementedError(
            f"{name} does not support 1D (N, 2) or 3D (N, 2, 3) boxes; only weighted_boxes_fusion does"
        )


def _resolve_semantics(semantics, oriented):
    """``None`` means the default of the box layout: sahi for (N, 4), supervision for (N, 4, 2)."""
    if semantics is None:
        return "supervision" if oriented else "sahi"
    if oriented and semantics in _SAHI_SEMANTICS:
        raise ValueError(
            "oriented boxes (N, 4, 2) support semantics='supervision' only: SAHI has no oriented-box "
            "geometry (it merges the axis-aligned envelopes). Use semantics='supervision', or pass the "
            "axis-aligned envelopes (N, 4) with semantics='sahi'."
        )
    return semantics


def _run_core_obb(
    b, s, c, metric_code, threshold, class_agnostic, pair_code, method, weight_xyxy=None, score_dtype=None,
    reorder=True,
):
    """Oriented-box core call plus the NumPy corner merge for greedy NMM (validated inputs).

    ``score_dtype`` is the dtype of the caller's scores (default: that of ``s``). The result's scores
    follow ``Detections.merge``: a merged group has a float32 score, singletons and groups without any
    weight area keep the input dtype, and the concatenation is float32 when every group has a weighted
    score, else the promotion with the input dtype.
    """
    score_dtype = np.dtype(score_dtype if score_dtype is not None else s.dtype)
    if b.shape[0] == 0:
        return _empty_result(b.dtype, oriented=True)
    fn = _core.run_obb_f32 if b.dtype == np.float32 else _core.run_obb_f64
    ob, os_, oc, keep, indptr, indices, merged = fn(
        _METHODS[method], _SEMANTICS["supervision"], b, s, c, metric_code, threshold, bool(class_agnostic), pair_code
    )
    result = MergeResult(
        boxes=ob,
        scores=os_,
        class_ids=oc,
        keep=keep,
        groups=with_keeper(keep, indptr, indices, merged.view(np.bool_)),
    )
    weight = weight_xyxy if weight_xyxy is not None else _obb.corner_envelope(b)
    if method == "greedy_nmm":
        merged = _obb.merge_groups(b, weight, s, result)
        weighted = _obb.weighted_groups(weight, merged.groups)
        out_dtype = np.dtype(np.float32) if weighted.all() else np.result_type(np.float32, score_dtype)
        return dataclasses.replace(merged, scores=merged.scores.astype(out_dtype, copy=False))
    out = MergeResult(
        boxes=result.boxes,
        scores=result.scores.astype(score_dtype, copy=False),
        class_ids=result.class_ids,
        keep=result.keep,
        groups=result.groups,
        xyxy=np.ascontiguousarray(weight[keep]),
    )
    return _nms_reorder(out, class_agnostic) if method == "nms" and reorder else out


def _prepare_weight_xyxy(weight_boxes, n, oriented):
    if weight_boxes is None:
        return None
    if not oriented:
        raise ValueError("weight_boxes= is only used with oriented boxes (N, 4, 2)")
    arr = _as_numeric(weight_boxes, "weight_boxes")
    if arr.shape != (n, 4):
        raise ValueError(f"weight_boxes must have shape ({n}, 4), got {arr.shape}")
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("weight_boxes contains NaN or inf")
    return arr


def _run_core(
    b,
    s,
    c,
    metric_code,
    threshold,
    class_agnostic,
    pair_code,
    method="greedy_nmm",
    semantics="sahi",
    phase2=None,
    reorder=True,
    check_finite=False,
    classes=True,
) -> MergeResult:
    """Call the C++ core on validated, contiguous arrays.

    ``check_finite=True`` lets the core reject NaN or inf boxes and scores (``ValueError``, the messages of
    ``_check_finite``) in the pass that reads them anyway; ``classes=False`` returns ``class_ids=None``.

    ``phase2`` is an optional ``(boxes (N, 4), scores (N,))`` pair of float64 C-contiguous arrays in
    input order: the values SAHI's phase 2 uses (``ObjectPrediction`` coordinates and scores), while
    ``b`` and ``s`` hold their float32 copies for phase 1. The result's boxes and scores are then
    float64 and equal SAHI's merged values bit for bit.
    """
    if b.shape[0] == 0:
        out = _empty_result(np.float64 if phase2 is not None else b.dtype)
        return out if classes else dataclasses.replace(out, class_ids=None)
    fn = _core.run_f32 if b.dtype == np.float32 else _core.run_f64
    p2b, p2s = phase2 if phase2 is not None else (None, None)
    ob, os_, oc, keep, indptr, indices, merged, ob64, os64 = fn(
        _METHODS[method],
        _SEMANTICS[semantics],
        b,
        s,
        c,
        metric_code,
        threshold,
        bool(class_agnostic),
        pair_code,
        p2b,
        p2s,
        True,
        check_finite,
    )
    if phase2 is not None:
        ob, os_ = ob64, os64
    out = MergeResult(
        boxes=ob,
        scores=os_,
        class_ids=oc if classes else None,
        keep=keep,
        groups=Groups(indptr=indptr, indices=indices, merged=merged.view(np.bool_)),
    )
    return _nms_reorder(out, class_agnostic) if method == "nms" and semantics == "supervision" and reorder else out


def _merge_impl(*args, **kw) -> MergeResult:
    """`_merge_raw`, then `class_ids=None` in the result when the caller gave no class ids."""
    r = _merge_raw(*args, **kw)
    return without_classes(r, args[3] if len(args) > 3 else kw.get("class_ids"))


def without_classes(r: MergeResult, class_ids) -> MergeResult:
    """`r` with `class_ids=None` when the call had none (the core numbers such rows 0)."""
    return r if class_ids is not None or r.class_ids is None else dataclasses.replace(r, class_ids=None)


def _merge_raw(
    method,
    boxes,
    scores,
    class_ids=None,
    *,
    threshold=0.5,
    metric=None,
    class_agnostic=False,
    semantics=None,
    pair_search="auto",
    phase2=None,
    weight_boxes=None,
    masks=None,
    mask_output=True,
    native=True,
    reorder=True,
) -> MergeResult:
    class_agnostic = check_bool(class_agnostic, "class_agnostic")
    if masks is not None:
        from . import _mask_merge

        if weight_boxes is not None:
            raise ValueError("weight_boxes= is only used with oriented boxes (N, 4, 2)")
        if method == "nms":
            return _mask_merge.run_nms(
                boxes, scores, class_ids, masks, threshold=threshold, metric=metric,
                class_agnostic=class_agnostic, semantics=semantics, build_masks=mask_output, reorder=reorder,
            )
        return _mask_merge.run_greedy_nmm(
            boxes, scores, class_ids, masks, threshold=threshold, metric=metric,
            class_agnostic=class_agnostic, semantics=semantics,
        )
    _reject_nd(boxes, method)
    oriented = _is_oriented(boxes)
    semantics = _resolve_semantics(semantics, oriented)
    metric_code, threshold, pair_code = _check_options(
        semantics, metric, threshold, pair_search, method, native
    )
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    s = _prepare_scores(scores, n, b.dtype)
    c = _prepare_class_ids(class_ids, n)
    if b.ndim == 3:
        _check_finite(b, s)
        weight = _prepare_weight_xyxy(weight_boxes, n, True)
        return _run_core_obb(
            b, s, c, metric_code, threshold, class_agnostic, pair_code, method, weight, reorder=reorder
        )
    if weight_boxes is not None:
        _check_finite(b, s)
        _prepare_weight_xyxy(weight_boxes, n, False)  # raises: weight_boxes is for oriented boxes only
    # The core checks boxes and scores for NaN and inf (one C++ pass, same messages as _check_finite).
    return _run_core(
        b, s, c, metric_code, threshold, class_agnostic, pair_code, method, semantics, phase2,
        reorder, check_finite=True, classes=class_ids is not None,
    )


def _greedy_nmm_impl(boxes, scores, class_ids=None, **kw) -> MergeResult:
    return _merge_impl("greedy_nmm", boxes, scores, class_ids, **kw)


def greedy_nmm(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    class_ids: npt.ArrayLike | None = None,
    *,
    threshold: _types.Real = 0.5,
    metric: _types.Metric | None = None,
    class_agnostic: bool = False,
    semantics: _types.Semantics | None = None,
    weight_boxes: npt.ArrayLike | None = None,
    masks: npt.ArrayLike | CropMasks | None = None,
    keypoints: npt.ArrayLike | None = None,
) -> MergeResult:
    """Greedy non-maximum merging that matches SAHI's ``GreedyNMMPostprocess``.

    A keeper absorbs every box that matches it. ``semantics="sahi"`` (the default for ``(N, 4)`` boxes) is SAHI
    0.16.0: every member merges. ``"sahi_0_15"`` and ``"sahi_0_14_1"`` are the rule of the releases up to 0.15.0,
    which check each member again against the box grown so far and drop it (``groups.merged`` False) on no match.

    ``boxes`` is ``(N, 4)`` xyxy (float32/float64 C-contiguous input is used
    without a copy). Returns merged boxes, scores and class ids plus the phase 1
    groups as CSR arrays. See ``docs/semantics.md`` for the exact
    semantics.

    Large coordinates: float32 input is matched in float32 and holds integers exactly only up to 2**24 (16,777,216).
    For pixel coordinates beyond that (mosaics of gigapixel images) pass float64 boxes.

    ``semantics=None`` selects ``"sahi"`` for ``(N, 4)`` boxes and ``"supervision"`` for oriented
    boxes ``(N, 4, 2)`` (corners). Oriented boxes reproduce supervision's
    ``oriented_box_non_max_merge`` only. The result then holds ``(K, 4, 2)`` merged corners and
    ``xyxy`` ``(K, 4)``; ``weight_boxes=`` (optional ``(N, 4)``) gives the boxes whose areas weight the
    merged score, the corner envelopes by default.

    ``masks=`` (``(N, H, W)`` bool or ``fpp.CropMasks``) decides overlap on pixels and merges masks
    by OR, as supervision's ``mask_non_max_merge`` does (``semantics`` resolves to ``"supervision"``;
    ``result.masks`` holds the merged masks in the input form).

    ``keypoints=`` (``(N, K, D)``, one row per box) is carried: ``result.keypoints`` holds the keeper's keypoints of
    each output row, never merged. The boxes alone decide the overlap.
    """
    if keypoints is not None:
        from ._keypoints import _carried

        kp = _carried(keypoints, boxes)
    r = _merge_impl(
        "greedy_nmm",
        boxes,
        scores,
        class_ids,
        threshold=threshold,
        metric=metric,
        class_agnostic=class_agnostic,
        semantics=semantics,
        weight_boxes=weight_boxes,
        masks=masks,
    )
    return r if keypoints is None else dataclasses.replace(r, keypoints=np.ascontiguousarray(kp[r.keep]))


def nmm(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    class_ids: npt.ArrayLike | None = None,
    *,
    threshold: _types.Real = 0.5,
    metric: _types.Metric | None = None,
    class_agnostic: bool = False,
    semantics: _types.Semantics | None = None,
) -> MergeResult:
    """Transitive non-maximum merging that matches SAHI's ``NMMPostprocess``.

    A box joins a group when a box already in the group matches it and sorts before it (a higher score, or an equal
    score and smaller coordinates). ``semantics`` picks the SAHI release whose rule applies:

    - ``"sahi"`` (default): SAHI 0.16.0, as above; every member merges.
    - ``"sahi_0_15"``: SAHI 0.14.2 to 0.15.0. Among equal scores only exact duplicates join.
    - ``"sahi_0_14_1"``: SAHI 0.14.1. As ``"sahi_0_15"``, and each member is checked again against the grown keeper
      box, so members that joined only through another member can be dropped.

    supervision has no transitive NMM.

    Large coordinates: float32 input is matched in float32 and holds integers exactly only up to 2**24 (16,777,216).
    For pixel coordinates beyond that (mosaics of gigapixel images) pass float64 boxes.
    """
    return _merge_impl(
        "nmm",
        boxes,
        scores,
        class_ids,
        threshold=threshold,
        metric=metric,
        class_agnostic=class_agnostic,
        semantics=semantics,
    )


def _tv_core(b, s, threshold):
    """torchvision's NMS kernel on validated arrays: ``(keep, suppressed_by)``, both int64."""
    if b.shape[0] == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    fn = _core.tv_nms_f32 if b.dtype == np.float32 else _core.tv_nms_f64
    return fn(b, s, threshold)


def _tv_batched(b, s, c, threshold):
    """``torchvision.ops.batched_nms`` on validated arrays: ``(keep, suppressed_by)``.

    Up to 1,000 boxes (4,000 numbers, torchvision's CPU limit) the classes are separated by the
    coordinate trick, ``offset = float(class) * (boxes.max() + 1)`` in the box dtype, and one NMS runs. Above it
    each class runs its own NMS and the keepers are sorted by score descending (ties by input index).
    """
    n = b.shape[0]
    if c is None or n == 0:
        return _tv_core(b, s, threshold)
    if b.size <= 4000:
        offsets = c.astype(b.dtype) * (b.max() + b.dtype.type(1))
        return _tv_core(np.ascontiguousarray(b + offsets[:, None]), s, threshold)
    keep_mask = np.zeros(n, np.bool_)
    by = np.full(n, -1, np.int64)
    for cls in np.unique(c):
        idx = np.flatnonzero(c == cls)
        keep_c, by_c = _tv_core(np.ascontiguousarray(b[idx]), np.ascontiguousarray(s[idx]), threshold)
        keep_mask[idx[keep_c]] = True
        sup = by_c >= 0
        by[idx[sup]] = idx[by_c[sup]]
    kept = np.flatnonzero(keep_mask)
    order = np.argsort(-s[kept], kind="stable")
    return kept[order].astype(np.int64), by


def tv_batched_nms(boxes, scores, class_ids, threshold) -> np.ndarray:
    """Kept input indices in ``torchvision.ops.batched_nms`` order (``ops.nms`` when ``class_ids`` is None).

    Internal entry point of the decoders; arrays are already validated float32/float64 C-contiguous.
    """
    return _tv_batched(boxes, scores, class_ids, threshold)[0]


def _tv_groups(keep, by, s) -> Groups:
    """CSR groups of a torchvision NMS: the rows each keeper suppressed, in rank order."""
    k = keep.shape[0]
    sup = np.flatnonzero(by >= 0)
    sup = sup[np.argsort(-s[sup], kind="stable")]
    pos_of = np.full(by.shape[0], -1, np.int64)
    pos_of[keep] = np.arange(k, dtype=np.int64)
    owner = pos_of[by[sup]]
    members = sup[np.argsort(owner, kind="stable")]
    indptr = np.zeros(k + 1, np.int64)
    np.cumsum(np.bincount(owner, minlength=k), out=indptr[1:])
    return with_keeper(keep, indptr, members.astype(np.int64), np.zeros(members.shape[0], np.bool_))


def _nms_torchvision(boxes, scores, class_ids, threshold, metric, class_agnostic, masks) -> MergeResult:
    if masks is not None:
        raise ValueError("semantics='torchvision' does not take masks=")
    _reject_nd(boxes, "nms")
    if _is_oriented(boxes):
        raise ValueError("semantics='torchvision' supports (N, 4) boxes only, not oriented boxes (N, 4, 2)")
    if metric is not None and check_option(metric, "metric", tuple(_METRICS), lower=True) != "iou":
        raise ValueError("semantics='torchvision' has the IoU metric only; use metric='iou' (or None)")
    threshold = check_threshold(threshold)
    class_agnostic = check_bool(class_agnostic, "class_agnostic")
    b = _prepare_boxes(boxes)
    n = b.shape[0]
    s = _prepare_scores(scores, n, b.dtype)
    c = _prepare_class_ids(class_ids, n)
    _check_finite(b, s)
    keep, by = _tv_batched(b, s, None if class_agnostic else c, threshold)
    return MergeResult(
        boxes=np.ascontiguousarray(b[keep]),
        scores=np.ascontiguousarray(s[keep]),
        class_ids=np.zeros(keep.shape[0], np.int64) if c is None else np.ascontiguousarray(c[keep]),
        keep=keep,
        groups=_tv_groups(keep, by, s),
    )


def nms(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    class_ids: npt.ArrayLike | None = None,
    *,
    threshold: _types.Real = 0.5,
    metric: _types.Metric | None = None,
    class_agnostic: bool = False,
    semantics: _types.NmsSemantics | None = None,
    masks: npt.ArrayLike | CropMasks | None = None,
    max_det: int | None = None,
    keypoints: npt.ArrayLike | None = None,
) -> MergeResult:
    """Non-maximum suppression. Returns the kept rows and, in ``groups``, the boxes each keeper suppressed.

    ``semantics`` is ``"sahi"`` (``"sahi_0_15"`` and ``"sahi_0_14_1"`` give the same NMS), ``"supervision"`` or
    ``"torchvision"``. Rows follow the order of SAHI's ``batched_nms`` in the first two: score descending across classes,
    ties by class id, then x1, y1, x2, y2 (the envelope for oriented boxes) and input index. Boxes of
    different classes never suppress each other unless ``class_agnostic`` is true. Use ``.keep`` for
    the input indices of the kept boxes.

    ``semantics="torchvision"`` reproduces ``torchvision.ops.batched_nms`` (``ops.nms`` for ``class_agnostic`` or
    without class ids) for ``(N, 4)`` boxes with the IoU metric: a box is suppressed when its IoU is strictly above
    the threshold, rows are ordered by score descending with ties by input index, and the class-aware path follows
    torchvision's CPU rule: the class-offset trick up to 1,000 boxes, one NMS per class above. Above 1,000 boxes
    torchvision re-sorts the keepers with an unstable sort, so with tied scores the keep set is equal and the order
    of the tied rows is not reproducible (a GPU run of torchvision switches branches at 25,000 boxes instead).
    ``masks=``, oriented boxes and ``metric="ios"`` raise ``ValueError``.

    ``max_det`` keeps at most that many rows (the first ones in the row order of the semantics); ``None`` keeps
    all. The groups of the dropped rows are dropped with them.

    ``masks=`` (``(N, H, W)`` bool or ``fpp.CropMasks``) decides overlap on pixels, as supervision's
    ``mask_non_max_suppression`` does (``semantics`` resolves to ``"supervision"``).

    ``keypoints=`` (``(N, K, D)``, one row per box) is carried: ``result.keypoints`` holds the keypoints of the kept
    rows. The boxes (or masks) alone decide the overlap; for OKS overlap use :func:`fastpipo.oks_nms`.

    Large coordinates: float32 input is matched in float32 and holds integers exactly only up to 2**24 (16,777,216).
    For pixel coordinates beyond that (mosaics of gigapixel images) pass float64 boxes.
    """
    if keypoints is not None:
        from ._keypoints import _carried

        kp = _carried(keypoints, boxes)
    if max_det is not None:
        max_det = check_int(max_det, "max_det", 1)
    if isinstance(semantics, str) and semantics == "torchvision":
        r = _nms_torchvision(boxes, scores, class_ids, threshold, metric, class_agnostic, masks)
        r = without_classes(r, class_ids)
    else:
        r = _merge_impl(
            "nms",
            boxes,
            scores,
            class_ids,
            threshold=threshold,
            metric=metric,
            class_agnostic=class_agnostic,
            semantics=semantics,
            masks=masks,
        )
    if max_det is not None and r.keep.shape[0] > max_det:
        r = permute_rows(r, np.arange(max_det, dtype=np.int64))
    return r if keypoints is None else dataclasses.replace(r, keypoints=np.ascontiguousarray(kp[r.keep]))
