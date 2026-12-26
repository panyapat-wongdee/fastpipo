"""Drop-in replacement for the HBB functions of ensemble-boxes 1.0.11.

    from fastpipo import ensemble_boxes as eb       # instead of: import ensemble_boxes as eb
    boxes, scores, labels = eb.weighted_boxes_fusion(boxes_list, scores_list, labels_list)

The six HBB functions and the rotated and quadrangle WBF run on FastPiPo and return what ensemble-boxes returns (same values bit for bit,
same dtypes), apart from the differences listed in `docs/semantics.md` ("Documented differences"): `exit()`
becomes `ValueError`, `print()` messages are not reproduced (`warnings.warn` calls are), NaN and inf raise
`ValueError` where they would make the result meaningless. Equal scores are ordered by the reference's own
`argsort` (NumPy's on the reference's array layout; numba's for `nms`, so `nms` needs numba installed for tied scores,
else FastPiPo's rule applies and a `UserWarning` says so), which gives the reference's result on the same NumPy and
numba versions and the same machine.
`weighted_boxes_fusion_rotated` and `weighted_boxes_fusion_quadrangle` (v0.5) run on
FastPiPo too, and so do `weighted_boxes_fusion_3d` and `weighted_boxes_fusion_1d` (v0.6).

The input handling follows ensemble-boxes 1.0.11 (https://github.com/ZFTurbo/Weighted-Boxes-Fusion), MIT
License, Copyright (c) 2020 ZFTurbo (Roman Solovyev): the order of the swap, clamp and zero-area checks and
the per-function prefilter. The notice applies to those parts; the full license text is in
LICENSES/ensemble-boxes.txt, which the wheel and the sdist ship.
"""

from __future__ import annotations

import collections.abc as abc
import typing

import logging
import math
import warnings

import numpy as np
import numpy.typing as npt

from . import _oriented_fusion
from ._fusion_nd import _fuse_rows
from ._fusion import _F32_DIVISION, _eb_check_conf_type, _eb_nmw_rows, _eb_seed, _eb_wbf_rows
from ._soft_nms import _eb_soft_arrays

_log = logging.getLogger(__name__)

__all__ = [
    "weighted_boxes_fusion",
    "non_maximum_weighted",
    "nms_method",
    "nms",
    "soft_nms",
    "weighted_boxes_fusion_experimental",
    "weighted_boxes_fusion_3d",
    "weighted_boxes_fusion_1d",
    "weighted_boxes_fusion_rotated",
    "weighted_boxes_fusion_quadrangle",
]


# ---------------------------------------------------------------------------------------------------------------------
# shared helpers


def _not_nan(name, value):
    try:
        is_nan = math.isnan(float(value))
    except (TypeError, ValueError):
        return
    if is_nan:
        raise ValueError(f"{name} must not be NaN")


def _weights_array(weights, n_models):
    """`weights` as the reference prepares it: ones when missing or of the wrong length (the reference
    prints a message), then `np.array`. NaN and inf raise."""
    if weights is None:
        weights = np.ones(n_models)
    if len(weights) != n_models:
        weights = np.ones(n_models)
    return weights


def _checked_weights(weights):
    arr = np.array(weights)
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights contain NaN or inf")
    return arr


def _row_scores(raw, models, weights):
    """`float(score) * weights[t]` for every row, computed as the reference computes it per box: a Python
    float times a NumPy scalar of the weights' own dtype (float32 weights give a float32 product on NumPy 2)."""
    if weights.dtype == np.float64 or weights.dtype.kind in "iu":
        return raw * weights[models].astype(np.float64)
    return np.array([float(x) * weights[t] for x, t in zip(raw, models)], dtype=np.float64)


def _length_check(boxes, scores, labels, t):
    if len(boxes[t]) != len(scores[t]):
        raise ValueError(
            "Error. Length of boxes arrays not equal to length of scores array: {} != {}".format(
                len(boxes[t]), len(scores[t])
            )
        )
    if len(boxes[t]) != len(labels[t]):
        raise ValueError(
            "Error. Length of boxes arrays not equal to length of labels array: {} != {}".format(
                len(boxes[t]), len(labels[t])
            )
        )


def _below(scores, thr):
    """`score < thr` for every score, as the reference's scalar comparison does it. NumPy 1.x compares a
    float32 scalar with a Python float in float64, NumPy 2 in float32."""
    arr = np.asarray(scores)
    if _F32_DIVISION and arr.dtype.kind == "f" and arr.dtype != np.float64:
        arr = arr.astype(np.float64)
    return arr < thr


_CLAMP_WARNINGS = {
    "x1": ("X1 < 0 in box. Set it to 0.", "X1 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."),
    "x2": ("X2 < 0 in box. Set it to 0.", "X2 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."),
    "y1": ("Y1 < 0 in box. Set it to 0.", "Y1 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."),
    "y2": ("Y2 < 0 in box. Set it to 0.", "Y2 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."),
}


def _joined_rows(boxes_list, scores_list, labels_list, thr, width):
    """The rows of all models that pass the score filter, in the reference's order: float64 boxes `(m, width)`, float64
    scores, int64 labels and model indices. None when a model needs a closer look (mixed dtypes, wrong shapes, labels
    that are not finite) or no row is left: the general path decides."""
    if not len(boxes_list) == len(scores_list) == len(labels_list):
        return None
    counts: list = []
    parts: tuple = ([], [], [])
    try:
        for model in zip(boxes_list, scores_list, labels_list):
            b, s, c = (np.asarray(x) for x in model)
            counts.append(len(b))
            if not len(b) == len(s) == len(c):
                return None
            if len(b) == 0:
                continue
            if b.ndim != 2 or b.shape[1] < width or s.ndim != 1 or c.ndim != 1:
                return None
            if b.dtype.kind not in "fiu" or s.dtype.kind != "f" or c.dtype.kind not in "fiu":
                return None
            for part, x in zip(parts, (b[:, :width], s, c)):
                part.append(x)
    except (TypeError, ValueError):  # ragged lists, scalars
        return None
    _, scores, labels = parts
    if not scores or any(x.dtype != scores[0].dtype for x in scores) or any(x.dtype != labels[0].dtype for x in labels):
        return None
    box = np.concatenate(parts[0], dtype=np.float64, casting="unsafe")
    score, label = np.concatenate(scores), np.concatenate(labels)
    model_of = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    below = _below(score, thr)
    if below.any():
        keep = ~below
        box, score, label, model_of = box[keep], score[keep], label[keep], model_of[keep]
        if not len(box):
            return None
    if label.dtype.kind == "f":
        if not np.isfinite(label).all():
            return None
        label = np.trunc(label)
    return np.ascontiguousarray(box), np.ascontiguousarray(score, dtype=np.float64), label.astype(np.int64), model_of


def _clean_rows(boxes_list, scores_list, labels_list, thr, axes):
    """The rows of `_prefilter` (2 axes) and `_prefilter_axes` when no row needs a repair, a skip or an error: corners in
    order and in [0, 1], a size above 0, finite scores and labels. One pass over all models. None otherwise."""
    from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time

    rows = _joined_rows(boxes_list, scores_list, labels_list, thr, 2 * axes)
    return rows if rows is not None and _core.rows_in_unit_range(rows[0], rows[1]) else None


def _oriented_table(rows, geometry, weights):
    """The table of the oriented fusions (label, score * weight, weight, model, geometry) and the exact labels, or None when
    a weighted score is not finite."""
    _, raw, label, model_of = rows
    with np.errstate(all="ignore"):
        product = _row_scores(raw, model_of, weights)
    if not np.isfinite(product).all():
        return None
    table = np.empty((len(raw), 4 + geometry.shape[1]))
    table[:, 0], table[:, 1], table[:, 2], table[:, 3] = label, product, weights.astype(np.float64)[model_of], model_of
    table[:, 4:] = geometry
    return table, label


def _clean_rotated_rows(rows, weights):
    """`_oriented_prefilter_rotated` when no box needs a repair or a skip, else None."""
    if rows is None:
        return None
    box = rows[0]
    low, high = box.min(axis=0), box.max(axis=0)  # NaN fails every comparison below
    if not (min(low[:4]) >= 0 and max(high[:2]) <= 1 and max(high[2:4]) <= _oriented_fusion.MAX_EDGE
            and (box[:, 2] * box[:, 3]).min() > 0 and np.isfinite(box[:, 4]).all()):
        return None
    w, h, angle = box[:, 2], box[:, 3], box[:, 4]
    swap = w < h
    geometry = np.empty_like(box)
    geometry[:, :2] = box[:, :2]
    geometry[:, 2], geometry[:, 3] = np.where(swap, h, w), np.where(swap, w, h)
    geometry[:, 4] = _oriented_fusion.wrap_angle(np.where(swap, angle + 90, angle))
    return _oriented_table(rows, geometry, weights)


def _clean_quadrangle_rows(rows, weights):
    """`_oriented_prefilter_quadrangle` when no box needs a repair or a skip, else None."""
    if rows is None or not (rows[0].min() >= 0 and rows[0].max() <= 1):
        return None
    ordered = _oriented_fusion.order_quadrangle_rows(rows[0].reshape(-1, 4, 2))
    if not _oriented_fusion.polygon_area_batched(ordered).min() > 0:
        return None
    return _oriented_table(rows, ordered.reshape(-1, 8), weights)


def _needs_no_repair(x1, y1, x2, y2, scores):
    """Whether `_prefilter` would leave these rows as they are: ordered corners in [0, 1], positive area, finite scores.
    NaN fails every comparison, so such rows take the general path, which raises."""
    return bool(
        min(x1.min(), y1.min()) >= 0
        and max(x2.max(), y2.max()) <= 1
        and (x2 > x1).all()
        and (y2 > y1).all()
        and ((x2 - x1) * (y2 - y1) > 0).all()  # a tiny box may have an area of 0
        and np.isfinite(scores).all()
    )


def _prefilter(boxes_list, scores_list, labels_list, thr):
    """`prefilter_boxes` of WBF and NMW, vectorized per model. Returns float64 boxes `(m, 4)`, raw scores,
    int64 labels and model indices of the rows that survive, in the reference's iteration order."""
    clean = _clean_rows(boxes_list, scores_list, labels_list, thr, 2)
    if clean is not None:
        return clean
    parts_b, parts_s, parts_l, parts_t = [], [], [], []
    for t in range(len(boxes_list)):
        _length_check(boxes_list, scores_list, labels_list, t)
        count = len(boxes_list[t])
        if count == 0:
            continue
        scores = np.asarray(scores_list[t])
        keep = ~_below(scores, thr)
        rows = np.flatnonzero(keep)
        if rows.size == 0:
            continue
        barr = np.asarray(boxes_list[t], dtype=np.float64)
        if barr.ndim != 2 or barr.shape[1] < 4:
            raise ValueError(f"boxes of model {t} must have shape (N, 4)")
        x1, y1, x2, y2 = (barr[rows, k].copy() for k in range(4))
        larr = np.asarray(labels_list[t])[rows]
        if larr.dtype.kind == "f":
            if not np.all(np.isfinite(larr)):
                raise ValueError("labels contain NaN or inf")
            larr = np.trunc(larr)
        larr = larr.astype(np.int64)

        if _needs_no_repair(x1, y1, x2, y2, scores[rows]):
            parts_b.append(np.stack([x1, y1, x2, y2], axis=1))
            parts_s.append(scores[rows].astype(np.float64))
            parts_l.append(larr)
            parts_t.append(np.full(rows.size, t, dtype=np.int64))
            continue

        swap_x, swap_y = x2 < x1, y2 < y1
        x1, x2 = np.where(swap_x, x2, x1), np.where(swap_x, x1, x2)
        y1, y2 = np.where(swap_y, y2, y1), np.where(swap_y, y1, y2)
        coords = {"x1": x1, "x2": x2, "y1": y1, "y2": y2}
        low, high = {}, {}
        for name in ("x1", "x2", "y1", "y2"):
            low[name] = coords[name] < 0
            high[name] = coords[name] > 1
            coords[name] = np.where(high[name], 1.0, np.where(low[name], 0.0, coords[name]))
        zero = (coords["x2"] - coords["x1"]) * (coords["y2"] - coords["y1"]) == 0.0

        flagged = swap_x | swap_y | zero
        for name in coords:
            flagged = flagged | low[name] | high[name]
        for k in np.flatnonzero(flagged):
            if swap_x[k]:
                warnings.warn("X2 < X1 value in box. Swap them.")
            if swap_y[k]:
                warnings.warn("Y2 < Y1 value in box. Swap them.")
            for name in ("x1", "x2", "y1", "y2"):
                if low[name][k]:
                    warnings.warn(_CLAMP_WARNINGS[name][0])
                if high[name][k]:
                    warnings.warn(_CLAMP_WARNINGS[name][1])
            if zero[k]:
                warnings.warn("Zero area box skipped: {}.".format(boxes_list[t][int(rows[k])]))
        ok = ~zero
        if not ok.any():
            continue
        box = np.stack([coords["x1"][ok], coords["y1"][ok], coords["x2"][ok], coords["y2"][ok]], axis=1)
        raw = scores[rows[ok]].astype(np.float64)
        if np.isnan(box).any():
            raise ValueError("boxes contain NaN")
        if not np.all(np.isfinite(raw)):
            raise ValueError("scores contain NaN or inf")
        parts_b.append(box)
        parts_s.append(raw)
        parts_l.append(larr[ok])
        parts_t.append(np.full(int(ok.sum()), t, dtype=np.int64))
    if not parts_b:
        return None
    return (np.concatenate(parts_b), np.concatenate(parts_s), np.concatenate(parts_l), np.concatenate(parts_t))


def _empty_triple():
    return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))


def _round_joined_labels(class_ids, groups):
    """A joined cluster stores its label through a float32 array in the reference."""
    labels = class_ids.astype(np.float64)
    joined = np.diff(groups.indptr) > 1
    labels[joined] = labels[joined].astype(np.float32)
    return labels


# ---------------------------------------------------------------------------------------------------------------------
# WBF, NMW, experimental WBF


def weighted_boxes_fusion(
    boxes_list: abc.Sequence[npt.ArrayLike],
    scores_list: abc.Sequence[npt.ArrayLike],
    labels_list: abc.Sequence[npt.ArrayLike],
    weights: typing.Any = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
    allows_overflow: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted boxes fusion, ensemble-boxes 1.0.11 semantics. Returns ``(boxes, scores, labels)``."""
    weights = _weights_array(weights, len(boxes_list))
    weights = _checked_weights(weights)
    _eb_check_conf_type(conf_type)
    _not_nan("iou_thr", iou_thr)
    _not_nan("skip_box_thr", skip_box_thr)
    rows = _prefilter(boxes_list, scores_list, labels_list, skip_box_thr)
    if rows is None:
        return _empty_triple()
    b, s, labels, models = rows
    w_eff = weights.astype(np.float64)[models]
    result = _eb_wbf_rows(
        b, _row_scores(s, models, weights), w_eff, labels, models, weights, float(iou_thr), conf_type,
        allows_overflow, True, reference_order=True, float32_labels=True,
    )
    return result.boxes, result.scores, _round_joined_labels(result.class_ids, result.groups)


def non_maximum_weighted(boxes_list: abc.Sequence[npt.ArrayLike], scores_list: abc.Sequence[npt.ArrayLike], labels_list: abc.Sequence[npt.ArrayLike], weights: typing.Any = None, iou_thr: float = 0.55, skip_box_thr: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-maximum weighted fusion, ensemble-boxes 1.0.11 semantics. Returns float32 ``(boxes, scores, labels)``."""
    weights = _weights_array(weights, len(boxes_list))
    weights = _checked_weights(weights)
    _not_nan("iou_thr", iou_thr)
    _not_nan("skip_box_thr", skip_box_thr)
    weights = np.array(weights) / max(weights)
    rows = _prefilter(boxes_list, scores_list, labels_list, skip_box_thr)
    if rows is None:
        return _empty_triple()
    b, s, labels, models = rows
    result = _eb_nmw_rows(b, _row_scores(s, models, weights), labels, float(iou_thr), True, reference_order=True)
    return result.boxes, result.scores, result.class_ids.astype(np.float32)


def _experimental_prefilter(boxes, scores, labels, weights, thr, skip_checks):
    """`prefilter_boxes` of the experimental WBF: concatenate, filter, sort pairs, clamp, drop zero area.
    Returns the filtered rows `[label, score * weight, weight, model, x1, y1, x2, y2]` and the labels the
    reference sees before filtering."""
    all_boxes = np.concatenate(boxes, axis=0)
    all_scores = np.expand_dims(np.concatenate(scores, axis=0), axis=1)
    all_labels = np.expand_dims(np.concatenate(labels, axis=0), axis=1)
    unique_labels = np.unique(all_labels, return_counts=False)

    wp, tp = [], []
    for i in range(len(boxes)):
        wp.append(np.full(len(boxes[i]), weights[i]))
        tp.append(np.full(len(boxes[i]), i))
    all_weights = np.expand_dims(np.concatenate(wp), axis=1)
    all_index = np.expand_dims(np.concatenate(tp), axis=1)
    all_scaled_scores = all_scores * all_weights

    data = np.concatenate([all_labels, all_scaled_scores, all_weights, all_index, all_boxes], axis=1)
    data = data[data[:, 1] >= thr]
    if not skip_checks:
        data[:, [4, 6]] = np.sort(data[:, [4, 6]], axis=1)
        data[:, [5, 7]] = np.sort(data[:, [5, 7]], axis=1)
        part = data[:, 4:]
        part[part < 0.0] = 0.0
        part[part > 1.0] = 1.0
        data[:, 4:] = part
        area = (data[:, 6] - data[:, 4]) * (data[:, 7] - data[:, 5])
        data = data[area > 0.0]
    return data, unique_labels


def weighted_boxes_fusion_experimental(
    boxes_list: abc.Sequence[npt.ArrayLike],
    scores_list: abc.Sequence[npt.ArrayLike],
    labels_list: abc.Sequence[npt.ArrayLike],
    weights: typing.Any = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
    allows_overflow: bool = False,
    skip_checks: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Experimental seed-based weighted boxes fusion, ensemble-boxes 1.0.11 semantics (float32 results)."""
    weights = _weights_array(weights, len(boxes_list))
    weights = _checked_weights(weights)
    _eb_check_conf_type(conf_type)
    _not_nan("iou_thr", iou_thr)
    _not_nan("skip_box_thr", skip_box_thr)
    data, unique_labels = _experimental_prefilter(boxes_list, scores_list, labels_list, weights, skip_box_thr, skip_checks)
    if len(unique_labels) == 0:
        return _empty_triple()
    if data.size:
        if not np.all(np.isfinite(data[:, 4:])):
            raise ValueError("boxes contain NaN or inf")
        if not np.all(np.isfinite(data[:, 1])):
            raise ValueError("scores contain NaN or inf")
    present = np.unique(data[:, 0])
    if len(present) != len(unique_labels) or not np.array_equal(present, unique_labels):
        raise ValueError("need at least one array to stack")  # a label lost all its boxes, as np.stack in the reference
    if data.shape[1] != 8:
        # boxes with extra columns: the reference fails in `get_weighted_box` when it assigns the sums
        raise ValueError(
            f"could not broadcast input array from shape ({data.shape[1] - 4},) into shape (4,)"
        )
    codes = np.searchsorted(unique_labels, data[:, 0]).astype(np.int64)
    result = _eb_seed(
        np.ascontiguousarray(data[:, 4:]), np.ascontiguousarray(data[:, 1]), np.ascontiguousarray(data[:, 2]),
        codes, data[:, 3].astype(np.int64), weights, float(iou_thr), conf_type, allows_overflow,
        True, reference_order=True,
    )
    return result.boxes, result.scores, unique_labels[result.class_ids].astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# NMS and soft-NMS


def _prepare_boxes(boxes, scores, labels):
    """`prepare_boxes` of ensemble_boxes_nms without the prints."""
    result_boxes = boxes.copy()
    cond = result_boxes < 0
    if cond.any():
        result_boxes[cond] = 0
    cond = result_boxes > 1
    if cond.any():
        result_boxes[cond] = 1
    boxes1 = result_boxes.copy()
    result_boxes[:, 0] = np.min(boxes1[:, [0, 2]], axis=1)
    result_boxes[:, 2] = np.max(boxes1[:, [0, 2]], axis=1)
    result_boxes[:, 1] = np.min(boxes1[:, [1, 3]], axis=1)
    result_boxes[:, 3] = np.max(boxes1[:, [1, 3]], axis=1)
    area = (result_boxes[:, 2] - result_boxes[:, 0]) * (result_boxes[:, 3] - result_boxes[:, 1])
    if (area == 0).any():
        keep = area > 0
        result_boxes, scores, labels = result_boxes[keep], scores[keep], labels[keep]
    return result_boxes, scores, labels


_ARGSORT_CACHE: dict = {}


def _numba_argsort(values):
    """`values.argsort()` compiled by numba, the sort `nms_float_fast` of ensemble-boxes runs (its order of tied
    scores is part of the result, and it can change with the numba version). numba is optional and imported here;
    `None` when it is not available. The first call per score dtype compiles (about 1 to 2 s), as in the reference."""
    entry = _ARGSORT_CACHE.get("jit")
    if entry is None:
        try:
            import numba

            entry = numba.njit(lambda a: a.argsort())
        except Exception:  # ImportError, or a numba that cannot start
            _log.debug("numba not available; nms ties follow FastPiPo's rule")
            entry = False
        _ARGSORT_CACHE["jit"] = entry
    if entry is False:
        return None
    try:
        return entry(values)
    except Exception:  # a dtype numba cannot sort
        _log.debug("numba cannot sort %s; nms ties follow FastPiPo's rule", values.dtype)
        return None


def _nms_visit_order(scores, codes):
    """The visit order of `nms_float_fast`: per label (ascending), `scores.argsort()[::-1]` with numba's argsort.
    `None` when numba cannot sort (not installed). Tied scores then follow FastPiPo's rule, which can differ from
    the reference, so the call warns when scores tie."""
    grouped = np.argsort(codes, kind="stable")  # rows of a label in input order, labels ascending
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes))])
    parts = []
    for k in range(len(bounds) - 1):
        idx = grouped[bounds[k] : bounds[k + 1]]
        order = _numba_argsort(np.ascontiguousarray(scores[idx]))
        if order is None:
            if any(len(np.unique(scores[grouped[bounds[j] : bounds[j + 1]]])) < bounds[j + 1] - bounds[j]
                   for j in range(len(bounds) - 1)):
                warnings.warn(
                    "nms: scores tie and numba is not available, so tied boxes follow FastPiPo's order, which can "
                    "differ from ensemble-boxes (install numba to match it exactly)",
                    UserWarning,
                    stacklevel=4,
                )
            return None
        parts.append(idx[order[::-1]])
    return np.concatenate(parts).astype(np.int64)


def nms_method(boxes: typing.Any, scores: typing.Any, labels: typing.Any, method: int = 3, iou_thr: float = 0.5, sigma: float = 0.5, thresh: float = 0.001, weights: typing.Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NMS (``method=3``), linear (1) or Gaussian (2) soft-NMS, ensemble-boxes 1.0.11 semantics."""
    _not_nan("iou_thr", iou_thr)
    _not_nan("sigma", sigma)
    _not_nan("thresh", thresh)
    if weights is not None:
        if len(boxes) == len(weights):
            weights = np.array(weights)
            if not np.all(np.isfinite(weights)):
                raise ValueError("weights contain NaN or inf")
            scores = [(np.array(scores[i]) * weights[i]) / weights.sum() for i in range(len(weights))]

    filtered_boxes, filtered_scores, filtered_labels = [], [], []
    for i in range(len(boxes)):
        if len(boxes[i]) != len(scores[i]) or len(boxes[i]) != len(labels[i]):
            continue
        if len(boxes[i]) == 0:
            continue
        filtered_boxes.append(boxes[i])
        filtered_scores.append(scores[i])
        filtered_labels.append(labels[i])
    if len(filtered_boxes) == 0:
        return _empty_triple()

    boxes = np.concatenate(filtered_boxes)
    scores = np.concatenate(filtered_scores)
    labels = np.concatenate(filtered_labels)
    boxes, scores, labels = _prepare_boxes(boxes, scores, labels)
    if len(boxes) == 0:
        return _empty_triple()
    if boxes.dtype.kind == "f" and np.isnan(boxes[:, :4]).any():
        raise ValueError("boxes contain NaN")
    # -inf is a score the reference handles meaningfully (it sorts last and falls below `thresh`)
    if scores.dtype.kind == "f" and (np.isnan(scores).any() or np.isposinf(scores).any()):
        raise ValueError("scores contain NaN or +inf")
    if labels.dtype.kind == "f" and not np.all(np.isfinite(labels)):
        raise ValueError("labels contain NaN or inf")

    _, codes = np.unique(labels, return_inverse=True)
    codes = np.ascontiguousarray(codes.reshape(-1), dtype=np.int64)
    if method != 3 and boxes.shape[1] != 4:
        # the reference appends its index column after the extra ones and then reads the wrong column
        raise ValueError("soft-NMS needs boxes with 4 columns")
    if method == 3:
        if boxes.dtype == np.float16 or scores.dtype == np.float16:
            raise NotImplementedError("float16")  # numba has no float16 support; the reference fails the same way
        from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time

        work = boxes if boxes.dtype in (np.float32, np.float64) else boxes.astype(np.float64)
        work = np.ascontiguousarray(work[:, :4])  # extra columns are kept in the output only
        keep = (_core.eb_nms_f32 if work.dtype == np.float32 else _core.eb_nms_f64)(
            work, np.ascontiguousarray(scores, dtype=np.float64), codes, float(iou_thr), 0,
            _nms_visit_order(scores, codes),
        )
        return boxes[keep], scores[keep], labels[keep]

    work = boxes if boxes.dtype in (np.float32, np.float64) else boxes.astype(np.float64)
    work_scores = scores if scores.dtype in (np.float32, np.float64) else scores.astype(np.float64)
    rule = "linear" if method == 1 else "gaussian" if method == 2 else "hard"
    if rule == "gaussian" and float(sigma) == 0.0:
        raise ValueError("sigma must not be 0 with method=2 (the reference returns NaN scores)")
    out_scores, keep = _eb_soft_arrays(
        np.ascontiguousarray(work), np.ascontiguousarray(work_scores), codes, rule, iou_thr, sigma, thresh
    )
    return boxes[keep], out_scores[keep], labels[keep]


def nms(boxes: typing.Any, scores: typing.Any, labels: typing.Any, iou_thr: float = 0.5, weights: typing.Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard NMS, ensemble-boxes 1.0.11 semantics."""
    return nms_method(boxes, scores, labels, method=3, iou_thr=iou_thr, weights=weights)


def soft_nms(boxes: typing.Any, scores: typing.Any, labels: typing.Any, method: int = 2, iou_thr: float = 0.5, sigma: float = 0.5, thresh: float = 0.001, weights: typing.Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Soft-NMS (``method`` 1 linear, 2 Gaussian), ensemble-boxes 1.0.11 semantics."""
    return nms_method(boxes, scores, labels, method=method, iou_thr=iou_thr, sigma=sigma, thresh=thresh, weights=weights)


# ---------------------------------------------------------------------------------------------------------------------
# rotated and quadrangle WBF (v0.5)

_ROTATED_WARNINGS = {
    "cx": ("CX < 0 in box. Set it to 0.", "CX > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."),
    "cy": ("CY < 0 in box. Set it to 0.", "CY > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."),
    "w": (
        "W < 0 in box. Set it to 0.",
        "W > sqrt(2) in box. Set it to sqrt(2). Check that you normalize boxes in [0, 1] range.",
    ),
    "h": (
        "H < 0 in box. Set it to 0.",
        "H > sqrt(2) in box. Set it to sqrt(2). Check that you normalize boxes in [0, 1] range.",
    ),
}
_QUAD_WARNINGS = (
    "Coordinate < 0 in box. Set it to 0.",
    "Coordinate > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range.",
)


def _oriented_model_rows(boxes_list, scores_list, labels_list, thr, t, width):
    """The rows of model `t` that pass the score filter: raw boxes `(r, width)`, raw scores, labels and row ids."""
    _length_check(boxes_list, scores_list, labels_list, t)
    if len(boxes_list[t]) == 0:
        return None
    scores = np.asarray(scores_list[t])
    rows = np.flatnonzero(~_below(scores, thr))
    if rows.size == 0:
        return None
    barr = np.asarray(boxes_list[t], dtype=np.float64)
    if barr.ndim != 2 or barr.shape[1] < width:
        raise ValueError(f"boxes of model {t} must have shape (N, {width})")
    larr = np.asarray(labels_list[t])[rows]
    if larr.dtype.kind == "f":
        if not np.all(np.isfinite(larr)):
            raise ValueError("labels contain NaN or inf")
        larr = np.trunc(larr)
    return barr[rows, :width].copy(), scores, larr.astype(np.int64), rows


def _oriented_prefilter_rotated(boxes_list, scores_list, labels_list, thr, weights):
    """`prefilter_boxes` of `weighted_boxes_fusion_rotated`. Rows `(m, 9)` in the reference's iteration order and
    their exact int64 labels, or None."""
    clean = _clean_rotated_rows(_joined_rows(boxes_list, scores_list, labels_list, thr, 5), weights)
    if clean is not None:
        return clean
    parts, label_parts = [], []
    for t in range(len(boxes_list)):
        got = _oriented_model_rows(boxes_list, scores_list, labels_list, thr, t, 5)
        if got is None:
            continue
        box, scores, label, rows = got
        if np.isnan(box).any() or not np.all(np.isfinite(box[:, 4])):
            raise ValueError("boxes contain NaN, or an infinite angle")
        raw = scores[rows].astype(np.float64)
        if not np.all(np.isfinite(raw)):
            raise ValueError("scores contain NaN or inf")
        cx, cy, w, h, angle = (box[:, k].copy() for k in range(5))
        flags = {}
        for name, value, high in (("cx", cx, 1.0), ("cy", cy, 1.0), ("w", w, _oriented_fusion.MAX_EDGE),
                                  ("h", h, _oriented_fusion.MAX_EDGE)):
            flags[name] = (value < 0, value > high)
        for name, value, high in (("cx", cx, 1.0), ("cy", cy, 1.0), ("w", w, _oriented_fusion.MAX_EDGE),
                                  ("h", h, _oriented_fusion.MAX_EDGE)):
            low_mask, high_mask = flags[name]
            value[:] = np.where(high_mask, high, np.where(low_mask, 0.0, value))
        zero = w * h == 0.0
        flagged = zero.copy()
        for low_mask, high_mask in flags.values():
            flagged |= low_mask | high_mask
        for k in np.flatnonzero(flagged):
            for name in ("cx", "cy", "w", "h"):
                low_mask, high_mask = flags[name]
                if low_mask[k]:
                    warnings.warn(_ROTATED_WARNINGS[name][0])
                if high_mask[k]:
                    warnings.warn(_ROTATED_WARNINGS[name][1])
            if zero[k]:
                warnings.warn("Zero area box skipped: {}.".format(boxes_list[t][int(rows[k])]))
        ok = ~zero
        if not ok.any():
            continue
        swap = ok & (w < h)
        w, h = np.where(swap, h, w), np.where(swap, w, h)
        angle = np.where(swap, angle + 90, angle)
        angle = _oriented_fusion.wrap_angle(angle)
        weight = weights[t]
        part = np.empty((int(ok.sum()), 9))
        part[:, 0] = label[ok]
        part[:, 1] = _row_scores(raw[ok], np.full(int(ok.sum()), t), weights)
        part[:, 2] = float(weight)
        part[:, 3] = t
        part[:, 4], part[:, 5], part[:, 6], part[:, 7], part[:, 8] = cx[ok], cy[ok], w[ok], h[ok], angle[ok]
        parts.append(part)
        label_parts.append(label[ok])
    return (np.concatenate(parts), np.concatenate(label_parts)) if parts else None


def _oriented_prefilter_quadrangle(boxes_list, scores_list, labels_list, thr, weights):
    """`prefilter_boxes` of `weighted_boxes_fusion_quadrangle`. Rows `(m, 12)` in the reference's iteration order and
    their exact int64 labels, or None."""
    clean = _clean_quadrangle_rows(_joined_rows(boxes_list, scores_list, labels_list, thr, 8), weights)
    if clean is not None:
        return clean
    parts, label_parts = [], []
    for t in range(len(boxes_list)):
        got = _oriented_model_rows(boxes_list, scores_list, labels_list, thr, t, 8)
        if got is None:
            continue
        box, scores, label, rows = got
        if np.isnan(box).any():
            raise ValueError("boxes contain NaN")
        raw = scores[rows].astype(np.float64)
        if not np.all(np.isfinite(raw)):
            raise ValueError("scores contain NaN or inf")
        low, high = box < 0, box > 1
        coords = np.where(high, 1.0, np.where(low, 0.0, box))
        ordered = _oriented_fusion.order_quadrangle_rows(coords.reshape(-1, 4, 2))
        zero = _oriented_fusion.polygon_area_batched(ordered) == 0.0
        for k in np.flatnonzero(zero | low.any(axis=1) | high.any(axis=1)):
            for c in range(8):
                if low[k, c]:
                    warnings.warn(_QUAD_WARNINGS[0])
                if high[k, c]:
                    warnings.warn(_QUAD_WARNINGS[1])
            if zero[k]:
                warnings.warn("Zero area box skipped: {}.".format(boxes_list[t][int(rows[k])]))
        ok = ~zero
        if not ok.any():
            continue
        part = np.empty((int(ok.sum()), 12))
        part[:, 0] = label[ok]
        part[:, 1] = _row_scores(raw[ok], np.full(int(ok.sum()), t), weights)
        part[:, 2] = float(weights[t])
        part[:, 3] = t
        part[:, 4:] = ordered[ok].reshape(-1, 8)
        parts.append(part)
        label_parts.append(label[ok])
    return (np.concatenate(parts), np.concatenate(label_parts)) if parts else None


def weighted_boxes_fusion_rotated(
    boxes_list: abc.Sequence[npt.ArrayLike],
    scores_list: abc.Sequence[npt.ArrayLike],
    labels_list: abc.Sequence[npt.ArrayLike],
    weights: typing.Any = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
    allows_overflow: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted boxes fusion of rotated boxes ``(cx, cy, w, h, angle_deg)`` in [0, 1], ensemble-boxes 1.0.11
    semantics. Returns ``(boxes (K, 5), scores, labels)``."""
    weights = _weights_array(weights, len(boxes_list))
    weights = _checked_weights(weights)
    _eb_check_conf_type(conf_type)
    _not_nan("iou_thr", iou_thr)
    _not_nan("skip_box_thr", skip_box_thr)
    prefiltered = _oriented_prefilter_rotated(boxes_list, scores_list, labels_list, skip_box_thr, weights)
    if prefiltered is None:
        return np.zeros((0, 5)), np.zeros((0,)), np.zeros((0,))
    rows, row_labels = prefiltered
    return _oriented_fusion.fuse("rotated", rows, row_labels, weights, float(iou_thr), conf_type, allows_overflow,
                                   reference_order=True)


def weighted_boxes_fusion_quadrangle(
    boxes_list: abc.Sequence[npt.ArrayLike],
    scores_list: abc.Sequence[npt.ArrayLike],
    labels_list: abc.Sequence[npt.ArrayLike],
    weights: typing.Any = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
    allows_overflow: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted boxes fusion of quadrangles ``(x1, y1, ..., x4, y4)`` in [0, 1], ensemble-boxes 1.0.11 semantics.
    Returns ``(boxes (K, 8), scores, labels)``."""
    weights = _weights_array(weights, len(boxes_list))
    weights = _checked_weights(weights)
    _eb_check_conf_type(conf_type)
    _not_nan("iou_thr", iou_thr)
    _not_nan("skip_box_thr", skip_box_thr)
    prefiltered = _oriented_prefilter_quadrangle(boxes_list, scores_list, labels_list, skip_box_thr, weights)
    if prefiltered is None:
        return np.zeros((0, 8)), np.zeros((0,)), np.zeros((0,))
    rows, row_labels = prefiltered
    return _oriented_fusion.fuse("quadrangle", rows, row_labels, weights, float(iou_thr), conf_type, allows_overflow,
                                   reference_order=True)


# ---------------------------------------------------------------------------------------------------------------------
# 1D line segments and 3D boxes

_CLAMP_WARNINGS["z1"] = (
    "Z1 < 0 in box. Set it to 0.", "Z1 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."
)
_CLAMP_WARNINGS["z2"] = (
    "Z2 < 0 in box. Set it to 0.", "Z2 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range."
)


def _prefilter_axes(boxes_list, scores_list, labels_list, thr, axes, zero_text, weights):
    """`prefilter_line_segments` (1 axis, rows `x1, x2`) and the 3D `prefilter_boxes` (3 axes, rows
    `x1, y1, z1, x2, y2, z2`), vectorized per model. Returns float64 rows `(m, 2 * axes)`, raw scores, int64 labels and
    model indices of the rows that survive, and `score * weights[t]` of each, in the reference's iteration order. The
    warnings come in the reference's order: the swaps of every axis, the clamps x1, x2, y1, y2, z1, z2, the zero-size
    skip, then an overflow of `score * weights[t]`."""
    clean = _clean_rows(boxes_list, scores_list, labels_list, thr, axes)
    if clean is not None and (weights.dtype == np.float64 or weights.dtype.kind in "iu"):
        with np.errstate(all="ignore"):
            product = _row_scores(clean[1], clean[3], weights)
        if np.isfinite(product).all():  # an overflow warns in the reference's loop
            return *clean, product
    names = "xyz"[:axes]
    parts_b, parts_s, parts_l, parts_t, parts_e = [], [], [], [], []
    for t in range(len(boxes_list)):
        _length_check(boxes_list, scores_list, labels_list, t)
        count = len(boxes_list[t])
        if count == 0:
            continue
        scores = np.asarray(scores_list[t])
        rows = np.flatnonzero(~_below(scores, thr))
        if rows.size == 0:
            continue
        barr = np.asarray(boxes_list[t], dtype=np.float64)
        if barr.ndim != 2 or barr.shape[1] < 2 * axes:
            raise ValueError(f"boxes of model {t} must have shape (N, {2 * axes})")
        lo = [barr[rows, a].copy() for a in range(axes)]
        hi = [barr[rows, axes + a].copy() for a in range(axes)]
        larr = np.asarray(labels_list[t])[rows]
        if larr.dtype.kind == "f":
            if not np.all(np.isfinite(larr)):
                raise ValueError("labels contain NaN or inf")
            larr = np.trunc(larr)
        larr = larr.astype(np.int64)

        swap = []
        for a in range(axes):
            flag = hi[a] < lo[a]
            lo[a], hi[a] = np.where(flag, hi[a], lo[a]), np.where(flag, lo[a], hi[a])
            swap.append(flag)
        coords, low, high = {}, {}, {}
        for a, name in enumerate(names):
            for suffix, source in (("1", lo[a]), ("2", hi[a])):
                key = name + suffix
                low[key] = source < 0
                high[key] = source > 1
                coords[key] = np.where(high[key], 1.0, np.where(low[key], 0.0, source))
        size = coords[names[0] + "2"] - coords[names[0] + "1"]
        for name in names[1:]:
            size = size * (coords[name + "2"] - coords[name + "1"])
        zero = size == 0.0

        raw_all = scores[rows].astype(np.float64)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            product = _row_scores(raw_all, np.full(len(raw_all), t), weights)
        overflow = ~np.isfinite(product) & np.isfinite(raw_all) & ~zero  # warns in the reference's loop

        flagged = zero | overflow
        for flag in swap:
            flagged |= flag
        for key in coords:
            flagged |= low[key] | high[key]
        clamp_keys = [name + suffix for name in names for suffix in ("1", "2")]
        for k in np.flatnonzero(flagged):
            for a, name in enumerate(names):
                if swap[a][k]:
                    warnings.warn(f"{name.upper()}2 < {name.upper()}1 value in box. Swap them.")
            for key in clamp_keys:
                if low[key][k]:
                    warnings.warn(_CLAMP_WARNINGS[key][0])
                if high[key][k]:
                    warnings.warn(_CLAMP_WARNINGS[key][1])
            if zero[k]:
                warnings.warn(zero_text.format(boxes_list[t][int(rows[k])]))
            elif overflow[k]:
                float(raw_all[k]) * weights[t]  # the reference's own scalar product: NumPy warns about the overflow
        ok = ~zero
        if not ok.any():
            continue
        box = np.stack(
            [coords[name + "1"][ok] for name in names] + [coords[name + "2"][ok] for name in names], axis=1
        )
        raw = raw_all[ok]
        if np.isnan(box).any():
            raise ValueError("boxes contain NaN")
        if not np.all(np.isfinite(raw)):
            raise ValueError("scores contain NaN or inf")
        parts_b.append(box)
        parts_s.append(raw)
        parts_l.append(larr[ok])
        parts_t.append(np.full(int(ok.sum()), t, dtype=np.int64))
        parts_e.append(product[ok])
    if not parts_b:
        return None
    return (
        np.concatenate(parts_b), np.concatenate(parts_s), np.concatenate(parts_l), np.concatenate(parts_t),
        np.concatenate(parts_e),
    )


def _joined_labels(class_ids, joined):
    """A joined cluster stores its label through a float32 array in the reference."""
    labels = class_ids.astype(np.float64)
    labels[joined] = labels[joined].astype(np.float32)
    return labels


def weighted_boxes_fusion_1d(
    boxes_list: abc.Sequence[npt.ArrayLike],
    scores_list: abc.Sequence[npt.ArrayLike],
    labels_list: abc.Sequence[npt.ArrayLike],
    weights: typing.Any = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
    allows_overflow: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted fusion of line segments ``(x1, x2)``, ensemble-boxes 1.0.11 semantics. Returns ``(boxes, scores, labels)``."""
    weights = _weights_array(weights, len(boxes_list))
    weights = _checked_weights(weights)
    _eb_check_conf_type(conf_type)
    _not_nan("iou_thr", iou_thr)
    _not_nan("skip_box_thr", skip_box_thr)
    rows = _prefilter_axes(
        boxes_list, scores_list, labels_list, skip_box_thr, 1, "Zero length line segment skipped: {}.", weights
    )
    if rows is None:
        return np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,))
    b, s, labels, models, s_eff = rows
    w_eff = weights.astype(np.float64)[models]
    fused, scores, class_ids, joined, _ = _fuse_rows(
        1, b, s_eff, w_eff, labels, models, weights, float(iou_thr), conf_type,
        allows_overflow, reference_order=True,
    )
    return fused, scores, _joined_labels(class_ids, joined)


def weighted_boxes_fusion_3d(
    boxes_list: abc.Sequence[npt.ArrayLike],
    scores_list: abc.Sequence[npt.ArrayLike],
    labels_list: abc.Sequence[npt.ArrayLike],
    weights: typing.Any = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
    allows_overflow: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted fusion of 3D boxes ``(x1, y1, z1, x2, y2, z2)``, ensemble-boxes 1.0.11 semantics.

    Returns ``(boxes, scores, labels)``: float32 when every cluster was joined, float64 otherwise, as the reference
    does. An unknown ``conf_type`` falls back to ``'avg'`` (the reference prints a message; FastPiPo does not).
    """
    weights = _weights_array(weights, len(boxes_list))
    weights = _checked_weights(weights)
    if conf_type not in ("avg", "max"):
        conf_type = "avg"
    _not_nan("iou_thr", iou_thr)
    _not_nan("skip_box_thr", skip_box_thr)
    rows = _prefilter_axes(
        boxes_list, scores_list, labels_list, skip_box_thr, 3, "Zero volume box skipped: {}.", weights
    )
    if rows is None:
        return np.zeros((0, 6)), np.zeros((0,)), np.zeros((0,))
    b, s, labels, models, s_eff = rows
    w_eff = weights.astype(np.float64)[models]
    fused, scores, class_ids, joined, _ = _fuse_rows(
        3, b, s_eff, w_eff, labels, models, weights, float(iou_thr), conf_type,
        allows_overflow, reference_order=True,
    )
    out_labels = _joined_labels(class_ids, joined)
    if joined.all():  # every cluster is a float32 row: the reference's arrays stay float32
        return fused.astype(np.float32), scores.astype(np.float32), out_labels.astype(np.float32)
    return fused, scores, out_labels
