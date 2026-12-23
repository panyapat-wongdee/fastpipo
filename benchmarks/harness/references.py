"""Reference runs and ambiguity checks shared by the golden tests and the benchmarks (moved from bench_common.py).

Everything here uses the installed SAHI (0.16.0 in the goldens, 0.14.2 in the committed benchmark results, 0.14.1 and
0.15.0 in `golden-legacy`) and supervision (0.34.2, 0.33.1 and 0.32.3 the same way) as the reference implementations.
"""

from __future__ import annotations

import numpy as np
import shapely
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    NMMPostprocess,
    NMSPostprocess,
    batched_greedy_nmm,
    batched_nmm,
    batched_nms,
    greedy_nmm,
    nmm,
    nms,
)
from sahi.postprocess.utils import ObjectPredictionList, object_prediction_list_to_numpy
from sahi.prediction import ObjectPrediction

EPS = 1e-6
_METRIC = {"iou": "IOU", "ios": "IOS"}


# ---------------------------------------------------------------- SAHI runs


def to_object_predictions(arr):
    return [
        ObjectPrediction(
            bbox=[float(v) for v in row[:4]],
            score=float(row[4]),
            category_id=int(row[5]),
            category_name=str(int(row[5])),
            shift_amount=[0, 0],
            full_shape=None,
        )
        for row in arr
    ]


_FUNCS = {
    "greedy_nmm": (greedy_nmm, batched_greedy_nmm),
    "nmm": (nmm, batched_nmm),
    "nms": (nms, batched_nms),
}
_POST = {"greedy_nmm": GreedyNMMPostprocess, "nmm": NMMPostprocess, "nms": NMSPostprocess}
METHODS = tuple(_FUNCS)


def sahi_groups(arr, metric, threshold, agnostic, method="greedy_nmm"):
    """Phase 1 result. Merge methods: {keeper index: [member indices]} in SAHI's order.
    NMS: the list of kept indices (SAHI's output order)."""
    agnostic_fn, batched_fn = _FUNCS[method]
    fn = agnostic_fn if agnostic else batched_fn
    with np.errstate(all="ignore"):
        return fn(arr, _METRIC[metric], threshold)


def sahi_merged(arr, metric, threshold, agnostic, method="greedy_nmm"):
    """Full SAHI result: (boxes float64 (K, 4), scores float64, class ids int64)."""
    return sahi_merged_from_predictions(to_object_predictions(arr), metric, threshold, agnostic, method)


def sahi_merged_from_predictions(preds, metric, threshold, agnostic, method="greedy_nmm"):
    """Run the SAHI postprocess class of ``method`` on a list of ObjectPrediction (copied first)."""
    post = _POST[method](match_threshold=threshold, match_metric=_METRIC[metric], class_agnostic=agnostic)
    with np.errstate(all="ignore"):
        out = post(list(preds))
    boxes = np.array([p.bbox.to_xyxy() for p in out], dtype=np.float64).reshape(-1, 4)
    scores = np.array([p.score.value for p in out], dtype=np.float64)
    classes = np.array([p.category.id for p in out], dtype=np.int64)
    return boxes, scores, classes


def sahi_post(method, preds, metric, threshold, agnostic):
    """The list SAHI's postprocess class of ``method`` returns for ``preds``."""
    post = _POST[method](match_threshold=threshold, match_metric=_METRIC[metric], class_agnostic=agnostic)
    with np.errstate(all="ignore"):
        return post(list(preds))


def runnable_sahi_rules():
    """The merge rules (``semantics`` names) the installed SAHI can run: its own first, then an older one it can be
    switched to. 0.14.2 to 0.15.0 select the NMM re-check with a class attribute; 0.14.1 always re-checks, and runs the
    later rule when ``has_match`` always matches. 0.16.0 has one rule."""
    import sahi.postprocess.combine as combine

    if hasattr(combine.NMMPostprocess, "_recheck_match"):
        return ("sahi_0_15", "sahi_0_14_1")
    return ("sahi_0_14_1", "sahi_0_15") if hasattr(combine, "has_match") else ("sahi",)


def sahi_post_rule(method, preds, metric, threshold, agnostic, rule):
    """:func:`sahi_post` for greedy NMM or NMM under one of :func:`runnable_sahi_rules`."""
    from unittest import mock

    import sahi.postprocess.combine as combine

    rules = runnable_sahi_rules()
    if rule not in rules:
        raise ValueError(f"the installed SAHI cannot run {rule!r}, only {rules}")
    if method == "nmm" and rule != rules[0]:  # greedy NMM is the same under the two older rules
        if rules[0] == "sahi_0_15":
            patch = mock.patch.object(combine.NMMPostprocess, "_recheck_match", True)
        else:
            patch = mock.patch.object(combine, "has_match", lambda *args, **kwargs: True)
        with patch:
            return sahi_post(method, preds, metric, threshold, agnostic)
    return sahi_post(method, preds, metric, threshold, agnostic)


def sahi_path(method, backend, bucket, metric, threshold):
    """Which SAHI code path a bucket (rows of an (N, 6) array) takes, from SAHI's own predicates.

    numpy backend: ``match_all``, ``dense`` (metric matrix), ``csr`` (sparse pairs), ``stream``.
    numba backend: ``match_all``, ``dense`` (JIT loops) or ``numba_sparse`` (delegates to the numpy
    sparse code). ``empty`` for an empty bucket.
    """
    from sahi.postprocess._numba_backend import _should_use_numba_sparse
    from sahi.postprocess._numpy_backend import matches_all_pairs
    from sahi.postprocess._sparse_backend import (
        should_stream_nmm,
        should_stream_survivor,
        should_use_sparse,
    )

    n = len(bucket)
    if n == 0:
        return "empty"
    if matches_all_pairs(threshold):
        return "match_all"
    if backend == "numba":
        if method == "nmm":
            return "numba_sparse" if should_use_sparse(n, threshold) else "dense"
        return "numba_sparse" if _should_use_numba_sparse(bucket, _METRIC[metric], threshold) else "dense"
    if should_use_sparse(n, threshold):
        stream = should_stream_nmm(bucket[:, :4]) if method == "nmm" else should_stream_survivor(bucket[:, :4])
        return "stream" if stream else "csr"
    return "dense"


def case_paths(method, backend, arr, metric, threshold, agnostic):
    """Set of SAHI paths taken over the buckets of ``arr`` (one bucket when agnostic)."""
    if agnostic or arr.shape[0] == 0:
        buckets = [arr]
    else:
        buckets = [arr[arr[:, 5] == c] for c in np.unique(arr[:, 5])]
    return {sahi_path(method, backend, b, metric, threshold) for b in buckets}


EXPECTED_PATHS = {
    "numpy": {"match_all", "dense", "csr", "stream"},
    "numba": {"match_all", "dense", "numba_sparse"},
}


# ------------------------------------------------------------ supervision runs


def sv_overlap_function(name):
    """supervision's array function ``name`` from the module that holds it: ``detection.overlap.nms`` (0.33 and later) or
    ``detection.utils.iou_and_nms`` (0.32.3). The goldens run on both."""
    import importlib

    try:
        module = importlib.import_module("supervision.detection.overlap.nms")
    except ImportError:
        return getattr(importlib.import_module("supervision.detection.utils.iou_and_nms"), name)
    # 0.33 deprecates the public array functions; its private kernels do the same without a warning
    return getattr(module, "_" + name, None) or getattr(module, name)


def sv_nms_mask(arr, metric, threshold, agnostic):
    """supervision's box_non_max_suppression on an (N, 6) array: boolean keep mask."""
    box_non_max_suppression = sv_overlap_function("box_non_max_suppression")

    preds = arr[:, :5] if agnostic else arr[:, :6]
    return box_non_max_suppression(preds, iou_threshold=threshold, overlap_metric=_METRIC[metric])


def sv_nmm_groups(arr, metric, threshold, agnostic):
    """supervision's box_non_max_merge on an (N, 6) array: list of index groups."""
    box_non_max_merge = sv_overlap_function("box_non_max_merge")

    preds = arr[:, :5] if agnostic else arr[:, :6]
    return box_non_max_merge(preds, iou_threshold=threshold, overlap_metric=_METRIC[metric])


def sv_with(method, detections, metric, threshold, agnostic):
    """``Detections.with_nms`` / ``with_nmm`` (method ``nms`` or ``greedy_nmm``)."""
    fn = detections.with_nms if method == "nms" else detections.with_nmm
    return fn(threshold=threshold, class_agnostic=agnostic, overlap_metric=_METRIC[metric])


def predictions_to_array(preds):
    """The (N, 6) float32 array SAHI's postprocess builds from a prediction list."""
    return object_prediction_list_to_numpy(ObjectPredictionList(list(preds)))


def to_sahi_predictions(boxes, scores, class_ids, tile_counts, tile_offsets, full_shape):
    """Rebuild what ``get_sliced_prediction`` hands to its postprocess, from raw per-tile arrays.

    Mirrors ``UltralyticsDetectionModel._create_object_prediction_list_from_original_predictions``
    (clamp to >= 0, clamp to the full image shape in tile coordinates, skip boxes that are not
    x1 < x2 and y1 < y2) followed by ``get_shifted_object_prediction``.

    Returns ``(predictions, kept_rows)``; ``kept_rows[i]`` is the input row of ``predictions[i]``.
    """
    height, width = full_shape
    preds, kept = [], []
    row = 0
    for count, (ox, oy) in zip(tile_counts, tile_offsets):
        for _ in range(int(count)):
            bbox = [max(0, c) for c in np.asarray(boxes[row]).tolist()]
            bbox[0] = min(width, bbox[0])
            bbox[1] = min(height, bbox[1])
            bbox[2] = min(width, bbox[2])
            bbox[3] = min(height, bbox[3])
            if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                cid = int(class_ids[row])
                pred = ObjectPrediction(
                    bbox=bbox,
                    category_id=cid,
                    category_name=str(cid),
                    score=float(scores[row]),
                    shift_amount=[int(ox), int(oy)],
                    full_shape=[int(height), int(width)],
                )
                preds.append(pred.get_shifted_object_prediction())
                kept.append(row)
            row += 1
    return preds, np.asarray(kept, dtype=np.int64)


# ------------------------------------------------------------ ambiguity checks


def _metric(a, b, metric, dtype):
    """Vectorized pairwise metric in `dtype`, same operation order as SAHI."""
    a = a.astype(dtype)
    b = b.astype(dtype)
    zero = dtype(0)
    iw = np.maximum(zero, np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]))
    ih = np.maximum(zero, np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]))
    inter = iw * ih
    area_a = np.maximum(zero, a[:, 2] - a[:, 0]) * np.maximum(zero, a[:, 3] - a[:, 1])
    area_b = np.maximum(zero, b[:, 2] - b[:, 0]) * np.maximum(zero, b[:, 3] - b[:, 1])
    den = (area_a + area_b) - inter if metric == "iou" else np.minimum(area_a, area_b)
    with np.errstate(all="ignore"):
        return np.where(den > 0, inter / np.where(den > 0, den, 1), zero)


def _same_bucket_pairs(arr, agnostic):
    """Index pairs i < j of positive-area boxes that touch, restricted to one bucket."""
    boxes = arr[:, :4].astype(np.float64)
    ok = np.nonzero((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))[0]
    geoms = shapely.box(boxes[ok, 0], boxes[ok, 1], boxes[ok, 2], boxes[ok, 3])
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    keep = left < right
    i, j = ok[left[keep]], ok[right[keep]]
    if not agnostic:
        same = arr[i, 5] == arr[j, 5]
        i, j = i[same], j[same]
    return i, j


def ambiguous_pairs(arr, metric, threshold, agnostic, near=True, semantics="sahi"):
    """Index pairs (i, j) in the same bucket whose phase 1 decision is not robust.

    ``semantics="sahi"``: ambiguous when the float32 and float64 decisions differ (the two SAHI
    backends disagree), or, with ``near=True``, when |metric - threshold| < 1e-6.
    ``semantics="supervision"``: supervision and FastPiPo both evaluate the metric in float64, so
    there is no precision split; only the near-threshold rule applies (and only with ``near=True``).
    """
    if threshold <= 0:  # sahi: every pair matches; supervision: the rule needs a positive metric
        return np.zeros((0, 2), dtype=np.int64)
    i, j = _same_bucket_pairs(arr, agnostic)
    m64 = _metric(arr[i, :4], arr[j, :4], metric, np.float64)
    if semantics == "supervision":
        bad = np.abs(m64 - threshold) < EPS if near else np.zeros(i.shape, dtype=bool)
        return np.stack([i[bad], j[bad]], axis=1)
    m32 = _metric(arr[i, :4], arr[j, :4], metric, np.float32)
    bad = (m32 >= np.float32(threshold)) != (m64 >= threshold)
    if near:
        bad |= np.abs(m64 - threshold) < EPS
    return np.stack([i[bad], j[bad]], axis=1)


def count_exact_ties(arr, metric, threshold, agnostic):
    """Number of same-bucket pairs whose float64 metric equals the threshold exactly."""
    i, j = _same_bucket_pairs(arr, agnostic)
    m64 = _metric(arr[i, :4], arr[j, :4], metric, np.float64)
    return int(np.count_nonzero(m64 == threshold))


def drop_ambiguous(arr, metric, threshold, agnostic, max_rounds=5, near=True, semantics="sahi"):
    """Remove the lower-ranked box of every ambiguous pair until none remain.

    Returns (clean array, number of boxes dropped).
    """
    start = arr.shape[0]
    for _ in range(max_rounds):
        pairs = ambiguous_pairs(arr, metric, threshold, agnostic, near, semantics)
        if pairs.shape[0] == 0:
            return arr, start - arr.shape[0]
        order = np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0], -arr[:, 4]))
        rank = np.empty(arr.shape[0], dtype=np.int64)
        rank[order] = np.arange(arr.shape[0])
        lower = np.where(rank[pairs[:, 0]] > rank[pairs[:, 1]], pairs[:, 0], pairs[:, 1])
        mask = np.ones(arr.shape[0], dtype=bool)
        mask[lower] = False
        arr = arr[mask]
    raise RuntimeError("harness error: ambiguous pairs remain after dropping")


def phase2_ambiguous_keepers(arr, groups, metric, threshold):
    """Replay phase 2 on SAHI's groups in float64. Returns keepers with a near-threshold check."""
    flagged = set()
    for keeper, members in groups.items():
        grown = arr[keeper, :4].astype(np.float64)
        for j in members:
            other = arr[j, :4].astype(np.float64)
            m = _metric(grown[None], other[None], metric, np.float64)[0]
            # SAHI divides without a guard: a zero denominator is NaN there, 0 here.
            if abs(m - threshold) < EPS:
                flagged.add(keeper)
            if m >= threshold:
                grown = np.concatenate([np.minimum(grown[:2], other[:2]), np.maximum(grown[2:], other[2:])])
    return flagged


# ------------------------------------------------------------------ model and images

def rows_to_array_index(kept_rows, keep, indices):
    """Convert indices into raw rows to indices into the SAHI prediction array.

    ``kept_rows[i]`` is the raw row that became ``arr[i]`` (see ``to_sahi_predictions``).
    """
    inv = np.full(int(kept_rows.max()) + 1 if kept_rows.size else 0, -1, dtype=np.int64)
    inv[kept_rows] = np.arange(kept_rows.size)
    return inv[keep], inv[indices]


def equivalence_report(arr, preds, keep, indptr, indices, boxes, scores, class_ids,
                       metric, threshold, agnostic, sahi_backend):
    """Compare a FastPiPo result with SAHI's greedy NMM on the same input.

    ``keep`` and ``indices`` must index into ``arr``; each row of ``indices`` starts with its keeper. Runs SAHI with whatever backend is
    currently selected (``sahi_backend`` only labels it). Returns a dict. ``ok`` is True when
    keepers, order, members, classes, scores (bit-exact) and boxes (1e-5 rel / 1e-3 abs)
    match for every keeper not flagged as near the threshold in phase 2, and ``boxes_bit_exact``
    and ``all_keepers_bit_exact`` record exact equality. ``all_keepers_bit_exact`` is only expected
    when FastPiPo got SAHI's float64 values (``merge_tiles``, the ``Fast*Postprocess`` classes); a
    result computed from SAHI's float32 array alone (``fpp.sahi.*``) can differ from SAHI's float64
    boxes by float32 rounding, so ``ok`` does not require it. A mismatch counts as
    ``explained`` only when SAHI's float64 numba backend is the reference and float32 and
    float64 decisions differ for at least one pair (a "split" pair).
    """
    groups = sahi_groups(arr, metric, threshold, agnostic)
    ref_boxes, ref_scores, ref_classes = sahi_merged_from_predictions(preds, metric, threshold, agnostic)
    split = int(ambiguous_pairs(arr, metric, threshold, agnostic, near=False).shape[0])
    near = int(ambiguous_pairs(arr, metric, threshold, agnostic, near=True).shape[0])
    flagged = phase2_ambiguous_keepers(arr, groups, metric, threshold) if threshold > 0 else set()

    rep = {
        "sahi_backend": sahi_backend, "keepers": int(len(keep)), "sahi_keepers": len(groups),
        "split_pairs": split, "near_threshold_pairs": near, "phase2_flagged": len(flagged),
        "keepers_equal": False, "members_equal": False, "classes_equal": False,
        "scores_equal": False, "boxes_close": False, "boxes_bit_exact": False,
    }
    if list(keep) == list(groups):
        rep["keepers_equal"] = True
        rep["members_equal"] = all(
            list(indices[indptr[t] : indptr[t + 1]]) == [k, *groups[k]] for t, k in enumerate(groups)
        )
        ok = np.array([k not in flagged for k in groups], dtype=bool)
        rep["classes_equal"] = bool(np.array_equal(class_ids[ok], ref_classes[ok]))
        rep["scores_equal"] = bool(np.array_equal(scores[ok].astype(np.float64), ref_scores[ok]))
        rep["boxes_close"] = bool(np.allclose(boxes[ok], ref_boxes[ok], rtol=1e-5, atol=1e-3))
        rep["boxes_bit_exact"] = bool(np.array_equal(boxes[ok], ref_boxes[ok].astype(boxes.dtype)))
        rep["all_keepers_bit_exact"] = bool(
            np.array_equal(boxes.astype(np.float64), ref_boxes)
            and np.array_equal(scores.astype(np.float64), ref_scores)
            and np.array_equal(class_ids, ref_classes)
        )
    rep["ok"] = all(rep.get(k, False) for k in ("keepers_equal", "members_equal", "classes_equal", "scores_equal",
                                                 "boxes_close"))
    rep["explained"] = (not rep["ok"]) and sahi_backend == "numba" and split > 0
    return rep
