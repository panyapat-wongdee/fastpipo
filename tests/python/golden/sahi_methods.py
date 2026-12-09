"""Shared helpers for the SAHI golden tests of NMS and NMM (and the dataset matrix).

The greedy NMM tests from day 1 keep their own copy of ``compare``; this module generalizes it
to ``method in {"nms", "greedy_nmm", "nmm"}``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

import fastpipo as fpp
from fastpipo import _api
from benchmarks.harness import synthetic as datasets

import sahi_reference as ref
import versions

MAX_DROPPED_SHARE = 0.05
DATASETS = ("uniform", "seam", "clustered", "mixed_scale", "dense_cluster")
GENERATORS = {name: getattr(datasets, name) for name in DATASETS}


def matrix(include_dense_cluster=False):
    """(dataset, size, metric, agnostic, threshold) combinations of Requirement 8.1."""
    names = DATASETS if include_dense_cluster else DATASETS[:-1]
    out = []
    for dataset in names:
        for size in ("small", "large"):
            for agnostic in (False, True):
                for metric in ("iou", "ios"):
                    for threshold in (0.5, 0.3):
                        out.append((dataset, size, metric, agnostic, threshold))
    return out


def case_id(case):
    dataset, size, metric, agnostic, threshold = case
    return f"{dataset}-{size}-{metric}-{'agnostic' if agnostic else 'aware'}-{threshold}"


@lru_cache(maxsize=None)
def build(dataset, size, metric, agnostic, threshold):
    """The (ambiguity-free) array for one matrix entry. Cached: arrays are read-only."""
    # large: every class bucket has >= 2,000 boxes, so SAHI numpy takes its sparse/streaming path
    n = 1500 if size == "small" else (2600 if agnostic else 7800)
    arr = GENERATORS[dataset](n, seed=41)
    arr, dropped = ref.drop_ambiguous(arr, metric, threshold, agnostic)
    assert dropped < MAX_DROPPED_SHARE * n, "too many ambiguous pairs; adjust the dataset, not the harness"
    counts = [arr.shape[0]] if agnostic else np.unique(arr[:, 5], return_counts=True)[1].tolist()
    if size == "large":
        assert min(counts) >= 2000
    else:
        assert max(counts) < 2000
    arr.setflags(write=False)
    return arr, dropped


def case(boxes, scores, classes=None):
    boxes = np.asarray(boxes, dtype=np.float32)
    cls = np.zeros(len(boxes)) if classes is None else np.asarray(classes)
    return np.column_stack([boxes, np.asarray(scores, dtype=np.float32), cls]).astype(np.float32)


def members_of(result):
    g = result.groups
    return {int(k): g.indices[g.indptr[t] + 1 : g.indptr[t + 1]].tolist() for t, k in enumerate(result.keep)}


def ours(method, arr, metric, threshold, agnostic, **kw):
    # SAHI accepts any threshold (the special cases include negative ones), as the drop-in entry points do
    if method == "nmm":
        kw.setdefault("recheck_match", versions.sahi_recheck_match())  # the rule of the installed SAHI
    return _api._merge_impl(
        method,
        arr[:, :4],
        arr[:, 4],
        arr[:, 5].astype(np.int64),
        threshold=threshold,
        metric=metric,
        class_agnostic=agnostic,
        native=False,
        **kw,
    )


def compare(method, arr, metric, threshold, agnostic, record_property=None, check_ambiguity=True):
    """Assert FastPiPo equals SAHI (the currently selected backend) for ``method`` on ``arr``."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    ref_groups = ref.sahi_groups(arr, metric, threshold, agnostic, method)
    r = ours(method, arr, metric, threshold, agnostic)

    if method == "nms":
        assert r.keep.tolist() == list(ref_groups)  # keepers and their order, exactly
        ref_boxes, ref_scores, ref_classes = ref.sahi_merged(arr, metric, threshold, agnostic, "nms")
        assert np.array_equal(r.boxes.astype(np.float64), ref_boxes)
        assert np.array_equal(r.scores.astype(np.float64), ref_scores)
        assert np.array_equal(r.class_ids, ref_classes)
        assert int(r.groups.merged.sum()) == len(r.keep)  # only the keepers count as merged
        if record_property:
            record_property("keepers", len(r.keep))
        return True

    groups = ref_groups
    ref_boxes, ref_scores, ref_classes = ref.sahi_merged(arr, metric, threshold, agnostic, method)
    # Phase 2 runs in float64 on the same values SAHI uses, so every keeper must match exactly.
    flagged = set()
    assert r.keep.tolist() == list(groups)
    indptr, indices = r.groups.indptr, r.groups.indices
    for t, keeper in enumerate(groups):
        assert indices[indptr[t] : indptr[t + 1]].tolist() == [keeper, *groups[keeper]], f"keeper {keeper}"
    assert r.boxes.shape == ref_boxes.shape
    ok = np.array([k not in flagged for k in r.keep.tolist()], dtype=bool)
    assert np.array_equal(r.class_ids[ok], ref_classes[ok])
    assert np.array_equal(r.scores[ok].astype(np.float64), ref_scores[ok])
    assert np.array_equal(r.boxes[ok].astype(np.float64), ref_boxes[ok])
    exact = bool(np.array_equal(r.boxes[ok], ref_boxes[ok].astype(np.float32)))
    if record_property:
        record_property("keepers", len(r.keep))
        record_property("members", int(indices.size) - len(r.keep))
        record_property("boxes_bit_exact", exact)
        record_property("ambiguous_phase2_keepers", len(flagged))
    return exact


def integer_boxes(n, canvas, seed, num_classes=3):
    """Small integer boxes with heavy score ties: many pairs sit exactly on a threshold."""
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, canvas, n)
    y1 = rng.integers(0, canvas, n)
    w = rng.integers(1, 26, n)
    h = rng.integers(1, 26, n)
    scores = rng.choice(np.linspace(0.3, 0.9, 7), n)
    cls = rng.integers(0, num_classes, n)
    return np.column_stack([x1, y1, x1 + w, y1 + h, scores, cls]).astype(np.float32)


K = 2**20  # coordinates up to 3 * 2^20 stay exact in float32


def boundary_case(metric, where):
    d = {"below": -1, "exact": 0, "above": 1}[where]
    if metric == "iou":
        boxes = [[0, 0, K, 1], [0, 0, 2 * K - d, 1]]
    else:
        boxes = [[0, 0, 2 * K, 1], [K - d, 0, 3 * K, 1]]
    return case(boxes, [0.9, 0.8])


SPECIAL = {
    "abc": (case([[0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 8, 10]], [0.9, 0.8, 0.7]), "iou", 0.5, False),
    "chain": (case([[0, 0, 10, 10], [3, 0, 13, 10], [6, 0, 16, 10]], [0.9, 0.8, 0.7]), "iou", 0.5, False),
    "equal_scores": (
        case([[30, 0, 40, 10], [0, 20, 10, 30], [0, 0, 10, 10], [0, 0, 5, 5], [2, 0, 12, 10]], [0.5] * 5),
        "iou", 0.5, False,
    ),
    "equal_scores_overlapping": (case([[0, 0, 10, 10], [3, 0, 13, 10]], [0.9, 0.9]), "iou", 0.5, False),
    "equal_scores_nested": (case([[0, 0, 10, 10], [0, 0, 10, 5], [0, 0, 10, 3]], [0.5] * 3), "ios", 0.5, True),
    "exact_duplicates": (case([[0, 0, 10, 10]] * 4, [0.5] * 4), "iou", 0.5, False),
    "duplicates_mixed_scores": (case([[0, 0, 10, 10]] * 3 + [[0, 0, 10, 9]], [0.5, 0.7, 0.5, 0.5]), "iou", 0.5, False),
    "zero_area": (
        case([[0, 0, 100, 100], [50, 50, 50, 50], [10, 10, 10, 20], [0, 0, 60, 60]], [0.9, 0.8, 0.7, 0.6]),
        "ios", 0.5, False,
    ),
    "threshold_one": (case([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 9]], [0.9, 0.8, 0.7]), "iou", 1.0, False),
    "threshold_zero": (
        case([[0, 0, 10, 10], [100, 100, 110, 110], [200, 0, 210, 10], [0, 0, 1, 1]], [0.9, 0.8, 0.7, 0.6], [0, 0, 0, 1]),
        "iou", 0.0, False,
    ),
    "threshold_zero_agnostic": (
        case([[0, 0, 10, 10], [100, 100, 110, 110], [200, 0, 210, 10], [0, 0, 1, 1]], [0.9, 0.8, 0.7, 0.6], [0, 0, 0, 1]),
        "ios", 0.0, True,
    ),
    "threshold_zero_equal_scores": (case([[0, 0, 10, 10], [100, 100, 110, 110]], [0.5, 0.5]), "iou", 0.0, True),
    # SAHI's match-all shortcut (threshold <= 0): boxes tied with the top score stay separate keepers
    # even when they duplicate each other; only the top box claims.
    "threshold_zero_tied_duplicates": (
        case([[0, 0, 10, 10], [50, 50, 60, 60], [50, 50, 60, 60], [1, 1, 9, 9], [0, 0, 10, 10]],
             [0.9, 0.9, 0.9, 0.5, 0.9]),
        "iou", 0.0, True,
    ),
    "threshold_negative_tied_duplicates": (
        case([[50, 50, 60, 60], [0, 0, 10, 10], [50, 50, 60, 60], [1, 1, 9, 9]], [0.9, 0.9, 0.9, 0.5], [0, 0, 0, 0]),
        "ios", -1.0, False,
    ),
    "class_tie": (case([[0, 0, 10, 10], [1, 0, 11, 10]], [0.5, 0.5], [1, 2]), "iou", 0.5, True),
    "class_agnostic_scores": (case([[0, 0, 10, 10], [1, 0, 11, 10]], [0.9, 0.5], [1, 2]), "iou", 0.5, True),
    "classes_equal_scores": (case([[100, 100, 110, 110], [0, 0, 10, 10]], [0.5, 0.5], [1, 0]), "iou", 0.5, False),
}


def dense_cluster_inputs():
    """The dense-cluster inputs used by the streaming tests: (label, array, metric, agnostic)."""
    out = []
    for agnostic in (False, True):
        for metric in ("iou", "ios"):
            n = 2600 if agnostic else 7800
            arr, _ = ref.drop_ambiguous(GENERATORS["dense_cluster"](n, seed=3), metric, 0.5, agnostic)
            out.append((f"dense_cluster-{metric}-{'agnostic' if agnostic else 'aware'}", arr, metric, agnostic))
    return out


def golden_inputs():
    """Every (label, array, metric, threshold, agnostic) the SAHI golden tests feed to all methods."""
    for c in matrix():
        arr, _ = build(*c)
        yield case_id(c), arr, c[2], c[4], c[3]
    for label, arr, metric, agnostic in dense_cluster_inputs():
        yield label, arr, metric, 0.5, agnostic
    for name, (arr, metric, threshold, agnostic) in SPECIAL.items():
        yield f"special-{name}", arr, metric, threshold, agnostic
