"""Golden tests at and around the match threshold, and on float rounding edge cases.

The main matrix drops pairs whose metric is within 1e-6 of the threshold. These tests
keep them on purpose: exact ties must match (equality matches), values a few ULPs
below must not, and the float32/float64 split must follow SAHI per backend.
"""

import numpy as np
import pytest

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
from benchmarks.harness.synthetic import uniform  # noqa: E402

import sahi_reference as ref  # noqa: E402
import versions  # noqa: E402
from test_greedy_nmm_sahi import _case, compare  # noqa: E402

K = 2**20  # coordinates up to 3 * 2^20 stay exact in float32


def members_of(result):
    g = result.groups
    return {int(k): g.indices[g.indptr[t] + 1 : g.indptr[t + 1]].tolist() for t, k in enumerate(result.keep)}


# ---------------------------------------------------------------- exact boundary


def _boundary_case(metric, where):
    d = {"below": -1, "exact": 0, "above": 1}[where]
    if metric == "iou":
        # IoU = K / L. L = 2K + 1 is just below 0.5, 2K is exactly 0.5, 2K - 1 is just above.
        boxes = [[0, 0, K, 1], [0, 0, 2 * K - d, 1]]
    else:
        # IoS = (K + d) / (2K + min(d, 0)): d = -1 just below 0.5, 0 exact, +1 just above.
        boxes = [[0, 0, 2 * K, 1], [K - d, 0, 3 * K, 1]]
    return _case(boxes, [0.9, 0.8])


@pytest.mark.parametrize("where", ["below", "exact", "above"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_threshold_boundary(metric, where, backend):
    arr = _boundary_case(metric, where)
    compare(arr, metric, 0.5, False, check_ambiguity=False)
    # guard against a vacuous case: the expected outcome is actually produced
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64), threshold=0.5, metric=metric, semantics=versions.sahi_semantics())
    assert members_of(r) == ({0: []} if where == "below" else {0: [1]}) | ({1: []} if where == "below" else {})


@pytest.mark.parametrize("threshold", [0.1, 0.3, 0.7, 0.9])
def test_exact_tie_at_non_dyadic_threshold(threshold, backend):
    # B lies inside A, so IoU is exactly threshold as a rational number.
    height = round(threshold * 10)
    arr = _case([[0, 0, 10, 10], [0, 0, 10, height]], [0.9, 0.8])
    compare(arr, "iou", threshold, False, check_ambiguity=False)
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64), threshold=threshold, metric="iou", semantics=versions.sahi_semantics())
    assert members_of(r) == {0: [1]}  # equality matches


def test_phase2_equality_on_grown_box(backend):
    # B grows the box to [0, 0, 20, 10]; C (a copy of A) then has IoU exactly 0.5 with it.
    arr = _case([[0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 10, 10]], [0.9, 0.8, 0.7])
    compare(arr, "iou", 0.5, False, check_ambiguity=False)
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64), threshold=0.5, metric="iou", semantics=versions.sahi_semantics())
    assert r.groups.merged.tolist() == [True, True, True]
    assert r.boxes.tolist() == [[0, 0, 20, 10]]


def test_phase2_member_dropped_just_below_grown_threshold(backend):
    # Same shape, but C is one unit narrower: IoU with the grown box falls below 0.5.
    arr = _case([[0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 9, 10]], [0.9, 0.8, 0.7])
    compare(arr, "iou", 0.5, False, check_ambiguity=False)
    rule = versions.sahi_semantics()
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64), threshold=0.5, metric="iou", semantics=rule)
    assert r.groups.merged.tolist() == [True, True, rule == "sahi"]  # SAHI 0.16.0 merges it: no re-check


# ------------------------------------------------------------ exact-tie stress


def _integer_boxes(n, canvas, seed, num_classes=3):
    """Small integer boxes with heavy score ties: many pairs sit exactly on a threshold."""
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, canvas, n)
    y1 = rng.integers(0, canvas, n)
    w = rng.integers(1, 26, n)
    h = rng.integers(1, 26, n)
    scores = rng.choice(np.linspace(0.3, 0.9, 7), n)
    cls = rng.integers(0, num_classes, n)
    return np.column_stack([x1, y1, x1 + w, y1 + h, scores, cls]).astype(np.float32)


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("threshold", [0.5, 0.25, 0.7, 0.3, 0.1])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_exact_ties_stress(metric, threshold, agnostic, size, backend, record_property):
    n, canvas = (1500, 80) if size == "small" else ((2600, 150) if agnostic else (7800, 200))
    arr = _integer_boxes(n, canvas, seed=5)
    # Integer coordinates: float32 and float64 decisions cannot differ, only exact ties exist.
    assert ref.ambiguous_pairs(arr, metric, threshold, agnostic, near=False).shape[0] == 0
    ties = ref.count_exact_ties(arr, metric, threshold, agnostic)
    record_property("exact_ties", ties)
    assert ties > 0, "dataset has no pair exactly on the threshold"
    compare(arr, metric, threshold, agnostic, record_property, check_ambiguity=False)


@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_threshold_nudged_up_is_detected(metric, backend):
    """Sensitivity check: with ties present, a threshold one float32 step higher must fail."""
    arr = _integer_boxes(1500, 80, seed=5)
    nudged = float(np.nextafter(np.float32(0.5), np.float32(1.0)))
    with pytest.raises(AssertionError):
        compare(arr, metric, 0.5, False, check_ambiguity=False, ours_threshold=nudged)


# ---------------------------------------------------- float rounding edge cases


def _large_boxes(n, seed):
    """Boxes up to 6000 px on a 20000 x 15000 image: areas exceed 2^24, so float32 rounds."""
    rng = np.random.default_rng(seed)
    size = np.exp(rng.uniform(np.log(200), np.log(6000), (n, 2)))
    xy = rng.uniform(0, 1, (n, 2)) * np.array([20000, 15000])
    boxes = np.round(np.concatenate([xy, xy + size], axis=1) * 64) / 64
    scores = rng.uniform(0.05, 0.99, n)
    cls = rng.integers(0, 3, n)
    return np.column_stack([boxes, scores, cls]).astype(np.float32)


@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_large_boxes_beyond_float32_exact_area(metric, agnostic, backend, record_property):
    arr = _large_boxes(1500, seed=3)
    areas = (arr[:, 2] - arr[:, 0]).astype(np.float64) * (arr[:, 3] - arr[:, 1])
    assert (areas > 2**24).any()
    arr, dropped = ref.drop_ambiguous(arr, metric, 0.5, agnostic)
    record_property("ambiguous_phase1_dropped", dropped)
    compare(arr, metric, 0.5, agnostic, record_property)


# Pairs found by random search where the float32 and float64 decisions differ.
SPLIT_PAIRS = [
    ([[0, 0, 4187, 5723], [1249, 842, 5436, 6565]], 0.427),
    ([[0, 0, 3433, 5893], [1239, 2252, 4672, 8145]], 0.246),
]


@pytest.mark.parametrize("boxes,threshold", SPLIT_PAIRS)
def test_float32_input_follows_sahi_numpy_float32_math(boxes, threshold, backend):
    """On float32 input SAHI's numpy backend decides in float32; FastPiPo does the same.

    SAHI's numba backend casts to float64 and decides differently on these pairs, so
    only the numpy backend is a valid reference for float32 input.
    """
    if backend != "numpy":
        pytest.skip("numba casts float32 input to float64")
    arr = _case(boxes, [0.9, 0.8])
    assert ref.ambiguous_pairs(arr, "iou", threshold, True, near=False).shape[0] == 1  # a real split
    assert compare(arr, "iou", threshold, True, check_ambiguity=False) in (True, False)
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], threshold=threshold, metric="iou", semantics=versions.sahi_semantics())
    assert members_of(r) == {0: [1]}  # float32 metric rounds up to the threshold


@pytest.mark.parametrize("boxes,threshold", SPLIT_PAIRS)
def test_float64_input_follows_sahi_numba_float64_math(boxes, threshold, backend):
    """float64 input decides in float64, like SAHI's numba backend.

    SAHI's numpy backend always stores its metric matrix as float32, even for float64
    input, so it is not a reference for float64 input. SAHI feeds float32 arrays anyway.
    """
    if backend != "numba":
        pytest.skip("numpy backend rounds the metric to float32")
    arr = _case(boxes, [0.9, 0.8]).astype(np.float64)
    expected = ref.sahi_groups(arr, "iou", threshold, True)
    assert expected == {0: [], 1: []}  # float64 decision: no match
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], threshold=threshold, metric="iou", semantics=versions.sahi_semantics())
    assert members_of(r) == expected


@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_float64_noisy_boxes_match_sahi_groups(metric, agnostic, backend):
    if backend != "numba":
        pytest.skip("numpy backend rounds the metric to float32")
    rng = np.random.default_rng(9)
    arr = uniform(1500, seed=21).astype(np.float64)
    arr[:, :4] += rng.normal(0.0, 0.01, (arr.shape[0], 4))  # break 1/64 quantization
    arr[:, :4] = np.maximum(arr[:, :4], 0)
    arr[:, 2] = np.maximum(arr[:, 2], arr[:, 0])
    arr[:, 3] = np.maximum(arr[:, 3], arr[:, 1])
    # keep only pairs whose float64 decision is unambiguous (float64 is the reference here)
    i, j = ref._same_bucket_pairs(arr, agnostic)
    m64 = ref._metric(arr[i, :4], arr[j, :4], metric, np.float64)
    bad = np.abs(m64 - 0.5) < ref.EPS
    drop = np.unique(np.where(arr[i[bad], 4] >= arr[j[bad], 4], j[bad], i[bad]))
    keep = np.ones(arr.shape[0], dtype=bool)
    keep[drop] = False
    arr = arr[keep]
    expected = ref.sahi_groups(arr, metric, 0.5, agnostic)
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64), threshold=0.5, metric=metric,
                       class_agnostic=agnostic, semantics=versions.sahi_semantics())
    assert r.boxes.dtype == np.float64
    assert members_of(r) == expected
