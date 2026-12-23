"""Golden tests: FastPiPo greedy NMM vs the installed SAHI (numpy and numba backends)."""

import numpy as np
import pytest

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
from benchmarks.harness.synthetic import seam, uniform  # noqa: E402

import sahi_reference as ref  # noqa: E402
import versions  # noqa: E402

GENERATORS = {"uniform": uniform, "seam": seam}


def compare(arr, metric, threshold, agnostic, record_property=None, check_ambiguity=True, ours_threshold=None):
    """Assert FastPiPo equals SAHI on `arr` (an (N, 6) float32 array)."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    groups = ref.sahi_groups(arr, metric, threshold, agnostic)
    ref_boxes, ref_scores, ref_classes = ref.sahi_merged(arr, metric, threshold, agnostic)
    flagged = set()  # phase 2 is exact: no keeper is excluded

    r = fpp.greedy_nmm(
        arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64),
        threshold=threshold if ours_threshold is None else ours_threshold,
        metric=metric, class_agnostic=agnostic, semantics=versions.sahi_semantics(),
    )

    # keepers and their order: exact
    assert r.keep.tolist() == list(groups.keys())
    # members per keeper: exact ordered lists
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


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("threshold", [0.5, 0.3])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_matches_sahi(dataset, metric, agnostic, threshold, size, backend, record_property):
    # large: every class bucket has >= 2,000 boxes, so SAHI numpy takes its sparse/streaming path
    n = 1500 if size == "small" else (2600 if agnostic else 7800)
    arr = GENERATORS[dataset](n, seed=11)
    arr, dropped = ref.drop_ambiguous(arr, metric, threshold, agnostic)
    record_property("ambiguous_phase1_dropped", dropped)
    record_property("backend", backend)
    if size == "large":
        counts = [arr.shape[0]] if agnostic else np.unique(arr[:, 5], return_counts=True)[1].tolist()
        assert min(counts) >= 2000
    else:
        assert arr.shape[0] < 2000
    compare(arr, metric, threshold, agnostic, record_property)


def _case(boxes, scores, classes=None):
    boxes = np.asarray(boxes, dtype=np.float32)
    n = len(boxes)
    cls = np.zeros(n) if classes is None else np.asarray(classes)
    return np.column_stack([boxes, np.asarray(scores, dtype=np.float32), cls]).astype(np.float32)


SPECIAL = {
    "abc": (_case([[0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 8, 10]], [0.9, 0.8, 0.7]), "iou", 0.5, False),
    "equal_scores": (
        _case([[30, 0, 40, 10], [0, 20, 10, 30], [0, 0, 10, 10], [0, 0, 5, 5], [2, 0, 12, 10]], [0.5] * 5),
        "iou", 0.5, False,
    ),
    "exact_duplicates": (_case([[0, 0, 10, 10]] * 4, [0.5] * 4), "iou", 0.5, False),
    "zero_area": (
        _case([[0, 0, 100, 100], [50, 50, 50, 50], [10, 10, 10, 20], [0, 0, 60, 60]], [0.9, 0.8, 0.7, 0.6]),
        "ios", 0.5, False,
    ),
    "threshold_one": (_case([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 9]], [0.9, 0.8, 0.7]), "iou", 1.0, False),
    "threshold_zero": (
        _case([[0, 0, 10, 10], [100, 100, 110, 110], [200, 0, 210, 10], [0, 0, 1, 1]],
              [0.9, 0.8, 0.7, 0.6], [0, 0, 0, 1]),
        "iou", 0.0, False,
    ),
    "threshold_zero_agnostic": (
        _case([[0, 0, 10, 10], [100, 100, 110, 110], [200, 0, 210, 10], [0, 0, 1, 1]],
              [0.9, 0.8, 0.7, 0.6], [0, 0, 0, 1]),
        "ios", 0.0, True,
    ),
    "class_tie": (_case([[0, 0, 10, 10], [1, 0, 11, 10]], [0.5, 0.5], [1, 2]), "iou", 0.5, True),
    "class_agnostic_scores": (_case([[0, 0, 10, 10], [1, 0, 11, 10]], [0.9, 0.5], [1, 2]), "iou", 0.5, True),
}


@pytest.mark.parametrize("name", sorted(SPECIAL))
def test_special_cases_match_sahi(name, backend):
    arr, metric, threshold, agnostic = SPECIAL[name]
    compare(arr, metric, threshold, agnostic, check_ambiguity=False)
