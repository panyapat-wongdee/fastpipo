"""Golden tests: FastPiPo transitive NMM vs the installed SAHI (numpy and numba backends)."""

import numpy as np
import pytest

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
import sahi_methods as sm  # noqa: E402
import versions  # noqa: E402

METHOD = "nmm"
CASES = sm.matrix()


@pytest.mark.parametrize("c", CASES, ids=sm.case_id)
def test_matches_sahi(c, backend, record_property):
    arr, dropped = sm.build(*c)
    record_property("ambiguous_phase1_dropped", dropped)
    record_property("backend", backend)
    sm.compare(METHOD, arr, c[2], c[4], c[3], record_property)


@pytest.mark.parametrize("name", sorted(sm.SPECIAL))
def test_special_cases_match_sahi(name, backend):
    arr, metric, threshold, agnostic = sm.SPECIAL[name]
    sm.compare(METHOD, arr, metric, threshold, agnostic, check_ambiguity=False)


@pytest.mark.parametrize("where", ["below", "exact", "above"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_threshold_boundary(metric, where, backend):
    arr = sm.boundary_case(metric, where)
    sm.compare(METHOD, arr, metric, 0.5, False, check_ambiguity=False)
    r = fpp.nmm(arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64), threshold=0.5, metric=metric, semantics=versions.sahi_semantics())
    assert sm.members_of(r) == ({0: [], 1: []} if where == "below" else {0: [1]})  # equality matches


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("threshold", [0.5, 0.25, 0.7, 0.3, 0.1])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_exact_ties_stress(metric, threshold, agnostic, size, backend, record_property):
    n, canvas = (1500, 80) if size == "small" else ((2600, 150) if agnostic else (7800, 200))
    arr = sm.integer_boxes(n, canvas, seed=5)
    import sahi_reference as ref

    assert ref.ambiguous_pairs(arr, metric, threshold, agnostic, near=False).shape[0] == 0
    ties = ref.count_exact_ties(arr, metric, threshold, agnostic)
    record_property("exact_ties", ties)
    assert ties > 0
    sm.compare(METHOD, arr, metric, threshold, agnostic, record_property, check_ambiguity=False)


@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_dense_cluster_streaming(metric, agnostic, backend):
    """Mean degree above 150: SAHI numpy takes its streaming path."""
    import sahi_reference as ref

    n = 2600 if agnostic else 7800
    arr = sm.GENERATORS["dense_cluster"](n, seed=3)
    arr, dropped = ref.drop_ambiguous(arr, metric, 0.5, agnostic)
    assert dropped < sm.MAX_DROPPED_SHARE * n
    sm.compare(METHOD, arr, metric, 0.5, agnostic)


def test_tie_rule_equal_scores(backend):
    """From SAHI 0.16.0 on the box that sorts first claims; before, neither of the two did."""
    arr = sm.case([[0, 0, 10, 10], [3, 0, 13, 10]], [0.9, 0.9])
    sm.compare(METHOD, arr, "iou", 0.5, False, check_ambiguity=False)
    r = fpp.nmm(arr[:, :4], arr[:, 4], threshold=0.5, metric="iou", semantics=versions.sahi_semantics())
    assert r.keep.tolist() == ([0] if versions.sahi_semantics() == "sahi" else [0, 1])


def test_postprocess_class_matches_sahi(backend):
    from sahi.postprocess.combine import NMMPostprocess

    arr, _ = sm.build("seam", "small", "ios", False, 0.5)
    preds = sm.ref.to_object_predictions(arr)
    for agnostic in (False, True):
        expected = NMMPostprocess(match_threshold=0.5, match_metric="IOS", class_agnostic=agnostic)(list(preds))
        r = fpp.nmm(arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64), threshold=0.5, metric="ios", class_agnostic=agnostic,
                    semantics=versions.sahi_semantics())
        assert len(expected) == len(r.keep)
