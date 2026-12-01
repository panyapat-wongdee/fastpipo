"""Greedy NMM vs SAHI on the shared v0.1 matrix (all five sets, including the dense cluster)."""

import pytest

pytest.importorskip("sahi")

import sahi_reference as ref  # noqa: E402
import sahi_methods as sm  # noqa: E402

METHOD = "greedy_nmm"


@pytest.mark.parametrize("c", sm.matrix(), ids=sm.case_id)
def test_matches_sahi(c, backend, record_property):
    arr, dropped = sm.build(*c)
    record_property("ambiguous_phase1_dropped", dropped)
    sm.compare(METHOD, arr, c[2], c[4], c[3], record_property)


@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_dense_cluster_streaming(metric, agnostic, backend):
    """Mean degree above 150: SAHI numpy takes its streaming path for greedy NMM."""
    n = 2600 if agnostic else 7800
    arr = sm.GENERATORS["dense_cluster"](n, seed=3)
    arr, dropped = ref.drop_ambiguous(arr, metric, 0.5, agnostic)
    assert dropped < sm.MAX_DROPPED_SHARE * n
    sm.compare(METHOD, arr, metric, 0.5, agnostic)


@pytest.mark.parametrize("name", sorted(sm.SPECIAL))
def test_special_cases_match_sahi(name, backend):
    arr, metric, threshold, agnostic = sm.SPECIAL[name]
    sm.compare(METHOD, arr, metric, threshold, agnostic, check_ambiguity=False)
