"""Golden tests on the clustered and mixed-scale sets (the grid's weak cases)."""

import numpy as np
import pytest

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
from benchmarks.harness.synthetic import clustered, mixed_scale  # noqa: E402

import sahi_reference as ref  # noqa: E402
from test_greedy_nmm_sahi import compare  # noqa: E402

GENERATORS = {"clustered": clustered, "mixed_scale": mixed_scale}
MAX_DROPPED_SHARE = 0.05


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("dataset", ["clustered", "mixed_scale"])
def test_matches_sahi(dataset, metric, agnostic, size, backend, record_property):
    threshold = 0.5
    # large: every class bucket has >= 2,000 boxes (SAHI sparse/streaming path for numpy)
    n = 1500 if size == "small" else (2600 if agnostic else 7800)
    arr = GENERATORS[dataset](n, seed=31)
    arr, dropped = ref.drop_ambiguous(arr, metric, threshold, agnostic)
    record_property("ambiguous_phase1_dropped", dropped)
    record_property("backend", backend)
    assert dropped < MAX_DROPPED_SHARE * n, "too many ambiguous pairs; adjust the dataset, not the harness"
    if size == "large":
        counts = [arr.shape[0]] if agnostic else np.unique(arr[:, 5], return_counts=True)[1].tolist()
        assert min(counts) >= 2000
    compare(arr, metric, threshold, agnostic, record_property)


@pytest.mark.parametrize("dataset", ["clustered", "mixed_scale"])
def test_grid_equals_brute_force(dataset):
    """The weak cases must still give exactly the brute-force result."""
    from fastpipo import _api

    arr = GENERATORS[dataset](4000, seed=5)
    args = (arr[:, :4], arr[:, 4], arr[:, 5].astype(np.int64))
    for metric in ("iou", "ios"):
        a = _api._greedy_nmm_impl(*args, threshold=0.5, metric=metric, pair_search="grid")
        b = _api._greedy_nmm_impl(*args, threshold=0.5, metric=metric, pair_search="brute_force")
        assert np.array_equal(a.keep, b.keep)
        assert np.array_equal(a.boxes, b.boxes)
        assert np.array_equal(a.groups.indices, b.groups.indices)
        assert np.array_equal(a.groups.merged, b.groups.merged)
