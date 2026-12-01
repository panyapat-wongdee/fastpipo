"""Every SAHI code path of every method must be exercised by the golden inputs (Requirement 8.2).

The paths come from SAHI's own predicates (``bench_common.sahi_path``). The test enumerates the
inputs of the golden tests without running any comparison. If a path is missing, add a dataset size
or the ``dense_cluster`` set until it is reached.
"""

import pytest

pytest.importorskip("sahi")
pytest.importorskip("numba")

import sahi_methods as sm  # noqa: E402
import sahi_reference  # noqa: E402,F401  (puts benchmarks/python on sys.path)
import bench_common as bc  # noqa: E402


@pytest.fixture(scope="module")
def reached():
    seen = {(m, b): set() for m in bc.METHODS for b in bc.EXPECTED_PATHS}
    for _, arr, metric, threshold, agnostic in sm.golden_inputs():
        for method in bc.METHODS:
            for backend in bc.EXPECTED_PATHS:
                seen[(method, backend)] |= bc.case_paths(method, backend, arr, metric, threshold, agnostic)
    return seen


@pytest.mark.parametrize("backend", sorted(bc.EXPECTED_PATHS))
@pytest.mark.parametrize("method", bc.METHODS)
def test_every_path_is_exercised(method, backend, reached):
    missing = bc.EXPECTED_PATHS[backend] - reached[(method, backend)]
    assert not missing, f"{method} on {backend}: paths never reached: {sorted(missing)}"
