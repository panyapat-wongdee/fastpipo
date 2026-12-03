"""Golden-test helpers for the ensemble-boxes comparison (ensemble-boxes 1.0.11 is a test dependency only)."""

import numpy as np
import pytest


def import_reference():
    """Return the `ensemble_boxes` module, or skip the test when it is not installed."""
    return pytest.importorskip("ensemble_boxes", reason="ensemble-boxes 1.0.11 is not installed")


def assert_same(ref, got):
    """Every array of the two result tuples is equal bit for bit (NaN equal to NaN) and has the same dtype."""
    assert len(ref) == len(got)
    for index, (a, b) in enumerate(zip(ref, got)):
        a = np.asarray(a)
        b = np.asarray(b)
        assert a.dtype == b.dtype, f"array {index}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"array {index}: shape {a.shape} != {b.shape}"
        assert np.array_equal(a, b, equal_nan=True), f"array {index} differs"
