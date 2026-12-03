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


def canonical(result):
    """Rows ordered by label, box and score. The references order equal scores with an unstable sort, so
    results whose scores tie are compared as sets of rows (documented difference: FastPiPo's tie rule)."""
    boxes, scores, labels = (np.asarray(x) for x in result)
    if len(scores) == 0:
        return boxes, scores, labels
    order = np.lexsort((labels, boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], -scores))
    return boxes[order], scores[order], labels[order]


def assert_same_modulo_ties(ref, got):
    """`assert_same`, except that a result with tied scores is compared after a canonical row order."""
    scores = np.asarray(ref[1])
    finite = scores[~np.isnan(scores)]
    if np.isnan(scores).any() or len(np.unique(finite)) == len(finite):
        assert_same(ref, got)
    else:
        assert_same(canonical(ref), canonical(got))
