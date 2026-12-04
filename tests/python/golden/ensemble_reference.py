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
    flat = boxes.reshape(len(boxes), -1)
    order = np.lexsort((labels,) + tuple(flat[:, k] for k in reversed(range(flat.shape[1]))) + (-scores,))
    return boxes[order], scores[order], labels[order]


def assert_same_modulo_ties(ref, got):
    """`assert_same`, except that a result with tied scores is compared after a canonical row order."""
    scores = np.asarray(ref[1])
    finite = scores[~np.isnan(scores)]
    if np.isnan(scores).any() or len(np.unique(finite)) == len(finite):
        assert_same(ref, got)
    else:
        assert_same(canonical(ref), canonical(got))


def run_recorded(function, *args, **kwargs):
    """Call `function` and return `(result, warnings)`, each warning as `(category name, message)`, in order."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    return result, [(w.category.__name__, str(w.message)) for w in caught]


def assert_same_run(ref, got, *, ties=True, canonical_rows=False):
    """`ref` and `got` are `run_recorded` results: same arrays (bit for bit, dtypes included) and same warnings.

    `canonical_rows` compares rows in a canonical order, for results with tied or NaN scores (the references sort
    those unstably)."""
    (ref_result, ref_warnings), (got_result, got_warnings) = ref, got
    assert got_warnings == ref_warnings
    if canonical_rows:
        assert_same(canonical(ref_result), canonical(got_result))
    elif ties:
        assert_same_modulo_ties(ref_result, got_result)
    else:
        assert_same(ref_result, got_result)
