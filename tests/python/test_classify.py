import logging

import numpy as np
import pytest

import fastpipo as fpp


def test_softmax_rows_sum_to_one():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], np.float32)
    r = fpp.classify(x, activation="softmax", top_k=3)
    assert np.all(np.abs(r.probs.sum(1) - 1) < 1e-6)
    assert r.indices[0].tolist() == [2, 1, 0]
    assert r.indices[1].tolist() == [0, 1, 2]
    assert r.probs.dtype == np.float32


def test_sigmoid_and_none():
    r = fpp.classify(np.array([0.0], np.float32), activation="sigmoid", top_k=1)
    assert r.probs[0] == np.float32(0.5)
    x = np.array([[3.0, -1.0]], np.float64)
    r = fpp.classify(x, activation="none", top_k=2)
    assert np.array_equal(r.probs, x)
    assert r.probs.dtype == np.float64


def test_top_k_clamps_to_k():
    r = fpp.classify(np.zeros((2, 3), np.float32), activation="softmax", top_k=10)
    assert r.indices.shape == (2, 3)
    assert r.scores.shape == (2, 3)


def test_one_dimensional_input():
    r = fpp.classify(np.array([0.1, 0.9, 0.5], np.float32), activation="none", top_k=2)
    assert r.indices.shape == (2,)
    assert r.indices.tolist() == [1, 2]
    m = r.above(0.4)
    assert m.indptr.shape == (2,)
    assert m.indices.tolist() == [1, 2]


def test_above_is_inclusive():
    x = np.array([[0.5, 0.2, 0.5]], np.float32)
    m = fpp.classify(x, activation="none").above(0.5)
    assert m.indptr.tolist() == [0, 2]
    assert m.indices.tolist() == [0, 2]
    assert m.scores.tolist() == [0.5, 0.5]


def test_above_multiple_rows_csr():
    x = np.array([[0.9, 0.1], [0.1, 0.2], [0.3, 0.8]], np.float32)
    m = fpp.classify(x, activation="none").above(0.5)
    assert m.indptr.tolist() == [0, 1, 1, 2]
    assert m.indices.tolist() == [0, 1]


def test_validation():
    x = np.zeros((1, 3), np.float32)
    with pytest.raises(TypeError):
        fpp.classify(x)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        fpp.classify(x, activation="relu")
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError):
            fpp.classify(np.array([[bad, 0.0]], np.float32), activation="none")
    with pytest.raises(ValueError):
        fpp.classify(np.zeros((1, 0), np.float32), activation="none")
    with pytest.raises(ValueError):
        fpp.classify(x, activation="none", top_k=0)
    with pytest.raises(ValueError):
        fpp.classify(np.zeros((1, 2, 3), np.float32), activation="none")
    r = fpp.classify(x, activation="none")
    for t in (np.nan, np.inf):
        with pytest.raises(ValueError):
            r.above(t)


def test_int_logits_are_converted(caplog):
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        r = fpp.classify(np.array([[1, 2]], np.int64), activation="none")
    assert r.probs.dtype == np.float32
    assert any("logits" in m for m in caplog.messages)


@pytest.mark.parametrize("activation", ["softmax", "sigmoid", "none"])
def test_memory_layout_does_not_change_the_bits(activation):
    x = np.random.default_rng(0).normal(size=(50, 1000)).astype(np.float32)
    want = fpp.classify(x, activation=activation).probs
    for same_values in (np.asfortranarray(x), x[:, ::-1].copy()[:, ::-1]):
        assert np.array_equal(fpp.classify(same_values, activation=activation).probs, want)


def test_a_scalar_is_not_a_row_of_classes():
    with pytest.raises(ValueError, match="logits must have shape"):
        fpp.classify(np.float32(1.0), activation="none")
