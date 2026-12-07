"""v0.10 API conventions: result layout, names, defaults, validation (see .kiro/specs/v0.10-consistent-api)."""

import dataclasses

import numpy as np
import pytest

import fastpipo as fpp


def test_results_compare_by_identity():
    r = fpp.greedy_nmm([[0, 0, 1, 1]], [0.9])
    assert r == r and r != fpp.greedy_nmm([[0, 0, 1, 1]], [0.9])
    assert len({r, r.groups}) == 2
    cm = fpp.CropMasks.from_dense(np.ones((1, 2, 2), bool))
    assert cm == cm and hash(cm) == hash(cm)


def test_classify_order_is_private():
    r = fpp.classify(np.array([0.1, 0.7, 0.2]), activation="none", top_k=2)
    assert "_order" not in repr(r)
    assert [f.name for f in dataclasses.fields(r) if f.init] == ["probs", "indices", "scores"]
    assert r.above(0.15).indices.tolist() == [1, 2]


def test_greedy_nmm_result_alias_is_gone():
    assert not hasattr(fpp, "GreedyNmmResult") and "GreedyNmmResult" not in fpp.__all__
