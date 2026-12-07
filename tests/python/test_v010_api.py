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


def _three_boxes():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    return b, np.array([0.9, 0.8, 0.7], np.float32)


def _result(fn, *a, **kw):
    return getattr(fpp, "nms_result", fpp.nms)(*a, **kw) if fn is fpp.nms else fn(*a, **kw)


@pytest.mark.parametrize("fn", [fpp.nms, fpp.greedy_nmm, fpp.nmm])
@pytest.mark.parametrize("semantics", ["sahi", "supervision"])
def test_keeper_is_first_member(fn, semantics):
    if fn is fpp.nmm and semantics == "supervision":
        pytest.skip("no supervision nmm")
    r = _result(fn, *_three_boxes(), semantics=semantics)
    first = r.groups.indptr[:-1]
    assert np.array_equal(r.groups.indices[first], r.keep)
    assert r.groups.merged[first].all()


def test_nms_suppressed_members_not_merged():
    r = _result(fpp.nms, *_three_boxes())
    assert r.groups.indptr.tolist() == [0, 2, 3] and r.groups.merged.tolist() == [True, False, True]


def test_keeper_first_oriented_masks_and_tiles():
    b, s = _three_boxes()
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    r = fpp.greedy_nmm(corners, s)
    assert np.array_equal(r.groups.indices[r.groups.indptr[:-1]], r.keep)
    assert r.groups.indptr.tolist() == [0, 2, 3]
    m = np.zeros((3, 64, 64), bool)
    m[0, :10, :10] = m[1, 1:11, 1:11] = m[2, 50:60, 50:60] = True
    for fn in (_result_fn("nms"), fpp.greedy_nmm):
        r = fn(b, s, masks=m)
        assert np.array_equal(r.groups.indices[r.groups.indptr[:-1]], r.keep)
        assert r.groups.merged[r.groups.indptr[:-1]].all()
    r = fpp.merge_tiles(b, s, None, [3], np.zeros((1, 2)), method="greedy_nmm")
    assert np.array_equal(r.groups.indices[r.groups.indptr[:-1]], r.keep)


def _result_fn(name):
    return getattr(fpp, "nms_result", getattr(fpp, name))


def test_class_ids_none_without_input():
    assert fpp.greedy_nmm(*_three_boxes()).class_ids is None
    assert fpp.greedy_nmm(*_three_boxes(), class_ids=[0, 0, 1]).class_ids.dtype == np.int64


@pytest.mark.parametrize("fn", ["nms", "greedy_nmm", "nmm"])
def test_empty_input_layout(fn):
    r = _result_fn(fn)([], [])
    assert r.groups.indptr.tolist() == [0] and r.keep.size == 0 and r.class_ids is None
    r = _result_fn(fn)(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    assert r.groups.indptr.tolist() == [0] and r.class_ids.shape == (0,)
