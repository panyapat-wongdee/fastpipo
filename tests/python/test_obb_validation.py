"""Errors for oriented boxes."""

import numpy as np
import pytest

import fastpipo as fpp

OBB = np.array([[[0, 0], [10, 0], [10, 5], [0, 5]], [[1, 0], [11, 0], [11, 5], [1, 5]]], dtype=np.float32)
S = np.array([0.9, 0.8], dtype=np.float32)


@pytest.mark.parametrize("fn", [fpp.nms, fpp.greedy_nmm])
def test_sahi_semantics_on_obb_raises(fn):
    with pytest.raises(ValueError) as e:
        fn(OBB, S, semantics="sahi")
    assert "semantics='supervision'" in str(e.value) and "axis-aligned envelopes" in str(e.value)


def test_nmm_on_obb_raises():
    with pytest.raises(ValueError, match="transitive"):
        fpp.nmm(OBB, S)


def test_xyxy_argument_validation():
    hbb = np.array([[0, 0, 10, 5], [1, 0, 11, 5]], dtype=np.float32)
    with pytest.raises(ValueError, match="oriented"):
        fpp.greedy_nmm(hbb, S, weight_boxes=hbb)
    with pytest.raises(ValueError, match="weight_boxes"):
        fpp.greedy_nmm(OBB, S, weight_boxes=np.zeros((3, 4)), semantics="supervision")
    with pytest.raises(ValueError, match="weight_boxes"):
        fpp.greedy_nmm(OBB, S, weight_boxes=np.zeros((2, 3)))
    bad = np.array([[0, 0, np.nan, 5], [1, 0, 11, 5]])
    with pytest.raises(ValueError, match="weight_boxes"):
        fpp.greedy_nmm(OBB, S, weight_boxes=bad)


@pytest.mark.parametrize("shape", [(2, 5), (2, 8), (2, 3, 2), (2, 4, 3), (4,), (2, 4, 2, 1)])
def test_shape_error_lists_both_shapes(shape):
    with pytest.raises(ValueError) as e:
        fpp.nms(np.zeros(shape, dtype=np.float32), S).keep
    assert "(N, 4)" in str(e.value) and "(N, 4, 2)" in str(e.value)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_corners_raise(bad):
    obb = OBB.copy()
    obb[0, 0, 0] = bad
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.greedy_nmm(obb, S)


def test_threshold_range_for_obb():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fpp.nms(OBB, S, threshold=1.5).keep


def test_integer_corners_are_converted_to_float32(caplog):
    ints = OBB.astype(np.int32)
    r = fpp.nms(ints, S)
    assert r.boxes.dtype == np.float32


@pytest.mark.parametrize("semantics", [None, "sahi", "supervision"])
@pytest.mark.parametrize("shape", [(2, 4, 3), (2, 3, 2), (2, 4, 2, 1)])
def test_malformed_shape_reports_the_shape_first(shape, semantics):
    with pytest.raises(ValueError, match=r"must have shape \(N, 4\) or \(N, 4, 2\)"):
        fpp.nms(np.zeros(shape, dtype=np.float32), S, semantics=semantics).keep


def test_malformed_shape_in_merge_tiles_reports_the_shape_first():
    with pytest.raises(ValueError, match=r"must have shape \(N, 4\) or \(N, 4, 2\)"):
        fpp.merge_tiles(np.zeros((2, 4, 3), np.float32), S, None, tile_counts=[2], tiles=[[0, 0]], semantics="sahi")
