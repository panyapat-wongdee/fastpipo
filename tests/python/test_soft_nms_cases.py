import numpy as np
import pytest
from hypothesis import given, strategies as st

import fastpipo as fpp

SEMANTICS = ["supervision", "ensemble_boxes"]


def _boxes_strategy(max_n=25):
    coord = st.integers(0, 40)
    box = st.tuples(coord, coord, st.integers(1, 15), st.integers(1, 15)).map(
        lambda t: [t[0], t[1], t[0] + t[2], t[1] + t[3]]
    )
    return st.lists(box, min_size=1, max_size=max_n)


def test_soft_nms_two_identical_boxes():
    boxes = np.array([[0, 0, 4, 4], [0, 0, 4, 4]], dtype=np.float64)
    result = fpp.soft_nms(boxes, np.array([0.9, 0.8]), sigma=0.5)
    assert np.round(result.scores, 8).tolist() == [0.9, 0.10826823]
    assert result.keep.tolist() == [0, 1]
    assert result.keep.dtype == np.int64


@pytest.mark.parametrize("semantics", SEMANTICS)
@given(data=_boxes_strategy(), seed=st.integers(0, 10_000))
def test_soft_nms_never_raises_score(semantics, data, seed):
    boxes = np.array(data, dtype=np.float64)
    scores = np.random.default_rng(seed).random(len(boxes)) * 0.9 + 0.05
    result = fpp.soft_nms(boxes, scores, semantics=semantics)
    assert np.all(result.scores <= scores)


@pytest.mark.parametrize("semantics", SEMANTICS)
@given(data=_boxes_strategy(), seed=st.integers(0, 10_000))
def test_soft_nms_input_order_independent(semantics, data, seed):
    boxes = np.array(data, dtype=np.float64)
    n = len(boxes)
    rng = np.random.default_rng(seed)
    scores = (rng.permutation(n) + 1) / (n + 1)  # distinct
    perm = rng.permutation(n)
    a = fpp.soft_nms(boxes, scores, semantics=semantics, score_threshold=0.01)
    b = fpp.soft_nms(boxes[perm], scores[perm], semantics=semantics, score_threshold=0.01)
    # scores of the permuted input are the permuted scores
    assert np.array_equal(a.scores[perm], b.scores)
    # same kept set, mapped back to the original indices
    assert sorted(a.keep.tolist()) == sorted(perm[b.keep].tolist())


def test_soft_nms_validation():
    boxes = np.array([[0, 0, 4, 4], [0, 0, 4, 4]], dtype=np.float64)
    scores = np.array([0.9, 0.8])
    with pytest.raises(ValueError, match="sigma"):
        fpp.soft_nms(boxes, scores, sigma=0)
    with pytest.raises(ValueError, match="sigma"):
        fpp.soft_nms(boxes, scores, sigma=float("nan"))
    with pytest.raises(ValueError, match="sigma"):
        fpp.soft_nms(boxes, scores, sigma=float("nan"), semantics="ensemble_boxes")
    assert fpp.soft_nms(boxes, scores, sigma=np.inf).scores.tolist() == [0.9, 0.8]
    assert fpp.soft_nms(boxes, scores, sigma=np.inf, semantics="ensemble_boxes").scores.tolist() == [0.9, 0.8]
    with pytest.raises(ValueError, match="gaussian"):
        fpp.soft_nms(boxes, scores, method="linear")
    with pytest.raises(ValueError, match="ios"):
        fpp.soft_nms(boxes, scores, metric="ios", semantics="ensemble_boxes")
    with pytest.raises(ValueError, match="method"):
        fpp.soft_nms(boxes, scores, method="cubic")
    with pytest.raises(ValueError, match="semantics"):
        fpp.soft_nms(boxes, scores, semantics="sahi")
    with pytest.raises(ValueError, match="score_threshold"):
        fpp.soft_nms(boxes, scores, score_threshold=float("nan"))
    with pytest.raises(ValueError, match="iou_threshold"):
        fpp.soft_nms(boxes, scores, iou_threshold=float("nan"), method="linear", semantics="ensemble_boxes")
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.soft_nms(np.array([[0, 0, np.nan, 4]]), np.array([0.9]))
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.soft_nms(boxes, np.array([0.9, np.inf]))
    with pytest.raises(ValueError, match="ensemble-boxes has no oriented soft-NMS"):
        fpp.soft_nms(np.zeros((2, 4, 2)), scores, semantics="ensemble_boxes")
    for semantics in SEMANTICS:
        empty = fpp.soft_nms(np.zeros((0, 4)), np.zeros(0), semantics=semantics)
        assert empty.scores.shape == (0,) and empty.keep.shape == (0,)
        assert empty.keep.dtype == np.int64


def test_soft_nms_ensemble_linear_and_threshold():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float64)
    scores = np.array([0.9, 0.8, 0.7])
    result = fpp.soft_nms(
        boxes, scores, method="linear", iou_threshold=0.3, score_threshold=0.001, semantics="ensemble_boxes"
    )
    # IoU 1 gives weight 0: the duplicate drops out; the layout order is kept
    assert result.keep.tolist() == [0, 2]
    assert result.scores.tolist() == [0.9, 0.0, 0.7]


def test_soft_nms_classes_do_not_interact():
    boxes = np.array([[0, 0, 4, 4], [0, 0, 4, 4]], dtype=np.float64)
    scores = np.array([0.9, 0.8])
    for semantics in SEMANTICS:
        separate = fpp.soft_nms(boxes, scores, class_ids=[0, 1], semantics=semantics)
        assert separate.scores.tolist() == [0.9, 0.8]
        merged = fpp.soft_nms(boxes, scores, class_ids=[0, 1], class_agnostic=True, semantics=semantics)
        assert merged.scores[1] < 0.8
