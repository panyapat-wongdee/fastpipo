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
        fpp.soft_nms(boxes, scores, decay="linear")
    with pytest.raises(ValueError, match="ios"):
        fpp.soft_nms(boxes, scores, metric="ios", semantics="ensemble_boxes")
    with pytest.raises(ValueError, match="decay"):
        fpp.soft_nms(boxes, scores, decay="cubic")
    with pytest.raises(ValueError, match="semantics"):
        fpp.soft_nms(boxes, scores, semantics="sahi")
    with pytest.raises(ValueError, match="score_threshold"):
        fpp.soft_nms(boxes, scores, score_threshold=float("nan"))
    with pytest.raises(ValueError, match="threshold"):
        fpp.soft_nms(boxes, scores, threshold=float("nan"), decay="linear", semantics="ensemble_boxes")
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
        boxes, scores, decay="linear", threshold=0.3, score_threshold=0.001, semantics="ensemble_boxes"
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


# ---- the supervision 0.33 rule (re-selection) and the 0.32 rule behind semantics="supervision_0_32" ----


def _reference_033(boxes, scores, classes, sigma, metric="iou"):
    """`_soft_nms_decay_from_iou_matrix` of supervision 0.33 written out in NumPy on `fpp.box_iou` (float32 matrix)."""
    boxes, scores = np.asarray(boxes), np.asarray(scores)
    n = len(boxes)
    dtype = np.result_type(boxes.dtype, scores.dtype, np.float64 if classes is None else np.asarray(classes).dtype)
    order = np.lexsort((boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], -scores))  # FastPiPo's tie rule
    ious = fpp.box_iou(boxes[order], boxes[order], metric=metric)
    cats = np.zeros(n, np.int64) if classes is None else np.asarray(classes)[order]
    decayed = scores[order].astype(dtype)
    work = decayed.copy()
    remaining = np.ones(n, bool)
    for _ in range(n - 1):
        m = int(np.argmax(work))
        remaining[m] = False
        work[m] = -np.inf
        mask = remaining & (cats == cats[m]) & (ious[m] > 0)
        if mask.any():
            updated = decayed[mask] * np.exp(-(ious[m, mask] ** 2) / sigma)
            decayed[mask] = updated
            work[mask] = updated
    out = np.empty(n, dtype)
    out[order] = decayed
    return out


@pytest.mark.parametrize("box_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("seed", range(4))
def test_reselect_matches_the_numpy_loop(box_dtype, metric, seed):
    rng = np.random.default_rng(seed)
    n = 120
    xy = rng.integers(0, 60, (n, 2))
    wh = rng.integers(8, 40, (n, 2))
    boxes = np.concatenate([xy, xy + wh], 1).astype(box_dtype)
    scores = (rng.integers(1, 21, n) / 20).astype(box_dtype)  # many equal scores
    classes = rng.integers(0, 3, n)
    for cls in (None, classes):
        got = fpp.soft_nms(boxes, scores, cls, metric=metric, sigma=0.3).scores
        want = _reference_033(boxes, scores, cls, 0.3, metric)
        assert got.dtype == want.dtype and np.array_equal(got, want)


def _factor(overlap, sigma=0.5):
    """`exp(-(overlap ** 2) / sigma)` on a float32 array, as supervision computes it (a float32 scalar would follow
    NumPy 1.26's value-based promotion and widen to float64)."""
    return float(np.exp(-(np.array([overlap], np.float32) ** 2) / sigma)[0])


def test_reselect_tie_after_decay():
    # b and c are the same box; a decays both to the same score, then b (the lower index) is selected and decays c
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 5], [0, 0, 10, 5]], np.float64)
    r = fpp.soft_nms(boxes, np.array([0.9, 0.5, 0.5]), sigma=0.5)
    tied = 0.5 * _factor(0.5)
    assert r.scores[1] == tied
    assert r.scores[2] == tied * _factor(1.0)


def test_reselect_changes_the_order_of_decay():
    # a decays b below c; the 0.33 rule then lets c decay b, the 0.32 rule (initial order a, b, c) lets b decay c
    boxes = np.array([[0, 0, 8, 8], [0, 0, 8, 4], [0, 3, 8, 5]], np.float64)
    scores = np.array([0.9, 0.8, 0.79])
    new = fpp.soft_nms(boxes, scores, sigma=0.5).scores
    old = fpp.soft_nms(boxes, scores, sigma=0.5, semantics="supervision_0_32").scores
    assert new.tolist() == _reference_033(boxes, scores, None, 0.5).tolist()
    assert not np.array_equal(new, old)
    assert new[0] == old[0] == 0.9


def test_reselect_small_inputs():
    assert fpp.soft_nms(np.zeros((0, 4)), np.zeros(0)).scores.dtype == np.float64
    one = fpp.soft_nms(np.array([[0, 0, 4, 4]], np.float32), np.array([0.5], np.float32))
    assert one.scores.tolist() == [0.5] and one.scores.dtype == np.float64
    boxes = np.array([[0, 0, 4, 4], [0, 0, 4, 4]], np.float64)
    r = fpp.soft_nms(boxes, np.array([0.5, 0.5]), sigma=0.5)
    exact = _factor(1.0)
    assert r.scores.tolist() == [0.5, 0.5 * exact]
    kept = fpp.soft_nms(boxes, np.array([0.5, 0.5]), sigma=0.5, score_threshold=0.5 * exact)
    assert kept.keep.tolist() == [0]  # equal to the threshold is dropped (decayed > score_threshold keeps)


def test_the_old_rule_is_still_there():
    from fastpipo import _types

    assert "supervision_0_32" in _types.SoftSemantics.__args__
    boxes = np.array([[0, 0, 8, 8], [0, 0, 8, 4], [0, 3, 8, 5]], np.float64)
    r = fpp.soft_nms(boxes, np.array([0.9, 0.8, 0.79]), sigma=0.5, semantics="supervision_0_32")
    sums = fpp.box_iou(boxes, boxes)  # float32
    expected_c = 0.79 * np.exp(-(np.float32(sums[0, 2]) ** 2 + np.float32(sums[1, 2]) ** 2) / 0.5)
    assert r.scores[2] == pytest.approx(expected_c, rel=1e-6)
    with pytest.raises(ValueError, match="ensemble"):
        fpp.soft_nms(boxes, np.array([0.9, 0.8, 0.79]), semantics="supervision_0_31")
