import numpy as np
import pytest
from hypothesis import given, strategies as st

import fastpipo as fpp


def test_wbf_sv_docstring_examples():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
    result = fpp.weighted_boxes_fusion(boxes, np.array([0.9, 0.8]), np.array([0, 0]), threshold=0.5)
    assert np.round(result.scores, 8).tolist() == [0.85]
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0], [1.0, 1.0, 11.0, 11.0]])
    scores = np.array([0.9, 0.9, 0.8])
    classes = np.array([0, 0, 0])
    assert np.round(fpp.weighted_boxes_fusion(boxes, scores, classes).scores, 8).tolist() == [0.9, 0.85]
    with_models = fpp.weighted_boxes_fusion(boxes, scores, classes, num_models=2)
    assert np.round(with_models.scores, 8).tolist() == [0.85, 0.45]


def test_wbf_sv_all_duplicates():
    boxes = np.tile(np.array([[0.0, 0.0, 10.0, 10.0]]), (5000, 1))
    result = fpp.weighted_boxes_fusion(boxes, np.full(5000, 0.5))
    assert result.groups.indptr.tolist() == [0, 5000]
    assert result.groups.indices.tolist() == list(range(5000))
    assert result.boxes.shape == (1, 4)
    assert result.class_ids is None
    assert result.groups.merged.all()


@given(seed=st.integers(0, 10_000), n=st.integers(1, 80), classes=st.integers(1, 3))
def test_wbf_groups_partition(seed, n, classes):
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2)) * 30
    boxes = np.hstack([xy, xy + rng.random((n, 2)) * 15 + 0.5])
    scores = rng.random(n)
    result = fpp.weighted_boxes_fusion(boxes, scores, rng.integers(0, classes, n), threshold=0.3)
    assert sorted(result.groups.indices.tolist()) == list(range(n))
    assert result.groups.indptr[0] == 0 and result.groups.indptr[-1] == n
    assert len(result.boxes) == len(result.scores) == len(result.class_ids) == len(result.groups.indptr) - 1
    assert np.all(np.diff(result.scores) <= 0)  # sorted by descending score


def test_wbf_validation():
    good = np.array([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
    scores = np.array([0.9, 0.8])
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.weighted_boxes_fusion(np.array([[0, 0, np.nan, 4.0]]), np.array([0.5]))
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.weighted_boxes_fusion(good, np.array([0.9, np.inf]))
    with pytest.raises(ValueError, match="non-negative"):
        fpp.weighted_boxes_fusion(good, np.array([0.9, -0.1]))
    with pytest.raises(ValueError, match="x1 <= x2"):
        fpp.weighted_boxes_fusion(np.array([[5.0, 0.0, 1.0, 4.0]]), np.array([0.5]))
    with pytest.raises(ValueError, match="threshold"):
        fpp.weighted_boxes_fusion(good, scores, threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        fpp.weighted_boxes_fusion(good, scores, threshold=float("nan"))
    with pytest.raises(ValueError, match="num_models"):
        fpp.weighted_boxes_fusion(good, scores, num_models=0)
    with pytest.raises(TypeError, match="num_models"):
        fpp.weighted_boxes_fusion(good, scores, num_models=True)
    with pytest.raises(ValueError, match="metric"):
        fpp.weighted_boxes_fusion(good, scores, metric="giou")
    with pytest.raises(NotImplementedError, match="neither reference defines oriented WBF"):
        fpp.weighted_boxes_fusion(np.zeros((2, 4, 2)), scores)
    with pytest.raises(ValueError, match="conf_type"):
        fpp.weighted_boxes_fusion(good, scores, conf_type="max")
    with pytest.raises(ValueError, match="model_weights"):
        fpp.weighted_boxes_fusion(good, scores, model_weights=[1.0])
    empty = fpp.weighted_boxes_fusion(np.zeros((0, 4)), np.zeros(0))
    assert empty.boxes.shape == (0, 4) and empty.scores.shape == (0,) and empty.groups.indptr.tolist() == [0]


def test_wbf_dtype_follows_supervision():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    result = fpp.weighted_boxes_fusion(boxes, scores)
    assert result.boxes.dtype == np.float32 and result.scores.dtype == np.float32
    result = fpp.weighted_boxes_fusion(boxes.astype(np.float64), scores.astype(np.float64))
    assert result.boxes.dtype == np.float64


@given(seed=st.integers(0, 10_000), n=st.integers(1, 60), mode=st.sampled_from(["wbf", "nmw", "seed"]))
def test_wbf_eb_groups_partition(seed, n, mode):
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2)) * 0.7
    boxes = np.hstack([xy, xy + rng.random((n, 2)) * 0.25 + 0.02])
    scores = rng.random(n) * 0.9 + 0.05
    classes = rng.integers(0, 3, n)
    if mode == "nmw":
        result = fpp.non_maximum_weighted(boxes, scores, classes, threshold=0.4)
    else:
        result = fpp.weighted_boxes_fusion(
            boxes, scores, classes, threshold=0.4, semantics="ensemble_boxes",
            clustering="seed" if mode == "seed" else "sequential",
        )
    assert sorted(result.groups.indices.tolist()) == list(range(n))
    assert result.groups.indptr[-1] == n


# --- 1D and 3D shapes (v0.6) -------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(3, 2), (3, 2, 3)])
@pytest.mark.parametrize(
    "name", ["nms", "greedy_nmm", "nmm", "soft_nms", "non_maximum_weighted", "merge_tiles"]
)
def test_nd_shapes_rejected(name, shape):
    boxes = np.full(shape, 0.5)
    scores = np.array([0.9, 0.8, 0.7])
    with pytest.raises(NotImplementedError, match="weighted_boxes_fusion"):
        if name == "merge_tiles":
            fpp.merge_tiles(boxes, scores, None, tile_counts=np.array([3]), tiles=np.array([[0, 0]]))
        else:
            getattr(fpp, name)(boxes, scores)


def test_wbf_n6_hint():
    with pytest.raises(ValueError, match=r"reshape 3D boxes"):
        fpp.weighted_boxes_fusion(np.zeros((3, 6)), np.array([0.9, 0.8, 0.7]))


def test_wbf_default_semantics_unchanged_for_hbb():
    import sys
    from pathlib import Path

    from benchmarks.harness import synthetic

    b, s, l = synthetic.ensemble_lists(200, 3, seed=2)
    boxes, scores, labels = np.concatenate(b), np.concatenate(s), np.concatenate(l)
    default = fpp.weighted_boxes_fusion(boxes, scores, labels, threshold=0.5)
    explicit = fpp.weighted_boxes_fusion(boxes, scores, labels, threshold=0.5, semantics="supervision")
    assert np.array_equal(default.boxes, explicit.boxes)
    assert np.array_equal(default.scores, explicit.scores)
    assert default.boxes.dtype == explicit.boxes.dtype


@pytest.mark.parametrize("shape", [(3, 4), (3, 2), (3, 2, 3)])
def test_huge_model_id_without_weights_is_rejected(shape):
    # ones(max id + 1) would allocate gigabytes for model_ids=[0, 10**9, 1]
    boxes = np.random.default_rng(0).random(shape)
    if shape[-1] == 4:
        boxes[:, 2:] += 1.0
    scores, ids = np.array([0.9, 0.8, 0.7]), np.array([0, 10**9, 1])
    with pytest.raises(ValueError, match="model_weights"):
        fpp.weighted_boxes_fusion(boxes, scores, model_ids=ids, semantics="ensemble_boxes")
    if shape[-1] == 4:
        with pytest.raises(ValueError, match="model_weights"):
            fpp.non_maximum_weighted(boxes, scores, model_ids=ids)


@pytest.mark.parametrize("conf_type", ["avg", "max", "box_and_model_avg", "absent_model_aware_avg"])
def test_seed_clustering_keeps_a_box_that_does_not_match_itself(conf_type):
    """A box without area has IoU 0 with itself, and no IoU is above a threshold of 1: such a box is a cluster of its own."""
    boxes = np.array([[5, 5, 5, 5], [0, 0, 4, 4], [5, 5, 9, 5], [9, 9, 6, 6]], np.float32)
    scores = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
    kwargs = dict(semantics="ensemble_boxes", clustering="seed", conf_type=conf_type)
    for threshold in (0.5, 1.0):
        r = fpp.weighted_boxes_fusion(boxes, scores, threshold=threshold, **kwargs)
        np.testing.assert_allclose(r.boxes, boxes, rtol=1e-6)
        np.testing.assert_allclose(r.scores, scores, rtol=1e-6)
        assert r.groups.indptr.tolist() == [0, 1, 2, 3, 4] and r.groups.indices.tolist() == [0, 1, 2, 3]


def test_seed_clustering_with_the_highest_score():
    """The reference fails on every input with ``conf_type="max"``; the native call applies the rule its code has for it."""
    boxes = np.array([[0, 0, 4, 4], [0, 0, 4, 4.2], [9, 9, 12, 12]], np.float32)
    kwargs = dict(semantics="ensemble_boxes", clustering="seed", model_ids=[0, 1, 0], model_weights=[1.0, 2.0])
    r = fpp.weighted_boxes_fusion(boxes, np.array([0.8, 0.3, 0.5]), threshold=0.5, conf_type="max", **kwargs)
    mean = fpp.weighted_boxes_fusion(boxes, np.array([0.8, 0.3, 0.5]), threshold=0.5, conf_type="avg", **kwargs)
    assert r.groups.indptr.tolist() == [0, 2, 3]
    np.testing.assert_allclose(r.scores, [0.8 / 2, 0.5 / 2], rtol=1e-6)
    np.testing.assert_array_equal(r.boxes, mean.boxes)
