"""Native cases for the DETR decoders (no reference library needed)."""

import numpy as np
import pytest

import fastpipo as fpp


def boxes_for(q):
    b = np.zeros((1, q, 4), np.float32)
    b[0, :, 0] = np.linspace(0.2, 0.8, q)
    b[0, :, 1] = 0.5
    b[0, :, 2] = 0.2
    b[0, :, 3] = 0.4
    return b


def test_detr_hand_checked_with_target_sizes():
    # 3 queries, 2 classes + no-object: query 0 is class 1, query 1 is no-object, query 2 is class 0
    logits = np.array([[[0, 8, 0], [0, 0, 9], [7, 0, 0]]], np.float32)
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1], [0.25, 0.75, 0.5, 0.5]]], np.float32)
    (r,) = fpp.decode_detr(logits, boxes, target_sizes=[(100, 200)])
    assert r.index.tolist() == [0, 2] and r.class_ids.tolist() == [1, 0]
    assert r.scores.dtype == np.float32 and r.boxes.dtype == np.float32
    want = np.array([[0.5 - 0.1, 0.5 - 0.2, 0.5 + 0.1, 0.5 + 0.2], [0.0, 0.5, 0.5, 1.0]], np.float32)
    want = want * np.array([200, 100, 200, 100], np.float32)
    assert np.allclose(r.boxes, want, atol=1e-4)
    (n,) = fpp.decode_detr(logits, boxes)  # no target_sizes: boxes stay normalized
    assert np.allclose(n.boxes[0], [0.4, 0.3, 0.6, 0.7], atol=1e-6)
    assert r.extra is None


def test_detr_topk_hand_checked():
    logits = np.array([[[-4, 3, 0], [2, -4, -4], [-4, -4, -1]]], np.float32)  # sigmoid scores per (query, class)
    boxes = boxes_for(3)
    (r,) = fpp.decode_detr_topk(logits, boxes, score_threshold=0.6)
    assert r.index.tolist() == [0, 1] and r.class_ids.tolist() == [1, 0]
    assert r.scores[0] > r.scores[1] > 0.6
    (two,) = fpp.decode_detr_topk(logits, boxes, score_threshold=0.0, top_k=2)
    assert len(two.scores) == 2
    (default_k,) = fpp.decode_detr_topk(logits, boxes, score_threshold=0.0)  # top_k=None means the query count (3)
    assert len(default_k.scores) == 3
    (big,) = fpp.decode_detr_topk(logits, boxes, score_threshold=0.0, top_k=1000)  # capped at queries * classes
    assert len(big.scores) == 9


def test_detr_topk_can_repeat_a_query_with_several_classes():
    logits = np.array([[[5, 4, -9], [-9, -9, -9]]], np.float32)
    (r,) = fpp.decode_detr_topk(logits, boxes_for(2), score_threshold=0.5)
    assert r.index.tolist() == [0, 0] and r.class_ids.tolist() == [0, 1]


def test_detr_validation():
    boxes = boxes_for(3)
    with pytest.raises(ValueError, match="same number of queries"):
        fpp.decode_detr(np.zeros((1, 4, 3), np.float32), boxes)
    with pytest.raises(ValueError, match="x\\[None\\]"):
        fpp.decode_detr(np.zeros((3, 3), np.float32), boxes[0])
    with pytest.raises(ValueError, match="at least 2"):
        fpp.decode_detr(np.zeros((1, 3, 1), np.float32), boxes)
    with pytest.raises(ValueError, match="target_sizes"):
        fpp.decode_detr(np.zeros((1, 3, 3), np.float32), boxes, target_sizes=[(10, 10), (10, 10)])
    with pytest.raises(ValueError, match="target_sizes"):
        fpp.decode_detr(np.zeros((1, 3, 3), np.float32), boxes, target_sizes=np.ones((1, 3)))
    with pytest.raises(ValueError, match="NaN or inf"):
        fpp.decode_detr_topk(np.full((1, 3, 3), np.nan, np.float32), boxes)
    with pytest.raises(ValueError):
        fpp.decode_detr_topk(np.zeros((1, 3, 3), np.float32), boxes, top_k=0)
    with pytest.raises(TypeError):
        fpp.decode_detr(np.zeros((1, 3, 3), np.float32), boxes, 0.5)  # options are keyword-only


def test_detr_meta_needs_target_sizes_and_maps_to_the_original_image():
    meta = fpp.ImageMeta(
        orig_shape=(100, 200), resized_shape=(50, 100), scale=(0.5, 0.5), crop=(0, 0),
        pad=(0, 10, 0, 10), batch_pad=(0, 0), output_shape=(70, 100),
    )
    logits = np.array([[[0, 8, 0]]], np.float32)
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4]]], np.float32)
    with pytest.raises(ValueError, match="target_sizes"):
        fpp.decode_detr(logits, boxes, meta=meta)
    (raw,) = fpp.decode_detr(logits, boxes, target_sizes=[(70, 100)])
    (mapped,) = fpp.decode_detr(logits, boxes, target_sizes=[(70, 100)], meta=meta)
    assert np.array_equal(mapped.boxes, meta.to_original(raw.boxes, clip=True))


def test_detr_input_policy_and_empty_result():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 2, (2, 20, 6)).astype(np.float32)
    boxes = rng.random((2, 20, 4), dtype=np.float32)
    ref = fpp.decode_detr(logits, boxes, score_threshold=0.3)
    half = fpp.decode_detr(logits.astype(np.float16), boxes.astype(np.float16), score_threshold=0.3)
    ref_half = fpp.decode_detr(logits.astype(np.float16).astype(np.float32), boxes.astype(np.float16).astype(np.float32),
                               score_threshold=0.3)
    for a, b in zip(half, ref_half):
        assert np.array_equal(a.boxes, b.boxes) and np.array_equal(a.scores, b.scores)
    strided = np.ascontiguousarray(logits.transpose(0, 2, 1)).transpose(0, 2, 1)
    assert not strided.flags["C_CONTIGUOUS"]
    for a, b in zip(fpp.decode_detr(strided, boxes, score_threshold=0.3), ref):
        assert np.array_equal(a.index, b.index) and np.array_equal(a.scores, b.scores)
    (e,) = fpp.decode_detr(np.zeros((1, 3, 3), np.float32), boxes_for(3), score_threshold=0.99)
    assert e.boxes.shape == (0, 4) and e.scores.shape == (0,) and e.class_ids.dtype == np.int64
    (t,) = fpp.decode_detr_topk(np.full((1, 3, 3), -9, np.float32), boxes_for(3), score_threshold=0.5)
    assert t.boxes.shape == (0, 4) and t.index.dtype == np.int64


def test_detr_limits_with_zero_queries():
    (r,) = fpp.decode_detr(np.zeros((1, 0, 4), np.float32), np.zeros((1, 0, 4), np.float32))
    assert len(r.scores) == 0
    (t,) = fpp.decode_detr_topk(np.zeros((1, 0, 4), np.float32), np.zeros((1, 0, 4), np.float32))
    assert len(t.scores) == 0


# ---- review fixes ----


@pytest.mark.parametrize("bad", [[(np.nan, 10)], [(0, 10)], [(-5, 10)], [(10, np.inf)]])
def test_target_sizes_must_be_finite_and_positive(bad):
    with pytest.raises(ValueError, match="target_sizes"):
        fpp.decode_detr(np.zeros((1, 3, 3), np.float32), boxes_for(3), target_sizes=bad)


def test_target_sizes_rejects_bool_and_names_the_dtype():
    with pytest.raises(TypeError, match="target_sizes"):
        fpp.decode_detr(np.zeros((1, 3, 3), np.float32), boxes_for(3), target_sizes=np.ones((1, 2), bool))


def test_huge_top_k_means_every_candidate():
    logits = np.array([[[5, 4, -9], [-9, -9, 6]]], np.float32)
    (a,) = fpp.decode_detr_topk(logits, boxes_for(2), score_threshold=0.5, top_k=10**30)
    (b,) = fpp.decode_detr_topk(logits, boxes_for(2), score_threshold=0.5, top_k=1000)
    assert a.index.tolist() == b.index.tolist() and len(a.scores) == 3
