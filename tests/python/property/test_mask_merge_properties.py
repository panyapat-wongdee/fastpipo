import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import fastpipo as fpp


@st.composite
def problem(draw):
    n = draw(st.integers(1, 12))
    h = draw(st.integers(1, 24))
    w = draw(st.integers(1, 24))
    seed = draw(st.integers(0, 100_000))
    rng = np.random.default_rng(seed)
    masks = rng.random((n, h, w)) > draw(st.sampled_from([0.3, 0.6, 0.9]))
    if draw(st.booleans()) and n > 1:
        masks[rng.integers(n)] = False  # an empty mask
    xy = rng.random((n, 2)) * 10
    boxes = np.hstack([xy, xy + rng.random((n, 2)) * 10 + 1]).astype(np.float32)
    scores = ((rng.permutation(n) + 1) / (n + 1)).astype(np.float32)  # distinct
    classes = rng.integers(0, draw(st.integers(1, 3)), n).astype(np.int64)
    return (
        masks,
        boxes,
        scores,
        classes,
        draw(st.sampled_from([0.0, 0.2, 0.5, 1.0])),
        draw(st.sampled_from(["iou", "ios"])),
        draw(st.booleans()),
    )


@settings(max_examples=120, deadline=None)
@given(problem())
def test_nms_is_a_subset_and_dense_equals_crop(p):
    masks, boxes, scores, classes, thr, metric, agnostic = p
    keep = fpp.nms(boxes, scores, classes, masks=masks, threshold=thr, metric=metric, class_agnostic=agnostic)
    assert len(set(keep.tolist())) == len(keep) and keep.min(initial=0) >= 0 and keep.max(initial=-1) < len(boxes)
    assert np.all(np.diff(keep) > 0)
    crop = fpp.nms(boxes, scores, classes, masks=fpp.CropMasks.from_dense(masks), threshold=thr, metric=metric, class_agnostic=agnostic)
    assert np.array_equal(keep, crop)
    # No kept pair of one bucket overlaps above the threshold.
    for a in keep:
        for b in keep:
            if a < b and (agnostic or classes[a] == classes[b]):
                inter = (masks[a] & masks[b]).sum()
                denom = (masks[a].sum() + masks[b].sum() - inter) if metric == "iou" else min(masks[a].sum(), masks[b].sum())
                assert denom == 0 or not inter / denom > thr


@settings(max_examples=120, deadline=None)
@given(problem())
def test_nmm_groups_partition_and_union_is_or(p):
    masks, boxes, scores, classes, thr, metric, agnostic = p
    r = fpp.greedy_nmm(boxes, scores, classes, masks=masks, threshold=thr, metric=metric, class_agnostic=agnostic)
    members = np.concatenate([_leaders(r), r.groups.indices])
    assert sorted(members.tolist()) == list(range(len(boxes)))  # disjoint and covering
    for g in range(len(r.keep)):
        group = np.concatenate([[_leaders(r)[g]], r.groups.indices[r.groups.indptr[g] : r.groups.indptr[g + 1]]]).astype(int)
        assert np.array_equal(r.masks[g], np.logical_or.reduce(masks[group]))
    c = fpp.greedy_nmm(boxes, scores, classes, masks=fpp.CropMasks.from_dense(masks), threshold=thr, metric=metric, class_agnostic=agnostic)
    assert np.array_equal(c.masks.to_dense(), r.masks) and np.array_equal(c.scores, r.scores) and np.array_equal(c.boxes, r.boxes)


def _leaders(r):
    # `keep` holds the winner of each group, which is the leader (the best score of the group)
    return r.keep


@settings(max_examples=120, deadline=None)
@given(problem(), st.integers(0, 10_000))
def test_result_is_independent_of_input_order(p, seed):
    masks, boxes, scores, classes, thr, metric, agnostic = p
    perm = np.random.default_rng(seed).permutation(len(boxes))
    a = fpp.greedy_nmm(boxes, scores, classes, masks=masks, threshold=thr, metric=metric, class_agnostic=agnostic)
    b = fpp.greedy_nmm(boxes[perm], scores[perm], classes[perm], masks=masks[perm], threshold=thr, metric=metric, class_agnostic=agnostic)
    # same groups, in the same order (distinct scores), with the same merged rows
    assert np.array_equal(a.scores, b.scores) and np.array_equal(a.boxes, b.boxes)
    assert np.array_equal(a.masks, b.masks) and np.array_equal(a.class_ids, b.class_ids)
    assert np.array_equal(perm[b.keep], a.keep)
    sa = fpp.nms(boxes, scores, classes, masks=masks, threshold=thr, metric=metric, class_agnostic=agnostic)
    sb = fpp.nms(boxes[perm], scores[perm], classes[perm], masks=masks[perm], threshold=thr, metric=metric, class_agnostic=agnostic)
    assert sorted(sa.tolist()) == sorted(perm[sb].tolist())
