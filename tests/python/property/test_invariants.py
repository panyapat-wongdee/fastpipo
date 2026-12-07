"""hypothesis invariants for every method and semantics (no reference library needed).

Boxes use small integer coordinates so that float32 and float64 compute identical metrics.
They include mixed scales, duplicates, touching edges, zero-area and inverted boxes, 1-3 classes
and score ties.
"""

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, strategies as st  # noqa: E402

from fastpipo import _api  # noqa: E402

METHODS = ["nms", "greedy_nmm", "nmm"]
CASES = [(m, "sahi") for m in METHODS] + [("nms", "supervision"), ("greedy_nmm", "supervision")]


@st.composite
def box_sets(draw, distinct_scores=False, max_n=60):
    n = draw(st.integers(1, max_n))
    canvas = draw(st.sampled_from([12, 40, 150]))
    boxes = []
    for _ in range(n):
        kind = draw(st.sampled_from(["small", "small", "small", "large", "zero", "inverted", "dup"]))
        if kind == "dup" and boxes:
            boxes.append(boxes[draw(st.integers(0, len(boxes) - 1))])
            continue
        x, y = draw(st.integers(0, canvas)), draw(st.integers(0, canvas))
        if kind == "large":
            w, h = draw(st.integers(canvas, 4 * canvas)), draw(st.integers(canvas, 4 * canvas))
        else:
            w, h = draw(st.integers(1, max(2, canvas // 3))), draw(st.integers(1, max(2, canvas // 3)))
        if kind == "zero":
            w = 0
        if kind == "inverted":
            w, h = -w, -h
        boxes.append([x, y, x + w, y + h])
    boxes = np.array(boxes, dtype=np.float64)
    if distinct_scores:
        scores = draw(st.permutations(list(range(1, n + 1))))
        scores = np.array(scores, dtype=np.float64) / (n + 1)
    else:
        scores = np.array(draw(st.lists(st.sampled_from([0.2, 0.4, 0.5, 0.9]), min_size=n, max_size=n)))
    classes = np.array(draw(st.lists(st.integers(0, 2), min_size=n, max_size=n)))
    return boxes, scores, classes


options = st.fixed_dictionaries(
    {
        "threshold": st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0]),
        "metric": st.sampled_from(["iou", "ios"]),
        "class_agnostic": st.booleans(),
        "use_classes": st.booleans(),
    }
)


def run(method, semantics, data, opt, dtype=np.float64, **kw):
    boxes, scores, classes = data
    cls = classes if opt["use_classes"] else None
    return _api._merge_impl(
        method, boxes.astype(dtype), scores.astype(dtype), cls, threshold=opt["threshold"],
        metric=opt["metric"], class_agnostic=opt["class_agnostic"], semantics=semantics, **kw,
    )


def same(a, b):
    for field in ("boxes", "scores", "class_ids", "keep"):
        assert np.array_equal(getattr(a, field), getattr(b, field)), field
    for field in ("indptr", "indices", "merged"):
        assert np.array_equal(getattr(a.groups, field), getattr(b.groups, field)), field


def metric64(a, b, name):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area = lambda x: max(0.0, x[2] - x[0]) * max(0.0, x[3] - x[1])  # noqa: E731
    den = (area(a) + area(b)) - inter if name == "iou" else min(area(a), area(b))
    return inter / den if den > 0 else 0.0


@pytest.mark.parametrize("method,semantics", CASES)
@given(data=box_sets(), opt=options, dtype=st.sampled_from([np.float32, np.float64]))
def test_grid_equals_brute_force(method, semantics, data, opt, dtype):
    grid = run(method, semantics, data, opt, dtype, pair_search="grid")
    brute = run(method, semantics, data, opt, dtype, pair_search="brute_force")
    auto = run(method, semantics, data, opt, dtype, pair_search="auto")
    same(grid, brute)
    same(auto, brute)


@pytest.mark.parametrize("semantics", ["sahi", "supervision"])
@given(data=box_sets(), opt=options)
def test_nms_keeps_a_subset_without_matching_pairs(semantics, data, opt):
    boxes, scores, classes = data
    r = run("nms", semantics, data, opt)
    keep = r.keep
    assert len(set(keep.tolist())) == len(keep) and keep.min(initial=0) >= 0 and keep.max(initial=0) < len(boxes)
    assert np.array_equal(r.boxes, boxes[keep]) and np.array_equal(r.scores, scores[keep])
    thr = opt["threshold"]
    bucket = (lambda i: 0) if (opt["class_agnostic"] or not opt["use_classes"]) else (lambda i: int(classes[i]))
    for x in range(len(keep)):
        for y in range(x + 1, len(keep)):
            i, j = int(keep[x]), int(keep[y])
            if bucket(i) != bucket(j):
                continue
            m = metric64(boxes[i], boxes[j], opt["metric"])
            if semantics == "sahi":
                assert m < thr, (i, j, m, thr)
            else:
                assert float(np.float32(m)) <= thr, (i, j, m, thr)


@pytest.mark.parametrize("method,semantics", CASES)
@given(data=box_sets(), opt=options)
def test_groups_partition_the_input(method, semantics, data, opt):
    r = run(method, semantics, data, opt)
    n = len(data[0])
    everyone = r.groups.indices  # keepers included
    assert sorted(everyone.tolist()) == list(range(n))
    assert r.groups.indptr[0] == 0 and r.groups.indptr[-1] == r.groups.indices.size
    assert np.all(np.diff(r.groups.indptr) >= 0)
    if method == "nms":
        assert int(r.groups.merged.sum()) == len(r.keep)


def by_keeper(r, relabel):
    """Result rows keyed by the keeper's original index."""
    g = r.groups
    out = {}
    for t, k in enumerate(r.keep.tolist()):
        members = relabel[g.indices[g.indptr[t] : g.indptr[t + 1]]].tolist()
        out[int(relabel[k])] = (members, r.boxes[t].tolist(), float(r.scores[t]), None if r.class_ids is None else int(r.class_ids[t]))
    return out


@pytest.mark.parametrize("method,semantics", CASES)
@given(data=box_sets(distinct_scores=True), opt=options, seed=st.integers(0, 2**16))
def test_output_is_independent_of_input_order(method, semantics, data, opt, seed):
    boxes, scores, classes = data
    n = len(boxes)
    perm = np.random.default_rng(seed).permutation(n)  # new row r is old row perm[r]
    shuffled = (boxes[perm], scores[perm], classes[perm])
    a = run(method, semantics, data, opt)
    b = run(method, semantics, shuffled, opt)
    ra, rb = by_keeper(a, np.arange(n)), by_keeper(b, perm)
    assert ra.keys() == rb.keys()
    for k in ra:
        if method == "nmm":
            # SAHI's NMM lists claims in input-index order and phase 2 depends on that order, so only
            # the phase 1 group (as a set) is order independent.
            assert sorted(ra[k][0]) == sorted(rb[k][0])
        else:
            assert ra[k] == rb[k]
    if method == "nms" and semantics == "sahi":  # distinct scores: output order is fully determined
        assert a.keep.tolist() == perm[b.keep].tolist()
