"""The merge rules of ``semantics=`` against SAHI, and how the drop-in picks one.

SAHI 0.16.0 has one rule (``"sahi"``). The environment with the previous pins (SAHI 0.14.1) runs the two older ones:
its own, and with ``has_match`` always matching the rule of SAHI 0.14.2 to 0.15.0 (PR #1524), see
``references.runnable_sahi_rules``.
"""

import numpy as np
import pytest

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
import fastpipo.sahi as fsahi  # noqa: E402
import sahi_methods as sm  # noqa: E402
import sahi_reference as ref  # noqa: E402
import versions  # noqa: E402
from test_adapter_sahi import as_arrays  # noqa: E402

NAMES = {"iou": "IOU", "ios": "IOS"}
CLASSES = {"nmm": fsahi.FastNMMPostprocess, "greedy_nmm": fsahi.FastGreedyNMMPostprocess}
METHODS = sorted(CLASSES)
RULES = ref.runnable_sahi_rules()
CHAIN = np.array([[0, 0, 10, 10, 0.9, 0], [5, 0, 15, 10, 0.8, 0], [10, 0, 20, 10, 0.7, 0]], dtype=np.float32)
CHAIN_BOX = {"sahi": [0, 0, 20, 10], "sahi_0_15": [0, 0, 20, 10], "sahi_0_14_1": [0, 0, 15, 10]}


def compare_rule(method, arr, metric, threshold, agnostic, rule):
    """Assert ``fpp.sahi.<method>(semantics=rule)`` equals SAHI under ``rule`` on ``arr``."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    groups = ref.sahi_groups(arr, metric, threshold, agnostic, method)
    r = getattr(fsahi, method)(arr, threshold=threshold, metric=metric, class_agnostic=agnostic, semantics=rule)
    assert r.keep.tolist() == list(groups)
    for t, keeper in enumerate(groups):
        assert r.groups.indices[r.groups.indptr[t] : r.groups.indptr[t + 1]].tolist() == [keeper, *groups[keeper]]
    if rule == "sahi" or (rule == "sahi_0_15" and method == "nmm"):
        assert r.groups.merged.all()  # no re-check
    expected = ref.sahi_post_rule(method, ref.to_object_predictions(arr), metric, threshold, agnostic, rule)
    boxes, scores, classes, _ = as_arrays(expected)
    assert np.array_equal(r.class_ids, classes)
    assert np.array_equal(r.scores.astype(np.float64), scores)
    assert np.array_equal(r.boxes.astype(np.float64), boxes)
    return r


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("c", sm.matrix(), ids=sm.case_id)
def test_matches_sahi(c, method, rule, backend):
    arr, _ = sm.build(*c)
    compare_rule(method, arr, c[2], c[4], c[3], rule)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", sorted(sm.SPECIAL))
def test_special_cases(name, method, rule, backend):
    arr, metric, threshold, agnostic = sm.SPECIAL[name]
    compare_rule(method, arr, metric, threshold, agnostic, rule)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_dense_cluster_streaming(agnostic, method, rule, backend):
    n = 2600 if agnostic else 7800
    arr, _ = ref.drop_ambiguous(sm.GENERATORS["dense_cluster"](n, seed=3), "ios", 0.5, agnostic)
    compare_rule(method, arr, "ios", 0.5, agnostic, rule)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("levels", [2, 5])
def test_many_tied_scores(levels, method, backend):
    """Small scenes with few score levels and duplicates: the tie rule of NMM decides most groups."""
    rng = np.random.default_rng(levels)
    for _ in range(150):
        n = int(rng.integers(2, 25))
        xy = rng.integers(0, 60, (n, 2))
        boxes = np.concatenate([xy, xy + rng.integers(5, 40, (n, 2))], axis=1)
        boxes[n // 2 :: 3] = boxes[0]
        arr = np.column_stack([boxes, rng.integers(1, levels + 1, n) / 8, np.zeros(n)]).astype(np.float32)
        for threshold in (0.0, 0.2, 0.5):
            compare_rule(method, arr, "ios", threshold, True, RULES[0])


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_member_that_joins_through_another(agnostic, rule, backend):
    """The example of SAHI PR #1524: the third box overlaps the second one only."""
    assert compare_rule("nmm", CHAIN, "iou", 0.3, agnostic, rule).boxes.tolist() == [CHAIN_BOX[rule]]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("method", METHODS)
def test_postprocess_class_with_an_explicit_rule(method, metric, size, rule, backend):
    arr, _ = sm.build("seam", size, metric, False, 0.5)
    preds = ref.to_object_predictions(arr)
    mine = CLASSES[method](match_threshold=0.5, match_metric=NAMES[metric], class_agnostic=False, semantics=rule)(preds)
    theirs = ref.sahi_post_rule(method, preds, metric, 0.5, False, rule)
    b1, s1, c1, n1 = as_arrays(mine)
    b2, s2, c2, n2 = as_arrays(theirs)
    assert np.array_equal(b1, b2) and np.array_equal(s1, s2) and np.array_equal(c1, c2) and n1 == n2


@pytest.mark.parametrize("method", METHODS)
def test_postprocess_classes_follow_the_installed_sahi(method):
    installed = versions.sahi_semantics()
    assert fsahi.installed_semantics() == installed
    assert CLASSES[method]().semantics == installed
    for rule in CHAIN_BOX:
        assert CLASSES[method](semantics=rule).semantics == rule
    with pytest.raises(ValueError, match="semantics"):
        CLASSES[method](semantics="supervision")


@pytest.mark.parametrize("recheck,rule", [(True, "sahi_0_14_1"), (False, "sahi_0_15")])
def test_installed_semantics_reads_the_recheck_attribute(monkeypatch, recheck, rule):
    """SAHI 0.14.2 to 0.15.0 carry the class attribute; the others do not (0.14.1 and 0.16.0 differ by has_match)."""
    import sahi.postprocess.combine as combine

    monkeypatch.setattr(combine.NMMPostprocess, "_recheck_match", recheck, raising=False)
    assert fsahi.installed_semantics() == rule
    out = fsahi.FastNMMPostprocess(match_threshold=0.3, match_metric="IOU")(ref.to_object_predictions(CHAIN))
    assert [p.bbox.to_xyxy() for p in out] == [CHAIN_BOX[rule]]


def test_register_with_a_rule():
    import sahi.predict as predict

    before = dict(predict.POSTPROCESS_NAME_TO_CLASS)
    try:
        for rule, box in CHAIN_BOX.items():
            fsahi.register(semantics=rule)
            table = predict.POSTPROCESS_NAME_TO_CLASS
            assert issubclass(table["NMM"], fsahi.FastNMMPostprocess)
            assert table["GREEDYNMM"](match_threshold=0.3).semantics == rule
            out = table["NMM"](match_threshold=0.3, match_metric="IOU", class_agnostic=False)(
                ref.to_object_predictions(CHAIN)
            )
            assert [p.bbox.to_xyxy() for p in out] == [box]
        fsahi.register()
        assert predict.POSTPROCESS_NAME_TO_CLASS["NMM"] is fsahi.FastNMMPostprocess
        with pytest.raises(ValueError, match="semantics"):
            fsahi.register(semantics="supervision")
    finally:
        fsahi.unregister()
    assert predict.POSTPROCESS_NAME_TO_CLASS == before


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_merge_tiles_with_an_explicit_rule(agnostic, method, rule, backend):
    from test_merge_tiles_sahi import IMAGE_HW, cut_into_tiles

    arr, _ = ref.drop_ambiguous(sm.GENERATORS["seam"](2500, seed=17), "ios", 0.5, agnostic)
    raw, counts, offsets = cut_into_tiles(arr)
    boxes, scores, classes = raw[:, :4].copy(), raw[:, 4].copy(), raw[:, 5].astype(np.int64)
    preds, _ = ref.to_sahi_predictions(boxes, scores, classes, counts, offsets, IMAGE_HW)
    expected = ref.sahi_post_rule(method, preds, "ios", 0.5, agnostic, rule)
    r = fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offsets, image_shape=IMAGE_HW, method=method,
                        threshold=0.5, metric="ios", class_agnostic=agnostic, semantics=rule)
    b2, s2, c2, _ = as_arrays(expected)
    assert np.array_equal(r.boxes, b2)
    assert np.array_equal(r.scores.astype(np.float64), s2) and np.array_equal(r.class_ids, c2)
