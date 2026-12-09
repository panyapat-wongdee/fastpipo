"""NMM with recheck_match=False vs SAHI's NMMPostprocess under the rule of SAHI PR #1524.

The reference is SAHI's own NMMPostprocess under the PR rule (released in 0.14.2; on 0.14.1 ``has_match`` is patched to always match),
which is the only change the PR makes (see ``references.sahi_nmm_pr1524``).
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
PR_EXAMPLE = np.array(
    [[0, 0, 10, 10, 0.9, 0], [5, 0, 15, 10, 0.8, 0], [10, 0, 20, 10, 0.7, 0]], dtype=np.float32
)


def compare_pr(arr, metric, threshold, agnostic):
    """Assert fpp.nmm(recheck_match=False) equals the PR #1524 reference on ``arr``."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    groups = ref.sahi_groups(arr, metric, threshold, agnostic, "nmm")
    r = fpp.sahi.nmm(arr, threshold=threshold, metric=metric, class_agnostic=agnostic, recheck_match=False)
    assert r.keep.tolist() == list(groups)
    for t, keeper in enumerate(groups):
        assert r.groups.indices[r.groups.indptr[t] : r.groups.indptr[t + 1]].tolist() == [keeper, *groups[keeper]]
    assert r.groups.merged.all()
    expected = ref.sahi_nmm_pr1524(ref.to_object_predictions(arr), metric, threshold, agnostic)
    boxes, scores, classes, _ = as_arrays(expected)
    # No re-check, so nothing is near a phase 2 threshold: unions and maxima are exact.
    assert np.array_equal(r.class_ids, classes)
    assert np.array_equal(r.scores.astype(np.float64), scores)
    assert np.array_equal(r.boxes.astype(np.float64), boxes)
    return r


@pytest.mark.parametrize("c", sm.matrix(), ids=sm.case_id)
def test_matches_sahi_with_pr1524(c, backend):
    arr, _ = sm.build(*c)
    compare_pr(arr, c[2], c[4], c[3])


@pytest.mark.parametrize("name", sorted(sm.SPECIAL))
def test_special_cases(name, backend):
    arr, metric, threshold, agnostic = sm.SPECIAL[name]
    compare_pr(arr, metric, threshold, agnostic)


@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_dense_cluster_streaming(agnostic, backend):
    n = 2600 if agnostic else 7800
    arr, _ = ref.drop_ambiguous(sm.GENERATORS["dense_cluster"](n, seed=3), "ios", 0.5, agnostic)
    compare_pr(arr, "ios", 0.5, agnostic)


@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_pr_example(agnostic, backend):
    """The example from the PR description: the third box joins only through the second."""
    r = compare_pr(PR_EXAMPLE, "iou", 0.3, agnostic)
    assert r.boxes.tolist() == [[0, 0, 20, 10]]
    old = fpp.nmm(PR_EXAMPLE[:, :4], PR_EXAMPLE[:, 4], threshold=0.3, metric="iou", recheck_match=True)
    assert old.boxes.tolist() == [[0, 0, 15, 10]]  # SAHI 0.14.1 drops the third box
    assert fpp.nmm(PR_EXAMPLE[:, :4], PR_EXAMPLE[:, 4], threshold=0.3, metric="iou").boxes.tolist() == [[0, 0, 20, 10]]
    assert old.groups.merged.tolist() == [True, True, False]
    released = ref.sahi_post("nmm", ref.to_object_predictions(PR_EXAMPLE), "iou", 0.3, agnostic)
    assert [p.bbox.to_xyxy() for p in released] == ([[0, 0, 15, 10]] if versions.sahi_recheck_match() else [[0, 0, 20, 10]])


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_postprocess_class_with_pr1524(metric, size, backend):
    arr, _ = sm.build("seam", size, metric, False, 0.5)
    preds = ref.to_object_predictions(arr)
    mine = fsahi.FastNMMPostprocess(
        match_threshold=0.5, match_metric=NAMES[metric], class_agnostic=False, recheck_match=False
    )(preds)
    theirs = ref.sahi_nmm_pr1524(preds, metric, 0.5, False)
    b1, s1, c1, n1 = as_arrays(mine)
    b2, s2, c2, n2 = as_arrays(theirs)
    assert np.array_equal(b1, b2) and np.array_equal(s1, s2) and np.array_equal(c1, c2) and n1 == n2


def test_postprocess_class_follows_installed_sahi(monkeypatch):
    from sahi.postprocess.combine import NMMPostprocess

    installed = versions.sahi_recheck_match()  # True on SAHI 0.14.1, False from 0.14.2
    assert fsahi.installed_nmm_recheck_match() is installed
    assert fsahi.FastNMMPostprocess().recheck_match is installed
    monkeypatch.setattr(NMMPostprocess, "_recheck_match", not installed, raising=False)  # the other release's rule
    assert fsahi.installed_nmm_recheck_match() is (not installed)
    assert fsahi.FastNMMPostprocess().recheck_match is (not installed)
    assert fsahi.FastNMMPostprocess(recheck_match=installed).recheck_match is installed
    preds = ref.to_object_predictions(PR_EXAMPLE)
    out = fsahi.FastNMMPostprocess(match_threshold=0.3, match_metric="IOU")(preds)
    flipped_recheck = not installed  # the monkeypatch is still active: the class follows it
    assert [p.bbox.to_xyxy() for p in out] == ([[0, 0, 15, 10]] if flipped_recheck else [[0, 0, 20, 10]])


def test_default_recheck_match_is_sahi_0_14_2():
    import inspect

    assert inspect.signature(fpp.nmm).parameters["recheck_match"].default is False
    assert inspect.signature(fsahi.nmm).parameters["recheck_match"].default is False
    arr = PR_EXAMPLE
    assert fpp.merge_tiles(
        arr[:, :4], arr[:, 4], None, tile_counts=[3], tiles=[[0, 0]], method="nmm", threshold=0.3, metric="iou"
    ).boxes.tolist() == [[0, 0, 20, 10]]


def test_register_with_pr1524():
    import sahi.predict as predict

    before = dict(predict.POSTPROCESS_NAME_TO_CLASS)
    try:
        fsahi.register(nmm_recheck_match=False)
        cls = predict.POSTPROCESS_NAME_TO_CLASS["NMM"]
        assert issubclass(cls, fsahi.FastNMMPostprocess)
        out = cls(match_threshold=0.3, match_metric="IOU", class_agnostic=False)(ref.to_object_predictions(PR_EXAMPLE))
        assert [p.bbox.to_xyxy() for p in out] == [[0, 0, 20, 10]]
        fsahi.register(nmm_recheck_match=True)
        assert predict.POSTPROCESS_NAME_TO_CLASS["NMM"](match_threshold=0.3).recheck_match is True
        fsahi.register()
        assert predict.POSTPROCESS_NAME_TO_CLASS["NMM"] is fsahi.FastNMMPostprocess
    finally:
        fsahi.unregister()
    assert predict.POSTPROCESS_NAME_TO_CLASS == before


@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
def test_merge_tiles_with_pr1524(agnostic, backend):
    """merge_tiles(method="nmm", recheck_match=False) on tiled rows equals the reference."""
    from test_merge_tiles_sahi import IMAGE_HW, cut_into_tiles

    arr, _ = ref.drop_ambiguous(sm.GENERATORS["seam"](2500, seed=17), "ios", 0.5, agnostic)
    raw, counts, offsets = cut_into_tiles(arr)
    boxes, scores, classes = raw[:, :4].copy(), raw[:, 4].copy(), raw[:, 5].astype(np.int64)
    preds, kept = ref.to_sahi_predictions(boxes, scores, classes, counts, offsets, IMAGE_HW)
    expected = ref.sahi_nmm_pr1524(preds, "ios", 0.5, agnostic)
    r = fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offsets, image_shape=IMAGE_HW, method="nmm", threshold=0.5, metric="ios", class_agnostic=agnostic, recheck_match=False)
    b2, s2, c2, _ = as_arrays(expected)
    assert np.array_equal(r.boxes, b2)
    assert np.array_equal(r.scores.astype(np.float64), s2) and np.array_equal(r.class_ids, c2)


def test_recheck_match_validation():
    b, s = PR_EXAMPLE[:, :4], PR_EXAMPLE[:, 4]
    with pytest.raises(ValueError, match="PR #1524"):
        fpp._api._merge_impl("greedy_nmm", b, s, recheck_match=False)
    with pytest.raises(TypeError, match="recheck_match"):  # merge_tiles takes it for method="nmm" only
        fpp.merge_tiles(b, s, None, tile_counts=[3], tiles=[[0, 0]], method="greedy_nmm", recheck_match=False)
    with pytest.raises(TypeError):
        fpp.nmm(b, s, recheck_match="no")
