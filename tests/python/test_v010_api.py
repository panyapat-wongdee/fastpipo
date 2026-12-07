"""v0.10 API conventions: result layout, names, defaults, validation (see .kiro/specs/v0.10-consistent-api)."""

import dataclasses
import inspect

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
    return fn(*a, **kw)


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
    r = fpp.merge_tiles(b, s, None, tile_counts=[3], tiles=np.zeros((1, 2)), method="greedy_nmm")
    assert np.array_equal(r.groups.indices[r.groups.indptr[:-1]], r.keep)


def _result_fn(name):
    return getattr(fpp, name)


def test_class_ids_none_without_input():
    assert fpp.greedy_nmm(*_three_boxes()).class_ids is None
    assert fpp.greedy_nmm(*_three_boxes(), class_ids=[0, 0, 1]).class_ids.dtype == np.int64


@pytest.mark.parametrize("fn", ["nms", "greedy_nmm", "nmm"])
def test_empty_input_layout(fn):
    r = _result_fn(fn)([], [])
    assert r.groups.indptr.tolist() == [0] and r.keep.size == 0 and r.class_ids is None
    r = _result_fn(fn)(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    assert r.groups.indptr.tolist() == [0] and r.class_ids.shape == (0,)


def _four_boxes():
    b = np.array([[0, 0, 10, 10], [100, 100, 110, 110], [200, 200, 210, 210], [300, 300, 310, 310]], np.float32)
    s = np.array([0.5, 0.9, 0.7, 0.8], np.float32)
    return b, s, np.array([0, 1, 0, 1])


def test_nms_returns_merge_result():
    r = fpp.nms(*_three_boxes())
    assert isinstance(r, fpp.MergeResult) and not hasattr(fpp, "nms_result")


def test_nms_order_same_in_both_semantics():
    b, s, c = _four_boxes()
    assert fpp.nms(b, s, c).keep.tolist() == [1, 3, 2, 0]
    assert fpp.nms(b, s, c, semantics="supervision").keep.tolist() == [1, 3, 2, 0]
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    assert fpp.nms(corners, s, c).keep.tolist() == [1, 3, 2, 0]
    m = np.zeros((4, 320, 320), bool)
    for i in range(4):
        x1, y1, x2, y2 = b[i].astype(int)
        m[i, y1:y2, x1:x2] = True
    assert fpp.nms(b, s, c, masks=m).keep.tolist() == [1, 3, 2, 0]


def test_nms_rows_follow_keep_in_supervision_semantics():
    b, s, c = _four_boxes()
    r = fpp.nms(b, s, c, semantics="supervision")
    assert np.array_equal(r.boxes, b[r.keep]) and np.array_equal(r.scores, s[r.keep])
    assert np.array_equal(r.class_ids, c[r.keep])
    assert np.array_equal(r.groups.indices[r.groups.indptr[:-1]], r.keep)


def test_with_nms_keeps_input_order():
    sv = pytest.importorskip("supervision")
    b, s, c = _four_boxes()
    det = sv.Detections(xyxy=b, confidence=s, class_id=c)
    assert np.array_equal(fpp.supervision.with_nms(det).xyxy, det.with_nms().xyxy)


def test_soft_nms_keep_is_input_order():
    r = fpp.soft_nms(*_four_boxes(), semantics="ensemble_boxes", score_threshold=0.0)
    assert np.all(np.diff(r.keep) > 0)


NATIVE = [fpp.nms, fpp.greedy_nmm, fpp.nmm, fpp.non_maximum_weighted]


@pytest.mark.parametrize("fn", NATIVE)
@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_threshold_range(fn, bad):
    with pytest.raises(ValueError, match="threshold"):
        fn(*_three_boxes(), threshold=bad)


@pytest.mark.parametrize("method", ["greedy_nmm", "nmm", "nms"])
@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_merge_tiles_threshold_range(method, bad):
    b, s = _three_boxes()
    with pytest.raises(ValueError, match="threshold"):
        fpp.merge_tiles(b, s, None, tile_counts=[3], tiles=[[0, 0]], method=method, threshold=bad)


@pytest.mark.parametrize("bad", [None, "0.5", True])
def test_threshold_type(bad):
    with pytest.raises(TypeError, match="threshold"):
        fpp.nms(*_three_boxes(), threshold=bad)


def test_threshold_accepts_numpy_and_int_scalars():
    for t in (np.float32(0.5), np.float64(0.5), 0, 1):
        fpp.greedy_nmm(*_three_boxes(), threshold=t)


def test_option_errors():
    with pytest.raises(TypeError):
        fpp.nms(*_three_boxes(), metric=3)
    with pytest.raises(ValueError, match="'iou'"):
        fpp.nms(*_three_boxes(), metric="giou")
    with pytest.raises(TypeError):
        fpp.classify(np.ones(3), activation="softmax", top_k=None)
    with pytest.raises(TypeError):
        fpp.classify(np.ones(3), activation=1)


def test_sahi_drop_in_keeps_any_threshold():
    preds = np.array([[0, 0, 10, 10, 0.9, 0], [1, 1, 11, 11, 0.8, 0]], np.float32)
    fpp.sahi.greedy_nmm(preds, threshold=1.5)  # SAHI accepts any finite value; must not raise
    fpp.sahi.nmm(preds, threshold=-1.0)
    assert fpp.sahi.nms(preds, threshold=2.0).tolist() == [0, 1]


def test_threshold_name_everywhere():
    for fn in (fpp.soft_nms, fpp.weighted_boxes_fusion, fpp.non_maximum_weighted):
        assert "threshold" in inspect.signature(fn).parameters
        assert "iou_threshold" not in inspect.signature(fn).parameters
    assert "decay" in inspect.signature(fpp.soft_nms).parameters
    assert "method" not in inspect.signature(fpp.soft_nms).parameters
    assert "weight_boxes" in inspect.signature(fpp.greedy_nmm).parameters
    assert "xyxy" not in inspect.signature(fpp.greedy_nmm).parameters


def test_soft_nms_threshold_only_for_linear_ensemble_boxes():
    with pytest.raises(TypeError, match="threshold"):
        fpp.soft_nms(*_three_boxes(), threshold=0.3)
    with pytest.raises(TypeError, match="threshold"):
        fpp.soft_nms(*_three_boxes(), semantics="ensemble_boxes", threshold=0.3)  # gaussian
    fpp.soft_nms(*_three_boxes(), semantics="ensemble_boxes", decay="linear", threshold=0.3)


def test_metric_default_follows_semantics():
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 4]], np.float32)  # IoS 1.0, IoU 0.4
    s = np.array([0.9, 0.8], np.float32)
    assert len(fpp.greedy_nmm(b, s).keep) == 1                            # sahi -> ios
    assert len(fpp.greedy_nmm(b, s, semantics="supervision").keep) == 2   # supervision -> iou
    assert len(fpp.greedy_nmm(b, s, semantics="supervision", metric="ios").keep) == 1
    assert len(fpp.nmm(b, s).keep) == 1 and len(fpp.nms(b, s).keep) == 2  # nms -> iou
    for fn in (fpp.soft_nms, fpp.greedy_nmm, fpp.nmm, fpp.nms, fpp.weighted_boxes_fusion):
        assert inspect.signature(fn).parameters["metric"].default is None
        if "semantics" in inspect.signature(fn).parameters:
            assert inspect.signature(fn).parameters["semantics"].default is None


def _tiled():
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
    return b, np.array([0.9, 0.8, 0.7], np.float32), dict(tile_counts=[2, 1], tiles=np.array([[0, 0], [5, 0]]))


def test_merge_tiles_class_ids_optional():
    b, s, kw = _tiled()
    assert fpp.merge_tiles(b, s, **kw).class_ids is None
    assert fpp.merge_tiles(b, s, [0, 0, 1], **kw).class_ids.dtype == np.int64


def test_merge_tiles_counts_and_tiles_are_keyword_only():
    b, s, kw = _tiled()
    with pytest.raises(TypeError):
        fpp.merge_tiles(b, s, None, [2, 1], kw["tiles"])
    with pytest.raises(TypeError):
        fpp.merge_tiles(b, s, tiles=kw["tiles"])


@pytest.mark.parametrize("method,extra", [
    ("nms", {"sigma": 0.1}), ("nms", {"num_models": 3}), ("soft_nms", {"threshold": 0.01}),
    ("soft_nms", {"recheck_match": False}), ("greedy_nmm", {"recheck_match": True}), ("wbf", {"sigma": 0.5}),
    ("greedy_nmm", {"num_models": 2}),
])
def test_merge_tiles_rejects_unused(method, extra):
    b, s, kw = _tiled()
    with pytest.raises(TypeError, match=next(iter(extra))):
        fpp.merge_tiles(b, s, method=method, semantics="supervision", **extra, **kw)


def test_merge_tiles_unknown_method_lists_all():
    b, s, kw = _tiled()
    with pytest.raises(ValueError, match="greedy_nmm.*nmm.*nms.*soft_nms.*wbf"):
        fpp.merge_tiles(b, s, method="foo", **kw)
    with pytest.raises(TypeError):
        fpp.merge_tiles(b, s, method=3, **kw)


def test_merge_tiles_image_shape_is_sahi_clamp():
    b = np.array([[-5, 0, 300, 10]], np.float32)
    s = np.array([0.9], np.float32)
    kw = dict(tile_counts=[1], tiles=[[0, 0]])
    clamped = fpp.merge_tiles(b, s, image_shape=(20, 100), **kw)
    assert clamped.boxes.tolist() == [[0, 0, 100, 10]]
    assert fpp.merge_tiles(b, s, **kw).boxes.tolist() == [[0, 0, 300, 10]]
    tiles = fpp.tile_grid((20, 100), 100, overlap_ratio=0.0)
    with pytest.raises(ValueError, match="image_shape"):
        fpp.merge_tiles(b, s, tile_counts=[1], tiles=tiles, image_shape=(20, 100))
    assert "full_shape" not in inspect.signature(fpp.merge_tiles).parameters
    assert "tile_offsets" not in inspect.signature(fpp.merge_tiles).parameters


def test_merge_tiles_overloads_give_the_method_result_type():
    b, s, kw = _tiled()
    assert isinstance(fpp.merge_tiles(b, s, method="nms", **kw), fpp.MergeResult)
    assert isinstance(fpp.merge_tiles(b, s, method="soft_nms", semantics="supervision", **kw), fpp.SoftNmsResult)
    assert isinstance(fpp.merge_tiles(b, s, method="wbf", semantics="supervision", **kw), fpp.FusionResult)


def test_tile_pair_needs_order():
    with pytest.raises(TypeError, match="order='hw' or order='wh'"):
        fpp.tile_grid((100, 200), (50, 30))
    with pytest.raises(TypeError, match="order='hw' or order='wh'"):
        fpp.tile_grid((100, 200), 50, overlap_ratio=(0.1, 0.2))
    hw = fpp.tile_grid((100, 200), (50, 30), order="hw", overlap_ratio=0.0)
    wh = fpp.tile_grid((100, 200), (30, 50), order="wh", overlap_ratio=0.0)
    assert hw == wh and hw.xyxy[0].tolist() == [0, 0, 30, 50]
    with pytest.raises(ValueError, match="order"):
        fpp.tile_grid((100, 200), 50, order="xy")
    with pytest.raises(TypeError, match="order"):
        fpp.tile_grid((100, 200), 50, order=1)


def test_tile_scalars_need_no_order():
    fpp.tile_grid((100, 200), 64)
    fpp.tile_grid((100, 200), 64, order="wh")
    assert fpp.tile_grid((100, 200), 64, order="hw") == fpp.tile_grid((100, 200), 64)


def test_supervision_slicer_port():
    sv = pytest.importorskip("supervision")
    ours = fpp.tile_grid((120, 150), (64, 48), overlap_px=(8, 4), order="wh", semantics="supervision")
    theirs = sv.InferenceSlicer._generate_offset(resolution_wh=(150, 120), slice_wh=(64, 48), overlap_wh=(8, 4))
    assert np.array_equal(ours.xyxy, np.asarray(theirs))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8, np.float16])
def test_wbf_non_float_boxes_give_float32(dtype):
    r = fpp.weighted_boxes_fusion(np.array([[0, 0, 10, 10]], dtype), np.array([0.9], np.float32))
    assert r.boxes.dtype == np.float32


def test_wbf_float_box_dtypes_are_kept():
    for dtype in (np.float32, np.float64):
        r = fpp.weighted_boxes_fusion(np.array([[0, 0, 10, 10]], dtype), np.array([0.9], np.float32))
        assert r.boxes.dtype == dtype


def test_wbf_reference_dtypes_unchanged():
    b = np.array([[0, 0, 0.5, 0.5]], np.float32)
    s = np.array([0.9], np.float32)
    assert fpp.weighted_boxes_fusion(b, s, semantics="ensemble_boxes").boxes.dtype == np.float64
    assert fpp.non_maximum_weighted(b.astype(np.float64), s).boxes.dtype == np.float32


def test_paste_masks_image_shape_forms():
    m = np.full((1, 4, 4), 0.9, np.float32)
    bx = np.array([[2, 2, 10, 10]], np.float32)
    ref = fpp.paste_masks(m, bx, (20, 30), threshold=0.5)
    assert ref.shape == (1, 20, 30)
    meta = fpp.ImageMeta(orig_shape=(20, 30), resized_shape=(20, 30), scale=(1.0, 1.0), crop=(0, 0),
                         pad=(0, 0, 0, 0), batch_pad=(0, 0), output_shape=(20, 30))
    for shape in (np.array([20, 30]), [20, 30], (np.int64(20), np.int64(30)), meta):
        assert np.array_equal(fpp.paste_masks(m, bx, shape, threshold=0.5), ref)
    with pytest.raises(ValueError):
        fpp.paste_masks(m, bx, (20, 30, 3), threshold=0.5)
    with pytest.raises(ValueError):
        fpp.paste_masks(m, bx, (0, 30), threshold=0.5)


def test_obb_benchmark_core_result_uses_the_public_groups_layout():
    """benchmarks/python/bench_obb.py times `_obb.merge_groups` on the core result; it must match `greedy_nmm`."""
    sv = pytest.importorskip("supervision")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "python"))
    import bench_obb
    from fastpipo import _obb

    base = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float64)
    corners = np.stack([base, base + [1, 1], base + [100, 100]])
    env = np.concatenate([corners.min(1), corners.max(1)], axis=1)
    det = sv.Detections(xyxy=env, confidence=np.array([0.9, 0.8, 0.7]), class_id=np.zeros(3, int),
                        data={"xyxyxyxy": corners})
    core = bench_obb.core_result(det, "greedy_nmm")
    merged = _obb.merge_groups(corners, env, det.confidence, core)
    want = fpp.greedy_nmm(corners, det.confidence, det.class_id, threshold=bench_obb.THRESHOLD, metric="iou")
    assert np.array_equal(merged.boxes, want.boxes) and len(merged.boxes) == 2


def test_internal_nms_without_reorder_keeps_core_order():
    from fastpipo import _api

    b, s, c = _four_boxes()
    r = _api._merge_impl("nms", b, s, c, semantics="supervision", reorder=False)
    assert r.keep.tolist() == [0, 1, 2, 3]  # supervision's core order is input order
    assert _api._merge_impl("nms", b, s, c, semantics="supervision").keep.tolist() == [1, 3, 2, 0]


def test_supervision_adapter_accepts_boolean_thresholds():
    sv = pytest.importorskip("supervision")
    b, s, c = _four_boxes()
    det = sv.Detections(xyxy=b, confidence=s, class_id=c)
    for fn, name in ((fpp.supervision.with_nms, "with_nms"), (fpp.supervision.with_nmm, "with_nmm")):
        for value in (True, False):
            got, want = fn(det, threshold=value), getattr(det, name)(threshold=value)
            assert np.array_equal(got.xyxy, want.xyxy) and np.array_equal(got.confidence, want.confidence)


def test_type_hints_resolve_without_supervision_imported_by_the_module():
    import typing

    for name in fpp.supervision.__all__:
        typing.get_type_hints(getattr(fpp.supervision, name))  # no localns: must not raise NameError


def test_oriented_nms_order_ignores_weight_boxes():
    from fastpipo import _api

    base = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float64)
    corners = np.stack([base, base + [100, 0], base + [200, 0]])
    s = np.array([0.5, 0.5, 0.5])  # tied scores: the corner envelope decides the order
    weights = np.array([[300, 0, 310, 10], [0, 0, 10, 10], [100, 0, 110, 10]], np.float64)
    weighted = _api._merge_impl("nms", corners, s, weight_boxes=weights)
    assert weighted.keep.tolist() == fpp.nms(corners, s).keep.tolist() == [0, 1, 2]
