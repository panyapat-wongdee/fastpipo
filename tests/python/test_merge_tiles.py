"""merge_tiles: shift, clamp, validity filter, index mapping and validation. No SAHI needed."""

import logging

import numpy as np
import pytest

import fastpipo as fpp


def f32(rows):
    return np.asarray(rows, dtype=np.float32)


def test_shift_by_tile_offset():
    boxes = f32([[0, 0, 10, 10], [1, 2, 11, 12]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8]), None, tile_counts=[1, 1], tiles=[[0, 0], [100, 200]], threshold=0.5)
    assert r.boxes.tolist() == [[0, 0, 10, 10], [101, 202, 111, 212]]
    assert r.keep.tolist() == [0, 1]


def test_duplicates_across_tiles_merge():
    # The same object seen by two overlapping tiles.
    boxes = f32([[100, 0, 110, 10], [0, 0, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8]), None, tile_counts=[1, 1], tiles=[[0, 0], [100, 0]], metric="iou")
    assert r.keep.tolist() == [0]
    assert r.boxes.tolist() == [[100, 0, 110, 10]]
    assert r.groups.indices.tolist() == [0, 1] and r.groups.merged.tolist() == [True, True]


def test_tile_order_is_the_final_tie_break():
    # Identical boxes and scores after the shift: the earlier row wins.
    boxes = f32([[100, 0, 110, 10], [0, 0, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.5, 0.5]), None, tile_counts=[1, 1], tiles=[[0, 0], [100, 0]], metric="iou")
    assert r.keep.tolist() == [0] and r.groups.indices.tolist() == [0, 1]
    r = fpp.merge_tiles(boxes[::-1], f32([0.5, 0.5]), None, tile_counts=[1, 1], tiles=[[100, 0], [0, 0]], metric="iou")
    assert r.keep.tolist() == [0] and r.groups.indices.tolist() == [0, 1]


def test_clamp_to_full_shape_in_tile_coordinates():
    # full_shape = (height 50, width 200). SAHI clamps before shifting.
    boxes = f32([[190, 0, 260, 10], [250, 0, 300, 10], [-5, -5, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8, 0.7]), None, tile_counts=[3], tiles=[[0, 0]], image_shape=(50, 200), threshold=0.99)
    # row 1 starts past the right edge: x1 = x2 = 200 after clamping, so it is dropped
    assert r.keep.tolist() == [0, 2]
    assert r.boxes.tolist() == [[190, 0, 200, 10], [0, 0, 10, 10]]


def test_clamp_applies_before_the_shift():
    # x2 = 260 is clamped to 200 first, then the offset 100 is added.
    r = fpp.merge_tiles(f32([[190, 0, 260, 10]]), f32([0.9]), None, tile_counts=[1], tiles=[[100, 0]], image_shape=(50, 200))
    assert r.boxes.tolist() == [[290, 0, 300, 10]]


def test_without_full_shape_only_lower_clamp_and_validity():
    boxes = f32([[-5, -5, 10, 10], [250, 0, 300, 10], [5, 5, 5, 9], [8, 8, 3, 3]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8, 0.7, 0.6]), None, tile_counts=[4], tiles=[[0, 0]], threshold=0.99)
    assert r.keep.tolist() == [0, 1]
    assert r.boxes.tolist() == [[0, 0, 10, 10], [250, 0, 300, 10]]


def test_indices_refer_to_input_rows_after_drops(caplog):
    # row 1 is dropped (zero width); row 3 duplicates row 2 and merges into it.
    boxes = f32([[0, 0, 10, 10], [5, 5, 5, 9], [50, 50, 60, 60], [50, 50, 60, 60]])
    scores = f32([0.9, 0.8, 0.7, 0.6])
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        r = fpp.merge_tiles(boxes, scores, None, tile_counts=[4], tiles=[[0, 0]], metric="iou")
    assert r.keep.tolist() == [0, 2]
    assert r.groups.indptr.tolist() == [0, 1, 3]
    assert r.groups.indices.tolist() == [0, 2, 3]
    assert any("dropped 1 of 4" in m for m in caplog.messages)


def test_nothing_dropped_equals_greedy_nmm_on_shifted_boxes():
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 400, (300, 2))
    wh = rng.uniform(5, 60, (300, 2))
    tile_boxes = np.round(np.concatenate([base, base + wh], axis=1) * 64) / 64
    boxes = tile_boxes.astype(np.float32)
    scores = rng.uniform(0.1, 0.99, 300).astype(np.float32)
    cls = rng.integers(0, 3, 300)
    counts = [100, 100, 100]
    offsets = np.array([[0, 0], [300, 0], [0, 300]])
    shifted = boxes + np.repeat(offsets, counts, axis=0).astype(np.float32)[:, [0, 1, 0, 1]]
    expected = fpp.greedy_nmm(shifted, scores, cls, threshold=0.5, metric="ios")
    got = fpp.merge_tiles(boxes, scores, cls, tile_counts=counts, tiles=offsets, threshold=0.5, metric="ios")
    for name in ("boxes", "scores", "class_ids", "keep"):
        assert np.array_equal(getattr(got, name), getattr(expected, name)), name
    assert np.array_equal(got.groups.indptr, expected.groups.indptr)
    assert np.array_equal(got.groups.indices, expected.groups.indices)
    assert np.array_equal(got.groups.merged, expected.groups.merged)


def test_empty_tiles_in_counts():
    boxes = f32([[0, 0, 10, 10], [0, 0, 10, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8]), None, tile_counts=[0, 2, 0], tiles=[[5, 5], [0, 0], [9, 9]], metric="iou")
    assert r.keep.tolist() == [0]


def test_all_rows_dropped_gives_empty_result():
    r = fpp.merge_tiles(f32([[5, 5, 5, 9]]), f32([0.9]), None, tile_counts=[1], tiles=[[0, 0]])
    assert r.boxes.shape == (0, 4) and r.boxes.dtype == np.float64  # sahi semantics: SAHI's float64 values
    assert r.keep.shape == (0,) and r.groups.indptr.tolist() == [0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_input(dtype):
    r = fpp.merge_tiles(np.zeros((0, 4), dtype), np.zeros(0, dtype), None, tile_counts=[0], tiles=[[0, 0]])
    assert r.boxes.shape == (0, 4) and r.boxes.dtype == np.float64
    r = fpp.merge_tiles(np.zeros((0, 4), dtype), np.zeros(0, dtype), None, tile_counts=[], tiles=np.zeros((0, 2)))
    assert r.keep.shape == (0,)


def test_float64_input_keeps_dtype():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float64)
    r = fpp.merge_tiles(boxes, np.array([0.9, 0.8]), None, tile_counts=[1, 1], tiles=[[0, 0], [0, 0]], metric="iou")
    assert r.boxes.dtype == np.float64 and r.keep.tolist() == [0]


def test_class_ids_follow_rows():
    boxes = f32([[0, 0, 10, 10], [0, 0, 10, 10], [200, 0, 210, 10]])
    r = fpp.merge_tiles(boxes, f32([0.9, 0.8, 0.7]), np.array([1, 2, 3]), tile_counts=[3], tiles=[[0, 0]], threshold=0.5)
    assert r.keep.tolist() == [0, 1, 2] and r.class_ids.tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "counts,offsets",
    [
        ([1, 2], [[0, 0], [0, 0]]),  # counts sum to 3, boxes has 2 rows
        ([1, 1], [[0, 0]]),  # offsets rows != T
        ([1, 1], [[0, 0, 0], [0, 0, 0]]),  # wrong offset width
        ([-1, 3], [[0, 0], [0, 0]]),  # negative count
        ([1.0, 1.0], [[0, 0], [0, 0]]),  # non-integer dtype counts
        ([[1, 1]], [[0, 0]]),  # counts not 1-D
    ],
)
def test_bad_tile_arguments(counts, offsets):
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]] * 2), f32([0.9, 0.8]), None, tile_counts=counts, tiles=offsets)


@pytest.mark.parametrize("bad", [0.5, float("nan"), float("inf"), 2.0**53 + 2, -(2.0**53) - 2])
def test_bad_offsets(bad):
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([0.9]), None, tile_counts=[1], tiles=np.array([[bad, 0]], dtype=np.float64))


def test_large_offsets_are_exact_in_the_result():
    """The shift is done in float64 (as SAHI's ObjectPrediction coordinates); only matching uses float32."""
    r = fpp.merge_tiles(f32([[0.25, 0, 10, 10]]), f32([0.9]), None, tile_counts=[1], tiles=[[2**24 + 2, 0]])
    assert r.boxes.dtype == np.float64 and r.boxes.tolist() == [[2**24 + 2.25, 0, 2**24 + 12, 10]]


def test_large_offsets_allowed_for_float64():
    r = fpp.merge_tiles(np.array([[0.0, 0, 10, 10]]), np.array([0.9]), None, tile_counts=[1], tiles=[[2**24 + 2, 0]])
    assert r.boxes.tolist() == [[2**24 + 2, 0, 2**24 + 12, 10]]


def test_offset_exactly_2_pow_24_is_allowed():
    r = fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([0.9]), None, tile_counts=[1], tiles=[[2**24, 0]])
    assert r.boxes[0, 0] == np.float32(2**24)


def test_nan_in_boxes_or_scores_rejected():
    boxes = f32([[0, 0, 10, np.nan]])
    with pytest.raises(ValueError):
        fpp.merge_tiles(boxes, f32([0.9]), None, tile_counts=[1], tiles=[[0, 0]])
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([np.nan]), None, tile_counts=[1], tiles=[[0, 0]])


def test_bad_full_shape():
    with pytest.raises(ValueError):
        fpp.merge_tiles(f32([[0, 0, 10, 10]]), f32([0.9]), None, tile_counts=[1], tiles=[[0, 0]], image_shape=(0, 100))


def test_method_and_semantics_errors():
    args = (f32([[0, 0, 10, 10]]), f32([0.9]), None)
    kw = dict(tile_counts=[1], tiles=[[0, 0]])
    with pytest.raises(ValueError, match="unknown method"):
        fpp.merge_tiles(*args, method="bogus", **kw)  # was "wbf" before v0.4 made it a method
    with pytest.raises(ValueError, match="greedy_nmm"):
        fpp.merge_tiles(*args, method="nmm", semantics="supervision", **kw)


# --- merge_tiles accepts Tiles -------------------------------------------------------------------


def _tiled_detections(tiles, seed=0, per_tile=40):
    rng = np.random.default_rng(seed)
    t = len(tiles)
    counts = rng.integers(0, per_tile, t)
    n = int(counts.sum())
    xy = rng.uniform(0, 400, (n, 2))
    wh = rng.uniform(10, 100, (n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
    scores = rng.permutation(n).astype(np.float32) / max(n, 1)
    class_ids = rng.integers(0, 3, n)
    return boxes, scores, class_ids, counts


def _same(a, b):
    assert np.array_equal(a.boxes, b.boxes)
    assert a.boxes.dtype == b.boxes.dtype
    assert np.array_equal(a.scores, b.scores)
    assert np.array_equal(a.class_ids, b.class_ids)
    assert np.array_equal(a.keep, b.keep)
    assert np.array_equal(a.groups.indptr, b.groups.indptr)
    assert np.array_equal(a.groups.indices, b.groups.indices)


@pytest.mark.parametrize("method", ["greedy_nmm", "nmm", "nms"])
def test_tiles_sahi_equals_explicit(method):
    tiles = fpp.tile_grid((1000, 1000), 512)
    b, s, c, counts = _tiled_detections(tiles)
    got = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles, method=method)
    want = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles.offsets, image_shape=(1000, 1000), semantics="sahi", method=method)
    _same(got, want)


@pytest.mark.parametrize("method", ["greedy_nmm", "nms"])
def test_tiles_supervision_equals_explicit(method):
    tiles = fpp.tile_grid((1000, 1000), 512, semantics="supervision")
    b, s, c, counts = _tiled_detections(tiles)
    got = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles, method=method)
    want = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles.offsets, semantics="supervision", method=method)
    _same(got, want)


def test_tiles_supervision_dtype():
    tiles = fpp.tile_grid((1000, 1000), 512, semantics="supervision")
    b, s, c, counts = _tiled_detections(tiles)
    assert b.dtype == np.float32
    got = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles)
    assert got.boxes.dtype == np.float64
    assert got.boxes.dtype == fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles.offsets, semantics="supervision").boxes.dtype


def test_tiles_semantics_override():
    tiles = fpp.tile_grid((1000, 1000), 512, semantics="supervision")
    b, s, c, counts = _tiled_detections(tiles)
    got = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles, semantics="sahi")
    want = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles.offsets, image_shape=(1000, 1000), semantics="sahi")
    _same(got, want)


def test_tiles_with_full_image():
    base = fpp.tile_grid((1000, 1000), 512)
    tiles = base.with_full_image()
    b, s, c, counts = _tiled_detections(tiles)
    got = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles)
    offsets = np.concatenate([base.offsets, [[0, 0]]])
    want = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=offsets, image_shape=(1000, 1000))
    _same(got, want)


def test_tiles_full_shape_error():
    tiles = fpp.tile_grid((1000, 1000), 512)
    b, s, c, counts = _tiled_detections(tiles)
    with pytest.raises(ValueError, match="image_shape"):
        fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles, image_shape=(1000, 1000))


def test_tiles_count_mismatch():
    tiles = fpp.tile_grid((1000, 1000), 512)
    b, s, c, counts = _tiled_detections(tiles)
    with pytest.raises(ValueError):
        fpp.merge_tiles(b, s, c, tile_counts=counts[:-1], tiles=tiles)


def test_default_semantics_unchanged():
    tiles = fpp.tile_grid((1000, 1000), 512)
    b, s, c, counts = _tiled_detections(tiles)
    got = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles.offsets, image_shape=(1000, 1000))
    want = fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles.offsets, image_shape=(1000, 1000), semantics="sahi")
    _same(got, want)


# ---- oriented boxes -----------------------------------------------------------------------------


def _obb_tiles():
    from benchmarks.datasets import synthetic

    corners, _, classes = synthetic.obb_clustered(120, num_classes=2, image_wh=(300, 200), seed=3)
    scores = (np.random.default_rng(3).permutation(120) + 1.0) / 121.0
    counts = [50, 0, 40, 30]
    tiles = fpp.tile_grid((400, 600), 256, overlap_px=64, semantics="supervision")
    assert len(tiles) >= 4
    return corners.astype(np.float32), scores.astype(np.float32), classes, counts, tiles


def test_obb_tiles_equals_shifted_call():
    corners, scores, classes, counts, tiles = _obb_tiles()
    offsets = tiles.offsets[:4]
    r = fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=offsets)
    row_off = np.repeat(offsets, counts, axis=0)
    shifted = corners + row_off[:, None, :]  # float32 + int64 -> float64
    assert shifted.dtype == np.float64
    ref = fpp.greedy_nmm(shifted, scores.astype(np.float64), classes, semantics="supervision")
    for f in ("boxes", "scores", "class_ids", "keep", "xyxy"):
        assert np.array_equal(getattr(r, f), getattr(ref, f)), f
    assert r.boxes.dtype == np.float64 and r.boxes.shape[1:] == (4, 2)
    n = fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=offsets, method="nms", metric="iou")
    assert np.array_equal(n.keep, fpp.nms(shifted, scores.astype(np.float64), classes, semantics="supervision").keep)


def test_obb_tiles_sahi_raises():
    corners, scores, classes, counts, _ = _obb_tiles()
    tiles = fpp.tile_grid((400, 600), 256, overlap_ratio=0.2, semantics="sahi")
    counts = [len(corners)] + [0] * (len(tiles) - 1)
    with pytest.raises(ValueError, match="axis-aligned envelopes") as e:
        fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=tiles)
    assert "tile_grid" in str(e.value) and "semantics='supervision'" in str(e.value)  # says how to fix it
    with pytest.raises(ValueError, match="axis-aligned envelopes"):
        fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=tiles.offsets, semantics="sahi")


def test_obb_full_shape_raises():
    corners, scores, classes, counts, tiles = _obb_tiles()
    with pytest.raises(ValueError, match="image_shape"):
        fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=tiles.offsets[:4], image_shape=(400, 600))


def test_obb_nmm_raises():
    corners, scores, classes, counts, tiles = _obb_tiles()
    with pytest.raises(ValueError, match="transitive"):
        fpp.merge_tiles(corners, scores, classes, tile_counts=counts, tiles=tiles.offsets[:4], method="nmm")


def test_obb_tiles_empty():
    r = fpp.merge_tiles(np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32), None, tile_counts=[0, 0], tiles=[[0, 0], [5, 5]])
    assert r.boxes.shape == (0, 4, 2) and r.xyxy.shape == (0, 4)


def test_merge_tiles_soft_wbf_sahi_raises():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    for method in ("soft_nms", "wbf"):
        with pytest.raises(ValueError, match="supervision"):
            fpp.merge_tiles(boxes, scores, None, tile_counts=[2], tiles=[[0, 0]], method=method, semantics="sahi", image_shape=(100, 100))
        r = fpp.merge_tiles(boxes, scores, None, tile_counts=[2], tiles=[[5, 5]], method=method)  # defaults to supervision
        assert r is not None


def test_merge_tiles_soft_wbf_validation():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    with pytest.raises(ValueError, match="sigma"):
        fpp.merge_tiles(boxes, scores, None, tile_counts=[2], tiles=[[0, 0]], method="soft_nms", sigma=0)
    with pytest.raises(ValueError, match="num_models"):
        fpp.merge_tiles(boxes, scores, None, tile_counts=[2], tiles=[[0, 0]], method="wbf", num_models=0)
    with pytest.raises(ValueError, match="image_shape"):
        fpp.merge_tiles(boxes, scores, None, tile_counts=[2], tiles=[[0, 0]], method="wbf", image_shape=(10, 10))
    soft = fpp.merge_tiles(boxes, scores, None, tile_counts=[2], tiles=[[0, 0]], method="soft_nms")
    assert isinstance(soft, fpp.SoftNmsResult) and soft.keep.tolist() == [0, 1]
    fused = fpp.merge_tiles(boxes, scores, None, tile_counts=[2], tiles=[[0, 0]], method="wbf", threshold=0.5)
    assert isinstance(fused, fpp.FusionResult) and fused.groups.indptr.tolist() == [0, 2]
