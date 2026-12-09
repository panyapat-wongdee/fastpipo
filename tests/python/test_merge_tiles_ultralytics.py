"""merge_tiles(semantics="ultralytics"): validation and hand cases (no reference library)."""

import numpy as np
import pytest

import fastpipo as fpp

TILES = fpp.tile_grid((300, 500), 320, semantics="ultralytics")  # two windows: x 0..320 and x 180..500


def _call(boxes=None, scores=None, cls=None, counts=(2, 0), **kw):
    boxes = np.array([[10, 10, 50, 50], [10, 12, 52, 50.0]], np.float32) if boxes is None else boxes
    scores = np.array([0.9, 0.8], np.float32) if scores is None else scores
    kw.setdefault("tiles", TILES)
    return fpp.merge_tiles(boxes, scores, cls, tile_counts=list(counts), **kw)


def test_defaults_resolve_from_the_tiles():
    r = _call()
    assert r.keep.tolist() == [0] and r.class_ids is None and r.boxes.dtype == np.float32
    assert r.groups.indptr.tolist() == [0, 1] and r.groups.indices.tolist() == [0]


def test_threshold_default_is_07():
    near = np.array([[10, 10, 50, 50], [10, 10, 50, 30.0]], np.float32)  # IoU 0.5
    assert _call(near).keep.tolist() == [0, 1]
    assert _call(near, threshold=0.4).keep.tolist() == [0]


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"method": "greedy_nmm"}, ValueError),
        ({"method": "soft_nms"}, ValueError),
        ({"method": "bogus"}, ValueError),
        ({"metric": "oks"}, ValueError),
        ({"metric": "ios"}, ValueError),
        ({"recheck_match": True}, TypeError),
        ({"sigma": 0.5}, TypeError),
        ({"sigmas": [0.1]}, TypeError),
        ({"max_det": 0}, ValueError),
        ({"max_det": True}, TypeError),
        ({"max_det": 3.0}, TypeError),
        ({"threshold": 1.5}, ValueError),
        ({"image_shape": (300, 500)}, ValueError),
        ({"class_agnostic": "no"}, TypeError),
    ],
)
def test_validation(kwargs, exc):
    with pytest.raises(exc):
        _call(**kwargs)


def test_max_det_needs_ultralytics():
    t = fpp.tile_grid((300, 500), 320)
    with pytest.raises(TypeError, match="max_det"):
        fpp.merge_tiles(np.zeros((0, 4), np.float32), np.zeros(0), tile_counts=[0] * len(t), tiles=t, max_det=5)


def test_offset_array_and_corners_are_rejected():
    with pytest.raises(ValueError, match="window ends"):
        _call(tiles=np.array([[0, 0], [180, 0]]), semantics="ultralytics", image_shape=(300, 500))
    with pytest.raises(ValueError, match="corners"):
        _call(boxes=np.zeros((2, 4, 2), np.float32))
    with pytest.raises(ValueError, match="xyxy"):
        _call(boxes=np.zeros((2, 6), np.float32))


def test_xywhr_only_with_ultralytics():
    five = np.array([[30, 30, 40, 20, 0.1], [31, 30, 40, 20, 0.1]], np.float32)
    r = _call(five)
    assert r.boxes.shape == (1, 5)
    with pytest.raises(ValueError):
        fpp.merge_tiles(five, [0.9, 0.8], tile_counts=[2], tiles=np.array([[0, 0]]), semantics="sahi")


def test_window_array_needs_image_shape_and_bounds():
    w = np.array([[0, 0, 320, 300], [180, 0, 500, 300]])
    with pytest.raises(ValueError, match="image_shape"):
        _call(tiles=w, semantics="ultralytics")
    assert _call(tiles=w, semantics="ultralytics", image_shape=(300, 500)).keep.tolist() == [0]
    with pytest.raises(ValueError, match="inside the image"):
        _call(tiles=np.array([[0, 0, 320, 300], [180, 0, 900, 300]]), semantics="ultralytics", image_shape=(300, 500))


def test_shift_by_window_and_counts():
    b = np.array([[10, 10, 30, 30], [10, 10, 30, 30.0]], np.float32)
    r = _call(b, np.array([0.5, 0.9], np.float32), counts=(1, 1), threshold=0.99)
    assert r.keep.tolist() == [1, 0]
    assert r.boxes.tolist() == [[190, 10, 210, 30], [10, 10, 30, 30]]
    with pytest.raises(ValueError, match="tile_counts"):
        _call(counts=(1, 0))


def test_class_aware_and_agnostic():
    b = np.array([[10, 10, 50, 50], [10, 10, 50, 50.0]], np.float32)
    assert _call(b, cls=[0, 1]).keep.tolist() == [0, 1]
    assert _call(b, cls=[0, 1], class_agnostic=True).keep.tolist() == [0]
    r = _call(b, cls=[0, 1])
    assert r.class_ids.tolist() == [0, 1]


def test_pass_through_keeps_rows():
    t = fpp.tile_grid((100, 200), 640, semantics="ultralytics")
    b = np.array([[1, 2, 30, 40], [1, 2, 30, 41.0]], np.float32)
    r = fpp.merge_tiles(b, [0.9, 0.8], tile_counts=[2], tiles=t, threshold=0.1, max_det=1)
    assert r.keep.tolist() == [0, 1] and np.array_equal(r.boxes, b)


def test_empty_input():
    r = _call(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), counts=(0, 0))
    assert r.keep.shape == (0,) and r.boxes.shape == (0, 4) and r.class_ids is None
    r = _call([], [], counts=(0, 0), keypoints=np.zeros((0, 17, 3), np.float32))
    assert r.keypoints.shape == (0, 17, 3)


def test_inputs_are_not_modified():
    b = np.array([[10, 10, 50, 50], [10, 12, 52, 50.0]], np.float32)
    kp = np.ones((2, 3, 3), np.float32)
    b0, kp0 = b.copy(), kp.copy()
    _call(b, counts=(1, 1), keypoints=kp)
    assert np.array_equal(b, b0) and np.array_equal(kp, kp0)


def test_non_finite_values_raise():
    with pytest.raises(ValueError):
        _call(np.array([[0, 0, np.nan, 1], [0, 0, 1, 1]], np.float32))
    with pytest.raises(ValueError):
        _call(scores=np.array([np.inf, 1.0]))


def test_keypoints_are_shifted_by_the_window_origin():
    b = np.array([[10, 10, 50, 50], [10, 10, 50, 50.0]], np.float32)
    kp = np.array([[[11, 12, 0.5]] * 2, [[11, 12, 0.7]] * 2], np.float32)
    r = _call(b, np.array([0.5, 0.9], np.float32), counts=(1, 1), threshold=0.99, keypoints=kp)
    assert r.keypoints.shape == (2, 2, 3)
    assert r.keypoints[0, 0].tolist() == [191, 12, np.float32(0.7)]  # row 1 comes from the second window
    assert r.keypoints[1, 0].tolist() == [11, 12, np.float32(0.5)]


def test_masks_are_moved_and_clipped():
    b = np.array([[10, 10, 50, 50], [10, 10, 50, 50.0]], np.float32)
    m0 = np.zeros((1, 300, 320), bool)
    m0[0, 10:50, 10:50] = True
    m1 = np.zeros((1, 300, 320), bool)
    m1[0, 10:50, 300:320] = True  # at the window's right edge, past the image border once moved by 180
    r = _call(b, np.array([0.5, 0.9], np.float32), counts=(1, 1), threshold=0.99, masks=[m0, m1])
    assert isinstance(r.masks, fpp.CropMasks) and r.masks.image_shape == (300, 500)
    dense = r.masks.to_dense()
    assert dense.shape == (2, 300, 500)
    assert dense[0, 10:50, 480:500].all() and dense[0].sum() == 40 * 20
    assert dense[1, 10:50, 10:50].all() and dense[1].sum() == 40 * 40
    with pytest.raises(ValueError, match="masks"):
        _call(b, counts=(1, 1), masks=[m0])


def test_pass_through_does_not_alias_the_input_arrays():
    t = fpp.tile_grid((100, 200), 640, semantics="ultralytics")
    b = np.array([[1, 2, 30, 40]], np.float32)
    s = np.array([0.9], np.float32)
    r = fpp.merge_tiles(b, s, [0], tile_counts=[1], tiles=t)
    for out, src in ((r.boxes, b), (r.scores, s)):
        assert not np.shares_memory(out, src)


def test_masks_at_a_lower_resolution_are_rejected_with_a_hint():
    b = np.array([[10, 10, 50, 50]], np.float32)
    small = np.zeros((1, 150, 160), bool)  # half the window: stride 2
    with pytest.raises(ValueError, match="stride"):
        _call(b, np.array([0.9], np.float32), counts=(1, 0), masks=[small, np.zeros((0, 300, 320), bool)])


def test_single_window_smaller_than_the_image_and_unequal_windows():
    w = np.array([[0, 0, 100, 80], [60, 20, 100, 60]])  # unequal sizes are allowed by the merge
    b = np.array([[10, 10, 50, 50], [10, 10, 50, 50.0]], np.float32)
    r = fpp.merge_tiles(b, [0.9, 0.8], tile_counts=[1, 1], tiles=w, semantics="ultralytics", image_shape=(80, 100))
    assert r.keep.tolist() == [0, 1]  # the second is shifted by (60, 20): another object
    r = fpp.merge_tiles(b[:1], [0.9], tile_counts=[1], tiles=w[:1], semantics="ultralytics", image_shape=(120, 150))
    assert r.keep.tolist() == [0]


def test_max_det_default_is_1000():
    # 1,200 separate boxes in the first window (x 0..320 of the 300 x 500 image, away from the shared strip)
    k = np.arange(1200)
    x, y = (k % 30) * 10, (k // 30) * 7
    boxes = np.stack([x, y, x + 5, y + 5], 1).astype(np.float32)
    scores = np.linspace(0.99, 0.5, 1200).astype(np.float32)
    small = fpp.tile_grid((300, 500), 320, semantics="ultralytics")
    r = fpp.merge_tiles(boxes, scores, tile_counts=[1200, 0], tiles=small)
    assert len(r.keep) == 1000 and r.keep.tolist() == list(range(1000))
    r300 = fpp.merge_tiles(boxes, scores, tile_counts=[1200, 0], tiles=small, max_det=300)
    assert len(r300.keep) == 300
