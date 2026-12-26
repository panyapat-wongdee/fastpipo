"""fastpipo.supervision on masked Detections and merge_tiles(masks=) against the installed supervision (the main and
the legacy pins)."""

import warnings

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import supervision as fsv

sv = pytest.importorskip("supervision")
from supervision import CompactMask, OverlapMetric  # noqa: E402

import versions  # noqa: E402
from test_mask_merge_golden import blobs, inputs  # noqa: E402


def make(n, seed, compact, h=64, w=64, with_classes=True):
    m = blobs(n, h, w, seed)
    b, s, c = inputs(m, seed, with_classes)
    mask = CompactMask.from_dense(m, b, (h, w)) if compact else m
    return sv.Detections(xyxy=b, mask=mask, confidence=s, class_id=c)


def assert_same(a, b):
    assert len(a) == len(b)
    assert np.array_equal(a.xyxy, b.xyxy) and a.xyxy.dtype == b.xyxy.dtype
    assert np.array_equal(a.confidence, b.confidence) and a.confidence.dtype == b.confidence.dtype
    if a.class_id is None:
        assert b.class_id is None
    else:
        assert np.array_equal(a.class_id, b.class_id)
    assert type(a.mask) is type(b.mask)
    if isinstance(a.mask, CompactMask):
        assert np.array_equal(a.mask.offsets, b.mask.offsets)
        assert np.array_equal(a.mask._crop_shapes, b.mask._crop_shapes)
        assert a.mask.image_shape == b.mask.image_shape
        for x, y in zip(a.mask._rles, b.mask._rles):
            assert np.array_equal(x, y)
        assert np.array_equal(a.mask.to_dense(), b.mask.to_dense())
    else:
        assert np.array_equal(a.mask, b.mask)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("metric", ["IOU", "IOS"])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("n,seed", [(30, 1), (120, 2)])
def test_with_nms_nmm_soft(compact, metric, agnostic, n, seed):
    det = make(n, seed, compact)
    om = OverlapMetric.from_value(metric)
    assert_same(fsv.with_nms(det, 0.4, agnostic, metric), det.with_nms(0.4, agnostic, om))
    assert_same(fsv.with_nmm(det, 0.25, agnostic, metric), det.with_nmm(0.25, agnostic, om))
    a, b = fsv.with_soft_nms(det, 0.5, agnostic, 0.3), det.with_soft_nms(0.5, agnostic, 0.3)
    assert_same(a, b)
    assert_same(fsv.with_soft_nms(det, 0.7, agnostic), det.with_soft_nms(0.7, agnostic))


@pytest.mark.parametrize("method", ["with_nms", "with_nmm"])
def test_compact_masks_are_not_decoded_one_by_one(monkeypatch, method):
    # supervision 0.34 merges on the run lengths; a decode and an encode per mask made FastPiPo the slower one.
    det = make(120, 5, True)
    want = getattr(det, method)(0.3)
    crops = []
    orig = CompactMask.crop
    monkeypatch.setattr(CompactMask, "crop", lambda self, i: crops.append(i) or orig(self, i))
    assert_same(getattr(fsv, method)(det, 0.3), want)
    assert not crops


def test_with_nmm_keeps_the_run_lengths_of_unmerged_masks():
    # A valid encoding that is not the shortest one: supervision returns the row unchanged, and so does the adapter.
    rles = [np.array([2, 0, 0, 2], np.int32), np.array([0, 4], np.int32), np.array([1, 3], np.int32)]
    shapes, offsets = np.array([[2, 2]] * 3, np.int32), np.array([[0, 0], [10, 10], [10, 10]], np.int32)
    det = sv.Detections(xyxy=np.array([[0, 0, 2, 2], [10, 10, 12, 12], [10, 10, 12, 12]], np.float32),
                        confidence=np.array([0.9, 0.8, 0.7], np.float32), class_id=np.zeros(3, int),
                        mask=CompactMask(rles, shapes, offsets, (20, 30)))
    got = fsv.with_nmm(det, 0.5)
    assert len(got) == 2
    assert_same(got, det.with_nmm(0.5))


def test_run_lengths_that_do_not_cover_the_crop_decode_as_supervision_does():
    # The rest of a crop whose counts stop early is background in supervision.
    rles = [np.array([0, 3], np.int32), np.array([0, 4], np.int32)]
    det = sv.Detections(xyxy=np.array([[0, 0, 2, 2], [0, 0, 2, 2]], np.float32),
                        confidence=np.array([0.9, 0.8], np.float32), class_id=np.zeros(2, int),
                        mask=CompactMask(rles, np.array([[2, 2]] * 2, np.int32), np.zeros((2, 2), np.int32), (4, 4)))
    try:
        want = det.with_nmm(0.7)
    except Exception as e:  # noqa: BLE001 - a release may refuse such counts
        with pytest.raises(type(e)):
            fsv.with_nmm(det, 0.7)
    else:
        assert_same(fsv.with_nmm(det, 0.7), want)


ZERO, UNIT, INVERTED = [5, 5, 5, 5], [0, 0, 2, 2], [2, 0, 0, 1]


@pytest.mark.parametrize("oriented", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rows", [[ZERO] * 4, [ZERO, ZERO, UNIT, UNIT], [INVERTED, INVERTED, UNIT, UNIT],
                                  [ZERO, UNIT, UNIT, UNIT], [ZERO, ZERO, UNIT]])
def test_with_nmm_groups_without_box_area(oriented, dtype, rows):
    # Masks and corners decide the groups, `xyxy` the weights: a group whose boxes have no area keeps the winner's
    # confidence in the input dtype, so the result is float64 although every group merged.
    n = len(rows)
    conf = np.array([19 / 21, 0.5, 0.7, 0.3], dtype)[:n]
    kw = {}
    if oriented:
        square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype)
        kw["data"] = {"xyxyxyxy": np.stack([square, square, square + 20, square + 20])[:n]}
    else:
        kw["mask"] = np.zeros((n, 4, 8), bool)
        kw["mask"][:2, :, :4] = True
        kw["mask"][2:, :, 4:] = True
    det = sv.Detections(xyxy=np.array(rows, dtype), confidence=conf, class_id=np.zeros(n, int), **kw)
    a, b = fsv.with_nmm(det, 0.3), det.with_nmm(0.3)
    assert len(a) == 2
    assert_same(a, b)


def test_nmm_uses_fastpipo(monkeypatch):
    import fastpipo._api as api

    calls = []
    orig = api.greedy_nmm
    monkeypatch.setattr(api, "greedy_nmm", lambda *a, **k: calls.append(1) or orig(*a, **k))
    fsv.with_nmm(make(20, 3, False), 0.3, False, "IOU")
    assert calls


def _outcome(call):
    """``call()``'s result or the exception it raised, and the warnings it emitted as (category, message) pairs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = call()
        except Exception as e:  # noqa: BLE001 - compared with the reference's outcome below
            out = e
    return out, [(w.category, str(w.message)) for w in caught]


def test_uint8_masks_are_delegated():
    """uint8 masks go to supervision's own method: the same result, and the same deprecation warning (0.34) or error
    (when a later release raises, as the warning announces)."""
    det = make(20, 4, False)
    det.mask = det.mask.astype(np.uint8)
    got, got_warnings = _outcome(lambda: fsv.with_nms(det, 0.4, False, "IOU"))
    ref, ref_warnings = _outcome(lambda: det.with_nms(0.4, False, OverlapMetric.IOU))
    assert got_warnings == ref_warnings
    if isinstance(ref, Exception):
        assert type(got) is type(ref) and str(got) == str(ref)
    else:
        assert_same(got, ref)


def test_five_column_class_agnostic_without_class_ids():
    det = make(25, 5, False, with_classes=False)
    assert_same(fsv.with_nmm(det, 0.3, True, "IOS"), det.with_nmm(0.3, True, OverlapMetric.IOS))


def _slicer_callback():
    """A callback with distinct scores across tiles (a per-run counter), deterministic content per call."""
    state = {"k": 0}

    def callback(tile):
        k = state["k"]
        state["k"] += 1
        h, w = tile.shape[:2]
        m = blobs(6, h, w, 100 + k, spread=0.2)
        b, s, c = inputs(m, 200 + k)
        s = (s * 0.5 + np.float32(k) * 0.001).astype(np.float32)
        return sv.Detections(xyxy=b, mask=m, confidence=s, class_id=c)

    return callback


@pytest.mark.parametrize("compact", [False, True])
def test_inference_slicer_with_nmm_and_nms(compact):
    image = np.zeros((120, 150, 3), np.uint8)
    for flt, fn in ((sv.OverlapFilter.NON_MAX_MERGE, fsv.with_nmm), (sv.OverlapFilter.NON_MAX_SUPPRESSION, fsv.with_nms)):
        own = sv.InferenceSlicer(_slicer_callback(), slice_wh=(64, 64), overlap_wh=(16, 16), overlap_filter=flt,
                                 iou_threshold=0.3, overlap_metric="IOS", compact_masks=compact)
        raw = sv.InferenceSlicer(_slicer_callback(), slice_wh=(64, 64), overlap_wh=(16, 16),
                                 overlap_filter=sv.OverlapFilter.NONE, compact_masks=compact)
        want = own(image)
        got = fn(raw(image), threshold=0.3, class_agnostic=False, overlap_metric="IOS")
        assert len(got) == len(want) > 0
        assert np.array_equal(got.xyxy, want.xyxy) and np.array_equal(got.confidence, want.confidence)
        assert np.array_equal(got.class_id, want.class_id)
        assert type(got.mask) is type(want.mask)
        assert np.array_equal(np.asarray(got.mask), np.asarray(want.mask))


def test_merge_tiles_masks_equal_slicer():
    image = np.zeros((120, 150, 3), np.uint8)
    records = []
    base = _slicer_callback()

    def recording(tile):
        d = base(tile)
        records.append(d)
        return d

    raw = sv.InferenceSlicer(recording, slice_wh=(64, 64), overlap_wh=(16, 16), overlap_filter=sv.OverlapFilter.NONE)
    raw(image)
    offsets = sv.InferenceSlicer._generate_offset((150, 120), (64, 64), (16, 16))
    assert len(records) == len(offsets)
    counts = np.array([len(d) for d in records])
    boxes = np.concatenate([d.xyxy for d in records])
    scores = np.concatenate([d.confidence for d in records])
    classes = np.concatenate([d.class_id for d in records])
    offs = np.array([[o[0], o[1]] for o in offsets])
    own = sv.InferenceSlicer(_slicer_callback(), slice_wh=(64, 64), overlap_wh=(16, 16),
                             overlap_filter=sv.OverlapFilter.NON_MAX_MERGE, iou_threshold=0.3, overlap_metric="IOS")
    want = own(image)
    r = fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offs, masks=[d.mask for d in records], image_shape=(120, 150), method="greedy_nmm", threshold=0.3, metric="ios")
    assert np.array_equal(r.boxes, want.xyxy) and np.array_equal(r.scores, want.confidence)
    assert np.array_equal(r.masks, np.asarray(want.mask))
    n = fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offs, masks=[fpp.CropMasks.from_dense(d.mask) for d in records], image_shape=(120, 150), method="nms", threshold=0.3, metric="ios")
    own_nms = sv.InferenceSlicer(_slicer_callback(), slice_wh=(64, 64), overlap_wh=(16, 16),
                                 overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION, iou_threshold=0.3, overlap_metric="IOS")
    want = own_nms(image)
    o = np.argsort(n.keep)  # supervision's NMS filter keeps input order
    assert np.array_equal(n.boxes[o], want.xyxy) and np.array_equal(n.masks.to_dense()[o], np.asarray(want.mask))


@pytest.mark.skipif(not versions.sv_033(), reason="supervision 0.32.3 raises for a masked array")
@pytest.mark.parametrize("method", ["with_nms", "with_nmm", "with_soft_nms"])
def test_hidden_pixels_of_a_masked_array_are_background(method):
    # supervision counts the pixels that a `np.ma.MaskedArray` hides as background.
    masks = np.zeros((2, 20, 20), bool)
    masks[0, :10, :10] = masks[1, :10, :9] = True
    hidden = np.zeros_like(masks)
    hidden[0, 5:] = True
    det = sv.Detections(xyxy=np.array([[0, 0, 10, 10], [0, 0, 9, 10]], np.float32), mask=np.ma.MaskedArray(masks, hidden),
                        confidence=np.array([0.9, 0.8], np.float32), class_id=np.zeros(2, int))
    want, got = getattr(det, method)(0.7), getattr(fsv, method)(det, 0.7)
    assert len(want) == len(got) == 2  # IoU 45 / 95; without the mask 90 / 100
    assert np.array_equal(got.confidence, want.confidence) and type(got.mask) is type(want.mask)
    assert np.array_equal(np.ma.getmaskarray(got.mask), np.ma.getmaskarray(want.mask))
    assert np.array_equal(np.ma.getdata(got.mask), np.ma.getdata(want.mask))
