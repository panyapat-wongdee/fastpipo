"""Native cases for the YOLO and end-to-end decoders (no reference library needed)."""

import numpy as np
import pytest

import fastpipo as fpp


def make_pred(rows, extra=0):
    """rows: list of (cx, cy, w, h, *class_scores[, *extra]) -> (1, C, A) float32."""
    arr = np.array(rows, dtype=np.float32)
    return arr.T[None].copy()


def test_hand_checked_nms_and_class_aware_offset():
    pred = make_pred(
        [
            (50, 50, 20, 20, 0.9, 0.1),
            (52, 50, 20, 20, 0.8, 0.0),  # overlaps the first box, same class: suppressed
            (50, 50, 20, 20, 0.0, 0.7),  # same box, other class: kept
            (150, 50, 20, 20, 0.1, 0.1),  # below the threshold
        ]
    )
    (r,) = fpp.decode_yolo(pred)
    assert r.index.tolist() == [0, 2]
    assert r.class_ids.tolist() == [0, 1]
    assert r.boxes.tolist() == [[40, 40, 60, 60], [40, 40, 60, 60]]
    assert r.scores.tolist() == pytest.approx([0.9, 0.7])
    assert r.boxes.dtype == np.float32 and r.scores.dtype == np.float32
    assert r.class_ids.dtype == np.int64 and r.index.dtype == np.int64 and r.extra is None
    (a,) = fpp.decode_yolo(pred, class_agnostic=True)
    assert a.index.tolist() == [0]


def test_multi_label_and_classes_filter():
    pred = make_pred([(50, 50, 20, 20, 0.9, 0.8), (150, 150, 20, 20, 0.2, 0.6)])
    (r,) = fpp.decode_yolo(pred, multi_label=True, class_agnostic=False)
    assert r.index.tolist() == [0, 0, 1] and r.class_ids.tolist() == [0, 1, 1]
    (r,) = fpp.decode_yolo(pred, multi_label=True, classes=[1])
    assert r.class_ids.tolist() == [1, 1] and r.index.tolist() == [0, 1]
    (r,) = fpp.decode_yolo(pred, classes=np.array([0]))
    assert r.class_ids.tolist() == [0]


def test_extra_columns_are_carried_row_aligned():
    pred = make_pred([(50, 50, 20, 20, 0.9, 1.0, 2.0, 3.0), (150, 150, 20, 20, 0.8, 4.0, 5.0, 6.0)])
    (r,) = fpp.decode_yolo(pred, num_classes=1)
    assert r.extra is not None and r.extra.dtype == np.float32
    assert r.extra.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert r.index.tolist() == [0, 1]


def test_empty_image_in_a_batch():
    full = make_pred([(50, 50, 20, 20, 0.9, 0.0, 7.0)], extra=1)
    none = make_pred([(50, 50, 20, 20, 0.1, 0.0, 7.0)], extra=1)
    out = fpp.decode_yolo(np.concatenate([full, none]), num_classes=2)
    assert [len(r.scores) for r in out] == [1, 0]
    e = out[1]
    assert e.boxes.shape == (0, 4) and e.boxes.dtype == np.float32
    assert e.scores.shape == (0,) and e.class_ids.dtype == np.int64 and e.index.dtype == np.int64
    assert e.extra is not None and e.extra.shape == (0, 1)


def test_shape_validation():
    with pytest.raises(ValueError, match=r"x\[None\]"):
        fpp.decode_yolo(np.zeros((5, 10), np.float32))
    with pytest.raises(ValueError, match="channels"):
        fpp.decode_yolo(np.zeros((1, 4, 10), np.float32))
    with pytest.raises(ValueError, match="num_classes"):
        fpp.decode_yolo(np.zeros((1, 6, 10), np.float32), num_classes=3)
    with pytest.raises(ValueError, match="num_classes"):
        fpp.decode_yolo(np.zeros((1, 6, 10), np.float32), num_classes=0)
    with pytest.raises(TypeError):
        fpp.decode_yolo(np.zeros((1, 6, 10), bool))


def test_option_validation():
    pred = np.zeros((1, 6, 10), np.float32)
    for kw, exc in [
        ({"score_threshold": 1.5}, ValueError),
        ({"iou_threshold": -0.1}, ValueError),
        ({"max_det": 0}, ValueError),
        ({"max_det": True}, TypeError),
        ({"max_nms": 0}, ValueError),
        ({"class_agnostic": 1}, TypeError),
        ({"multi_label": "yes"}, TypeError),
        ({"classes": [0.5]}, ValueError),
    ]:
        with pytest.raises(exc):
            fpp.decode_yolo(pred, **kw)
    with pytest.raises(TypeError):
        fpp.decode_yolo(pred, 0.25)  # options are keyword-only


def test_nan_and_inf_raise():
    pred = make_pred([(50, 50, 20, 20, 0.9)])
    for bad in (np.nan, np.inf):
        p = pred.copy()
        p[0, 2, 0] = bad
        with pytest.raises(ValueError, match="NaN or inf"):
            fpp.decode_yolo(p)


def test_yolo_input_policy():
    rng = np.random.default_rng(0)
    base = rng.random((2, 12, 300), dtype=np.float32)
    base[:, :4] *= 200
    ref = fpp.decode_yolo(base, score_threshold=0.9)
    half = base.astype(np.float16)
    ref_half = fpp.decode_yolo(half.astype(np.float32), score_threshold=0.9)
    for got, want in zip(fpp.decode_yolo(half, score_threshold=0.9), ref_half):
        assert np.array_equal(got.boxes, want.boxes) and np.array_equal(got.scores, want.scores)
    strided = np.ascontiguousarray(base.transpose(0, 2, 1)).transpose(0, 2, 1)  # (B, C, A) view, not contiguous
    assert not strided.flags["C_CONTIGUOUS"]
    for got, want in zip(fpp.decode_yolo(strided, score_threshold=0.9), ref):
        assert np.array_equal(got.boxes, want.boxes) and np.array_equal(got.index, want.index)
    for got, want in zip(fpp.decode_yolo(base.astype(np.float64), score_threshold=0.9), ref):
        assert np.array_equal(got.index, want.index)


def test_yolo_limits():
    rng = np.random.default_rng(1)
    pred = rng.random((1, 9, 500), dtype=np.float32)
    pred[:, :2] *= 1000
    pred[:, 2:4] = pred[:, 2:4] * 20 + 5
    (full,) = fpp.decode_yolo(pred, score_threshold=0.5, iou_threshold=1.0)
    assert len(full.scores) > 10
    (one,) = fpp.decode_yolo(pred, score_threshold=0.5, iou_threshold=1.0, max_det=1)
    assert one.index.tolist() == full.index[:1].tolist()
    (cut,) = fpp.decode_yolo(pred, score_threshold=0.5, iou_threshold=1.0, max_nms=10)
    assert len(cut.scores) == 10
    assert cut.scores.tolist() == sorted(full.scores.tolist(), reverse=True)[:10]


def test_meta_maps_like_to_original_with_clip():
    meta = fpp.ImageMeta(
        orig_shape=(100, 200), resized_shape=(50, 100), scale=(0.5, 0.5), crop=(0, 0),
        pad=(0, 10, 0, 10), batch_pad=(0, 0), output_shape=(70, 100),
    )
    pred = make_pred([(30, 30, 40, 20, 0.9, 0.1), (5, 15, 20, 20, 0.0, 0.8)])
    (raw,) = fpp.decode_yolo(pred)
    (mapped,) = fpp.decode_yolo(pred, meta=meta)
    assert np.array_equal(mapped.boxes, meta.to_original(raw.boxes, clip=True))
    assert np.array_equal(mapped.scores, raw.scores) and np.array_equal(mapped.index, raw.index)
    batch = fpp.BatchMeta([meta, meta])
    both = fpp.decode_yolo(np.concatenate([pred, pred]), meta=batch)
    assert np.array_equal(both[1].boxes, mapped.boxes)
    with pytest.raises(ValueError, match="meta"):
        fpp.decode_yolo(np.concatenate([pred, pred]), meta=meta)  # one ImageMeta for two images
    with pytest.raises(ValueError, match="meta"):
        fpp.decode_yolo(pred, meta=batch)
    empty = fpp.decode_yolo(make_pred([(50, 50, 20, 20, 0.1, 0.1)]), meta=meta)
    assert empty[0].boxes.shape == (0, 4)


def test_end2end_filters_by_score_class_and_max_det():
    pred = np.array(
        [[[10, 10, 20, 20, 0.9, 3, 1.5], [0, 0, 5, 5, 0.1, 1, 2.5], [30, 30, 40, 40, 0.6, 5, 3.5], [1, 1, 9, 9, 0.7, 3, 4.5]]],
        dtype=np.float32,
    )
    (r,) = fpp.decode_end2end(pred)
    assert r.index.tolist() == [0, 2, 3] and r.class_ids.tolist() == [3, 5, 3]
    assert r.boxes.tolist() == [[10, 10, 20, 20], [30, 30, 40, 40], [1, 1, 9, 9]]  # xyxy as the model gave them
    assert r.extra is not None and r.extra.tolist() == [[1.5], [3.5], [4.5]]
    (r,) = fpp.decode_end2end(pred, classes=[3], max_det=1)
    assert r.index.tolist() == [0]
    (r,) = fpp.decode_end2end(pred[..., :6])
    assert r.extra is None
    with pytest.raises(ValueError, match="x\\[None\\]"):
        fpp.decode_end2end(pred[0])
    with pytest.raises(ValueError, match="columns"):
        fpp.decode_end2end(pred[..., :5])




# ---- YOLO-OBB (rotated=True) ----


def make_obb(rows):
    """rows: (cx, cy, w, h, *class_scores, angle) -> (1, C, A) float32."""
    return make_pred(rows)


def test_rotated_hand_checked():
    pred = make_obb(
        [
            (50, 50, 40, 10, 0.9, 0.0, 0.3),
            (50, 50, 40, 10, 0.8, 0.0, 0.3),  # identical box and class: suppressed
            (50, 50, 40, 10, 0.0, 0.7, 0.3),  # same box, other class: kept
            (50, 50, 40, 10, 0.6, 0.0, 1.5),  # same center, rotated by 1.2 rad: kept (low probiou)
        ]
    )
    (r,) = fpp.decode_yolo(pred, rotated=True)
    assert r.index.tolist() == [0, 2, 3] and r.class_ids.tolist() == [0, 1, 0]
    assert r.boxes.shape == (3, 5) and r.boxes.dtype == np.float32
    assert r.boxes.tolist()[0] == pytest.approx([50, 50, 40, 10, 0.3], rel=1e-6)
    assert r.extra is None
    (a,) = fpp.decode_yolo(pred, rotated=True, class_agnostic=True)
    assert a.index.tolist() == [0, 3]


def test_rotated_needs_a_class_and_an_angle_channel():
    with pytest.raises(ValueError, match="rotated"):
        fpp.decode_yolo(np.zeros((1, 5, 10), np.float32), rotated=True)
    with pytest.raises(ValueError, match="num_classes"):
        fpp.decode_yolo(np.zeros((1, 7, 10), np.float32), rotated=True, num_classes=3)


def test_rotated_meta_keeps_the_angle_and_does_not_clip():
    meta = fpp.ImageMeta(
        orig_shape=(100, 200), resized_shape=(50, 100), scale=(0.5, 0.5), crop=(0, 0),
        pad=(4, 10, 0, 10), batch_pad=(0, 0), output_shape=(70, 104),
    )
    pred = make_obb([(30, 30, 40, 20, 0.9, 0.1, 0.7), (200, 5, 20, 20, 0.0, 0.8, -0.2)])
    (raw,) = fpp.decode_yolo(pred, rotated=True)
    (mapped,) = fpp.decode_yolo(pred, rotated=True, meta=meta)
    want = raw.boxes.copy()
    want[:, 0] = (want[:, 0] - np.float32(4)) / np.float32(0.5)
    want[:, 1] = (want[:, 1] - np.float32(10)) / np.float32(0.5)
    want[:, 2:4] = want[:, 2:4] / np.float32(0.5)
    assert np.array_equal(mapped.boxes, want)  # the second box lies outside the image and is not clipped
    assert mapped.boxes[:, 4].tolist() == raw.boxes[:, 4].tolist()


# ---- review fixes ----


def test_rotated_reads_the_angle_from_the_last_channel_and_keeps_the_channels_between():
    # layout: xywh, 1 class, 2 extra channels, angle
    pred = make_obb([(50, 50, 40, 10, 0.9, 7.0, 8.0, 0.3), (150, 150, 40, 10, 0.8, 9.0, 10.0, 1.0)])
    (r,) = fpp.decode_yolo(pred, rotated=True, num_classes=1)
    assert r.boxes[:, 4].tolist() == pytest.approx([0.3, 1.0], rel=1e-6)
    assert r.extra is not None and r.extra.tolist() == [[7, 8], [9, 10]]


def test_classes_must_fit_in_int64():
    pred = np.zeros((1, 6, 10), np.float32)
    for bad in ([1e30], [2.0**63], np.array([2**63], dtype=np.uint64)):
        with pytest.raises(ValueError, match="int64"):
            fpp.decode_yolo(pred, classes=bad)
        with pytest.raises(ValueError, match="int64"):
            fpp.decode_end2end(np.zeros((1, 3, 6), np.float32), classes=bad)


def test_rotated_max_det_stops_early_and_equals_the_prefix_of_the_full_result():
    rng = np.random.default_rng(3)
    n = 1500
    xy = rng.random((n, 2)) * 400
    pred = np.concatenate([xy, rng.random((n, 2)) * 30 + 10, rng.random((n, 3)) * 0.5 + 0.3, rng.random((n, 1))], 1)
    pred = np.ascontiguousarray(pred.astype(np.float32).T[None])
    (full,) = fpp.decode_yolo(pred, rotated=True, num_classes=3, max_det=10_000)
    assert len(full.scores) > 40
    for k in (1, 7, 40):
        (cut,) = fpp.decode_yolo(pred, rotated=True, num_classes=3, max_det=k)
        assert cut.index.tolist() == full.index[:k].tolist()
        assert np.array_equal(cut.boxes, full.boxes[:k])


def test_non_contiguous_float16_is_converted_in_one_copy(caplog):
    import logging

    base = np.random.default_rng(0).random((1, 12, 50), dtype=np.float32).astype(np.float16)
    strided = np.ascontiguousarray(base.transpose(0, 2, 1)).transpose(0, 2, 1)
    assert not strided.flags["C_CONTIGUOUS"]
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        fpp.decode_yolo(strided)
    assert len([r for r in caplog.records if r.name == "fastpipo"]) == 1
