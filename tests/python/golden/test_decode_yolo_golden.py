"""decode_yolo and decode_end2end against Ultralytics (8.4.222 and 8.4.231) `non_max_suppression` (return_idxs=True).

Selection-only results (boxes after xywh -> xyxy, scores, extra channels, labels, index, order) must be
bit-exact; the only tolerated differences are rows that tie at a `max_nms` cut, where torch's argsort order is
not defined (docs/semantics.md, "v0.13 decoding rules").
"""

import numpy as np
import pytest

import fastpipo as fpp
import versions
from decode_compare import compare

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
nms_mod = pytest.importorskip("ultralytics.utils.nms")


def _ours(function, pred, **kw):
    """FastPiPo's decoder with the `max_det` the installed Ultralytics uses when none is given (300 on 8.4.222, 1000
    from 8.4.231), so both sides cut at the same place whatever the version."""
    kw.setdefault("max_det", versions.ultralytics_max_det())
    return function(pred, **kw)


def _yolo(pred, **kw):
    return _ours(fpp.decode_yolo, pred, **kw)


def _end2end(pred, **kw):
    return _ours(fpp.decode_end2end, pred, **kw)


def make_pred(rng, batch, nc, anchors, extra, levels=0, hot=0.04):
    """(B, 4 + nc + E, A) float32 with overlapping clusters, scores spread out (mostly below 0.25)."""
    n_clusters = max(anchors // 60, 5)
    centers = rng.random((batch, n_clusters, 2)) * [600, 440] + 20
    which = rng.integers(0, n_clusters, (batch, anchors))
    xy = np.take_along_axis(centers, which[..., None], 1) + rng.normal(0, 6, (batch, anchors, 2))
    wh = rng.random((batch, anchors, 2)) * 70 + 8
    scores = rng.random((batch, anchors, nc)) ** 6 * 0.2
    pick = rng.integers(0, nc, (batch, anchors))
    strong = rng.random((batch, anchors)) < hot
    high = rng.random((batch, anchors)) * 0.75 + 0.25
    np.put_along_axis(scores, pick[..., None], np.where(strong, high, 0.1)[..., None], 2)
    if nc > 1:  # a second class above the threshold on some anchors, for multi_label
        pick2 = (pick + 1 + rng.integers(0, nc - 1, (batch, anchors))) % nc
        second = strong & (rng.random((batch, anchors)) < 0.3)
        np.put_along_axis(scores, pick2[..., None], np.where(second, high * 0.8, 0.0)[..., None], 2)
    if levels:
        scores = np.round(scores * levels) / levels
    ex = rng.normal(0, 1, (batch, anchors, extra))
    pred = np.concatenate([xy, wh, scores, ex], 2).astype(np.float32)
    return np.ascontiguousarray(pred.transpose(0, 2, 1))


def reference(pred, **kw):
    kw.setdefault("max_det", versions.ultralytics_max_det())
    out, idx = nms_mod.non_max_suppression(torch.from_numpy(pred.copy()), return_idxs=True, **kw)
    return out, idx


def check(ours, out, idx, nc, extra, near=lambda _i: False, max_ambiguous=0.1):
    ambiguous = 0
    for r, o, i in zip(ours, out, idx):
        o = o.numpy()
        ambiguous += compare(
            r, o[:, :4], o[:, 4], o[:, 5], i.numpy(), near=near,
            ref_extra=o[:, 6:] if extra else None, max_ambiguous=max_ambiguous,
        )
        if extra:
            assert r.extra is not None and r.extra.shape == (len(r.scores), extra)
    return ambiguous


SHAPES = [(2, 1, 8400, 0), (2, 80, 8400, 0), (1, 80, 8400, 32), (1, 80, 33600, 51), (1, 3, 8400, 0)]
OPTIONS = [
    {},
    {"multi_label": True},
    {"class_agnostic": True},
    {"classes": [0, 2, 5]},
    {"max_det": 7},
    {"max_nms": 400},
    {"iou_threshold": 0.3, "score_threshold": 0.4},
    {"multi_label": True, "class_agnostic": True, "max_det": 50},
]


def _ref_kwargs(opts, nc):
    m = {"score_threshold": "conf_thres", "iou_threshold": "iou_thres", "class_agnostic": "agnostic"}
    kw = {m.get(k, k): v for k, v in opts.items()}
    kw["nc"] = nc
    return kw


@pytest.mark.parametrize("opts", OPTIONS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("batch, nc, anchors, extra", SHAPES)
def test_decode_yolo_matches_ultralytics(batch, nc, anchors, extra, opts):
    pred = make_pred(np.random.default_rng(7), batch, nc, anchors, extra)
    if opts.get("classes"):  # keep the filter valid for few-class models
        opts = {**opts, "classes": [c for c in opts["classes"] if c < nc] or [0]}
    out, idx = reference(pred, **_ref_kwargs(opts, nc))
    ours = _yolo(pred, num_classes=nc, **opts)
    assert sum(len(r.scores) for r in ours) > 0
    assert check(ours, out, idx, nc, extra) == 0


def test_decode_yolo_quantized_scores_without_a_cut():
    """Scores rounded to 1/16 (INT8-like): many ties, no max_nms cut. torchvision's NMS sort is stable, so the
    result is exact."""
    pred = make_pred(np.random.default_rng(11), 1, 80, 8400, 0, levels=16, hot=0.08)
    for opts in ({}, {"multi_label": True}):
        out, idx = reference(pred, **_ref_kwargs(opts, 80))
        assert check(_yolo(pred, num_classes=80, **opts), out, idx, 80, 0) == 0


@pytest.mark.parametrize("opts", [{"max_nms": 300}, {"multi_label": True, "max_nms": 600}], ids=str)
def test_decode_yolo_quantized_scores_at_a_max_nms_cut(opts):
    """With a cut, torch's argsort order of tied scores is undefined and decides which tied row survives and the
    NMS order of every tied row: a row that ties with another candidate is ambiguous (counted, not a failure)."""
    pred = make_pred(np.random.default_rng(11), 1, 80, 8400, 0, levels=2048, hot=0.08)
    out, idx = reference(pred, **_ref_kwargs(opts, 80))
    ours = _yolo(pred, num_classes=80, **opts)
    cls = pred[0, 4:84]
    values = cls[cls > 0.25] if opts.get("multi_label") else cls.max(0)[cls.max(0) > 0.25]
    uniq, counts = np.unique(values, return_counts=True)
    tied = set(uniq[counts > 1].tolist())
    assert len(values) > opts["max_nms"]

    def near(anchor):
        return bool(tied & set(cls[:, anchor].tolist()))

    ambiguous = check(ours, out, idx, 80, 0, near, max_ambiguous=0.5)
    print(f"quantized {opts}: {ambiguous} ambiguous row(s) of {len(out[0])}")


def test_yolo_mixed_batch():
    """One image without candidates next to one with thousands (the empty one keeps the right shapes)."""
    rng = np.random.default_rng(5)
    dense = make_pred(rng, 1, 80, 8400, 32, hot=0.3)
    quiet = make_pred(rng, 1, 80, 8400, 32, hot=0.0)
    quiet[:, 4:84] = np.minimum(quiet[:, 4:84], 0.2)
    pred = np.concatenate([quiet, dense, quiet])
    out, idx = reference(pred, nc=80)
    ours = _yolo(pred, num_classes=80)
    assert [len(r.scores) for r in ours][0] == 0 and len(ours[1].scores) > 100
    assert check(ours, out, idx, 80, 32) == 0
    assert ours[0].extra is not None and ours[0].extra.shape == (0, 32)


@pytest.mark.parametrize("extra", [0, 17])
@pytest.mark.parametrize("opts", [{}, {"classes": [1, 3]}, {"max_det": 20}, {"score_threshold": 0.6}], ids=str)
def test_decode_end2end_matches_ultralytics(extra, opts):
    rng = np.random.default_rng(3)
    pred = np.concatenate(
        [
            rng.random((2, 300, 2)) * 300,
            rng.random((2, 300, 2)) * 300 + 300,
            rng.random((2, 300, 1)),
            rng.integers(0, 6, (2, 300, 1)),
            rng.normal(0, 1, (2, 300, extra)),
        ],
        2,
    ).astype(np.float32)
    kw = {"conf_thres": opts.get("score_threshold", 0.25), "max_det": versions.ultralytics_max_det()}
    kw.update({k: v for k, v in opts.items() if k != "score_threshold"})
    out, idx = nms_mod.non_max_suppression(torch.from_numpy(pred), end2end=True, return_idxs=True, **kw)
    ours = _end2end(pred, **opts)
    for r, o, i in zip(ours, out, idx):
        o = o.numpy()
        assert np.array_equal(r.boxes, o[:, :4]) and np.array_equal(r.scores, o[:, 4])
        assert np.array_equal(r.class_ids, o[:, 5].astype(np.int64)) and np.array_equal(r.index, i.numpy())
        if extra:
            assert r.extra is not None and np.array_equal(r.extra, o[:, 6:])


def test_yolo_float16_input_matches_float32_reference():
    pred = make_pred(np.random.default_rng(9), 1, 80, 8400, 0).astype(np.float16)
    out, idx = reference(pred.astype(np.float32), nc=80)
    ours = _yolo(pred, num_classes=80)
    assert check(ours, out, idx, 80, 0) == 0


# ---- YOLO-OBB ----


def make_obb(rng, batch, nc, anchors, hot=0.1):
    n_clusters = max(anchors // 50, 5)
    centers = rng.random((batch, n_clusters, 2)) * [600, 440] + 20
    which = rng.integers(0, n_clusters, (batch, anchors))
    xy = np.take_along_axis(centers, which[..., None], 1) + rng.normal(0, 5, (batch, anchors, 2))
    wh = np.stack([rng.random((batch, anchors)) * 60 + 20, rng.random((batch, anchors)) * 20 + 8], 2)
    angle = rng.random((batch, anchors, 1)) * 1.2 - 0.3
    scores = rng.random((batch, anchors, nc)) ** 6 * 0.2
    pick = rng.integers(0, nc, (batch, anchors))
    strong = rng.random((batch, anchors)) < hot
    high = rng.random((batch, anchors)) * 0.75 + 0.25
    np.put_along_axis(scores, pick[..., None], np.where(strong, high, 0.1)[..., None], 2)
    pred = np.concatenate([xy, wh, scores, angle], 2).astype(np.float32)
    return np.ascontiguousarray(pred.transpose(0, 2, 1))


def _obb_near(pred_img, nc, opts, thr):
    """Anchors that have a pair within 1e-5 of the probiou threshold with another candidate (ambiguous)."""
    from ultralytics.utils.metrics import batch_probiou

    cls_scores = pred_img[4 : 4 + nc]
    best, cls = cls_scores.max(0), cls_scores.argmax(0)
    cand = np.flatnonzero(best > opts.get("score_threshold", 0.25))
    boxes = np.concatenate([pred_img[:4, cand].T, pred_img[4 + nc, cand][:, None]], 1).copy()
    if not opts.get("class_agnostic"):
        boxes[:, :2] += (cls[cand] * 7680).astype(np.float32)[:, None]
    pr = batch_probiou(torch.from_numpy(boxes), torch.from_numpy(boxes)).numpy()
    close = np.abs(pr - thr) < 1e-5
    np.fill_diagonal(close, False)
    bad = set(cand[np.flatnonzero(close.any(0) | close.any(1))].tolist())
    return lambda anchor: anchor in bad


@pytest.mark.parametrize("opts", [{}, {"class_agnostic": True}, {"max_det": 9}, {"classes": [0, 2]}, {"iou_threshold": 0.3}],
                         ids=str)
@pytest.mark.parametrize("batch, nc, anchors", [(2, 1, 3000), (2, 15, 3000)])
def test_decode_yolo_obb_matches_ultralytics(batch, nc, anchors, opts):
    pred = make_obb(np.random.default_rng(4), batch, nc, anchors)
    if opts.get("classes"):  # keep the filter valid for few-class models
        opts = {**opts, "classes": [c for c in opts["classes"] if c < nc] or [0]}
    out, idx = reference(pred, rotated=True, **_ref_kwargs(opts, nc))
    ours = _yolo(pred, rotated=True, num_classes=nc, **opts)
    assert sum(len(r.scores) for r in ours) > 0
    thr = opts.get("iou_threshold", 0.5)
    ambiguous = 0
    for img, r, o, i in zip(pred, ours, out, idx):
        o = o.numpy()
        ambiguous += compare(r, o[:, [0, 1, 2, 3, 6]], o[:, 4], o[:, 5], i.numpy(), near=_obb_near(img, nc, opts, thr))
    print(f"obb {opts} nc={nc}: {ambiguous} ambiguous row(s)")


def test_probiou_ulp_against_ultralytics():
    from ultralytics.utils.metrics import batch_probiou
    from decode_compare import ulp_distance
    from fastpipo._decode_detect import _probiou

    rng = np.random.default_rng(2)
    b = np.concatenate(
        [rng.random((400, 2)) * 30, rng.random((400, 2)) * 40 + 4, rng.random((400, 1)) * 3.1 - 1.5], 1
    ).astype(np.float32)
    ref = batch_probiou(torch.from_numpy(b), torch.from_numpy(b)).numpy()
    mine = _probiou(b, b)
    off = ~np.eye(len(b), dtype=bool)  # identical boxes cancel to ~1e-7 inside the formula: a few 1e-5 apart
    worst = int(ulp_distance(ref, mine)[off].max())
    print(f"probiou: max ulp vs torch {worst} off the diagonal, max abs diff {np.abs(ref - mine)[off].max():.3g}")
    assert np.abs(ref - mine)[off].max() < 1e-5
    assert np.abs(ref - mine).max() < 1e-4


def test_obb_meta_matches_scale_boxes():
    from ultralytics.utils import ops

    meta = fpp.ImageMeta(
        orig_shape=(333, 517), resized_shape=(224, 352), scale=(352 / 517, 224 / 333), crop=(0, 0),
        pad=(0, 48, 0, 48), batch_pad=(0, 0), output_shape=(320, 352),
    )
    pred = make_obb(np.random.default_rng(6), 1, 4, 2000, hot=0.05)
    pred[:, :2] *= 0.5
    (raw,) = _yolo(pred, rotated=True, num_classes=4)
    (mapped,) = _yolo(pred, rotated=True, num_classes=4, meta=meta)
    ref = ops.scale_boxes(
        (320, 352), torch.from_numpy(raw.boxes[:, :4].copy()), (333, 517),
        ratio_pad=((meta.scale[1], meta.scale[0]), (0, 48)), xywh=True,
    ).numpy()
    assert np.array_equal(mapped.boxes[:, :4], ref)
    assert np.array_equal(mapped.boxes[:, 4], raw.boxes[:, 4])


def test_decode_yolo_obb_with_channels_between_the_classes_and_the_angle():
    """Ultralytics takes the angle from the last channel; channels in between come back as `extra`."""
    rng = np.random.default_rng(8)
    nc, between = 3, 2
    base = make_obb(rng, 1, nc, 2500)  # (1, 4 + nc + 1, A), angle last
    mid = rng.normal(0, 1, (1, between, base.shape[2])).astype(np.float32)
    pred = np.concatenate([base[:, :4 + nc], mid, base[:, 4 + nc:]], 1)
    out, idx = reference(pred, rotated=True, nc=nc)
    (ours,) = _yolo(pred, rotated=True, num_classes=nc)
    o = out[0].numpy()  # x, y, w, h, conf, cls, mid..., angle
    ambiguous = compare(
        ours, o[:, [0, 1, 2, 3, -1]], o[:, 4], o[:, 5], idx[0].numpy(),
        near=_obb_near(base[0], nc, {}, 0.5), ref_extra=o[:, 6:-1],
    )
    assert ours.extra is not None and ours.extra.shape == (len(ours.scores), between)
    print(f"obb with extra channels: {ambiguous} ambiguous row(s)")


# ---- pose keypoints: PosePredictor.construct_result (`pred[:, 6:].view(n, K, D)`, `ops.scale_coords`) ----


def _meta(orig, size):
    pre = fpp.Preprocessor(resize=fpp.Letterbox(size), normalize="unit", input_order="rgb", output_order="rgb")
    _, metas = pre([np.zeros((*orig, 3), np.uint8)])
    return metas[0]


@pytest.mark.parametrize("orig, size", [((333, 517), 640), ((480, 640), 640), ((720, 1280), 640), ((1000, 300), 416)])
def test_pose_keypoints_match_scale_coords(orig, size):
    from ultralytics.utils import ops

    rng = np.random.default_rng(11)
    pred = make_pred(rng, 1, 1, 8400, 51, hot=0.02)
    pred[:, 5:] = rng.uniform(-30, size + 30, pred[:, 5:].shape)  # some keypoints fall in the pad or outside
    meta = _meta(orig, size)
    out, idx = reference(pred, nc=1)
    o = out[0].numpy()
    assert len(o) > 5
    kpts = torch.from_numpy(o[:, 6:].copy()).view(len(o), 17, 3)
    ref = ops.scale_coords((size, size), kpts, orig).numpy()
    (raw,) = _yolo(pred, keypoint_shape=(17, 3))
    (ours,) = _yolo(pred, keypoint_shape=(17, 3), meta=meta)
    assert np.array_equal(raw.index, idx[0].numpy())
    assert np.array_equal(raw.keypoints, o[:, 6:].reshape(len(o), 17, 3))
    assert ours.keypoints.dtype == np.float32
    assert np.array_equal(ours.keypoints, ref), np.abs(ours.keypoints - ref).max()


def test_pose_end2end_keypoints_match_scale_coords():
    from ultralytics.utils import ops

    rng = np.random.default_rng(12)
    pred = np.concatenate(
        [
            rng.random((2, 300, 2)) * 300,
            rng.random((2, 300, 2)) * 300 + 300,
            rng.random((2, 300, 1)),
            np.zeros((2, 300, 1)),
            rng.uniform(-20, 660, (2, 300, 51)),
        ],
        2,
    ).astype(np.float32)
    out, idx = nms_mod.non_max_suppression(torch.from_numpy(pred), end2end=True, return_idxs=True, conf_thres=0.4, max_det=versions.ultralytics_max_det())
    metas = [_meta((333, 517), 640), _meta((480, 640), 640)]
    ours = _end2end(pred, score_threshold=0.4, keypoint_shape=(17, 3), meta=fpp.BatchMeta(metas))
    for r, o, i, orig in zip(ours, out, idx, [(333, 517), (480, 640)]):
        o = o.numpy()
        ref = ops.scale_coords((640, 640), torch.from_numpy(o[:, 6:].copy()).view(len(o), 17, 3), orig).numpy()
        assert np.array_equal(r.index, i.numpy()) and np.array_equal(r.keypoints, ref)


def test_default_max_det_is_ultralytics_8_4_231():
    import inspect

    for function in (fpp.decode_yolo, fpp.decode_end2end):
        assert inspect.signature(function).parameters["max_det"].default == 1000
    tiles = inspect.signature(fpp.merge_tiles).parameters
    assert tiles["max_det"].default is None  # resolved to 1000 for semantics="ultralytics" (test_merge_tiles_ultralytics)


@pytest.mark.skipif(versions.ultralytics_max_det() != 1000, reason="the installed Ultralytics defaults to another max_det")
def test_default_cut_matches_the_installed_ultralytics():
    rng = np.random.default_rng(11)
    pred = make_pred(rng, 1, 3, 20000, 0, hot=0.6)
    out, idx = nms_mod.non_max_suppression(torch.from_numpy(pred.copy()), return_idxs=True, iou_thres=0.99, nc=3)
    ours = fpp.decode_yolo(pred, num_classes=3, iou_threshold=0.99)
    assert len(out[0]) == 1000 == len(ours[0].scores)
    assert check(ours, out, idx, 3, 0) == 0
