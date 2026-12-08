"""decode_yolo and decode_end2end against Ultralytics 8.4.222 `non_max_suppression` (return_idxs=True).

Selection-only results (boxes after xywh -> xyxy, scores, extra channels, labels, index, order) must be
bit-exact; the only tolerated differences are rows that tie at a `max_nms` cut, where torch's argsort order is
not defined (docs/semantics.md, "v0.13 decoding rules").
"""

import numpy as np
import pytest

import fastpipo as fpp
from decode_compare import compare

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
nms_mod = pytest.importorskip("ultralytics.utils.nms")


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
    out, idx = nms_mod.non_max_suppression(torch.from_numpy(pred.copy()), return_idxs=True, **kw)
    return out, idx


def check(ours, out, idx, nc, extra, near=lambda _i: False):
    ambiguous = 0
    for r, o, i in zip(ours, out, idx):
        o = o.numpy()
        ambiguous += compare(
            r, o[:, :4], o[:, 4], o[:, 5], i.numpy(), near=near,
            ref_extra=o[:, 6:] if extra else None,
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
    if opts.get("classes") and max(opts["classes"]) >= nc:
        pytest.skip("class filter beyond the class count")
    out, idx = reference(pred, **_ref_kwargs(opts, nc))
    ours = fpp.decode_yolo(pred, num_classes=nc, **opts)
    assert sum(len(r.scores) for r in ours) > 0
    assert check(ours, out, idx, nc, extra) == 0


def test_decode_yolo_quantized_scores_without_a_cut():
    """Scores rounded to 1/16 (INT8-like): many ties, no max_nms cut. torchvision's NMS sort is stable, so the
    result is exact."""
    pred = make_pred(np.random.default_rng(11), 1, 80, 8400, 0, levels=16, hot=0.08)
    for opts in ({}, {"multi_label": True}):
        out, idx = reference(pred, **_ref_kwargs(opts, 80))
        assert check(fpp.decode_yolo(pred, num_classes=80, **opts), out, idx, 80, 0) == 0


@pytest.mark.parametrize("opts", [{"max_nms": 300}, {"multi_label": True, "max_nms": 600}], ids=str)
def test_decode_yolo_quantized_scores_at_a_max_nms_cut(opts):
    """With a cut, torch's argsort order of tied scores is undefined and decides which tied row survives and the
    NMS order of every tied row: a row that ties with another candidate is ambiguous (counted, not a failure)."""
    pred = make_pred(np.random.default_rng(11), 1, 80, 8400, 0, levels=2048, hot=0.08)
    out, idx = reference(pred, **_ref_kwargs(opts, 80))
    ours = fpp.decode_yolo(pred, num_classes=80, **opts)
    cls = pred[0, 4:84]
    values = cls[cls > 0.25] if opts.get("multi_label") else cls.max(0)[cls.max(0) > 0.25]
    uniq, counts = np.unique(values, return_counts=True)
    tied = set(uniq[counts > 1].tolist())
    assert len(values) > opts["max_nms"]

    def near(anchor):
        return bool(tied & set(cls[:, anchor].tolist()))

    ambiguous = check(ours, out, idx, 80, 0, near)
    print(f"quantized {opts}: {ambiguous} ambiguous row(s) of {len(out[0])}")


def test_yolo_mixed_batch():
    """One image without candidates next to one with thousands (the empty one keeps the right shapes)."""
    rng = np.random.default_rng(5)
    dense = make_pred(rng, 1, 80, 8400, 32, hot=0.3)
    quiet = make_pred(rng, 1, 80, 8400, 32, hot=0.0)
    quiet[:, 4:84] = np.minimum(quiet[:, 4:84], 0.2)
    pred = np.concatenate([quiet, dense, quiet])
    out, idx = reference(pred, nc=80)
    ours = fpp.decode_yolo(pred, num_classes=80)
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
    kw = {"conf_thres": opts.get("score_threshold", 0.25)}
    kw.update({k: v for k, v in opts.items() if k != "score_threshold"})
    out, idx = nms_mod.non_max_suppression(torch.from_numpy(pred), end2end=True, return_idxs=True, **kw)
    ours = fpp.decode_end2end(pred, **opts)
    for r, o, i in zip(ours, out, idx):
        o = o.numpy()
        assert np.array_equal(r.boxes, o[:, :4]) and np.array_equal(r.scores, o[:, 4])
        assert np.array_equal(r.class_ids, o[:, 5].astype(np.int64)) and np.array_equal(r.index, i.numpy())
        if extra:
            assert r.extra is not None and np.array_equal(r.extra, o[:, 6:])


def test_yolo_float16_input_matches_float32_reference():
    pred = make_pred(np.random.default_rng(9), 1, 80, 8400, 0).astype(np.float16)
    out, idx = reference(pred.astype(np.float32), nc=80)
    ours = fpp.decode_yolo(pred, num_classes=80)
    assert check(ours, out, idx, 80, 0) == 0
