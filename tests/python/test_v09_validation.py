"""v0.9 input validation of the native API (N = 0 from lists, numeric dtypes, strict booleans).

The drop-ins (`fastpipo.ensemble_boxes`, `fastpipo.sahi`, `fastpipo.supervision`) keep their reference library's
handling of truthy options; the tests at the end pin that."""

import dataclasses
import warnings

import numpy as np
import pytest

import fastpipo as fpp

BOXES = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=np.float32)
SCORES = np.array([0.9, 0.8, 0.7], dtype=np.float32)
CLASSES = np.array([0, 0, 1], dtype=np.int64)


def _meta():
    return fpp.ImageMeta((10, 10), (10, 10), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (10, 10))


# Each entry calls one native function with (boxes, scores).
FUNCTIONS = {
    "nms": lambda b, s: fpp.nms(b, s).keep,
    "greedy_nmm": lambda b, s: fpp.greedy_nmm(b, s),
    "nmm": lambda b, s: fpp.nmm(b, s),
    "soft_nms": lambda b, s: fpp.soft_nms(b, s),
    "weighted_boxes_fusion": lambda b, s: fpp.weighted_boxes_fusion(b, s),
    "non_maximum_weighted": lambda b, s: fpp.non_maximum_weighted(b, s),
    "merge_tiles": lambda b, s: fpp.merge_tiles(b, s, None, tile_counts=[len(np.asarray(s))], tiles=[[0, 0]]),
}


def _arrays(result):
    if isinstance(result, np.ndarray):
        return [result]
    if dataclasses.is_dataclass(result):
        out = []
        for f in dataclasses.fields(result):
            v = getattr(result, f.name)
            if isinstance(v, np.ndarray):
                out.append(v)
            elif dataclasses.is_dataclass(v):
                out.extend(_arrays(v))
        return out
    return []


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_empty_list_is_n_zero(name):
    f = FUNCTIONS[name]
    from_lists = f([], [])
    from_arrays = f(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    a, b = _arrays(from_lists), _arrays(from_arrays)
    assert a and len(a) == len(b)
    for x, y in zip(a, b):
        assert x.shape == y.shape, (x.shape, y.shape)
    assert all(x.shape[0] == 0 or x.ndim == 0 for x in a if x.shape != (1,))


def test_empty_np_array_of_shape_0_is_n_zero():
    assert fpp.nms(np.array([]), np.array([])).keep.shape == (0,)


def test_empty_list_in_image_meta():
    m = _meta()
    assert m.to_original([]).shape == (0, 4)
    assert m.to_input([]).shape == (0, 4)
    assert fpp.BatchMeta([m]).to_original([], image_index=[]).shape == (0, 4)


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
@pytest.mark.parametrize(
    "bad",
    [
        np.array([1 + 1j, 2, 3]),
        np.array(["a", "b", "c"]),
        np.array([None, None, None], dtype=object),
        np.array([True, False, True]),
    ],
    ids=["complex", "str", "object", "bool"],
)
def test_non_numeric_scores_raise_type_error(name, bad):
    with pytest.raises(TypeError, match="scores"):
        FUNCTIONS[name](BOXES, bad)


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
@pytest.mark.parametrize("kind", ["complex", "str", "object", "bool"])
def test_non_numeric_boxes_raise_type_error(name, kind):
    bad = {
        "complex": BOXES.astype(np.complex64),
        "str": BOXES.astype(str),
        "object": BOXES.astype(object),
        "bool": BOXES.astype(bool),
    }[kind]
    with pytest.raises(TypeError, match="boxes"):
        FUNCTIONS[name](bad, SCORES)


def test_non_numeric_meta_boxes_raise_type_error():
    with pytest.raises(TypeError, match="boxes"):
        _meta().to_original(BOXES.astype(bool))


@pytest.mark.parametrize("name", ["nms", "greedy_nmm", "nmm", "weighted_boxes_fusion"])
def test_lists_int_and_float16_still_work(name):
    f = FUNCTIONS[name]
    want = _arrays(f(BOXES, SCORES))
    variants = [
        (BOXES.tolist(), SCORES.tolist()),
        (BOXES.astype(np.int32), SCORES),
        (BOXES.astype(np.float16), SCORES.astype(np.float16)),
        (BOXES.astype(np.int64), (SCORES * 100).astype(np.int64)),  # integer scores: order is kept
    ]
    for b, s in variants[:3]:
        got = _arrays(f(b, s))
        assert [x.shape for x in got] == [x.shape for x in want]
    got = _arrays(f(*variants[3]))
    assert [x.shape for x in got] == [x.shape for x in want]


BOOL_CALLS = {
    "nms": lambda v: fpp.nms(BOXES, SCORES, CLASSES, class_agnostic=v).keep,
    "greedy_nmm": lambda v: fpp.greedy_nmm(BOXES, SCORES, CLASSES, class_agnostic=v),
    "nmm": lambda v: fpp.nmm(BOXES, SCORES, CLASSES, class_agnostic=v),
    "soft_nms": lambda v: fpp.soft_nms(BOXES, SCORES, CLASSES, class_agnostic=v),
    "merge_tiles": lambda v: fpp.merge_tiles(BOXES, SCORES, CLASSES, tile_counts=[3], tiles=[[0, 0]], class_agnostic=v),
    "weighted_boxes_fusion": lambda v: fpp.weighted_boxes_fusion(
        BOXES / 100.0, SCORES, CLASSES, semantics="ensemble_boxes", allows_overflow=v
    ),
    "to_original": lambda v: _meta().to_original(BOXES, clip=v),
    "per_image": lambda v: fpp.Normalize.per_image(per_channel=v),
    "tiles": lambda v: fpp.Tiles(np.array([[0, 0, 10, 10]]), (10, 10), "sahi", has_full_image=v),
    "letterbox": lambda v: fpp.Letterbox(64, square=v),
}


@pytest.mark.parametrize("name", sorted(BOOL_CALLS))
@pytest.mark.parametrize("value", ["no", 1, 0, "", None, 0.0], ids=repr)
def test_truthy_options_raise_type_error(name, value):
    with pytest.raises(TypeError, match="bool"):
        BOOL_CALLS[name](value)


@pytest.mark.parametrize("name", sorted(BOOL_CALLS))
@pytest.mark.parametrize("value", [True, False, np.True_, np.False_])
def test_real_booleans_are_accepted(name, value):
    BOOL_CALLS[name](value)


def test_drop_in_ensemble_boxes_keeps_truthy_allows_overflow():
    eb = pytest.importorskip("ensemble_boxes")
    from fastpipo import ensemble_boxes as fpp_eb

    boxes = [np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.52, 0.5]])]
    scores = [np.array([0.9, 0.8])]
    labels = [np.array([0, 0])]
    ref = eb.weighted_boxes_fusion(boxes, scores, labels, allows_overflow=1)
    got = fpp_eb.weighted_boxes_fusion(boxes, scores, labels, allows_overflow=1)
    for r, g in zip(ref, got):
        assert np.array_equal(r, g)


def test_drop_in_sahi_keeps_truthy_class_agnostic():
    pytest.importorskip("sahi")
    from sahi.postprocess.combine import NMSPostprocess

    from fastpipo.sahi import FastNMSPostprocess

    arr = np.concatenate([BOXES, SCORES[:, None], CLASSES[:, None].astype(np.float32)], axis=1)
    from sahi.prediction import ObjectPrediction

    def preds(a):
        return [
            ObjectPrediction(bbox=[float(r[0]), float(r[1]), float(r[2]), float(r[3])], category_id=int(r[5]),
                             category_name=str(int(r[5])), score=float(r[4]))
            for r in a
        ]

    ref = NMSPostprocess(match_threshold=0.5, match_metric="IOU", class_agnostic=1)(preds(arr))
    got = FastNMSPostprocess(match_threshold=0.5, match_metric="IOU", class_agnostic=1)(preds(arr))
    assert [p.score.value for p in ref] == [p.score.value for p in got]


@pytest.mark.parametrize("semantics", ["ensemble_boxes"])
def test_zero_scores_follow_reference(semantics):
    """All-zero scores: ensemble-boxes divides by a zero total and returns NaN boxes with a RuntimeWarning.
    The native function reproduces that (it is the documented reference behavior, not a FastPiPo choice)."""
    eb = pytest.importorskip("ensemble_boxes")
    # All scores tie, so the visit order is the tie rule. Rows are listed by descending coordinates, which makes
    # FastPiPo's rule (smallest coordinates first) visit the rows in the order of the reference's argsort (last first).
    boxes = np.array([[0.7, 0.7, 0.9, 0.9], [0.12, 0.1, 0.52, 0.5], [0.1, 0.1, 0.5, 0.5]])
    scores = np.zeros(3)
    with warnings.catch_warnings(record=True) as w_ref:
        warnings.simplefilter("always")
        ref = eb.weighted_boxes_fusion([boxes], [scores], [np.zeros(3)], iou_thr=0.5)
    with warnings.catch_warnings(record=True) as w_got:
        warnings.simplefilter("always")
        got = fpp.weighted_boxes_fusion(boxes, scores, None, threshold=0.5, semantics=semantics)
    assert np.isnan(ref[0]).any()
    assert np.array_equal(got.boxes, ref[0], equal_nan=True)
    assert any(issubclass(w.category, RuntimeWarning) for w in w_ref)
    assert any(issubclass(w.category, RuntimeWarning) for w in w_got)
    with warnings.catch_warnings(record=True) as w_nmw:
        warnings.simplefilter("always")
        nmw_ref = eb.non_maximum_weighted([boxes], [scores], [np.zeros(3)], iou_thr=0.5)
        nmw_got = fpp.non_maximum_weighted(boxes, scores, None, threshold=0.5)
    assert np.array_equal(nmw_got.boxes, nmw_ref[0], equal_nan=True)


# ---- the same dtypes in the decoders of class scores and masks (v0.24) ----

_MAPS = np.ones((2, 10, 10), np.float32)
_CORNERS = np.array([[[0, 0], [10, 0], [10, 5], [0, 5]], [[1, 0], [11, 0], [11, 5], [1, 5]]], np.float32)
_NUMERIC_ARGUMENTS = {
    "logits-classify": (np.ones(3), lambda a: fpp.classify(a, activation="softmax")),
    "logits-semantic": (_MAPS, lambda a: fpp.semantic_masks(a, _meta())),
    "masks-resize": (_MAPS, lambda a: fpp.resize_masks(a, _meta(), threshold=0.5)),
    "masks-paste": (_MAPS, lambda a: fpp.paste_masks(a, BOXES[:2], (10, 10), threshold=0.5)),
    "boxes-paste": (BOXES[:2], lambda a: fpp.paste_masks(_MAPS, a, (10, 10), threshold=0.5)),
    "protos": (_MAPS, lambda a: fpp.masks_from_prototypes(a, np.ones((2, 2)), BOXES[:2], _meta())),
    "coefficients": (np.ones((2, 2)), lambda a: fpp.masks_from_prototypes(_MAPS, a, BOXES[:2], _meta())),
    "boxes-protos": (BOXES[:2], lambda a: fpp.masks_from_prototypes(_MAPS, np.ones((2, 2)), a, _meta())),
    "weight_boxes": (BOXES[:2], lambda a: fpp.greedy_nmm(_CORNERS, SCORES[:2], weight_boxes=a)),
}
_BINARY_MASKS = ("masks-resize", "masks-paste")


@pytest.mark.parametrize("name", _NUMERIC_ARGUMENTS)
def test_non_numeric_arrays_raise(name):
    good, call = _NUMERIC_ARGUMENTS[name]
    call(good)
    bad = [good + 0j, np.full(good.shape, "1.0"), good.astype(object), np.zeros(good.shape, "M8[s]")]
    if name not in _BINARY_MASKS:
        bad.append(good > 0)
    for values in bad:
        with pytest.raises(TypeError, match=name.split("-")[0]):
            call(values)


@pytest.mark.parametrize("name", _BINARY_MASKS)
def test_binary_masks_may_be_bool(name):
    good, call = _NUMERIC_ARGUMENTS[name]
    assert np.array_equal(call(good > 0), call(good))
