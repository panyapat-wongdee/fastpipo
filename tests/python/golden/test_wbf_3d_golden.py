"""weighted_boxes_fusion_3d and the native (N, 2, 3) path against ensemble-boxes 1.0.11, bit for bit."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

import fastpipo as fpp  # noqa: E402
from fastpipo import _core  # noqa: E402
from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402
from fastpipo._fusion_nd import _tie_order_nd  # noqa: E402

from ensemble_reference import assert_same, assert_same_run, import_reference, run_recorded  # noqa: E402

eb = import_reference()

CONF_TYPES = ["avg", "max"]


def _both(*args, **kwargs):
    ref = run_recorded(eb.weighted_boxes_fusion_3d, *args, **kwargs)
    got = run_recorded(fpp_eb.weighted_boxes_fusion_3d, *args, **kwargs)
    assert_same_run(ref, got, ties=False)
    return ref[0]


def _weights(kind, n_models):
    return None if kind is None else list(np.random.default_rng(11).random(n_models) * 2 + 0.25)


@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("allows_overflow", [False, True])
@pytest.mark.parametrize("weights", [None, "random"])
@pytest.mark.parametrize("skip_box_thr", [0.0, 0.3])
@pytest.mark.parametrize("out_of_range", [False, True])
@pytest.mark.parametrize("size", [(300, 3), (2000, 2)])
def test_3d_matches(conf_type, allows_overflow, weights, skip_box_thr, out_of_range, size):
    b, s, l = synthetic.ensemble_3d_lists(size[0], size[1], seed=1, out_of_range=out_of_range)
    _both(b, s, l, weights=_weights(weights, size[1]), iou_thr=0.4, skip_box_thr=skip_box_thr,
          conf_type=conf_type, allows_overflow=allows_overflow)


@pytest.mark.parametrize("thr", [0.4, -2.0])
@pytest.mark.parametrize("big", [2**24 + 1, 2**53 + 1])
def test_3d_large_labels_match(thr, big):
    # a joined cluster stores its label in float32 and is skipped for a box whose float64 label differs
    rng = np.random.default_rng(3)
    labels = rng.choice([big, big + 2, big + 4, 5], 60)
    b, s, _ = synthetic.ensemble_3d_lists(60, 3, seed=4)
    _both(b, s, [labels, labels, labels], iou_thr=thr)


def _zero_case(name):
    a = [0.1, 0.1, 0.1, 0.5, 0.5, 0.5]
    a2 = [0.11, 0.1, 0.1, 0.51, 0.5, 0.5]
    far = [0.6, 0.6, 0.6, 0.9, 0.9, 0.9]
    far2 = [0.605, 0.6, 0.6, 0.895, 0.9, 0.9]
    if name == "mixed":
        boxes = [[a, far], [a2], [far2]]
        scores = [[0.0, 0.7], [0.0], [0.5]]
    elif name == "pair":
        boxes = [[a], [a2]]
        scores = [[0.0], [0.0]]
    else:  # three zero-score boxes that all join at a negative threshold
        boxes = [[a, far], [a2]]
        scores = [[0.0, 0.0], [0.0]]
    return boxes, scores, [[0] * len(x) for x in boxes]


@pytest.mark.parametrize("thr", [0.55, -0.5])
@pytest.mark.parametrize("case", ["mixed", "pair", "three"])
def test_3d_zero_score_matches(thr, case):
    boxes, scores, labels = _zero_case(case)
    _both(boxes, scores, labels, iou_thr=thr)


@pytest.mark.parametrize("kind", ["float32", "int64", "float16", "zero_sum"])
@pytest.mark.parametrize("conf_type", CONF_TYPES)
def test_3d_weight_dtypes_match(kind, conf_type):
    b, s, l = synthetic.ensemble_3d_lists(120, 2, seed=5)
    weights = {
        "float32": np.array([0.3, 0.7], np.float32),
        "int64": np.array([3, 7]),
        "float16": np.array([0.3, 0.7], np.float16),
        "zero_sum": np.array([0.5, -0.5]),
    }[kind]
    _both(b, s, l, weights=weights, iou_thr=0.4, conf_type=conf_type)


_BOX = [0.1, 0.1, 0.1, 0.5, 0.5, 0.5]
_FAR = [0.6, 0.6, 0.6, 0.9, 0.9, 0.9]


@pytest.mark.parametrize(
    "case",
    ["all_joined", "one_singleton", "two_labels_mixed"],
)
def test_3d_output_dtype_matches(case):
    boxes, scores, labels = {
        "all_joined": ([[_BOX], [_BOX]], [[0.9], [0.8]], [[0], [0]]),
        "one_singleton": ([[_BOX, _FAR], [_BOX]], [[0.9, 0.7], [0.8]], [[0, 0], [0]]),
        "two_labels_mixed": ([[_BOX, _FAR], [_BOX]], [[0.9, 0.7], [0.8]], [[0, 1], [0]]),
    }[case]
    ref = _both(boxes, scores, labels)
    expected = np.float32 if case == "all_joined" else np.float64
    assert ref[0].dtype == expected


@pytest.mark.parametrize("form", ["list", "array"])
def test_3d_zero_size_warning_text_matches(form):
    rows = [[0.2, 0.2, 0.2, 0.2, 0.4, 0.4], [0.1, 0.1, 0.1, 0.4, 0.4, 0.4], [0.5, 0.5, 0.5, 0.6, 0.6, 0.5]]
    boxes = [rows if form == "list" else np.array(rows)]
    _both(boxes, [[0.9, 0.8, 0.7]], [[0, 0, 0]])


def test_3d_swap_and_clamp_warnings_match():
    boxes = [np.array([
        [0.5, 0.5, 0.5, 0.1, 0.1, 0.1],
        [-0.2, -0.2, -0.2, 1.5, 1.5, 1.5],
        [1.2, 1.2, 1.2, 1.4, 1.4, 1.4],
        [-0.3, 0.1, 0.2, -0.1, 0.4, 0.6],
        [0.3, 0.3, 0.3, 0.6, 0.6, 0.6],
    ])]
    _both(boxes, [np.array([0.9, 0.8, 0.7, 0.6, 0.5])], [np.array([0, 0, 1, 1, 0])])


def test_3d_unknown_conf_type_falls_back_to_avg():
    b, s, l = synthetic.ensemble_3d_lists(100, 2, seed=8)
    with _quiet():
        ref = eb.weighted_boxes_fusion_3d(b, s, l, conf_type="nope")
        got = fpp_eb.weighted_boxes_fusion_3d(b, s, l, conf_type="nope")
        avg = fpp_eb.weighted_boxes_fusion_3d(b, s, l, conf_type="avg")
    assert_same(ref, got)
    assert_same(avg, got)
    boxes = np.concatenate(b).reshape(-1, 2, 3)
    with pytest.raises(ValueError):
        fpp.weighted_boxes_fusion(boxes, np.concatenate(s), conf_type="nope")


class _quiet:
    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore")

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


@pytest.mark.parametrize("conf_type", ["box_and_model_avg", "absent_model_aware_avg"])
def test_3d_native_rejects_box_and_model_avg(conf_type):
    boxes = np.array([[[0.1, 0.1, 0.1], [0.5, 0.5, 0.5]]])
    with pytest.raises(ValueError):
        fpp.weighted_boxes_fusion(boxes, np.array([0.5]), conf_type=conf_type)


def test_3d_native_rejects_what_the_reference_has_no_rule_for():
    boxes = np.array([[[0.1, 0.1, 0.1], [0.5, 0.5, 0.5]]])
    scores = np.array([0.5])
    with pytest.raises(ValueError):
        fpp.weighted_boxes_fusion(boxes, scores, semantics="supervision")
    with pytest.raises(ValueError):
        fpp.weighted_boxes_fusion(boxes, scores, metric="ios")
    with pytest.raises(ValueError):
        fpp.weighted_boxes_fusion(boxes, scores, num_models=2)
    with pytest.raises(ValueError):
        fpp.weighted_boxes_fusion(boxes, scores, clustering="seed")
    with pytest.raises(ValueError):
        fpp.weighted_boxes_fusion(np.where(boxes > 0.3, np.nan, boxes), scores)


@pytest.mark.parametrize("conf_type", CONF_TYPES)
def test_3d_native_matches_dropin(conf_type):
    b, s, l = synthetic.ensemble_3d_lists(400, 3, seed=6)
    weights = [1.0, 0.6, 1.4]
    ref_boxes, ref_scores, ref_labels = fpp_eb.weighted_boxes_fusion_3d(
        b, s, l, weights=weights, iou_thr=0.4, conf_type=conf_type
    )
    result = fpp.weighted_boxes_fusion(
        np.concatenate(b).reshape(-1, 2, 3), np.concatenate(s), np.concatenate(l),
        iou_threshold=0.4, conf_type=conf_type,
        model_ids=np.repeat(np.arange(3), 400), model_weights=weights,
    )
    assert result.boxes.shape == (len(ref_boxes), 2, 3) and result.boxes.dtype == np.float64
    assert np.array_equal(result.boxes.reshape(-1, 6), ref_boxes.astype(np.float64))
    assert np.array_equal(result.scores, ref_scores.astype(np.float64))
    assert result.class_ids.dtype == np.int64
    assert np.array_equal(result.class_ids, ref_labels.astype(np.int64))


@pytest.mark.parametrize("pair_search", [0, 1, 2])
def test_3d_pair_search_identical(pair_search):
    b, s, l = synthetic.ensemble_3d_lists(500, 3, seed=7)
    boxes = np.concatenate(b)
    scores = np.concatenate(s)
    labels = np.concatenate(l).astype(np.int64)
    weights = np.ones(len(boxes))
    order = _tie_order_nd(boxes, scores, labels).astype(np.int64)

    def run(search):
        return _core.eb_fuse_nd(3, boxes, scores, weights, labels, order, 0.4, False, False, search)

    base, other = run(2), run(pair_search)
    for x, y in zip(base, other):
        assert np.array_equal(x, y, equal_nan=True)


@pytest.mark.parametrize("thr", [-0.3, -0.9])
def test_3d_negative_threshold_matches(thr):
    b, s, l = synthetic.ensemble_3d_lists(150, 3, seed=9)
    _both(b, s, l, iou_thr=thr)


@pytest.mark.parametrize("decimals", [1, 2])
@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("size", [(300, 3), (2000, 2)])
def test_3d_tied_scores_match(decimals, conf_type, size):
    # many equal scores: the drop-in orders them with the reference's own argsort calls, so it matches exactly
    b, s, l = synthetic.ensemble_3d_lists(size[0], size[1], seed=3)
    s = [np.round(x, decimals) for x in s]
    _both(b, s, l, iou_thr=0.4, conf_type=conf_type)


_A = [0.1, 0.1, 0.1, 0.5, 0.5, 0.5]
_B = [0.11, 0.1, 0.1, 0.51, 0.5, 0.5]
_C = [0.6, 0.6, 0.6, 0.9, 0.9, 0.9]


def test_3d_float32_sum_overflow_warnings_match():
    # 3e38 * 0.5 + 3e38 * 0.51 does not fit float32: "overflow encountered in add", then inf and NaN rows
    _both([[_A, _C], [_B]], [[3e38, 0.5], [3e38]], [[0, 0], [0]], iou_thr=0.5)


def test_3d_float64_total_overflow_warnings_match():
    _both([[_A], [_B]], [[1.5e308], [1.5e308]], [[0], [0]], iou_thr=0.5)


@pytest.mark.parametrize("weights", [[2.0, 2.0], np.array([2.0, 2.0], np.float32), np.array([2.0, 2.0], np.float16),
                                     np.array([2, 2])])
def test_3d_score_times_weight_overflow_warnings_match(weights):
    # the product score * weight overflows (float16 weights: 6e4 * 2 > 65504; float64: 1e308 * 2). The reference
    # warns while it prefilters, after the swap, clamp and zero-size warnings of the same box.
    score = 6e4 if np.asarray(weights).dtype == np.float16 else (3e38 if np.asarray(weights).dtype == np.float32 else 1e308)
    swapped = [0.3, 0.1] if 3 == 1 else [0.3, 0.1, 0.1, 0.1, 0.5, 0.5]
    boxes = [[_A, swapped, _C], [_B]]  # the overflow of the first box comes before the swap warning of the second
    _both(boxes, [[score, 0.9, 0.5], [0.7]], [[0, 0, 0], [0]], weights=weights, iou_thr=0.5)
