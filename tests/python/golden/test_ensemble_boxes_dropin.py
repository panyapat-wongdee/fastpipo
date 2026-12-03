import inspect
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402

from ensemble_reference import assert_same, assert_same_modulo_ties, import_reference  # noqa: E402

eb = import_reference()

CONF_TYPES = ["avg", "max", "box_and_model_avg", "absent_model_aware_avg"]
IMPLEMENTED = [
    "weighted_boxes_fusion",
    "non_maximum_weighted",
    "nms_method",
    "nms",
    "soft_nms",
    "weighted_boxes_fusion_experimental",
]


@pytest.fixture(autouse=True)
def _quiet(capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _weights(kind, n_models):
    if kind is None:
        return None
    return list(np.random.default_rng(11).random(n_models) * 2 + 0.25)


def _both(name, *args, **kwargs):
    ref = getattr(eb, name)(*args, **kwargs)
    got = getattr(fpp_eb, name)(*args, **kwargs)
    if name in ("soft_nms", "nms_method", "nms"):
        assert_same(ref, got)  # their order is deterministic or follows the tie rule
    else:
        assert_same_modulo_ties(ref, got)
    return ref


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_eb_signatures_match(name):
    assert inspect.signature(getattr(fpp_eb, name)) == inspect.signature(getattr(eb, name))


@pytest.mark.parametrize("name", ["weighted_boxes_fusion_3d", "weighted_boxes_fusion_1d",
                                  "weighted_boxes_fusion_rotated", "weighted_boxes_fusion_quadrangle"])
def test_eb_forwarder_signatures_match(name):
    assert inspect.signature(getattr(fpp_eb, name)) == inspect.signature(getattr(eb, name))


@pytest.mark.parametrize("conf_type", CONF_TYPES)
@pytest.mark.parametrize("allows_overflow", [False, True])
@pytest.mark.parametrize("weights", [None, "random"])
@pytest.mark.parametrize("skip_box_thr", [0.0, 0.3])
@pytest.mark.parametrize("out_of_range", [False, True])
@pytest.mark.parametrize("size", [(300, 3), (2000, 2)])
def test_eb_wbf_matches(conf_type, allows_overflow, weights, skip_box_thr, out_of_range, size):
    b, s, l = synthetic.ensemble_lists(size[0], size[1], seed=1, out_of_range=out_of_range)
    _both("weighted_boxes_fusion", b, s, l, weights=_weights(weights, size[1]), iou_thr=0.55,
          skip_box_thr=skip_box_thr, conf_type=conf_type, allows_overflow=allows_overflow)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("weights", [None, "random"])
@pytest.mark.parametrize("out_of_range", [False, True])
def test_eb_nmw_matches(dtype, weights, out_of_range):
    b, s, l = synthetic.ensemble_lists(500, 3, seed=2, out_of_range=out_of_range, dtype=dtype)
    _both("non_maximum_weighted", b, s, l, weights=_weights(weights, 3), iou_thr=0.5, skip_box_thr=0.1)


@pytest.mark.parametrize("conf_type", ["avg", "box_and_model_avg", "absent_model_aware_avg"])
@pytest.mark.parametrize("skip_checks", [False, True])
@pytest.mark.parametrize("allows_overflow", [False, True])
@pytest.mark.parametrize("weights", [None, "random"])
def test_eb_experimental_matches(conf_type, skip_checks, allows_overflow, weights):
    b, s, l = synthetic.ensemble_lists(400, 3, seed=3, out_of_range=not skip_checks)
    _both("weighted_boxes_fusion_experimental", b, s, l, weights=_weights(weights, 3), iou_thr=0.5,
          skip_box_thr=0.2, conf_type=conf_type, allows_overflow=allows_overflow, skip_checks=skip_checks)


@pytest.mark.parametrize("method", [1, 2, 0])
@pytest.mark.parametrize("thresh", [0.001, -1.0, 0.4])
@pytest.mark.parametrize("weights", [None, "random"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("out_of_range", [False, True])
def test_eb_soft_nms_matches(method, thresh, weights, dtype, out_of_range):
    b, s, l = synthetic.ensemble_lists(300, 3, seed=4, out_of_range=out_of_range, dtype=dtype)
    _both("soft_nms", b, s, l, method=method, iou_thr=0.3, sigma=0.5, thresh=thresh, weights=_weights(weights, 3))
    _both("nms_method", b, s, l, method=method, iou_thr=0.3, sigma=0.7, thresh=thresh, weights=_weights(weights, 3))


@pytest.mark.parametrize("weights", [None, "random"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("out_of_range", [False, True])
@pytest.mark.parametrize("iou_thr", [0.0, 0.4, 0.9])
def test_eb_nms_matches(weights, dtype, out_of_range, iou_thr):
    b, s, l = synthetic.ensemble_lists(800, 3, seed=5, out_of_range=out_of_range, dtype=dtype)
    _both("nms", b, s, l, iou_thr=iou_thr, weights=_weights(weights, 3))
    _both("nms_method", b, s, l, method=3, iou_thr=iou_thr, weights=_weights(weights, 3))


@pytest.mark.parametrize("fn", ["soft_nms", "nms"])
@pytest.mark.parametrize("dtype", [np.float16, np.int32, np.int64, np.uint8])
def test_eb_unusual_box_dtypes_match(fn, dtype):
    b, s, l = synthetic.ensemble_lists(200, 2, seed=6)
    if np.issubdtype(dtype, np.floating):
        b = [x.astype(dtype) for x in b]
    else:  # integer boxes clamp to 0 or 1, so only [0, 0, 1, 1] survives: put some in
        b = [np.where((np.arange(len(x)) % 5 == 0)[:, None], np.array([0, 0, 1, 1]), np.round(x)).astype(dtype) for x in b]
    ref_err = got_err = None
    try:
        ref = getattr(eb, fn)(b, s, l)
    except Exception as exc:  # noqa: BLE001
        ref_err = exc
    try:
        got = getattr(fpp_eb, fn)(b, s, l)
    except Exception as exc:  # noqa: BLE001
        got_err = exc
    if ref_err is not None:
        assert type(got_err) is type(ref_err)
        assert str(got_err) == str(ref_err)
    else:
        assert got_err is None
        assert_same(ref, got)


def test_eb_reference_failures():
    b, s, l = synthetic.ensemble_lists(60, 2, seed=7)
    with pytest.raises(IndexError):
        eb.weighted_boxes_fusion_experimental(b, s, l, conf_type="max")
    with pytest.raises(IndexError):
        fpp_eb.weighted_boxes_fusion_experimental(b, s, l, conf_type="max")
    # a label emptied by skip_box_thr
    labels = [np.where(np.arange(60) < 5, 7, x) for x in l]
    scores = [np.where(np.arange(60) < 5, 0.01, x) for x in s]
    with pytest.raises(ValueError) as ref_exc:
        eb.weighted_boxes_fusion_experimental(b, scores, labels, skip_box_thr=0.2)
    with pytest.raises(ValueError) as got_exc:
        fpp_eb.weighted_boxes_fusion_experimental(b, scores, labels, skip_box_thr=0.2)
    assert str(got_exc.value) == str(ref_exc.value)
    # iou_thr of 1 leaves a seed without members
    with pytest.raises(IndexError):
        eb.weighted_boxes_fusion_experimental(b, s, l, iou_thr=1.0)
    with pytest.raises(IndexError):
        fpp_eb.weighted_boxes_fusion_experimental(b, s, l, iou_thr=1.0)


# --- review focus -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["weighted_boxes_fusion", "non_maximum_weighted"])
def test_eb_zero_conf_cluster_matches(name):
    boxes = [np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.52, 0.5], [0.7, 0.7, 0.9, 0.9]])]
    labels = [np.array([0, 0, 1])]
    # scores of exactly 0 are kept by skip_box_thr=0.0: the cluster has conf == 0
    ref = getattr(eb, name)(boxes, [np.array([0.0, 0.0, 0.5])], labels, iou_thr=0.5)
    got = getattr(fpp_eb, name)(boxes, [np.array([0.0, 0.0, 0.5])], labels, iou_thr=0.5)
    assert np.isnan(ref[0]).any()
    assert_same(ref, got)
    # a model with weight 0
    two = [boxes[0], boxes[0] + 0.01]
    scores = [np.array([0.9, 0.8, 0.7]), np.array([0.9, 0.8, 0.7])]
    lab = [labels[0], labels[0]]
    ref = getattr(eb, name)(two, scores, lab, weights=[0, 1], iou_thr=0.5)
    got = getattr(fpp_eb, name)(two, scores, lab, weights=[0, 1], iou_thr=0.5)
    assert_same(ref, got)


def test_eb_empty_inputs_match():
    b, s, l = synthetic.ensemble_lists(40, 3, seed=8)
    empty = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64))
    cases = [
        ([empty[0], b[1], b[2]], [empty[1], s[1], s[2]], [empty[2], l[1], l[2]]),  # one empty model
        ([empty[0]] * 3, [empty[1]] * 3, [empty[2]] * 3),  # everything empty
        ([[], b[1], []], [[], s[1], []], [[], l[1], []]),  # empty Python lists
        (b, [x * 0.1 for x in s], l),  # everything below skip_box_thr
    ]
    for name in ["weighted_boxes_fusion", "non_maximum_weighted", "soft_nms", "nms"]:
        for args in cases:
            kwargs = {"skip_box_thr": 0.5} if name in ("weighted_boxes_fusion", "non_maximum_weighted") else {}
            _both(name, *args, **kwargs)
    # experimental WBF: whatever the reference does, the drop-in does the same
    for args in cases:
        ref_err = got_err = None
        try:
            ref = eb.weighted_boxes_fusion_experimental(*args, skip_box_thr=0.5)
        except Exception as exc:  # noqa: BLE001
            ref_err = exc
        try:
            got = fpp_eb.weighted_boxes_fusion_experimental(*args, skip_box_thr=0.5)
        except Exception as exc:  # noqa: BLE001
            got_err = exc
        if ref_err is not None:
            assert type(got_err) is type(ref_err)
        else:
            assert got_err is None
            assert_same(ref, got)


def test_eb_float_labels_match():
    b, s, l = synthetic.ensemble_lists(120, 3, seed=9)
    fl = [x.astype(np.float64) + np.where(np.arange(120) % 3 == 0, 0.7, 0.2) for x in l]
    for name in ["weighted_boxes_fusion", "non_maximum_weighted", "soft_nms", "nms"]:
        _both(name, b, s, fl)
    _both("weighted_boxes_fusion_experimental", b, s, fl)
    _both("weighted_boxes_fusion", b, s, [x.astype(np.float32) for x in l])


def test_eb_input_containers_match():
    b, s, l = synthetic.ensemble_lists(80, 3, seed=10)
    as_lists = ([x.tolist() for x in b], [x.tolist() for x in s], [x.tolist() for x in l])
    mixed = ([b[0].astype(np.float32), b[1].tolist(), b[2]], [s[0], s[1].astype(np.float32), s[2].tolist()],
             [l[0].astype(np.int32), l[1].tolist(), l[2]])
    tuples = (tuple(map(tuple, b[0].tolist())), tuple(s[0].tolist()), tuple(l[0].tolist()))
    for name in ["weighted_boxes_fusion", "non_maximum_weighted", "soft_nms", "nms", "weighted_boxes_fusion_experimental"]:
        for args in (as_lists, mixed, ([tuples[0]], [tuples[1]], [tuples[2]])):
            if name == "weighted_boxes_fusion_experimental" and args is mixed:
                continue  # the reference concatenates the mixed dtypes the same way; covered by lists
            _both(name, *args)


def test_eb_inf_accepted_matches():
    b, s, l = synthetic.ensemble_lists(50, 2, seed=12)
    b2 = [x.copy() for x in b]
    b2[0][3, 0] = -np.inf
    b2[0][4, 2] = np.inf
    b2[1][5, 1] = np.inf
    s2 = [x.copy() for x in s]
    s2[0][6] = -np.inf  # removed by skip_box_thr
    for name in ["weighted_boxes_fusion", "non_maximum_weighted"]:
        _both(name, b2, s2, l, skip_box_thr=0.1)
    for name in ["soft_nms", "nms"]:
        _both(name, b2, [x.copy() for x in s], l)
    _both("soft_nms", b, s, l, thresh=-np.inf)
    _both("soft_nms", b, s, l, sigma=np.inf)
    _both("soft_nms", b, s, l, method=1, iou_thr=-np.inf)
    _both("weighted_boxes_fusion", b, s, l, iou_thr=np.inf)
    _both("weighted_boxes_fusion", b, s, l, iou_thr=-np.inf)
    _both("non_maximum_weighted", b, s, l, iou_thr=-np.inf)
    _both("nms", b, s, l, iou_thr=np.inf)
    _both("nms", b, s, l, iou_thr=-np.inf)


def test_eb_forwarders_call_reference(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return "result"

    for name in ["weighted_boxes_fusion_rotated", "weighted_boxes_fusion_quadrangle",
                 "weighted_boxes_fusion_3d", "weighted_boxes_fusion_1d"]:
        monkeypatch.setattr(eb, name, fake)
        assert getattr(fpp_eb, name)([1], [2], [3], weights=[1], iou_thr=0.3) == "result"
        assert calls[-1] == (([1], [2], [3]), {"weights": [1], "iou_thr": 0.3})


# --- final review fixes ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("weight_dtype", [np.float32, np.float16, np.int32])
@pytest.mark.parametrize("name", ["weighted_boxes_fusion", "non_maximum_weighted", "weighted_boxes_fusion_experimental"])
@pytest.mark.parametrize("conf_type", ["avg", "box_and_model_avg", "absent_model_aware_avg"])
def test_eb_non_float64_weights_match(weight_dtype, name, conf_type):
    b, s, l = synthetic.ensemble_lists(300, 3, seed=14)
    weights = np.array([3, 7, 5] if weight_dtype is np.int32 else [0.3, 0.7, 0.55], dtype=weight_dtype)
    kwargs = {"conf_type": conf_type} if name != "non_maximum_weighted" else {}
    _both(name, b, s, l, weights=weights, iou_thr=0.5, **kwargs)
    _both(name, b, s, l, weights=list(weights), iou_thr=0.5, **kwargs)


def test_eb_zero_conf_cluster_warns_like_the_reference():
    boxes = [np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.52, 0.5]])]
    scores = [np.array([0.0, 0.0])]
    labels = [np.array([0, 0])]
    with warnings.catch_warnings(record=True) as ref_record:
        warnings.simplefilter("always")
        eb.weighted_boxes_fusion(boxes, scores, labels, iou_thr=0.5)
    with warnings.catch_warnings(record=True) as got_record:
        warnings.simplefilter("always")
        fpp_eb.weighted_boxes_fusion(boxes, scores, labels, iou_thr=0.5)
    assert any(issubclass(w.category, RuntimeWarning) for w in ref_record)
    assert any(issubclass(w.category, RuntimeWarning) for w in got_record)


# --- minor review findings ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["weighted_boxes_fusion", "non_maximum_weighted"])
def test_eb_float16_scores_near_threshold_match(name):
    # float16(0.2998) is below 0.2999 in float64 but equals it once the threshold is rounded to float16
    boxes = [np.array([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9], [0.0, 0.5, 0.2, 0.9]])]
    scores = [np.array([np.float16(0.2998), np.float16(0.8), np.float16(0.2998)], dtype=np.float16)]
    labels = [np.array([0, 0, 1])]
    _both(name, boxes, scores, labels, skip_box_thr=0.2999)


@pytest.mark.parametrize("method", [3, 0])
def test_eb_nms_with_extra_box_columns_matches(method):
    b, s, l = synthetic.ensemble_lists(120, 2, seed=15)
    extra = [np.hstack([x, np.full((len(x), 1), 0.5)]) for x in b]
    if method == 3:
        _both("nms", extra, s, l)
    else:
        with pytest.raises(ValueError, match="4 columns"):
            fpp_eb.soft_nms(extra, s, l)


def test_eb_experimental_extra_box_columns_raise_like_the_reference():
    b, s, l = synthetic.ensemble_lists(40, 2, seed=16)
    extra = [np.hstack([x, np.full((len(x), 1), 0.5)]) for x in b]
    with pytest.raises(ValueError) as ref_exc:
        eb.weighted_boxes_fusion_experimental(extra, s, l)
    with pytest.raises(ValueError) as got_exc:
        fpp_eb.weighted_boxes_fusion_experimental(extra, s, l)
    assert str(got_exc.value) == str(ref_exc.value)


@pytest.mark.parametrize("name", ["nms", "soft_nms"])
def test_eb_minus_inf_scores_match(name):
    b, s, l = synthetic.ensemble_lists(150, 2, seed=17)
    s = [x.copy() for x in s]
    s[0][3] = -np.inf
    s[1][10] = -np.inf
    _both(name, b, s, l)
    _both(name, b, s, l, iou_thr=0.2) if name == "nms" else _both(name, b, s, l, method=1, iou_thr=0.2, thresh=-np.inf)
