import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

import fastpipo as fpp  # noqa: E402


def _reference(predictions, **kwargs):
    pytest.importorskip("supervision")
    from supervision.detection.utils.iou_and_nms import box_weighted_box_fusion

    return box_weighted_box_fusion(predictions, **kwargs)


def _ours(predictions, metric="iou", with_class=True, **kwargs):
    if "iou_threshold" in kwargs:  # the reference's name; the native one is `threshold`
        kwargs["threshold"] = kwargs.pop("iou_threshold")
    result = fpp.weighted_boxes_fusion(
        predictions[:, :4],
        predictions[:, 4],
        predictions[:, 5] if with_class else None,
        metric=metric,
        semantics="supervision",
        **kwargs,
    )
    columns = [result.boxes, result.scores[:, None]]
    if with_class:
        columns.append(result.class_ids[:, None].astype(result.boxes.dtype))
    return np.hstack(columns)


def _assert_same(expected, got):
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    assert np.array_equal(got, expected)


@pytest.mark.parametrize("dataset", ["clustered", "dense_cluster", "seam"])
@pytest.mark.parametrize("n", [1000, 5000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("with_class", [True, False])
@pytest.mark.parametrize("num_models", [None, 3])
def test_wbf_sv_golden(dataset, n, dtype, metric, with_class, num_models):
    from supervision.detection.utils.iou_and_nms import OverlapMetric

    arr = getattr(synthetic, dataset)(n).astype(dtype)
    predictions = arr if with_class else arr[:, :5]
    expected = _reference(
        predictions,
        iou_threshold=0.5,
        overlap_metric=OverlapMetric.IOU if metric == "iou" else OverlapMetric.IOS,
        num_models=num_models,
    )
    got = _ours(arr, metric=metric, with_class=with_class, iou_threshold=0.5, num_models=num_models)
    _assert_same(expected, got)


@pytest.mark.parametrize("dataset", ["dense_cluster", "clustered"])
@pytest.mark.parametrize("thr", [0.0, 0.2, 0.8, 1.0])
def test_wbf_sv_thresholds(dataset, thr):
    arr = getattr(synthetic, dataset)(1500).astype(np.float64)
    _assert_same(_reference(arr, iou_threshold=thr), _ours(arr, iou_threshold=thr))


@pytest.mark.parametrize("levels", [2, 5, 0])
def test_wbf_sv_ties(levels):
    arr = synthetic.dense_cluster(2000).astype(np.float64)
    if levels:
        arr[:, 4] = np.round(arr[:, 4] * levels) / levels
    else:
        arr[:, 4] = 0.0  # all-zero scores: plain mean
    _assert_same(_reference(arr, iou_threshold=0.4), _ours(arr, iou_threshold=0.4))


def test_wbf_sv_exact_path():
    cases = []
    # coordinates beyond float64_max / (2 n)
    big = np.array(
        [[1e305, 1e305, 1.001e305, 1.001e305, 0.9, 0], [1.0001e305, 1e305, 1.0011e305, 1.001e305, 0.8, 0],
         [3.0, 3.0, 4.0, 4.0, 0.5, 1], [3.0, 3.0, 4.0, 4.1, 0.4, 1]]
    )
    cases.append(big)
    # a score so small that scaling underflows
    tiny = np.array([[0.0, 0.0, 10.0, 10.0, 1.0, 0], [1.0, 1.0, 11.0, 11.0, 1e-310, 0], [0.5, 0.5, 10.5, 10.5, 0.7, 0]])
    cases.append(tiny)
    for arr in cases:
        _assert_same(_reference(arr, iou_threshold=0.5), _ours(arr, iou_threshold=0.5))
        _assert_same(_reference(arr, iou_threshold=0.5, num_models=2), _ours(arr, iou_threshold=0.5, num_models=2))


def test_wbf_sv_exact_path_needs_no_supervision():
    code = textwrap.dedent(
        """
        import sys
        sys.modules["supervision"] = None  # any import of supervision now fails
        import numpy as np
        import fastpipo as fpp
        boxes = np.array([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
        r = fpp.weighted_boxes_fusion(boxes, np.array([1.0, 1e-310]))
        assert len(r.scores) == 1
        r = fpp.weighted_boxes_fusion(boxes * 1e305, np.array([0.9, 0.8]))
        assert len(r.scores) in (1, 2)
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
