"""Golden tests: FastPiPo with semantics="supervision" vs supervision 0.32.3 functions and Detections.

Scores are made distinct (supervision orders equal scores with an unstable sort). The
Detections-level adapter tests (extra data columns, tracker ids, metadata) are in
test_adapter_supervision.py.
"""

import numpy as np
import pytest

pytest.importorskip("supervision")

import fastpipo as fpp  # noqa: E402
from benchmarks.harness import synthetic as datasets  # noqa: E402

import sahi_reference as ref  # noqa: E402

DATASETS = ("uniform", "seam", "clustered", "mixed_scale")
THRESHOLDS = (0.0, 0.3, 0.5, 1.0)


def make(dataset, n, dtype, seed=7):
    arr = datasets.distinct_scores(getattr(datasets, dataset)(n, seed=seed), seed=2)
    boxes = arr[:, :4].astype(dtype)
    return arr, boxes, arr[:, 4], arr[:, 5].astype(np.int64)


@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dataset", DATASETS)
def test_nms_matches_supervision(dataset, dtype, threshold, metric, agnostic, record_property):
    arr, boxes, scores, classes = make(dataset, 2000, dtype)
    sv_arr = arr.astype(dtype)
    mask = ref.sv_nms_mask(sv_arr, metric, threshold, agnostic)
    keep = np.sort(fpp.nms(
        boxes, scores, classes, threshold=threshold, metric=metric, class_agnostic=agnostic,
        semantics="supervision",
    ).keep)  # the reference returns a mask: input order
    assert keep.tolist() == np.flatnonzero(mask).tolist()
    record_property("near_threshold_pairs", ref.ambiguous_pairs(arr, metric, threshold, agnostic, semantics="supervision").shape[0])


@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dataset", DATASETS)
def test_greedy_nmm_groups_match_supervision(dataset, dtype, threshold, metric, agnostic):
    arr, boxes, scores, classes = make(dataset, 2000, dtype)
    sv_arr = arr.astype(dtype)
    groups = ref.sv_nmm_groups(sv_arr, metric, threshold, agnostic)
    r = fpp.greedy_nmm(
        boxes, scores, classes, threshold=threshold, metric=metric, class_agnostic=agnostic,
        semantics="supervision",
    )
    ours = [
        r.groups.indices[r.groups.indptr[t] : r.groups.indptr[t + 1]].tolist()
        for t in range(len(r.keep))
    ]
    assert ours == groups
    assert r.groups.merged.all()


@pytest.mark.parametrize("method", ["nms", "greedy_nmm"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dataset", DATASETS)
def test_detections_outputs_match(dataset, dtype, threshold, metric, agnostic, method):
    import supervision as sv

    arr, boxes, scores, classes = make(dataset, 1200, dtype)
    det = sv.Detections(xyxy=boxes.copy(), confidence=scores.copy(), class_id=classes.copy())
    expected = ref.sv_with(method, det, metric, threshold, agnostic)
    kw = dict(threshold=threshold, metric=metric, class_agnostic=agnostic, semantics="supervision")
    if method == "nms":
        keep = np.sort(fpp.nms(boxes, scores, classes, **kw).keep)
        assert np.array_equal(expected.xyxy, boxes[keep]) and np.array_equal(expected.confidence, scores[keep])
        assert expected.xyxy.dtype == boxes.dtype
        return
    r = fpp.greedy_nmm(boxes, scores, classes, **kw)
    assert len(expected) == len(r.keep)
    assert np.array_equal(expected.xyxy, r.boxes)
    assert expected.xyxy.dtype == r.boxes.dtype  # promote_types(input, float32)
    assert np.array_equal(expected.confidence.astype(np.float32), r.scores.astype(np.float32))
    assert np.array_equal(expected.class_id, r.class_ids)
