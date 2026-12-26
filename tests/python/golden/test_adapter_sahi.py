"""Golden tests: FastGreedyNMMPostprocess vs SAHI's GreedyNMMPostprocess."""

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("sahi")

from benchmarks.harness.synthetic import seam, uniform  # noqa: E402
from sahi.postprocess.combine import GreedyNMMPostprocess, NMMPostprocess, NMSPostprocess  # noqa: E402
from sahi.prediction import ObjectPrediction  # noqa: E402

import fastpipo.sahi as fs  # noqa: E402
import sahi_reference as ref  # noqa: E402
from fastpipo.sahi import FastGreedyNMMPostprocess  # noqa: E402
from versions import release  # noqa: E402

GENERATORS = {"uniform": uniform, "seam": seam}
METRIC_NAME = {"iou": "IOU", "ios": "IOS"}


def as_arrays(preds):
    boxes = np.array([p.bbox.to_xyxy() for p in preds], dtype=np.float64).reshape(-1, 4)
    scores = np.array([p.score.value for p in preds], dtype=np.float64)
    ids = np.array([p.category.id for p in preds], dtype=np.int64)
    names = [p.category.name for p in preds]
    return boxes, scores, ids, names


def run_both(arr, metric, threshold, agnostic):
    preds = ref.to_object_predictions(arr)
    snapshot = list(preds)
    mine = FastGreedyNMMPostprocess(
        match_threshold=threshold, match_metric=METRIC_NAME[metric], class_agnostic=agnostic
    )(preds)
    assert preds == snapshot and all(a is b for a, b in zip(preds, snapshot)), "input list was modified"
    theirs = ref.sahi_merged_from_predictions(preds, metric, threshold, agnostic)
    return preds, mine, theirs


def check(arr, metric, threshold, agnostic, exact_ties_ok=False):
    preds, mine, (ref_boxes, ref_scores, ref_classes) = run_both(arr, metric, threshold, agnostic)
    groups = ref.sahi_groups(arr, metric, threshold, agnostic)
    flagged = set()  # phase 2 is exact
    boxes, scores, ids, names = as_arrays(mine)
    assert boxes.shape == ref_boxes.shape
    ok = np.array([k not in flagged for k in groups], dtype=bool)
    assert np.array_equal(ids[ok], ref_classes[ok])
    assert np.array_equal(scores[ok], ref_scores[ok])
    assert np.array_equal(boxes[ok], ref_boxes[ok])
    assert names == [str(i) for i in ids]  # category names come from the inputs
    return preds, mine, groups


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_adapter_matches_sahi(dataset, metric, agnostic, size, backend):
    n = 1500 if size == "small" else (2600 if agnostic else 7800)
    arr = GENERATORS[dataset](n, seed=29)
    arr, _ = ref.drop_ambiguous(arr, metric, 0.5, agnostic)
    check(arr, metric, 0.5, agnostic)


def test_abc_example(backend):
    arr = np.array(
        [[0, 0, 10, 10, 0.9, 0], [0, 0, 20, 10, 0.8, 0], [0, 0, 8, 10, 0.7, 0]], dtype=np.float32
    )
    _, mine, _ = check(arr, "iou", 0.5, False, exact_ties_ok=True)
    assert len(mine) == 1 and mine[0].bbox.to_xyxy() == [0, 0, 20, 10]


def test_unmerged_keepers_are_the_original_objects(backend):
    arr = np.array(
        [[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0], [100, 100, 110, 110, 0.7, 0], [200, 0, 210, 10, 0.6, 1]],
        dtype=np.float32,
    )
    preds, mine, groups = check(arr, "iou", 0.5, False)
    assert len(mine) == 3
    assert mine[0] is not preds[0]  # absorbed a duplicate: a new object
    assert mine[1] is preds[2] and mine[2] is preds[3]  # untouched keepers: same objects


def test_input_is_not_modified_and_small_inputs_pass_through():
    arr = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    preds = ref.to_object_predictions(arr)
    out = FastGreedyNMMPostprocess()(preds)
    assert out == preds and out is not preds
    assert FastGreedyNMMPostprocess()([]) == []


def test_shift_amount_of_the_keeper_is_kept():
    a = ObjectPrediction(bbox=[0, 0, 10, 10], category_id=0, category_name="a", score=0.9, shift_amount=[7, 9])
    b = ObjectPrediction(bbox=[0, 0, 10, 10], category_id=0, category_name="a", score=0.8, shift_amount=[1, 2])
    out = FastGreedyNMMPostprocess(match_threshold=0.5, match_metric="IOU")([a, b])
    assert len(out) == 1 and list(out[0].bbox.shift_amount) == [7, 9]


def test_masks_merge_like_sahi():
    seg1 = [[0, 0, 10, 0, 10, 10, 0, 10]]
    seg2 = [[0, 0, 12, 0, 12, 10, 0, 10]]
    a = ObjectPrediction(segmentation=seg1, category_id=0, category_name="a", score=0.9, shift_amount=[0, 0], full_shape=[50, 50])
    b = ObjectPrediction(segmentation=seg2, category_id=0, category_name="a", score=0.8, shift_amount=[0, 0], full_shape=[50, 50])
    out = FastGreedyNMMPostprocess(match_threshold=0.5, match_metric="IOU")([a, b])
    from sahi.postprocess.combine import GreedyNMMPostprocess

    expected = GreedyNMMPostprocess(match_threshold=0.5, match_metric="IOU")([a, b])
    assert len(out) == len(expected) == 1 and out[0].mask is not None  # SAHI's own merge keeps masks
    assert out[0].mask.segmentation == expected[0].mask.segmentation
    assert out[0].bbox.to_xyxy() == expected[0].bbox.to_xyxy() and out[0].score.value == expected[0].score.value


def test_importing_fastpipo_does_not_import_sahi():
    code = "import sys, fastpipo, fastpipo.sahi; assert 'sahi' not in sys.modules, 'sahi was imported'"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("fast, reference", [(fs.FastGreedyNMMPostprocess, GreedyNMMPostprocess),
                                             (fs.FastNMMPostprocess, NMMPostprocess), (fs.FastNMSPostprocess, NMSPostprocess)])
def test_match_metric_is_read_as_sahi_0_18_does(fast, reference):
    preds = [ObjectPrediction(bbox=b, category_id=0, score=s) for b, s in
             (([0, 0, 10, 10], 0.9), ([2, 0, 14, 10], 0.8), ([30, 30, 34, 34], 0.7), ([30, 30, 50, 50], 0.6))]
    for metric in ("IOU", "IOS"):
        want = [(p.bbox.to_xyxy(), p.score.value) for p in reference(0.7, metric)(preds)]
        for text in (metric, metric.lower(), f" {metric.title()} "):
            post = fast(0.7, text)
            assert post.match_metric == metric
            assert [(p.bbox.to_xyxy(), p.score.value) for p in post(preds)] == want
    for wrong in ("GIOU", "", None):
        with pytest.raises(ValueError):
            fast(0.7, wrong)
    if (release("sahi") or (0,)) >= (0, 18, 0):
        assert reference(0.7, " ios ").match_metric == "IOS"
        with pytest.raises(ValueError):
            reference(0.7, "GIOU")
