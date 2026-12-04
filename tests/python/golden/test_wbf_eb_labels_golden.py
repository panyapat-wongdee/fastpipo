"""HBB weighted_boxes_fusion: labels that float32 cannot hold, and tied scores, against ensemble-boxes 1.0.11."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from datasets import synthetic  # noqa: E402

from fastpipo import ensemble_boxes as fpp_eb  # noqa: E402

from ensemble_reference import assert_same_run, import_reference, run_recorded  # noqa: E402

eb = import_reference()


def _both(*args, **kwargs):
    ref = run_recorded(eb.weighted_boxes_fusion, *args, **kwargs)
    got = run_recorded(fpp_eb.weighted_boxes_fusion, *args, **kwargs)
    assert_same_run(ref, got, ties=False)
    return ref[0]


def test_hbb_identical_boxes_with_a_label_above_2_24():
    big = 2**24 + 1
    boxes, scores, labels = [[[0.1, 0.1, 0.5, 0.5]] * 4], [[0.9, 0.8, 0.7, 0.6]], [[big] * 4]
    ref = _both(boxes, scores, labels, iou_thr=0.5)
    assert len(ref[1]) == 2  # a joined cluster holds the float32 label, so the next box cannot join it


@pytest.mark.parametrize("thr", [0.55, -2.0])
@pytest.mark.parametrize("big", [2**24 + 1, 2**53 + 1])
def test_hbb_large_labels_match(thr, big):
    rng = np.random.default_rng(3)
    labels = rng.choice([big, big + 2, big + 4, 5], 60)
    b, s, _ = synthetic.ensemble_lists(60, 3, seed=4)
    _both(b, s, [labels, labels, labels], iou_thr=thr)


@pytest.mark.parametrize("decimals", [1, 2])
@pytest.mark.parametrize("conf_type", ["avg", "max", "box_and_model_avg", "absent_model_aware_avg"])
@pytest.mark.parametrize("size", [(300, 3), (2000, 2)])
def test_hbb_tied_scores_match(decimals, conf_type, size):
    b, s, l = synthetic.ensemble_lists(size[0], size[1], seed=3)
    s = [np.round(x, decimals) for x in s]
    _both(b, s, l, iou_thr=0.5, skip_box_thr=0.05, conf_type=conf_type)  # no zero scores: HBB warnings stay v0.4
