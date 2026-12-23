"""NMW weights a member by ``score * IoU(member, first box)``. A zero-area box has IoU 0 with itself, so its cluster's
weights sum to 0; ensemble-boxes never sees one (it skips them), the native function returns the box as given."""

import warnings

import numpy as np
import pytest

import fastpipo as fpp


@pytest.mark.parametrize("box", [[5, 5, 5, 5], [5, 5, 5, 9], [9, 9, 5, 5]], ids=["point", "line", "inverted"])
def test_box_without_area_is_returned_as_given(box):
    boxes = np.array([box, [50, 50, 60, 60], [51, 50, 61, 60]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = fpp.non_maximum_weighted(boxes, [0.9, 0.8, 0.7])
    assert r.boxes[0].tolist() == box
    assert np.isfinite(r.boxes).all() and len(r.boxes) == 2


def test_zero_weights_still_give_nan_as_ensemble_boxes_does():
    with pytest.warns(RuntimeWarning):
        r = fpp.non_maximum_weighted(np.array([[0.0, 0, 10, 10]]), [0.0])
    assert np.isnan(r.boxes).all()
