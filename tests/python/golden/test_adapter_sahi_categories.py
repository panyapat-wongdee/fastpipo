"""The category (id and name) of a merged row, against SAHI's ``get_merged_category``. (With tied scores SAHI's NMM
kept both rows until 0.15.0; the comparison covers that too.)"""

import pytest

pytest.importorskip("sahi")

from sahi.postprocess.combine import GreedyNMMPostprocess, NMMPostprocess  # noqa: E402
from sahi.prediction import ObjectPrediction  # noqa: E402

import fastpipo.sahi as fs  # noqa: E402

PAIRS = [(GreedyNMMPostprocess, fs.FastGreedyNMMPostprocess), (NMMPostprocess, fs.FastNMMPostprocess)]


def _predictions(ids, names, scores):
    boxes = ([0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 11.0, 10.0], [2.0, 0.0, 12.0, 10.0])
    return [ObjectPrediction(bbox=list(b), category_id=i, category_name=n, score=s)
            for b, i, n, s in zip(boxes, ids, names, scores)]


@pytest.mark.parametrize("reference, fast", PAIRS)
@pytest.mark.parametrize("ids, names, scores, agnostic", [
    ((2**24 + 1, 2**24 + 1), ("car", "car"), (0.9, 0.8), False),  # an id float32 cannot hold
    ((90_000_001, 90_000_001), ("car", "car"), (0.9, 0.8), True),
    ((1, 1), ("car", "van"), (0.9, 0.8), False),  # one id with two names: the higher score's
    ((1, 1), ("car", "van"), (0.8, 0.8), False),  # tied scores: the member's
    ((1, 2), ("car", "van"), (0.8, 0.8 + 1e-10), True),  # tied in float32, not in float64
    ((1, 1, 1), ("car", "van", "bus"), (0.8, 0.8, 0.5), False),  # the last of the tied rows, not the last member
    ((1, 2, 3), ("car", "van", "bus"), (0.8, 0.8 + 1e-10, 0.8), True),  # the highest in float64 is in the middle
])
def test_merged_category_matches_sahi(reference, fast, ids, names, scores, agnostic):
    want = reference(0.5, "IOS", agnostic)(_predictions(ids, names, scores))
    got = fast(0.5, "IOS", agnostic)(_predictions(ids, names, scores))
    assert [(p.category.id, p.category.name) for p in got] == [(p.category.id, p.category.name) for p in want]
