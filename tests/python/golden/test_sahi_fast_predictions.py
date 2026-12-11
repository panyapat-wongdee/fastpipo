"""v0.20: the SAHI drop-in builds merged predictions field by field and reads the input in one flat list.

The fast factory must give what the installed SAHI's ``ObjectPrediction`` constructor gives, field by field; the
category names must be the ones the old ``{id: name}`` comprehension gave; a SAHI whose constructor builds something
else must get the constructor.
"""

import numpy as np
import pytest

pytest.importorskip("sahi")

from sahi.prediction import ObjectPrediction  # noqa: E402

from fastpipo import sahi as fs  # noqa: E402


def _fields(p):
    return (type(p), list(vars(p)), p.score.value, type(p.score.value), p.mask, list(p.bbox.box),
            [type(v) for v in p.bbox.box], p.bbox.shift_amount, p.category.id, p.category.name, p.merged)


def test_fast_factory_equals_the_constructor():
    fs._prediction_factory.cache_clear()
    make = fs._prediction_factory()
    assert make is not fs._construct_prediction
    rng = np.random.default_rng(0)
    for i in range(500):
        x1, y1 = rng.uniform(0, 500, 2).tolist()
        box = [x1, y1, x1 + float(rng.uniform(0, 50)), y1 + float(rng.uniform(0, 50))]
        if i % 7 == 0:
            box[0] = -0.0
        if i % 11 == 0:
            box = [int(v) for v in box]
        cid = int(rng.integers(0, 5))
        name = [None, "", "car", "person"][i % 4]
        shift = [(0, 0), [16, 32], (np.int64(5), np.int64(7)), [3.0, 4.0]][i % 4]
        score = float(rng.random())
        assert _fields(make(box, cid, name, score, shift)) == _fields(
            fs._construct_prediction(box, cid, name, score, shift))


def test_names_are_the_last_seen_per_id():
    preds = [ObjectPrediction(bbox=[0, 0, 1, 1], category_id=c, category_name=n, score=0.5)
             for c, n in [(1, "a"), (2, "b"), (1, "c"), (3, "d"), (2, "e")]]
    want = {p.category.id: p.category.name for p in preds}
    assert fs._last_names(preds, {1, 2}) == {1: want[1], 2: want[2]}
    assert fs._last_names(preds, set()) == {}


def test_a_constructor_that_differs_turns_the_fast_factory_off(monkeypatch):
    fs._prediction_factory.cache_clear()
    monkeypatch.setattr(fs, "_same_prediction", lambda a, b: False)
    try:
        assert fs._prediction_factory() is fs._construct_prediction
    finally:
        fs._prediction_factory.cache_clear()


def test_flat_read_equals_the_row_read():
    rng = np.random.default_rng(1)
    preds = [ObjectPrediction(bbox=rng.uniform(0, 100, 4).cumsum().tolist(), category_id=int(rng.integers(0, 3)),
                              score=float(rng.random()), shift_amount=[int(rng.integers(0, 9)), 0]) for _ in range(50)]
    preds.append(ObjectPrediction(bbox=[1, 2, 3, 4], category_id=0, score=1))  # integer coordinates and score
    post = fs.FastGreedyNMMPostprocess(match_threshold=0.5, match_metric="IOS", class_agnostic=False)
    seen = {}
    monkeypatch_merge = post._merge

    def spy(p, arr, arr64):
        seen["arr64"] = arr64
        return monkeypatch_merge(p, arr, arr64)

    post._merge = spy
    post(preds)
    rows = np.array([(*p.bbox.box, p.score.value, p.category.id) for p in preds], dtype=np.float64)
    assert seen["arr64"].tobytes() == rows.tobytes()


def test_a_failing_check_falls_back_to_the_constructor(monkeypatch):
    fs._prediction_factory.cache_clear()

    def broken():
        raise RuntimeError("a SAHI whose classes cannot be built this way")

    monkeypatch.setattr(fs, "_fast_prediction_factory", broken)
    try:
        assert fs._prediction_factory() is fs._construct_prediction
    finally:
        fs._prediction_factory.cache_clear()


def test_nested_value_types_count():
    a = fs._construct_prediction([1.0, 2.0, 3.0, 4.0], 1, "a", 0.5, (0, 0))
    b = fs._construct_prediction([1, 2, 3, 4], 1, "a", 0.5, (0, 0))  # equal values, int coordinates
    assert not fs._same_prediction(a, b)
