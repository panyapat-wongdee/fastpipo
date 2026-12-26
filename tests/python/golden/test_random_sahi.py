"""Random lists of ``ObjectPrediction`` through the SAHI drop-in classes: every field of every returned object.

The other goldens build their predictions from an ``(N, 6)`` array, so an id has one name, the shift is zero and there is
no mask. Here ids are large or negative, one id has several names, scores tie (also only in float32), boxes hold ints or
floats, tiles have offsets and some lists carry masks. The seeds are fixed.
"""

import numpy as np
import pytest

pytest.importorskip("sahi")

from sahi.postprocess.combine import GreedyNMMPostprocess, NMMPostprocess, NMSPostprocess  # noqa: E402
from sahi.prediction import ObjectPrediction  # noqa: E402

import fastpipo.sahi as fs  # noqa: E402

PAIRS = {"greedy_nmm": (GreedyNMMPostprocess, fs.FastGreedyNMMPostprocess),
         "nmm": (NMMPostprocess, fs.FastNMMPostprocess), "nms": (NMSPostprocess, fs.FastNMSPostprocess)}
SEEDS = range(50)
SIDE = 128


def _scores(rng, n):
    kind = rng.integers(0, 4)
    if kind == 0:
        return rng.choice([0.3, 0.5, 0.9], n)  # many ties
    if kind == 1:
        return 0.8 + rng.integers(0, 3, n) * 1e-10  # tied in float32 only
    if kind == 2:
        return rng.random(n).astype(np.float32).astype(float)
    return rng.random(n)


def _ids(rng, n):
    pool = [[0, 1, 2], [2**24, 2**24 + 1, 7], [90_000_001, 90_000_002], [0]][rng.integers(0, 4)]
    return rng.choice(pool, n)


def make(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.choice([2, 3, 8, 30, 80]))
    centres = rng.uniform(25, SIDE - 25, (max(1, n // 6), 2))
    xy, wh = centres[rng.integers(0, len(centres), n)] + rng.normal(0, 4, (n, 2)), rng.uniform(6, 30, (n, 2))
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1).clip(0, SIDE)
    masks = n <= 30 and rng.random() < 0.3
    whole = masks or rng.random() < 0.4
    names = ["car", "van", "a longer name"][: rng.integers(1, 4)]
    shifts = [[0, 0]] if rng.random() < 0.5 else [[0, 0], [100, 0], [100, 200]]
    preds = []
    for box, score, category in zip(boxes, _scores(rng, n), _ids(rng, n)):
        box = [int(v) for v in box.round()] if whole else [float(v) for v in box]
        x1, y1, x2, y2 = box
        kw = {"segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]]} if masks else {}
        preds.append(ObjectPrediction(bbox=box, category_id=int(category), category_name=str(rng.choice(names)), score=float(score),
                                      shift_amount=shifts[rng.integers(0, len(shifts))], full_shape=[SIDE * 3, SIDE * 3], **kw))
    options = {"match_threshold": float(rng.choice([0.0, 0.1, 0.3, 0.5, 0.8, 1.0])),
               "match_metric": str(rng.choice(["IOU", "IOS"])), "class_agnostic": bool(rng.random() < 0.5)}
    return preds, options


def fields(p):
    return (p.bbox.to_xyxy(), [int(v) for v in p.bbox.shift_amount], p.score.value, p.category.id, p.category.name,
            None if p.mask is None else (p.mask.segmentation, list(p.mask.full_shape)))


@pytest.mark.parametrize("method", PAIRS)
@pytest.mark.parametrize("seed", SEEDS)
def test_classes_match_sahi(seed, method, backend):
    preds, options = make(seed)
    reference, fast = PAIRS[method]
    before = [fields(p) for p in preds]
    want, got = reference(**options)(list(preds)), fast(**options)(list(preds))
    assert [fields(p) for p in got] == [fields(p) for p in want]
    index = {id(p): i for i, p in enumerate(preds)}
    assert [index.get(id(p)) for p in got] == [index.get(id(p)) for p in want]  # an unmerged row is the same object
    assert [fields(p) for p in preds] == before  # the input is not changed


def test_the_seeds_cover_what_the_module_promises():
    names, merged, masks, shifted, ties = 0, 0, 0, 0, 0
    for seed in SEEDS:
        preds, options = make(seed)
        by_id = {}
        for p in preds:
            by_id.setdefault(p.category.id, set()).add(p.category.name)
        names += any(len(v) > 1 for v in by_id.values())
        masks += preds[0].mask is not None
        shifted += any(any(p.bbox.shift_amount) for p in preds)
        ties += len({p.score.value for p in preds}) < len(preds)
        merged += len(fs.FastGreedyNMMPostprocess(**options)(preds)) < len(preds)
    assert min(names, masks, shifted, ties) >= 8 and merged > len(SEEDS) // 2
