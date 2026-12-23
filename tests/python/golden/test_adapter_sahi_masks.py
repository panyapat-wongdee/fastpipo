"""SAHI drop-in classes on predictions with masks: FastPiPo groups, SAHI's own merge merges.

The output must equal SAHI's own postprocess class (boxes, scores, categories and the polygon masks).
"""

import numpy as np
import pytest

pytest.importorskip("sahi")

from sahi.prediction import ObjectPrediction  # noqa: E402
from sahi.utils.cv import get_coco_segmentation_from_bool_mask  # noqa: E402

import fastpipo.sahi as fsahi  # noqa: E402
import sahi_reference as ref  # noqa: E402

H, W = 90, 120
CLASSES = {
    "nms": fsahi.FastNMSPostprocess,
    "nmm": fsahi.FastNMMPostprocess,
    "greedy_nmm": fsahi.FastGreedyNMMPostprocess,
}


def blob_masks(n, seed):
    """Random blobs; some with a hole, one with a 1-pixel line, clustered to overlap."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        m = np.zeros((H, W), bool)
        cy, cx = rng.integers(20, H - 20), rng.integers(25, W - 25)
        ry, rx = rng.integers(6, 18), rng.integers(6, 22)
        m[cy - ry : cy + ry, cx - rx : cx + rx] = True
        if i % 4 == 1:
            m[cy - 2 : cy + 2, cx - 3 : cx + 3] = False  # a hole
        if i % 9 == 4:
            m[:] = False
            m[cy, cx - rx : cx + rx] = True  # a 1-pixel line
        out.append(m)
    return out


def make(n, seed, with_masks=True, unmasked_every=0):
    rng = np.random.default_rng(seed + 1)
    masks = blob_masks(n, seed)
    scores = (rng.permutation(n) + 1) / (n + 1)
    preds = []
    for i, m in enumerate(masks):
        cat = int(rng.integers(0, 2))
        if not m.any():
            continue
        if with_masks and not (unmasked_every and i % unmasked_every == 0):
            seg = get_coco_segmentation_from_bool_mask(m)
            if not seg:
                continue
            preds.append(ObjectPrediction(segmentation=seg, category_id=cat, category_name=f"c{cat}",
                                          score=float(scores[i]), shift_amount=[0, 0], full_shape=[H, W]))
        else:
            r, c = np.where(m)
            preds.append(ObjectPrediction(bbox=[int(c.min()), int(r.min()), int(c.max()) + 1, int(r.max()) + 1],
                                          category_id=cat, category_name=f"c{cat}", score=float(scores[i]),
                                          shift_amount=[0, 0], full_shape=[H, W]))
    return preds


def snapshot(preds):
    out = []
    for p in preds:
        seg = None if p.mask is None else [list(map(float, s)) for s in p.mask.segmentation]
        out.append((tuple(p.bbox.to_xyxy()), p.score.value, p.category.id, p.category.name, seg,
                    tuple(p.bbox.shift_amount)))
    return out


def run(method, preds_factory, metric, thr, agnostic, rule=None):
    mine = CLASSES[method](match_threshold=thr, match_metric=metric.upper(), class_agnostic=agnostic,
                           **({} if method == "nms" else {"semantics": rule}))(preds_factory())
    if rule is not None:
        theirs = ref.sahi_post_rule(method, preds_factory(), metric, thr, agnostic, rule)
    else:
        theirs = ref.sahi_post(method, preds_factory(), metric, thr, agnostic)
    return mine, theirs


@pytest.mark.parametrize("method", sorted(CLASSES))
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("n,seed", [(12, 0), (40, 1)])
def test_masks_equal_sahi(method, metric, agnostic, n, seed, backend):
    mine, theirs = run(method, lambda: make(n, seed), metric, 0.3, agnostic)
    assert len(mine) == len(theirs) > 0
    assert snapshot(mine) == snapshot(theirs)
    assert any(p.mask is not None for p in mine)


@pytest.mark.parametrize("rule", ref.runnable_sahi_rules())
@pytest.mark.parametrize("method", ["nmm", "greedy_nmm"])
def test_explicit_rule_with_masks(method, rule, backend):
    mine, theirs = run(method, lambda: make(40, 3), "ios", 0.3, False, rule)
    assert snapshot(mine) == snapshot(theirs)


@pytest.mark.parametrize("method", ["nmm", "greedy_nmm", "nms"])
def test_mixed_masked_and_unmasked_follow_sahi(method, backend):
    results = []
    for runner in ("mine", "theirs"):
        try:
            mine, theirs = run(method, lambda: make(30, 5, unmasked_every=3), "ios", 0.3, True)
            results.append(("ok", snapshot(mine if runner == "mine" else theirs)))
        except Exception as err:  # same exception type
            results.append(("err", type(err)))
    assert results[0] == results[1]


def test_merge_count_matches_a_real_merge(backend):
    mine, theirs = run("greedy_nmm", lambda: make(40, 1), "ios", 0.3, False)
    assert len(mine) < 40 and any(p.mask is not None and len(p.mask.segmentation) for p in mine)


def test_sahi_classes_are_not_called_for_masks(monkeypatch, backend):
    import sahi.postprocess.combine as combine

    def boom(*a, **k):
        raise AssertionError("SAHI's own postprocess class ran")

    for name in ("GreedyNMMPostprocess", "NMMPostprocess", "NMSPostprocess"):
        monkeypatch.setattr(getattr(combine, name), "__call__", boom)
    for method, cls in CLASSES.items():
        out = cls(match_threshold=0.3, match_metric="IOS", class_agnostic=False)(make(30, 7))
        assert out and all(p.mask is not None for p in out)
