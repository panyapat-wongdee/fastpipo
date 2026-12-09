"""decode_detr and decode_detr_topk against the transformers 5.26.0 image processors' post_process_object_detection.

Boxes are bit-exact; scores agree within S_SOFTMAX / S_SIGMOID ulp (docs/semantics.md, measured by
git 4feadc5, benchmarks/python/probe_decode.py). A row whose reference score lies within 1e-6 of the threshold, or ties within S ulp
with a neighbor in the top-k order, is ambiguous (counted, not a failure).
"""

from types import SimpleNamespace

import numpy as np
import pytest

import fastpipo as fpp
from decode_compare import compare, ulp_distance

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

S_SOFTMAX = 8
S_SIGMOID = 4


def make_outputs(rng, batch, queries, classes, quantize=False):
    logits = rng.normal(-1.0, 2.5, (batch, queries, classes)).astype(np.float32)
    if quantize:  # a few strong queries share exactly equal logits
        strong = rng.random((batch, queries, classes)) < 0.01
        logits = np.where(strong, np.float32(2.0) + np.round(rng.random(logits.shape) * 2) / 2, logits).astype(np.float32)
    cxcy = rng.random((batch, queries, 2)) * 0.8 + 0.1
    wh = rng.random((batch, queries, 2)) * 0.35 + 0.05
    boxes = np.concatenate([cxcy, wh], 2).astype(np.float32)
    return logits, boxes


def sizes_args(batch):
    sizes = [(480 + 40 * i, 640 - 30 * i) for i in range(batch)]
    return {
        "none": (None, None),
        "list": (sizes, sizes),
        "tensor": (torch.tensor(sizes), sizes),
    }


def run_reference(processor, logits, boxes, threshold, target_sizes, **kw):
    out = SimpleNamespace(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes))
    return processor.post_process_object_detection(out, threshold=threshold, target_sizes=target_sizes, **kw)


@pytest.mark.parametrize("size_kind", ["none", "list", "tensor"])
@pytest.mark.parametrize("queries, classes", [(100, 92), (300, 92), (100, 81)])
@pytest.mark.parametrize("batch", [1, 3])
def test_decode_detr_matches_detr_processor(batch, queries, classes, size_kind):
    from transformers import DetrImageProcessor

    logits, boxes = make_outputs(np.random.default_rng(1), batch, queries, classes)
    ref_sizes, our_sizes = sizes_args(batch)[size_kind]
    ref = run_reference(DetrImageProcessor(), logits, boxes, 0.5, ref_sizes)
    ours = fpp.decode_detr(logits, boxes, score_threshold=0.5, target_sizes=our_sizes)
    prob = torch.softmax(torch.from_numpy(logits), -1)[..., :-1]
    ambiguous = 0
    for i, (r, o) in enumerate(zip(ours, ref)):
        best = prob[i].max(-1).values.numpy()
        idx = np.flatnonzero(best > np.float32(0.5))
        assert len(idx) == len(o["scores"])
        ambiguous += compare(
            r, o["boxes"], o["scores"], o["labels"], idx, score_ulp=S_SOFTMAX,
            near=lambda q, best=best: abs(best[q] - 0.5) < 1e-6,
        )
    assert sum(len(r.scores) for r in ours) > 0


def _topk_reference(processor, logits, boxes, threshold, target_sizes, k, **kw):
    ref = run_reference(processor, logits, boxes, threshold, target_sizes, **kw)
    prob = torch.sigmoid(torch.from_numpy(logits)).flatten(1)
    top, flat = torch.topk(prob, min(k, prob.shape[1]), dim=1)
    return ref, top.numpy(), (flat // logits.shape[2]).numpy()


@pytest.mark.parametrize("size_kind", ["none", "list", "tensor"])
@pytest.mark.parametrize(
    "name, queries, classes, top_k",
    [
        ("RTDetrImageProcessor", 300, 80, None),
        ("RTDetrImageProcessor", 100, 91, None),
        ("DeformableDetrImageProcessor", 300, 91, 100),
        ("ConditionalDetrImageProcessor", 300, 91, 100),
        ("DeformableDetrImageProcessor", 50, 3, 100),  # top_k above queries * classes
    ],
)
@pytest.mark.parametrize("quantize", [False, True])
def test_decode_detr_topk_matches_processors(name, queries, classes, top_k, size_kind, quantize):
    processor = getattr(transformers, name)()
    batch = 2
    logits, boxes = make_outputs(np.random.default_rng(2), batch, queries, classes, quantize=quantize)
    ref_sizes, our_sizes = sizes_args(batch)[size_kind]
    threshold = 0.4
    kw = {} if name == "RTDetrImageProcessor" else {"top_k": top_k}
    ref, top, query = _topk_reference(processor, logits, boxes, threshold, ref_sizes, top_k or queries, **kw)
    ours = fpp.decode_detr_topk(logits, boxes, score_threshold=threshold, top_k=top_k, target_sizes=our_sizes)
    total = 0
    for i, (r, o) in enumerate(zip(ours, ref)):
        keep = top[i] > np.float32(threshold)
        assert keep.sum() == len(o["scores"])
        scores_all = torch.sigmoid(torch.from_numpy(logits[i])).numpy()
        flat_sorted = np.sort(scores_all.reshape(-1))[::-1]
        gap = ulp_distance(flat_sorted[:-1], flat_sorted[1:]) <= S_SIGMOID
        tied_values = np.unique(np.concatenate([flat_sorted[:-1][gap], flat_sorted[1:][gap]]))

        def near(q, scores_all=scores_all, tied_values=tied_values):
            row = scores_all[q]
            return bool(np.any(np.abs(row - threshold) < 1e-6) or np.any(np.isin(row, tied_values)))

        compare(r, o["boxes"], o["scores"], o["labels"], query[i][keep], score_ulp=S_SIGMOID, near=near)
        total += len(r.scores)
    assert total > 0


def test_decode_detr_mixed_batch_with_an_empty_image():
    from transformers import DetrImageProcessor

    rng = np.random.default_rng(3)
    logits, boxes = make_outputs(rng, 2, 100, 92)
    logits[0] = -20.0  # no query passes
    logits[0, :, -1] = 20.0  # all no-object
    ours = fpp.decode_detr(logits, boxes, target_sizes=[(480, 640), (480, 640)])
    ref = run_reference(DetrImageProcessor(), logits, boxes, 0.5, [(480, 640), (480, 640)])
    assert len(ours[0].scores) == 0 and len(ref[0]["scores"]) == 0 and len(ours[1].scores) > 0
    assert ours[0].boxes.shape == (0, 4)


def test_decode_detr_topk_limits_match_processor():
    from transformers import RTDetrImageProcessor

    logits, boxes = make_outputs(np.random.default_rng(4), 1, 1, 5)  # one query, five classes
    ref = run_reference(RTDetrImageProcessor(), logits, boxes, 0.0, None)
    ours = fpp.decode_detr_topk(logits, boxes, score_threshold=0.0)
    assert len(ours[0].scores) == len(ref[0]["scores"]) == 1  # top_k=None means Q = 1, not Q * C
