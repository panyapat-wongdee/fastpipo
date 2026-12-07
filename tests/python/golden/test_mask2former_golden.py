"""Mask2Former instance masks: two `resize_masks` calls against transformers' post-processing.

`Mask2FormerImageProcessor.post_process_instance_segmentation(..., return_binary_maps=True)` resizes the
query masks with `bilinear` to 384 x 384, keeps `value > 0`, then resizes the 0/1 maps to `target_sizes`
with `nearest`. FastPiPo has no one-call decoder: the chain is `resize_masks(mode="bilinear")` to 384
followed by `resize_masks(mode="nearest")`. The bilinear step may differ from torch within 1e-5 of the
threshold (documented ambiguous pixels); the nearest step must be exact.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import fastpipo as fpp

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
F = torch.nn.functional
TOL = 1e-5
SIZE = 384


def _meta(h, w):
    return fpp.ImageMeta((h, w), (SIZE, SIZE), (SIZE / w, SIZE / h), (0, 0), (0, 0, 0, 0), (0, 0), (SIZE, SIZE))


def _processor():
    try:
        from transformers import Mask2FormerImageProcessor

        return Mask2FormerImageProcessor()
    except Exception as e:  # missing optional dependencies of the processor
        pytest.skip(f"Mask2FormerImageProcessor is not usable here: {e}")


@pytest.mark.parametrize("target", [(480, 640), (100, 37), (900, 700), (384, 384), (200, 1000)])
def test_instance_chain_matches_transformers(target):
    proc = _processor()
    rng = np.random.default_rng(len(target) + target[0])
    q, classes, mh, mw = 6, 3, 96, 96
    cls = torch.from_numpy(rng.normal(scale=2.0, size=(1, q, classes + 1)).astype(np.float32))
    # smooth-ish blobs so masks are not noise
    logits = rng.normal(size=(q, 24, 24)).astype(np.float32)
    logits = torch.from_numpy(logits)[None]
    logits = F.interpolate(logits, size=(mh, mw), mode="bilinear", align_corners=False) * 2.0
    out = SimpleNamespace(class_queries_logits=cls, masks_queries_logits=logits)
    ref = proc.post_process_instance_segmentation(
        out, threshold=0.0, target_sizes=[target], return_binary_maps=True
    )[0]
    kept = ref["segmentation"]  # (K, H, W) float 0/1
    assert kept is not None and kept.shape[0] >= 3

    h, w = target
    x = logits[0].numpy()
    step1 = fpp.resize_masks(x, _meta(SIZE, SIZE), threshold=0.0, chain="direct")  # bilinear to 384, > 0
    got = fpp.resize_masks(step1.astype(np.float32), _meta(h, w), threshold=0.5, chain="direct", mode="nearest")
    assert got.shape == (q, h, w) and got.dtype == np.bool_

    big = F.interpolate(logits, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0]
    amb384 = (big.abs() < TOL).float()[:, None]
    amb = F.interpolate(amb384, size=(h, w), mode="nearest")[:, 0].bool().numpy()
    # the nearest step alone is exact: feed it torch's own 0/1 maps
    ref_maps = (big > 0).float().numpy()
    exact = fpp.resize_masks(ref_maps, _meta(h, w), threshold=0.5, chain="direct", mode="nearest")
    assert exact.shape == got.shape

    # The processor takes the top queries * classes (query, class) pairs, so one query can be kept several
    # times and another not at all: match every kept map to the query that produced it.
    for k in range(kept.shape[0]):
        want = kept[k].numpy() == 1
        mism = [(got[j] != want)[~amb[j]].sum() for j in range(q)]
        j = int(np.argmin(mism))
        assert mism[j] == 0, f"kept map {k} matches no query (best {mism[j]} pixels)"
        assert np.array_equal(exact[j], want)  # no ambiguity when the 384 maps are torch's own
