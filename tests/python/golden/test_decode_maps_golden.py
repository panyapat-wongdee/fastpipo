"""Semantic / instance map decoding against the torch and transformers reference chains.

Pixels whose reference value lies within 1e-5 of the threshold (or whose top two classes are within
1e-5) are ambiguous: the kernel is not bit-identical to torch on every path (design.md), so they are
counted and printed instead of failing.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import fastpipo as fpp

torch = pytest.importorskip("torch")
F = torch.nn.functional
TOL = 1e-5


def _meta(orig, resized, out, pad):
    return fpp.ImageMeta(orig, resized, (resized[1] / orig[1], resized[0] / orig[0]), (0, 0), pad, (0, 0), out)


CASES = [
    _meta((480, 640), (320, 320), (384, 384), (0, 32, 0, 32)),
    _meta((300, 200), (300, 200), (320, 320), (60, 10, 60, 10)),
    _meta((333, 517), (192, 288), (192, 288), (0, 0, 0, 0)),
]


def _torch_two_step(x, m):
    t = torch.from_numpy(x)[None]
    oh, ow = m.output_shape
    if tuple(t.shape[-2:]) != (oh, ow):
        t = F.interpolate(t, size=(oh, ow), mode="bilinear", align_corners=False)
    top, left, (h, w) = m.pad[1], m.pad[0], m.resized_shape
    t = t[:, :, top : top + h, left : left + w]
    return F.interpolate(t, size=m.orig_shape, mode="bilinear", align_corners=False)[0].numpy()


@pytest.mark.parametrize("m", CASES)
def test_semantic_two_step_vs_torch(m, capsys):
    x = np.random.default_rng(1).normal(size=(6, 48, 48)).astype(np.float32)
    ref = _torch_two_step(x, m)
    got = fpp.semantic_masks(x, m)
    want = ref.argmax(0)
    top2 = np.sort(ref, axis=0)[-2:]
    ambiguous = (top2[1] - top2[0]) < TOL
    assert np.array_equal(got[~ambiguous], want[~ambiguous])
    print(f"ambiguous pixels: {int(ambiguous.sum())} of {ambiguous.size}")


@pytest.mark.parametrize("m", CASES)
def test_resize_masks_two_step_vs_torch(m):
    x = np.random.default_rng(2).normal(size=(3, 40, 40)).astype(np.float32)
    got = fpp.resize_masks(x, m, threshold=0.25)
    for i in range(3):
        ref = _torch_two_step(x[i : i + 1], m)[0]
        amb = np.abs(ref - 0.25) < TOL
        assert np.array_equal(got[i][~amb], (ref > 0.25)[~amb])


def test_semantic_direct_vs_transformers():
    transformers = pytest.importorskip("transformers")
    proc = transformers.SegformerImageProcessor()
    x = np.random.default_rng(3).normal(size=(2, 7, 32, 32)).astype(np.float32)
    metas = [_meta((90, 120), (64, 64), (64, 64), (0, 0, 0, 0)), _meta((50, 70), (64, 64), (64, 64), (0, 0, 0, 0))]
    out = SimpleNamespace(logits=torch.from_numpy(x))
    ref = proc.post_process_semantic_segmentation(out, target_sizes=[m.orig_shape for m in metas])
    got = fpp.semantic_masks(x, fpp.BatchMeta(metas), chain="direct")
    for i in range(2):
        full = F.interpolate(torch.from_numpy(x[i : i + 1]), size=metas[i].orig_shape, mode="bilinear", align_corners=False)[0].numpy()
        top2 = np.sort(full, axis=0)[-2:]
        amb = (top2[1] - top2[0]) < TOL
        assert np.array_equal(got[i][~amb], ref[i].numpy()[~amb])
