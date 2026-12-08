"""Probes for the v0.13 decoding rules: tie orders of torch / torchvision primitives and ulp distances of
activations against plain NumPy. Run in an environment with torch and torchvision; prints one verdict per line.

    python benchmarks/python/probe_decode.py [--seed 0]

The verdicts are recorded in docs/semantics.md ("v0.13 decoding rules"). Nothing here is imported by the package.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torchvision
from torchvision import ops


def ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance in float32 units in the last place (both arrays float32, finite, same sign domain)."""
    ia = a.astype(np.float32).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32).view(np.int32).astype(np.int64)
    # map negative floats to a monotonic integer line
    ia = np.where(ia < 0, np.int64(-(2**31)) - ia, ia)
    ib = np.where(ib < 0, np.int64(-(2**31)) - ib, ib)
    return np.abs(ia - ib)


def probe_nms_ties() -> None:
    boxes = torch.tensor([[0, 0, 10, 10]] * 4 + [[100, 100, 110, 110]], dtype=torch.float32)
    scores = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5])
    keep = ops.nms(boxes, scores, 0.5).tolist()
    print(f"nms equal scores, identical boxes: keep={keep} (stable by input index: {keep == [0, 4]})")
    rng = np.random.default_rng(0)
    s = torch.from_numpy(np.round(rng.random(5000).astype(np.float32) * 8) / 8)  # heavy ties
    b = torch.zeros(5000, 4)
    b[:, 2:] = 1.0
    b[:, 0] = torch.arange(5000, dtype=torch.float32) * 10
    b[:, 2] = b[:, 0] + 1
    keep = ops.nms(b, s, 0.5)
    stable = torch.sort(s, descending=True, stable=True)[1]
    default = torch.sort(s, descending=True)[1]
    print(f"nms order with heavy ties equals stable descending sort: {bool((keep == stable).all())}; "
          f"torch.sort(descending) default equals stable: {bool((default == stable).all())}")


def probe_nms_threshold() -> None:
    boxes = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 5]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8])
    at = ops.nms(boxes, scores, 0.5).tolist()
    below = ops.nms(boxes, scores, float(np.nextafter(0.5, 0))).tolist()
    print(f"nms IoU == threshold keeps both: {at == [0, 1]}; threshold just below suppresses: {below == [0]}")
    # float32 IoU compared with a double threshold: IoU = 1/3 in float32 is below the double 1/3
    boxes = torch.tensor([[0, 0, 3, 1], [2, 0, 5, 1]], dtype=torch.float32)  # inter 1, union 5 -> 0.2
    iou32 = np.float32(1) / (np.float32(3) + np.float32(3) - np.float32(1))
    for thr in (float(iou32), float(np.nextafter(np.float64(iou32), 0)), float(np.nextafter(np.float64(iou32), 1))):
        kept = ops.nms(boxes, torch.tensor([0.9, 0.8]), thr).tolist()
        print(f"  iou32={float(iou32)!r} thr={thr!r}: keep={kept} (suppresses when double(iou32) > thr)")


def probe_nms_inverted() -> None:
    boxes = torch.tensor([[10, 10, 0, 0], [10, 10, 0, 0], [0, 0, 10, 10]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7])
    print(f"nms inverted boxes: keep={ops.nms(boxes, scores, 0.5).tolist()}")
    boxes = torch.tensor([[10, 0, 0, 10], [0, 0, 10, 10]], dtype=torch.float32)
    print(f"nms x-inverted vs normal: keep={ops.nms(boxes, torch.tensor([0.9, 0.8]), 0.1).tolist()}")


def probe_batched_nms() -> None:
    rng = np.random.default_rng(1)
    for n in (999, 1000, 1001):  # the switch is on numel = 4 * n > 4000
        xy = rng.random((n, 2), dtype=np.float32) * 300
        wh = rng.random((n, 2), dtype=np.float32) * 30 + 5
        boxes = torch.from_numpy(np.concatenate([xy, xy + wh], 1).astype(np.float32))
        scores = torch.from_numpy(rng.random(n, dtype=np.float32))
        idxs = torch.from_numpy(rng.integers(0, 5, n))
        got = ops.batched_nms(boxes, scores, idxs, 0.5)
        offsets = idxs.to(boxes) * (boxes.max() + 1)
        trick = ops.nms(boxes + offsets[:, None], scores, 0.5)
        print(f"batched_nms n={n}: equals coordinate trick: {bool(torch.equal(got, trick))}")
    # tie order of the vanilla branch: equal scores across classes
    n = 1001
    boxes = torch.zeros(n, 4)
    boxes[:, 0] = torch.arange(n, dtype=torch.float32) * 10
    boxes[:, 2] = boxes[:, 0] + 1
    boxes[:, 3] = 1
    scores = torch.full((n,), 0.5)
    idxs = torch.from_numpy(np.arange(n) % 3)
    got = ops.batched_nms(boxes, scores, idxs, 0.5)
    ref = torch.sort(scores[got], descending=True)[1]
    print(f"batched_nms vanilla ties: output follows class loop order then sort: first 6={got[:6].tolist()}")
    del ref


def probe_torch_primitives() -> None:
    x = torch.tensor([[0.2, 0.9, 0.9, 0.1], [0.5, 0.5, 0.5, 0.5]])
    v, i = x.max(1)
    print(f"torch.max(dim) ties: argmax={i.tolist()} (first index: {i.tolist() == [1, 0]})")
    t = torch.tensor([0.5, 0.9, 0.5, 0.9, 0.5, 0.1, 0.9])
    tv, ti = t.topk(4)
    print(f"torch.topk ties (small): idx={ti.tolist()} (by ascending index: {ti.tolist() == [1, 3, 6, 0]})")
    rng = np.random.default_rng(2)
    big = torch.from_numpy(np.round(rng.random(200000).astype(np.float32) * 16) / 16)
    for k in (100, 1000, 5000):
        _, bi = big.topk(k)
        _, si = torch.sort(big, descending=True, stable=True)
        print(f"torch.topk ties (n=200000, k={k}) equals stable sort prefix: {bool(torch.equal(bi, si[:k]))}")
    a = torch.from_numpy(np.round(rng.random(60000).astype(np.float32) * 16) / 16)
    ad = torch.argsort(a, descending=True)
    ast = torch.argsort(a, descending=True, stable=True)
    print(f"torch.argsort(descending) equals stable on 60000 ties: {bool(torch.equal(ad, ast))}")
    m = torch.tensor([[0.1, 0.9, 0.8], [0.7, 0.2, 0.95]])
    print(f"torch.where order on (n, nc): {torch.where(m > 0.5)[0].tolist()} {torch.where(m > 0.5)[1].tolist()}"
          " (row-major)")


def probe_activations(seed: int) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    x = (rng.random(2_000_000, dtype=np.float32) * 24 - 12).astype(np.float32)
    ref = torch.sigmoid(torch.from_numpy(x)).numpy()
    one = np.float32(1)
    mine = (one / (one + np.exp(-x))).astype(np.float32)
    sig = int(ulp_distance(ref, mine).max())
    print(f"sigmoid: max ulp of 1 / (1 + exp(-x)) in float32 NumPy vs torch.sigmoid = {sig}")
    out = {}
    for c in (92, 81):
        z = (rng.random((2_000_000 // c, c), dtype=np.float32) * 24 - 12).astype(np.float32)
        ref = torch.softmax(torch.from_numpy(z), -1).numpy()
        e = np.exp(z - z.max(-1, keepdims=True))
        mine = (e / e.sum(-1, keepdims=True)).astype(np.float32)
        out[c] = int(ulp_distance(ref, mine).max())
        print(f"softmax C={c}: max ulp of max-subtracted float32 NumPy vs torch.softmax = {out[c]}")
    soft = max(out.values())
    s_sig = min(16, sig + (sig % 2))
    s_soft = min(16, soft + (soft % 2))
    print(f"S_SIGMOID={s_sig} S_SOFTMAX={s_soft} (max rounded up to even, cap 16)")
    return s_sig, s_soft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(f"torch {torch.__version__} torchvision {torchvision.__version__} threads={torch.get_num_threads()}")
    probe_nms_ties()
    probe_nms_threshold()
    probe_nms_inverted()
    probe_batched_nms()
    probe_torch_primitives()
    probe_activations(args.seed)


if __name__ == "__main__":
    main()
