"""Probes of the v0.16 Ultralytics tiling rules (reference behavior, not a benchmark). One-line verdicts.

Run in the ML venv (needs torch, torchvision and ultralytics 8.4.222):

    python benchmarks/python/probe_ultralytics_tiles.py            # every probe
    python benchmarks/python/probe_ultralytics_tiles.py depth      # one probe
"""

from __future__ import annotations

import sys

import numpy as np


def _windows(shape, size, overlap=0.2):
    from ultralytics.data.utils import tile_windows

    return tile_windows(shape, size, overlap)


def probe_depth() -> bool:
    """The NumPy blend (out += map * weight, divide by the float32 weights) against ops.merge_tiles."""
    import torch
    from ultralytics.utils.ops import merge_tiles

    rng = np.random.default_rng(0)
    ok = True
    for dtype in (np.float16, np.float32, np.float64):
        shape = (700, 1000)
        wins = _windows(shape, 320)
        maps = [rng.uniform(0.1, 9.0, (y2 - y1, x2 - x1)).astype(dtype) for x1, y1, x2, y2 in wins]
        ref = merge_tiles([{"depth": torch.from_numpy(m)} for m in maps], wins, shape, 0.7, False, 300)["depth"].numpy()
        h, w = maps[0].shape
        y, x = np.arange(h), np.arange(w)
        weight = np.minimum(np.minimum(y + 1, h - y)[:, None], np.minimum(x + 1, w - x)[None]).astype(np.float32)
        out = np.zeros(shape, dtype)
        wsum = np.zeros(shape, np.float32)
        for m, (x1, y1, x2, y2) in zip(maps, wins):
            out[y1:y2, x1:x2] += m * weight
            wsum[y1:y2, x1:x2] += weight
        mine = out / wsum
        same = mine.dtype == ref.dtype and np.array_equal(mine, ref)
        ok &= same
        print(f"depth {np.dtype(dtype).name}: {'equal' if same else 'DIFFERENT'} (result dtype {ref.dtype})")
    return ok


def probe_probs() -> bool:
    """torch's probs mean(0) against NumPy's mean: informational, the adapter uses torch."""
    import torch

    rng = np.random.default_rng(1)
    differ = 0
    for _ in range(117):
        t = int(rng.integers(2, 40))
        p = rng.random((t, 80), dtype=np.float32)
        differ += not np.array_equal(torch.from_numpy(p).mean(0).numpy(), p.mean(0))
    print(f"probs: NumPy mean differs from torch mean(0) in {differ} of 117 cases (informational)")
    return True


def probe_float16_keypoints() -> bool:
    """np.add(kp16, off32, out=kp16, casting='same_kind') against torch's in-place float16 add."""
    import torch

    rng = np.random.default_rng(2)
    kp = rng.uniform(0, 3000, 100_000).astype(np.float16)
    off = rng.integers(0, 3000, 100_000).astype(np.float32)
    ref = torch.from_numpy(kp.copy())
    ref += torch.from_numpy(off)
    mine = kp.copy()
    np.add(mine, off, out=mine, casting="same_kind")
    same = np.array_equal(ref.numpy(), mine)
    print(f"float16 keypoint shift: {'equal' if same else 'DIFFERENT'} on 100,000 values")
    return same


def probe_float16_class_offset() -> bool:
    """fp16(c) * 7681 in NumPy against torch for c = 0..79 (the offset overflows to inf on a 3840-px image)."""
    import torch

    c = np.arange(80).astype(np.float16)
    ref = (torch.from_numpy(c)[:, None] * 7681).numpy()[:, 0]
    with np.errstate(over="ignore"):
        mine = (c[:, None] * 7681)[:, 0]
    same = mine.dtype == np.float16 and np.array_equal(ref, mine, equal_nan=True)
    print(f"float16 class offset: {'equal' if same else 'DIFFERENT'} for c = 0..79 (first inf at c = {int(np.argmax(np.isinf(ref)))})")
    return same


def probe_tv_nms() -> bool:
    """fpp's tv_nms_f32 on class-offset boxes against torchvision.ops.nms on 10 random 5,000-box sets."""
    import torch
    import torchvision

    from fastpipo import _core

    rng = np.random.default_rng(3)
    bad = 0
    for _ in range(10):
        n = 5000
        xy = rng.uniform(0, 3000, (n, 2)).astype(np.float32)
        wh = rng.uniform(5, 300, (n, 2)).astype(np.float32)
        boxes = np.concatenate([xy, xy + wh], 1)
        boxes += (rng.integers(0, 10, n).astype(np.float32) * 7681)[:, None]
        scores = rng.random(n, dtype=np.float32)
        ref = torchvision.ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), 0.7).numpy()
        mine = np.asarray(_core.tv_nms_f32(boxes, scores, 0.7)[0])
        bad += not np.array_equal(ref, mine)
    print(f"tv_nms_f32 vs torchvision.ops.nms: {'equal' if not bad else 'DIFFERENT'} on 10 sets ({bad} differ)")
    return not bad


PROBES = {
    "depth": probe_depth,
    "probs": probe_probs,
    "kp16": probe_float16_keypoints,
    "offset16": probe_float16_class_offset,
    "tvnms": probe_tv_nms,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(PROBES)
    results = [PROBES[n]() for n in names]
    sys.exit(0 if all(results) else 1)
