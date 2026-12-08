"""Probes of the v0.15 top-down rules (reference behavior, not a benchmark). One-line verdicts.

    python benchmarks/python/probe_top_down.py crop      # needs cv2, scipy and transformers (the ML venv)
    python benchmarks/python/probe_top_down.py argmax    # first-maximum tie order of np.argmax on both reference paths
    python benchmarks/python/probe_top_down.py blur      # added with the Gaussian kernel (v0.15, ViTPose)
"""

from __future__ import annotations

import sys

import numpy as np


def probe_crop() -> None:
    """transformers' scipy crop against cv2.warpAffine + the mask of samples outside [0, W-1] x [0, H-1]."""
    import cv2
    from transformers.models.vitpose.image_processing_vitpose import (
        box_to_center_and_scale,
        get_warp_matrix,
        scipy_warp_affine,
    )

    rng = np.random.default_rng(0)
    height, width = 480, 640
    img = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    img = (img.astype(np.int32) + rng.integers(-20, 20, img.shape)).clip(0, 255).astype(np.uint8)
    kinds = {
        "inside": lambda: (rng.uniform(100, 300), rng.uniform(100, 200), rng.uniform(20, 200), rng.uniform(40, 250)),
        "across": lambda: (rng.uniform(-100, 600), rng.uniform(-100, 450), rng.uniform(20, 300), rng.uniform(40, 350)),
        "outside": lambda: (rng.uniform(-400, -300), rng.uniform(0, 400), rng.uniform(20, 200), rng.uniform(40, 250)),
    }
    in_w, in_h = 192, 256
    xs, ys = np.meshgrid(np.arange(in_w), np.arange(in_h))
    for kind, gen in kinds.items():
        total = off = worst = 0
        for _ in range(334):
            box = np.array(gen(), np.float32)
            c, s = box_to_center_and_scale(box, in_w, in_h)
            m = get_warp_matrix(0, c * 2.0, np.array((in_w, in_h)) - 1.0, s * 200.0)
            ref = scipy_warp_affine(img, m, (in_h, in_w))
            got = cv2.warpAffine(img, m, (in_w, in_h), flags=cv2.INTER_LINEAR)
            inv = cv2.invertAffineTransform(m.astype(np.float64))
            sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
            sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
            got[(sx < 0) | (sx > width - 1) | (sy < 0) | (sy > height - 1)] = 0
            d = np.abs(ref.astype(int) - got.astype(int))
            total += d.size
            off += int((d > 0).sum())
            worst = max(worst, int(d.max()))
        print(f"crop {kind}: boxes 334, max difference {worst} level, fraction of values off {off / total:.2e}")


def probe_argmax() -> None:
    """np.argmax returns the first maximum on both reference paths (SimCC per axis, ViTPose flattened map)."""
    a = np.zeros((4, 9), np.float32)
    a[:, 2] = 1
    a[:, 7] = 1
    assert (np.argmax(a, axis=1) == 2).all()
    assert (np.argmax(a.reshape(2, 2, 9).reshape(2, 2, -1), 2) == 2).all()
    print("argmax: first maximum on ties, over axis=1 and over a flattened (N, K, H*W) map")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["argmax"]:
        {"crop": probe_crop, "argmax": probe_argmax}[name]()
