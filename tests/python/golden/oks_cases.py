"""Generators and the ambiguity rule shared by the OKS goldens."""

import numpy as np


def cluster_case(n, k, seed, vis=False, size=100.0, group=6):
    """`n` pose instances in clusters of about `group` jittered copies of one skeleton.

    The per-instance jitter varies, so pairwise OKS spreads around 0.5, 0.7 and 0.9 for COCO sigmas.
    Returns float32 keypoints `(n, k, 3 if vis else 2)`, distinct float64 scores and float64 areas (the
    box area, here the squared extent).
    """
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0, 1000, (max(1, n // group), 1, 2))
    shapes = rng.uniform(-size / 2, size / 2, (max(1, n // group), k, 2))
    which = rng.integers(0, centers.shape[0], n)
    jitter = rng.uniform(0.5, 8.0, (n, 1, 1)) * rng.normal(0, 1, (n, k, 2))
    xy = centers[which] + shapes[which] + jitter
    kpts = xy.astype(np.float32)
    if vis:
        kpts = np.concatenate([kpts, rng.uniform(0, 1, (n, k, 1)).astype(np.float32)], axis=2)
    scores = rng.permutation(n).astype(np.float64) / n + rng.uniform(0, 1e-3, n)
    ext = xy.max(axis=1) - xy.min(axis=1)
    areas = (ext[:, 0] * ext[:, 1]).astype(np.float64)
    return kpts, scores, areas


def ambiguous(mm, kpts, scores, areas, threshold, sigmas, vis, want, got, tol=1e-6):
    """True when a kept instance of either result has an OKS within `tol` of the threshold to another one."""
    n = kpts.shape[0]
    k3 = kpts if kpts.shape[2] == 3 else np.concatenate([kpts, np.zeros(kpts.shape[:2] + (1,), kpts.dtype)], axis=2)
    flat = k3.reshape(n, -1)
    for i in set(want.tolist()) | set(got.tolist()):
        others = np.delete(np.arange(n), i)
        v = mm.oks_iou(flat[i], flat[others], areas[i], areas[others], sigmas, vis)
        if np.any(np.abs(v.astype(np.float64) - threshold) < tol):
            return True
    return False
