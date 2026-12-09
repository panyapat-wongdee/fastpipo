"""The tile fragment kernels against a NumPy brute force written from the rules of the design (no reference library)."""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from fastpipo import _core


def brute_fragments(ext, own_idx, windows, W, H):
    f32 = np.float32
    own = windows[own_idx]
    border = np.array([0, 0, W, H], f32)
    cand = np.concatenate([ext[:, :2] <= own[:, :2] + f32(2), ext[:, 2:] >= own[:, 2:] - f32(2)], 1) & (own != border)
    cand = cand.any(1)
    out = np.zeros(len(ext), bool)
    for i in np.flatnonzero(cand):
        e = ext[i]
        inside = np.concatenate([windows[:, :2] + f32(2) < e[:2], windows[:, 2:] - f32(2) > e[2:]], 1) | (windows == border)
        out[i] = inside.all(1).any()
    return out


def brute_lone(ext, offsets, lone, kept):
    f32 = np.float32
    e = (ext + offsets[:, None])[lone][:, None]
    k = (ext + offsets[:, None])[kept]
    with np.errstate(invalid="ignore"):
        overlap = np.clip(np.minimum(e[..., 2:], k[:, 2:]) - np.maximum(e[..., :2], k[:, :2]), 0, None).prod(-1)
        half = (e[..., 2:] - e[..., :2]).prod(-1) / f32(2)
        return ~(overlap > half).any(1)


def windows_for(rng, t, W, H):
    x1 = rng.integers(0, W // 2, t)
    y1 = rng.integers(0, H // 2, t)
    x1[0] = y1[0] = 0
    x2 = np.minimum(x1 + rng.integers(W // 4, W, t), W)
    y2 = np.minimum(y1 + rng.integers(H // 4, H, t), H)
    x2[-1], y2[-1] = W, H
    return np.stack([x1, y1, x2, y2], 1).astype(np.float32)


def boxes_for(rng, n, W, H):
    xy = rng.uniform(0, 1, (n, 2)) * [W, H]
    wh = rng.uniform(0.02, 0.7, (n, 2)) * [W, H] * rng.uniform(0, 1, (n, 1)) ** 2
    return np.concatenate([xy, xy + wh], 1).astype(np.float32)


def test_tile_fragments_matches_brute_force():
    rng = np.random.default_rng(0)
    W, H = 1000, 600
    windows = windows_for(rng, 24, W, H)
    ext = boxes_for(rng, 2000, W, H)
    own = rng.integers(0, 24, 2000).astype(np.int64)
    # force many touching boxes: snap some sides to window edges +-2
    snap = rng.integers(0, 2000, 600)
    ext[snap, 0] = windows[own[snap], 0] + rng.choice([-2, 0, 1, 2, 3], 600)
    ext[snap, 2] = np.maximum(ext[snap, 2], ext[snap, 0] + 1)
    got = _core.tile_fragments(ext, own, windows, float(W), float(H))
    want = brute_fragments(ext, own, windows, W, H)
    assert got.dtype == bool and np.array_equal(got, want)
    assert want.any() and not want.all()


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(1, 8), st.integers(0, 60))
def test_tile_fragments_property(seed, t, n):
    rng = np.random.default_rng(seed)
    W, H = 200, 120
    windows = windows_for(rng, t, W, H)
    ext = np.round(boxes_for(rng, n, W, H))
    own = rng.integers(0, t, n).astype(np.int64)
    got = _core.tile_fragments(ext, own, windows, float(W), float(H))
    assert np.array_equal(got, brute_fragments(ext, own, windows, W, H))


def test_lone_fragments_matches_brute_force():
    rng = np.random.default_rng(1)
    ext = boxes_for(rng, 2000, 1000, 600)
    offsets = (rng.integers(0, 4, 2000) * np.float32(2001)).astype(np.float32)
    perm = rng.permutation(2000)
    lone, kept = perm[:300].astype(np.int64), perm[300:1200].astype(np.int64)
    got = _core.lone_fragments(ext, offsets, lone, kept)
    want = brute_lone(ext, offsets, lone, kept)
    assert got.dtype == bool and np.array_equal(got, want)


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(0, 30), st.integers(0, 30))
def test_lone_fragments_property(seed, f, k):
    rng = np.random.default_rng(seed)
    n = f + k + 1
    ext = np.round(boxes_for(rng, n, 100, 80))
    offsets = (rng.integers(0, 2, n) * np.float32(201)).astype(np.float32)
    perm = rng.permutation(n)
    lone, kept = perm[:f].astype(np.int64), perm[f : f + k].astype(np.int64)
    assert np.array_equal(_core.lone_fragments(ext, offsets, lone, kept), brute_lone(ext, offsets, lone, kept))


def test_lone_fragments_inf_offset_is_never_covered():
    ext = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], np.float32)
    offsets = np.array([np.inf, np.inf], np.float32)
    got = _core.lone_fragments(ext, offsets, np.array([0], np.int64), np.array([1], np.int64))
    assert got.tolist() == [True]


def test_kernels_empty_and_errors():
    w = np.array([[0, 0, 10, 10]], np.float32)
    assert _core.tile_fragments(np.zeros((0, 4), np.float32), np.zeros(0, np.int64), w, 10.0, 10.0).shape == (0,)
    assert _core.lone_fragments(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)).shape == (0,)
    ext = np.array([[1, 1, 2, 2]], np.float32)
    with pytest.raises(ValueError):
        _core.tile_fragments(ext, np.array([1], np.int64), w, 10.0, 10.0)
    with pytest.raises(ValueError):
        _core.tile_fragments(np.array([[np.nan, 1, 2, 2]], np.float32), np.array([0], np.int64), w, 10.0, 10.0)
    with pytest.raises(ValueError):
        _core.lone_fragments(ext, np.zeros(1, np.float32), np.array([1], np.int64), np.zeros(0, np.int64))
