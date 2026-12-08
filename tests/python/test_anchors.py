"""Native cases for grid_anchors and ssd_default_boxes (bit-exact comparisons with torchvision are in golden/)."""

import numpy as np
import pytest

import fastpipo as fpp


def test_grid_anchors_hand_checked():
    a = fpp.grid_anchors((64, 64), [(2, 2)], ((32,),), ((1.0,),))
    assert a.dtype == np.float32 and a.shape == (4, 4)
    assert a.tolist() == [[-16, -16, 16, 16], [16, -16, 48, 16], [-16, 16, 16, 48], [16, 16, 48, 48]]


def test_grid_anchors_orders_ratios_then_sizes_per_cell_and_levels_in_sequence():
    a = fpp.grid_anchors((64, 128), [(1, 2), (1, 1)], ((8, 16), (32,)), ((0.5, 2.0), (1.0,)))
    # level 0: 2 cells x 4 anchors (ratio-major, size-minor), stride (64 // 1, 128 // 2) = (64, 64); level 1: 1 cell
    assert a.shape == (2 * 4 + 1, 4)
    ws = a[:4, 2] - a[:4, 0]
    hs = a[:4, 3] - a[:4, 1]
    assert (ws < hs).tolist() == [False, False, True, True]  # ratio 0.5 (h/w) is wide, ratio 2.0 is tall
    assert a[4, 0] - a[0, 0] == 64  # the second cell is one stride (64) to the right
    assert a[8].tolist() == [-16, -16, 16, 16]  # level 1: one 32-pixel anchor


def test_grid_anchors_accepts_flat_sizes_like_anchor_generator():
    nested = fpp.grid_anchors((64, 64), [(2, 2), (1, 1)], ((16,), (32,)), ((1.0, 2.0), (1.0, 2.0)))
    flat = fpp.grid_anchors((64, 64), [(2, 2), (1, 1)], (16, 32), (1.0, 2.0))
    assert np.array_equal(nested, flat)


def test_grid_anchors_validation():
    with pytest.raises(ValueError, match="feature_sizes"):
        fpp.grid_anchors((64, 64), [(2, 2)], ((16,), (32,)), ((1.0,), (1.0,)))
    with pytest.raises(ValueError, match="aspect_ratios"):
        fpp.grid_anchors((64, 64), [(2, 2)], ((16,),), ((1.0,), (1.0,)))
    with pytest.raises(ValueError, match="image_size"):
        fpp.grid_anchors((0, 64), [(2, 2)], ((16,),), ((1.0,),))
    with pytest.raises(TypeError):
        fpp.grid_anchors((64.0, 64), [(2, 2)], ((16,),), ((1.0,),))
    with pytest.raises(ValueError, match="feature_sizes"):
        fpp.grid_anchors((64, 64), [(2, 0)], ((16,),), ((1.0,),))


def test_ssd_default_boxes_hand_checked():
    b = fpp.ssd_default_boxes((100, 200), [(1, 1)], [[]])
    assert b.dtype == np.float32 and b.shape == (2, 4)  # two boxes per cell without extra aspect ratios
    s, sp = 0.15, np.sqrt(0.15 * 0.9)
    want = [
        [(0.5 - 0.5 * s) * 200, (0.5 - 0.5 * s) * 100, (0.5 + 0.5 * s) * 200, (0.5 + 0.5 * s) * 100],
        [(0.5 - 0.5 * sp) * 200, (0.5 - 0.5 * sp) * 100, (0.5 + 0.5 * sp) * 200, (0.5 + 0.5 * sp) * 100],
    ]
    assert np.allclose(b, want, atol=1e-4)


def test_ssd_default_boxes_counts_and_clip():
    b = fpp.ssd_default_boxes((300, 300), [(2, 2), (1, 1)], [[2], [2, 3]], scales=[0.2, 0.5, 1.2])
    assert b.shape == (4 * 4 + 1 * 6, 4)
    unclipped = fpp.ssd_default_boxes((300, 300), [(1, 1)], [[2, 3]], scales=[0.9, 1.5], clip=False)
    clipped = fpp.ssd_default_boxes((300, 300), [(1, 1)], [[2, 3]], scales=[0.9, 1.5], clip=True)
    assert not np.array_equal(unclipped, clipped)  # wh pairs above 1 are clamped only with clip=True


def test_ssd_default_boxes_validation():
    with pytest.raises(ValueError, match="aspect_ratios"):
        fpp.ssd_default_boxes((300, 300), [(2, 2)], [[2], [2]])
    with pytest.raises(ValueError, match="steps"):
        fpp.ssd_default_boxes((300, 300), [(2, 2)], [[2]], steps=[8, 16])
    with pytest.raises(ValueError, match="scales"):
        fpp.ssd_default_boxes((300, 300), [(2, 2)], [[2]], scales=[0.2])
