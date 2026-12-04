"""ensemble-boxes polygon rule (`eb::rotated_iou`, `eb::quad_iou`) against ensemble-boxes 1.0.11, bit for bit."""

import numpy as np
import pytest

eb_rotated = pytest.importorskip("ensemble_boxes.ensemble_boxes_wbf_rotated")
eb_quad = pytest.importorskip("ensemble_boxes.ensemble_boxes_wbf_quadrangle")
from fastpipo import _core  # noqa: E402

ROTATED, QUADRANGLE = 0, 1


def _rotated_pairs(n, seed):
    rng = np.random.default_rng(seed)
    a = np.column_stack([rng.random(n), rng.random(n), rng.uniform(0.02, 0.3, n), rng.uniform(0.02, 0.3, n),
                         rng.uniform(-180, 180, n)])
    b = a.copy()
    near = rng.random(n) < 0.8
    b[near, 0] += rng.normal(0, 0.03, near.sum())
    b[near, 1] += rng.normal(0, 0.03, near.sum())
    b[near, 2:4] *= 1 + rng.normal(0, 0.1, (near.sum(), 2))
    b[near, 4] += rng.normal(0, 5, near.sum())
    far = ~near
    b[far] = np.column_stack([rng.random(far.sum()), rng.random(far.sum()), rng.uniform(0.02, 0.3, far.sum()),
                              rng.uniform(0.02, 0.3, far.sum()), rng.uniform(-180, 180, far.sum())])
    # exact angles make parallel edges (|det| < 1e-12 in the clipper), identical boxes and containment
    special = rng.random(n) < 0.3
    a[special, 4] = rng.choice([0.0, 90.0, 45.0, -45.0], special.sum())
    b[special, 4] = rng.choice([0.0, 90.0, 45.0, -45.0], special.sum())
    same = rng.random(n) < 0.05
    b[same] = a[same]
    inside = rng.random(n) < 0.05
    b[inside, :2] = a[inside, :2]
    b[inside, 4] = a[inside, 4]
    b[inside, 2:4] = a[inside, 2:4] * 0.5
    # shared edge: same height and angle, shifted by exactly one width along x for angle 0
    edge = rng.random(n) < 0.05
    a[edge, 4] = 0.0
    b[edge] = a[edge]
    b[edge, 0] = a[edge, 0] + a[edge, 2]
    return a, b


def _quad_pairs(n, seed):
    rng = np.random.default_rng(seed)
    a, b = _rotated_pairs(n, seed)
    out = []
    for rows in (a, b):
        corners = np.stack([eb_rotated.rotated_box_corners(*r) for r in rows])
        corners = corners + rng.normal(0, 0.005, corners.shape) * (rng.random((n, 1, 1)) < 0.5)
        out.append(corners.reshape(n, 8))
    return out


@pytest.mark.parametrize("seed", [0, 1])
def test_eb_iou_matches_reference_rotated(seed):
    a, b = _rotated_pairs(20000, seed)
    for ra, rb in zip(a, b):
        ca, cb = eb_rotated.rotated_box_corners(*ra), eb_rotated.rotated_box_corners(*rb)
        got = _core._eb_iou(ROTATED, ca, cb, ra[2], ra[3], rb[2], rb[3])
        assert got == eb_rotated.bb_intersection_over_union_rotated(ra, rb)


@pytest.mark.parametrize("seed", [0, 1])
def test_eb_iou_matches_reference_quadrangle(seed):
    a, b = _quad_pairs(20000, seed)
    for ra, rb in zip(a, b):
        oa, ob = eb_quad.order_quadrangle(ra), eb_quad.order_quadrangle(rb)
        got = _core._eb_iou(QUADRANGLE, oa, ob, 0.0, 0.0, 0.0, 0.0)
        assert got == eb_quad.bb_intersection_over_union_quadrangle(ra, rb)
