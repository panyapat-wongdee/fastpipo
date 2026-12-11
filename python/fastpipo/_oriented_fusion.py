"""Engine of `weighted_boxes_fusion_rotated` and `weighted_boxes_fusion_quadrangle` (ensemble-boxes 1.0.11).

Approach A of `specs/v0.5-oriented-fusion/design.md`: Python drives the per-box loop of each label. The C++
state (`_core.EbOrientedFusion`) does the candidate search with the reference prefilter, the polygon clipping, the
member sums and the float32 rounding of the fused rows. Every call that uses a transcendental function or `np.dot`
(`np.radians`, `np.cos`, `np.sin`, `np.log`, `np.arctan2`, `np.hypot`) stays here, in NumPy, with the reference's own
call shapes where the batched form is not provably identical (docs/semantics.md, "v0.5 reference rules"). Since v0.20
the loop defers the fused corners to batched calls and lets C++ decide alignments and quadrangle orders that are not
near ties (`_loop_deferred`; docs/architecture.md, "Oriented soft-NMS and fusion").

The helper functions that mirror the reference (`rotated_box_corners`, `order_quadrangle`, `polygon_area`,
`align_to_reference`, `wrap_angle`) follow ensemble-boxes 1.0.11 (https://github.com/ZFTurbo/Weighted-Boxes-Fusion),
MIT License, Copyright (c) 2020 ZFTurbo (Roman Solovyev). The notice applies to those functions; the full license
text is in LICENSES/ensemble-boxes.txt, which the wheel and the sdist ship.
"""

from __future__ import annotations

import functools
from math import isfinite

import numpy as np

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._fusion import (
    _F32_DIVISION,
    _eb_rescale,
    _first_seen_codes,
    _reference_final_order,
    _reference_visit_order,
    _tie_order,
)

MAX_EDGE = np.sqrt(2)  # the longest edge of a rotated box in a normalized image


# ---------------------------------------------------------------------------------------------------------------------
# the reference's scalar helpers


def wrap_angle(angle):
    """Wrap an angle in degrees into [-90, 90) with Python's floored `%`."""
    return ((angle + 90) % 180) - 90


def rotated_box_corners(cx, cy, w, h, angle_deg):
    """The reference's corner computation (`local.dot(rot.T)` goes through BLAS)."""
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    dx, dy = w / 2.0, h / 2.0
    local = np.array([(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)])
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    return local.dot(rot.T) + np.array([cx, cy])


def order_quadrangle(pts):
    """Canonical counter-clockwise order of 4 vertices, starting from the top-left-most one."""
    pts = np.asarray(pts, dtype=float).reshape(4, 2)
    offsets = (pts - np.add.reduce(pts, axis=0) * 0.25).T
    angles = np.arctan2(offsets[1], offsets[0])
    pts = pts[angles.argsort()]
    ys = pts.T[1]
    start = 0 if ys[0] < ys[1] and ys[0] < ys[2] and ys[0] < ys[3] else np.lexsort(pts.T)[0]
    if start:
        pts = pts.take(((0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2))[start], axis=0)
    return pts


def polygon_area(pts):
    """Shoelace area, `abs(sum) / 2.0` (0.0 below 3 points)."""
    if len(pts) < 3:
        return 0.0
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def align_to_reference(w, h, angle, ref_w, ref_h, ref_angle):
    """Pick the parametrization of a rotated box closest to the reference box (see the reference's docstring)."""
    d_same = wrap_angle(angle - ref_angle)
    d_swap = wrap_angle(angle + 90 - ref_angle)
    cost_same = abs(np.log(w / ref_w)) + abs(np.log(h / ref_h)) + abs(np.radians(d_same))
    cost_swap = abs(np.log(h / ref_w)) + abs(np.log(w / ref_h)) + abs(np.radians(d_swap))
    if cost_swap < cost_same:
        return h, w, ref_angle + d_swap
    return w, h, ref_angle + d_same


# ---------------------------------------------------------------------------------------------------------------------
# batched forms of the per-box NumPy calls (checked against the scalar forms at first use)


def rotated_corners_batched(cx, cy, w, h, angle_deg):
    """`rotated_box_corners` for arrays, `(n, 4, 2)`. A batched `np.matmul` equals the reference's `dot`; the explicit
    `lx * cos - ly * sin` form does not (BLAS fuses the multiply-add)."""
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    n = theta.shape[0]
    dx = w / 2.0
    dy = h / 2.0
    ndx, ndy = -dx, -dy
    # the arrays np.stack would build, filled in place (the same values and layout, fewer calls)
    local = np.empty((n, 4, 2))
    local[:, 0, 0], local[:, 0, 1] = ndx, ndy
    local[:, 1, 0], local[:, 1, 1] = dx, ndy
    local[:, 2, 0], local[:, 2, 1] = dx, dy
    local[:, 3, 0], local[:, 3, 1] = ndx, dy
    rot = np.empty((n, 2, 2))
    rot[:, 0, 0], rot[:, 0, 1] = cos_t, -sin_t
    rot[:, 1, 0], rot[:, 1, 1] = sin_t, cos_t
    centre = np.empty((n, 1, 2))
    centre[:, 0, 0], centre[:, 0, 1] = cx, cy
    return np.matmul(local, np.transpose(rot, (0, 2, 1))) + centre


def order_quadrangle_batched(pts):
    """`order_quadrangle` for `(n, 4, 2)` float64 points: one `arctan2`, `argsort(axis=1)`, then the lexicographic
    minimum of (y, x) with the first index on ties (what `np.lexsort(pts.T)[0]` returns)."""
    n = pts.shape[0]
    offsets = pts - np.add.reduce(pts, axis=1)[:, None, :] * 0.25
    angles = np.arctan2(offsets[:, :, 1], offsets[:, :, 0])
    order = np.argsort(angles, axis=1)
    pts = np.take_along_axis(pts, order[:, :, None], axis=1)
    ys, xs = pts[:, :, 1], pts[:, :, 0]
    start = np.zeros(n, dtype=np.int64)
    best_y, best_x = ys[:, 0].copy(), xs[:, 0].copy()
    for k in range(1, 4):
        better = (ys[:, k] < best_y) | ((ys[:, k] == best_y) & (xs[:, k] < best_x))
        start = np.where(better, k, start)
        best_y = np.where(better, ys[:, k], best_y)
        best_x = np.where(better, xs[:, k], best_x)
    idx = (start[:, None] + np.arange(4)[None, :]) % 4
    return np.take_along_axis(pts, idx[:, :, None], axis=1)


def polygon_area_batched(pts):
    """`polygon_area` of `(n, 4, 2)` points, adding the four terms in the reference's order."""
    area = np.zeros(pts.shape[0])
    for i in range(4):
        j = (i + 1) % 4
        area = area + (pts[:, i, 0] * pts[:, j, 1] - pts[:, j, 0] * pts[:, i, 1])
    return np.abs(area) / 2.0


@functools.lru_cache(maxsize=None)
def _batched_forms_match():
    """(rotated corners, order_quadrangle) batched forms equal the reference's per-box calls on this build of NumPy.
    A mismatch (another BLAS, another SIMD path) switches to the per-box calls, which are exact by construction."""
    rng = np.random.default_rng(20261202)
    n = 1024
    cx, cy = rng.random(n), rng.random(n)
    w, h = rng.random(n) * 1.5, rng.random(n) * 1.5
    angle = rng.uniform(-180.0, 180.0, n)
    special = rng.random(n) < 0.1
    angle[special] = rng.choice([0.0, 45.0, -45.0, 90.0, -90.0, 180.0], special.sum())
    scalar = np.stack([rotated_box_corners(cx[i], cy[i], w[i], h[i], angle[i]) for i in range(n)])
    rotated_ok = np.array_equal(scalar, rotated_corners_batched(cx, cy, w, h, angle))
    pts = rng.random((n, 4, 2))
    pts[: n // 8, 1, 1] = pts[: n // 8, 0, 1]
    pts[n // 8 : n // 4, 2] = pts[n // 8 : n // 4, 0]
    pts[n // 4 : n // 3, :, 1] = 0.5
    scalar = np.stack([order_quadrangle(pts[i]) for i in range(n)])
    quad_ok = np.array_equal(scalar, order_quadrangle_batched(pts))
    return bool(rotated_ok), bool(quad_ok)


def rotated_corners_rows(rows):
    """Corners `(n, 4, 2)` of rows with columns cx, cy, w, h, angle at 4..8."""
    if _batched_forms_match()[0]:
        return np.ascontiguousarray(rotated_corners_batched(rows[:, 4], rows[:, 5], rows[:, 6], rows[:, 7], rows[:, 8]))
    return np.ascontiguousarray(np.stack([rotated_box_corners(*r[4:9]) for r in rows]).reshape(-1, 4, 2))


def order_quadrangle_rows(points):
    """`order_quadrangle` of every row of `points` `(n, 4, 2)`."""
    points = np.ascontiguousarray(points, dtype=np.float64)
    if len(points) and _batched_forms_match()[1]:
        return np.ascontiguousarray(order_quadrangle_batched(points))
    if len(points) == 0:
        return points.reshape(0, 4, 2)
    return np.ascontiguousarray(np.stack([order_quadrangle(p) for p in points]))


# ---------------------------------------------------------------------------------------------------------------------
# the engine


def _rotated_division_warnings(terms):
    """The RuntimeWarnings of `get_weighted_box` for a cluster whose fused row is not finite (a zero total score): the
    reference's scalar divisions on the sums, in its order, so that NumPy raises the same warnings."""
    sum_cx, sum_cy, sum_w, sum_h, sum_angle, conf = (np.float64(t) for t in terms)
    fused_w, fused_h, fused_angle = sum_w / conf, sum_h / conf, sum_angle / conf
    if fused_w < fused_h:
        fused_w, fused_h, fused_angle = fused_h, fused_w, fused_angle + 90
    sum_cx / conf  # noqa: B018
    sum_cy / conf  # noqa: B018
    wrap_angle(fused_angle)


def _quadrangle_division_warnings(terms):
    """The same for `box[4:] /= conf` of the quadrangle fusion (a float32 array divided by a float64 scalar)."""
    box = np.array(terms[:8], dtype=np.float32)
    box /= np.float64(terms[8])


def _loop_rotated(state, rows, thr):
    """One label: the reference's clustering loop with the NumPy calls between the C++ steps."""
    values = rows.tolist()
    first = []
    for j in range(len(values)):
        k = state.step(j, thr)
        if k < 0:
            first.append(j)
            continue
        member = values[j]
        ref = values[first[k]]
        bw, bh, bangle = align_to_reference(member[6], member[7], member[8], ref[6], ref[7], ref[8])
        fused = state.join_rotated(k, j, bw, bh, bangle)
        cx, cy, w, h, angle = fused[4:9].tolist()
        if not (isfinite(cx) and isfinite(cy) and isfinite(w) and isfinite(h) and isfinite(angle)):
            _rotated_division_warnings(state.terms(k))
        state.set_geometry(k, rotated_box_corners(cx, cy, w, h, angle), float(np.hypot(w, h) / 2.0))


def _loop_quadrangle(state, rows, thr):
    for j in range(len(rows)):
        k = state.step(j, thr)
        if k < 0:
            continue
        fused = state.join_quad(k, j)
        if not np.isfinite(fused[4:12]).all():
            _quadrangle_division_warnings(state.terms(k))
        state.set_geometry(k, order_quadrangle(fused[4:12]), 0.0)


@functools.lru_cache(maxsize=None)
def _deferred_forms_match():
    """The batched corners, quadrangle order and `np.hypot` equal the per-join calls on this build of NumPy
    (`_batched_forms_match` and a check here); otherwise the stepwise loop runs."""
    rng = np.random.default_rng(20261211)
    w, h = rng.random(2048) * 0.5 + 1e-3, rng.random(2048) * 0.5 + 1e-3
    hyp = (np.hypot(w, h) / 2.0).tolist()
    hyp_ok = all(float(np.hypot(x, y) / 2.0) == v for x, y, v in zip(w.tolist(), h.tolist(), hyp))
    return bool(hyp_ok and all(_batched_forms_match()))


def _flush_rotated(state, rows):
    fused = state.pending_rows()
    if not len(fused):
        return
    for i in np.flatnonzero(~np.isfinite(fused[:, 4:9]).all(axis=1)):  # overflowing sums only
        _rotated_division_warnings(state.terms(int(state.pending()[i])))
    corners = rotated_corners_batched(fused[:, 4], fused[:, 5], fused[:, 6], fused[:, 7], fused[:, 8])
    state.finish_geometry(np.ascontiguousarray(corners), np.hypot(fused[:, 6], fused[:, 7]) / 2.0)


def _flush_quadrangle(state, rows):
    fused = state.pending_rows()
    if not len(fused):
        return
    bad = ~np.isfinite(fused[:, 4:12]).all(axis=1)
    for k in state.pending()[bad]:  # overflowing sums only
        _quadrangle_division_warnings(state.terms(int(k)))
    state.finish_geometry(np.ascontiguousarray(order_quadrangle_batched(fused[:, 4:12].reshape(-1, 4, 2))), None)


def _loop_deferred(state, rows, thr, rotated):
    """The clustering loop with deferred corners (`EbOrientedFusion.step_deferred`): equal to `_loop_rotated` /
    `_loop_quadrangle` when every weighted score is positive and finite and every row is finite (`_deferrable`).
    A step whose alignment is too close to call in C++ (ALIGN) runs as in `_loop_rotated`."""
    flush = _flush_rotated if rotated else _flush_quadrangle
    flush_code, align_code = _core.EbOrientedFusion.FLUSH, _core.EbOrientedFusion.ALIGN
    n = len(rows)
    step = state.step_deferred
    values = rows.tolist() if rotated else None
    j = 0
    while j < n:
        k = step(j, thr)
        if k == flush_code:
            flush(state, rows)
            continue
        if k == align_code:
            flush(state, rows)
            k = state.step(j, thr)
            member, ref = values[j], values[int(state.first(k))]
            bw, bh, bangle = align_to_reference(member[6], member[7], member[8], ref[6], ref[7], ref[8])
            fused = state.join_rotated(k, j, bw, bh, bangle)
            cx, cy, w, h, angle = fused[4:9].tolist()
            if not (isfinite(cx) and isfinite(cy) and isfinite(w) and isfinite(h) and isfinite(angle)):
                _rotated_division_warnings(state.terms(k))
            state.set_geometry(k, rotated_box_corners(cx, cy, w, h, angle), float(np.hypot(w, h) / 2.0))
        j += 1
    flush(state, rows)


def _deferrable(rows, rotated):
    """Positive finite weighted scores, finite rows and (rotated) positive sizes, and the batched forms match."""
    if not len(rows) or not (np.isfinite(rows).all() and (rows[:, 1] > 0).all()):
        return False
    if rotated and not ((rows[:, 6] > 0).all() and (rows[:, 7] > 0).all()):
        return False
    return _deferred_forms_match()


def fuse(shape, rows, labels, weights, thr, conf_type, allows_overflow, pair_search=0, reference_order=False):
    """Cluster, rescale and sort prefiltered rows.

    `shape` is "rotated" (rows `(m, 9)`: label, score * weight, weight, model, cx, cy, w, h, angle) or "quadrangle"
    (rows `(m, 12)`: label, score * weight, weight, model, x1, y1, ..., x4, y4), in the reference's prefilter order.
    `labels` holds the exact int64 labels (the float64 column of `rows` cannot tell labels above 2**53 apart).
    Returns the reference's `(boxes, scores, labels)`: boxes `(K, 5)` or `(K, 8)`, all float64. `pair_search` is
    0 (auto), 1 (envelope index) or 2 (scan every cluster); the three give identical results. With
    `reference_order` (the drop-in) equal scores are ordered by the reference's own `argsort` calls on its float64
    tables, instead of FastPiPo's tie rule.
    """
    rotated = shape == "rotated"
    width = 9 if rotated else 12
    codes, _ = _first_seen_codes(labels)
    n_labels = int(codes.max()) + 1
    if rotated:
        corners = rotated_corners_rows(rows)
        radius = np.hypot(rows[:, 6], rows[:, 7]) / 2.0
    else:
        corners = order_quadrangle_rows(rows[:, 4:12].reshape(-1, 4, 2))
        radius = None
    envelope = np.stack(
        [corners[..., 0].min(1), corners[..., 1].min(1), corners[..., 0].max(1), corners[..., 1].max(1)], 1
    )
    # labels in first-seen order, each by descending weighted score with the FastPiPo tie rule
    if reference_order:
        order = _reference_visit_order(labels, rows[:, 1], width)
    else:
        order = _tie_order(envelope, rows[:, 1], codes)
    rows, corners = np.ascontiguousarray(rows[order]), np.ascontiguousarray(corners[order])
    if radius is not None:
        radius = np.ascontiguousarray(radius[order])
    starts = np.searchsorted(codes[order], np.arange(n_labels + 1))
    parts = []
    for code in range(n_labels):
        lo, hi = int(starts[code]), int(starts[code + 1])
        local = rows[lo:hi]
        state = _core.EbOrientedFusion(
            0 if rotated else 1, local, corners[lo:hi], None if radius is None else radius[lo:hi],
            conf_type == "max", _F32_DIVISION, pair_search,
        )
        if _deferrable(local, rotated):
            _loop_deferred(state, local, thr, rotated)
        else:
            (_loop_rotated if rotated else _loop_quadrangle)(state, local, thr)
        out_rows, indptr, indices = state.result(width)
        ids = local[:, 3].astype(np.int64)
        out_rows[:, 1] = _eb_rescale(
            conf_type, allows_overflow, out_rows[:, 1].copy(), out_rows[:, 2].copy(), indptr, indices, ids, local[:, 2],
            weights,
        )
        parts.append(out_rows)
    overall = np.concatenate(parts, axis=0)
    if reference_order:
        final = _reference_final_order(overall[:, 1], width, False)
    else:
        final = _tie_order(overall[:, 4:], overall[:, 1])
    overall = overall[final]
    return np.ascontiguousarray(overall[:, 4:]), np.ascontiguousarray(overall[:, 1]), np.ascontiguousarray(overall[:, 0])
