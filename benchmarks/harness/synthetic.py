"""Deterministic synthetic detection sets for golden tests and benchmarks.

Both generators return an ``(n, 6)`` float32 array ``[x1, y1, x2, y2, score, class_id]``
(SAHI's prediction layout). For a given seed the output is identical across runs.
Coordinates are multiples of 1/64 px, so they are exact in float32, and they are
non-negative with ``x2 >= x1`` and ``y2 >= y1``, as SAHI requires.
"""

from __future__ import annotations

import numpy as np

_QUANT = 64.0


def _object_boxes(rng, n_obj, image_wh, num_classes):
    """Random objects: (x1, y1, x2, y2) float64, base score, class id."""
    width, height = image_wh
    base = 0.015 * min(width, height)
    w = base * np.exp(rng.normal(0.0, 0.5, n_obj))
    h = base * np.exp(rng.normal(0.0, 0.5, n_obj))
    cx = rng.uniform(0.0, width, n_obj)
    cy = rng.uniform(0.0, height, n_obj)
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    score = rng.uniform(0.3, 0.95, n_obj)
    cls = rng.integers(0, num_classes, n_obj)
    return boxes, score, cls


def _finalize(boxes, scores, classes, obj_id, n, image_wh, rng):
    """Order by object, truncate to n rows, shuffle, quantize and pack."""
    order = np.argsort(obj_id, kind="stable")[:n]
    if order.shape[0] != n:
        raise RuntimeError("generator produced fewer boxes than requested")
    boxes, scores, classes = boxes[order], scores[order], classes[order]
    perm = rng.permutation(n)
    boxes, scores, classes = boxes[perm], scores[perm], classes[perm]

    width, height = image_wh
    boxes = np.clip(boxes, 0.0, [width, height, width, height])
    boxes = np.round(boxes * _QUANT) / _QUANT
    boxes[:, 2] = np.maximum(boxes[:, 2], boxes[:, 0])
    boxes[:, 3] = np.maximum(boxes[:, 3], boxes[:, 1])

    out = np.empty((n, 6), dtype=np.float32)
    out[:, :4] = boxes
    out[:, 4] = np.clip(scores, 0.05, 0.999)
    out[:, 5] = classes
    return out


def uniform(n, num_classes=3, image_wh=(4000, 3000), seed=0):
    """Objects placed uniformly, each with 1-3 jittered duplicate boxes.

    Duplicates are offset by at most 10% of the object size, with score jitter of
    +-0.05, and share the object's class.
    """
    rng = np.random.default_rng(seed)
    n_obj = n // 2 + 2  # every object yields at least 2 boxes
    obj, base_score, cls = _object_boxes(rng, n_obj, image_wh, num_classes)
    copies = 1 + rng.integers(1, 4, n_obj)  # original + 1..3 duplicates
    obj_id = np.repeat(np.arange(n_obj), copies)
    size = np.stack([obj[:, 2] - obj[:, 0], obj[:, 3] - obj[:, 1]] * 2, axis=1)
    boxes = obj[obj_id].copy()
    jitter = rng.uniform(-0.1, 0.1, (obj_id.shape[0], 4)) * size[obj_id]
    is_dup = np.ones(obj_id.shape[0], dtype=bool)
    is_dup[np.cumsum(copies) - copies] = False  # first box of each object stays exact
    boxes[is_dup] += jitter[is_dup]
    scores = base_score[obj_id] + rng.uniform(-0.05, 0.05, obj_id.shape[0])
    return _finalize(boxes, scores, cls[obj_id], obj_id, n, image_wh, rng)


def _tile_origins(extent, tile, step):
    """Tile start positions along one axis, last tile shifted to fit (SAHI style)."""
    if extent <= tile:
        return [0]
    starts = list(range(0, extent - tile, step))
    starts.append(extent - tile)
    return starts


def seam(n, num_classes=3, image_wh=(4000, 3000), tile=512, overlap=0.2, seed=0):
    """Simulated tiled inference: one clipped, jittered box per tile an object meets.

    A tile reports an object only when the clipped part is at least 25% of the
    object's area, as a detector would; the tile with the largest overlap always
    reports it. Objects on seams yield 2-4 partial boxes with jittered scores.
    """
    rng = np.random.default_rng(seed)
    width, height = image_wh
    step = max(1, int(tile * (1.0 - overlap)))
    xs = _tile_origins(width, tile, step)
    ys = _tile_origins(height, tile, step)

    n_obj = n // 2 + 2
    while True:
        obj, base_score, cls = _object_boxes(rng, n_obj, image_wh, num_classes)
        area = (obj[:, 2] - obj[:, 0]) * (obj[:, 3] - obj[:, 1])
        rows_box, rows_obj = [], []
        best_frac = np.zeros(n_obj)
        best_box = np.zeros((n_obj, 4))
        for ty in ys:
            for tx in xs:
                clip = np.stack(
                    [
                        np.maximum(obj[:, 0], tx),
                        np.maximum(obj[:, 1], ty),
                        np.minimum(obj[:, 2], tx + tile),
                        np.minimum(obj[:, 3], ty + tile),
                    ],
                    axis=1,
                )
                cw = clip[:, 2] - clip[:, 0]
                ch = clip[:, 3] - clip[:, 1]
                frac = np.where((cw > 0) & (ch > 0), cw * ch / area, 0.0)
                better = frac > best_frac
                best_frac[better] = frac[better]
                best_box[better] = clip[better]
                keep = frac >= 0.25
                if keep.any():
                    rows_box.append(clip[keep])
                    rows_obj.append(np.nonzero(keep)[0])
                    # Jitter inside the tile so reported boxes stay within it.
                    jb = rows_box[-1]
                    sz = np.stack([jb[:, 2] - jb[:, 0], jb[:, 3] - jb[:, 1]] * 2, axis=1)
                    jb = jb + rng.uniform(-0.05, 0.05, jb.shape) * sz
                    jb[:, [0, 2]] = np.clip(jb[:, [0, 2]], tx, tx + tile)
                    jb[:, [1, 3]] = np.clip(jb[:, [1, 3]], ty, ty + tile)
                    rows_box[-1] = jb
        covered = np.zeros(n_obj, dtype=bool)
        for ids in rows_obj:
            covered[ids] = True
        orphan = np.nonzero(~covered & (best_frac > 0))[0]
        if orphan.size:
            rows_box.append(best_box[orphan])
            rows_obj.append(orphan)
        obj_id = np.concatenate(rows_obj)
        if obj_id.shape[0] >= n:
            break
        n_obj *= 2  # not enough boxes: draw more objects (same rng stream, still deterministic)
    boxes = np.concatenate(rows_box)
    scores = base_score[obj_id] + rng.uniform(-0.05, 0.05, obj_id.shape[0])
    return _finalize(boxes, scores, cls[obj_id], obj_id, n, image_wh, rng)


def _with_duplicates(obj, base_score, cls, n, image_wh, rng):
    """Give every object 1-3 jittered duplicates (like ``uniform``), then finalize to n rows."""
    n_obj = obj.shape[0]
    copies = 1 + rng.integers(1, 4, n_obj)  # original + 1..3 duplicates
    obj_id = np.repeat(np.arange(n_obj), copies)
    size = np.stack([obj[:, 2] - obj[:, 0], obj[:, 3] - obj[:, 1]] * 2, axis=1)
    boxes = obj[obj_id].copy()
    jitter = rng.uniform(-0.1, 0.1, (obj_id.shape[0], 4)) * size[obj_id]
    is_dup = np.ones(obj_id.shape[0], dtype=bool)
    is_dup[np.cumsum(copies) - copies] = False  # the first box of each object stays exact
    boxes[is_dup] += jitter[is_dup]
    scores = base_score[obj_id] + rng.uniform(-0.05, 0.05, obj_id.shape[0])
    return _finalize(boxes, scores, cls[obj_id], obj_id, n, image_wh, rng)


CLUSTER_REGIONS = 6
CLUSTER_SIDE = 300  # px; 6 regions cover 540,000 px^2, 4.5% of a 4000 x 3000 image
CLUSTER_SHARE = 0.85


def cluster_regions(image_wh=(4000, 3000), seed=0):
    """The dense regions used by ``clustered`` as an (R, 4) array of x1, y1, x2, y2."""
    rng = np.random.default_rng([seed, 1])
    width, height = image_wh
    x = rng.uniform(0, width - CLUSTER_SIDE, CLUSTER_REGIONS)
    y = rng.uniform(0, height - CLUSTER_SIDE, CLUSTER_REGIONS)
    return np.stack([x, y, x + CLUSTER_SIDE, y + CLUSTER_SIDE], axis=1)


def clustered(n, num_classes=3, image_wh=(4000, 3000), seed=0):
    """Most objects packed into a few small regions (shelves, crowds): bad for a grid.

    85% of object centers fall inside six 300 x 300 px regions (4.5% of the default image);
    the rest are uniform. Sizes and duplicates follow ``uniform``.
    """
    rng = np.random.default_rng(seed)
    regions = cluster_regions(image_wh, seed)
    n_obj = n // 2 + 2
    obj, base_score, cls = _object_boxes(rng, n_obj, image_wh, num_classes)
    w = obj[:, 2] - obj[:, 0]
    h = obj[:, 3] - obj[:, 1]
    cx = rng.uniform(0.0, image_wh[0], n_obj)
    cy = rng.uniform(0.0, image_wh[1], n_obj)
    in_region = rng.random(n_obj) < CLUSTER_SHARE
    which = rng.integers(0, CLUSTER_REGIONS, n_obj)
    cx = np.where(in_region, regions[which, 0] + rng.uniform(0, CLUSTER_SIDE, n_obj), cx)
    cy = np.where(in_region, regions[which, 1] + rng.uniform(0, CLUSTER_SIDE, n_obj), cy)
    obj = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return _with_duplicates(obj, base_score, cls, n, image_wh, rng)


def mixed_scale(n, num_classes=3, image_wh=(4000, 3000), seed=0):
    """Very small and very large boxes together (150x size range): bad for a uniform grid.

    Width is log-uniform in [10, 1500] px, height follows with the aspect ratio clipped to
    [1/8, 8]. Centers are uniform; duplicates follow ``uniform``.
    """
    rng = np.random.default_rng(seed)
    n_obj = n // 2 + 2
    _, base_score, cls = _object_boxes(rng, n_obj, image_wh, num_classes)
    w = np.exp(rng.uniform(np.log(10.0), np.log(1500.0), n_obj))
    h = np.clip(np.exp(rng.uniform(np.log(10.0), np.log(1500.0), n_obj)), w / 8.0, w * 8.0)
    h = np.minimum(h, 1500.0)
    cx = rng.uniform(0.0, image_wh[0], n_obj)
    cy = rng.uniform(0.0, image_wh[1], n_obj)
    obj = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return _with_duplicates(obj, base_score, cls, n, image_wh, rng)


def dense_cluster(n, num_classes=3, image_wh=(4000, 3000), region=300.0, seed=0):
    """Many large boxes piled into one small region (mean degree far above 150).

    Used to reach SAHI's streaming path for NMS and greedy NMM, which needs a mean
    degree above 150, and the NMM streaming path (above 40). With ``n`` boxes per bucket
    of at least a few thousand, almost every box intersects hundreds of others.
    """
    rng = np.random.default_rng(seed)
    width, height = image_wh
    x0 = rng.uniform(0.0, width - region)
    y0 = rng.uniform(0.0, height - region)
    w = 60.0 * np.exp(rng.normal(0.0, 0.4, n))
    h = 60.0 * np.exp(rng.normal(0.0, 0.4, n))
    cx = x0 + rng.uniform(0.0, region, n)
    cy = y0 + rng.uniform(0.0, region, n)
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores = rng.uniform(0.3, 0.95, n)
    classes = rng.integers(0, num_classes, n)
    return _finalize(boxes, scores, classes, np.arange(n), n, image_wh, rng)


def distinct_scores(arr, seed=0):
    """Copy of ``arr`` with unique scores (needed where a reference breaks ties unstably).

    The score order of ``arr`` is kept; equal scores are ordered randomly (seeded). New scores are
    multiples of 2**-16 in [0.05, 0.999], so they are exact in float32.
    """
    arr = np.array(arr, dtype=np.float32, copy=True)
    n = arr.shape[0]
    if n == 0:
        return arr
    if n > 60000:
        raise ValueError("distinct_scores supports at most 60000 rows")
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), arr[:, 4]))
    levels = np.round(np.linspace(0.05, 0.999, n) * 65536.0) / 65536.0
    arr[order, 4] = levels.astype(np.float32)
    return arr


def obb_clustered(n, num_classes=3, image_wh=(4000, 3000), seed=0):
    """Rotated rectangles in clusters, with duplicates and jitter.

    Returns ``(corners (n, 4, 2) float64, scores (n,) float64, class_ids (n,) int64)``. Angles are
    uniform in [-90, 90] degrees, with exact 0, 45 and 90 degree cases mixed in. Sizes are 8-200 px.
    Corners are listed in a fixed winding order starting from the rectangle's (-w/2, -h/2) corner.
    """
    rng = np.random.default_rng(seed)
    width, height = image_wh
    n_obj = max(1, n // 3)
    cx = rng.uniform(0.0, width, n_obj)
    cy = rng.uniform(0.0, height, n_obj)
    w = np.exp(rng.uniform(np.log(8.0), np.log(200.0), n_obj))
    h = np.exp(rng.uniform(np.log(8.0), np.log(200.0), n_obj))
    ang = rng.uniform(-90.0, 90.0, n_obj)
    special = rng.random(n_obj) < 0.2
    ang[special] = rng.choice([0.0, 45.0, 90.0, -45.0], special.sum())
    ang = np.deg2rad(ang)
    base_score = rng.uniform(0.3, 0.95, n_obj)
    base_cls = rng.integers(0, num_classes, n_obj)

    obj = rng.integers(0, n_obj, n)
    obj[:n_obj] = np.arange(n_obj)[: min(n, n_obj)]
    jitter = rng.random(n) < 0.8
    j = lambda s: np.where(jitter, rng.normal(0.0, s, n), 0.0)  # noqa: E731
    bw = np.maximum(w[obj] * (1 + j(0.05)), 2.0)
    bh = np.maximum(h[obj] * (1 + j(0.05)), 2.0)
    bx = cx[obj] + j(3.0)
    by = cy[obj] + j(3.0)
    ba = ang[obj] + j(0.03)
    c, s = np.cos(ba), np.sin(ba)
    local = np.stack(
        [
            np.stack([-bw / 2, -bh / 2], 1),
            np.stack([bw / 2, -bh / 2], 1),
            np.stack([bw / 2, bh / 2], 1),
            np.stack([-bw / 2, bh / 2], 1),
        ],
        axis=1,
    )
    rot = np.stack([np.stack([c, -s], 1), np.stack([s, c], 1)], axis=1)  # (n, 2, 2)
    corners = np.einsum("nkj,nij->nki", local, rot) + np.stack([bx, by], 1)[:, None, :]
    scores = np.clip(base_score[obj] + j(0.05), 0.05, 0.999)
    classes = np.where(rng.random(n) < 0.9, base_cls[obj], rng.integers(0, num_classes, n))
    perm = rng.permutation(n)
    return corners[perm], scores[perm], classes[perm].astype(np.int64)


def ensemble_lists(n_per_model, n_models=3, num_classes=3, seed=0, jitter=0.02, out_of_range=False, dtype=np.float64):
    """Per-model lists for ensemble-boxes style fusion, with coordinates in [0, 1].

    The same ``n_per_model`` objects are seen by ``n_models`` models, each with a jittered copy of every box
    and its own score noise. Returns ``(boxes_list, scores_list, labels_list)``. With ``out_of_range`` about 5% of
    the coordinates fall outside [0, 1] and about 2% of the boxes are inverted (the drop-in clamps and swaps them).
    Scores are distinct across all rows, also after a cast to float32.
    """
    rng = np.random.default_rng(seed)
    centers = rng.random((n_per_model, 2)) * 0.9 + 0.05
    sizes = rng.random((n_per_model, 2)) * 0.08 + 0.01
    objects = np.hstack([centers - sizes / 2, centers + sizes / 2])
    labels = rng.integers(0, num_classes, n_per_model)
    base = rng.random(n_per_model) * 0.9 + 0.05
    boxes_list, scores_list, labels_list = [], [], []
    for model in range(n_models):
        boxes = objects + rng.normal(0.0, jitter, objects.shape) * np.tile(sizes, 2)
        boxes = np.clip(boxes, 0.0, 1.0)
        scores = np.clip(base + rng.normal(0.0, 0.05, n_per_model), 0.01, 0.9)
        if out_of_range:
            shift = rng.random(boxes.shape) < 0.05
            boxes = np.where(shift, boxes + rng.choice([-0.1, 0.1], boxes.shape), boxes)
            inverted = rng.random(n_per_model) < 0.02
            boxes[inverted] = boxes[inverted][:, [2, 3, 0, 1]]
        # distinct scores across all models (also in float32): add a term unique to each row
        scores = scores + (model * n_per_model + np.arange(n_per_model)) * 1e-6
        boxes_list.append(boxes.astype(dtype))
        scores_list.append(scores.astype(dtype))
        labels_list.append(labels.copy())
    return boxes_list, scores_list, labels_list


def _ensemble_nd_lists(dim, n_per_model, n_models, num_classes, seed, jitter, out_of_range, dtype):
    rng = np.random.default_rng(seed)
    centers = rng.random((n_per_model, dim)) * 0.9 + 0.05
    sizes = rng.random((n_per_model, dim)) * 0.08 + 0.02
    objects = np.hstack([centers - sizes / 2, centers + sizes / 2])
    labels = rng.integers(0, num_classes, n_per_model)
    base = rng.random(n_per_model) * 0.9 + 0.05
    swap = np.r_[dim : 2 * dim, 0:dim]
    boxes_list, scores_list, labels_list = [], [], []
    for model in range(n_models):
        boxes = objects + rng.normal(0.0, jitter, objects.shape) * np.tile(sizes, 2)
        boxes = np.clip(boxes, 0.0, 1.0)
        scores = np.clip(base + rng.normal(0.0, 0.05, n_per_model), 0.01, 0.9)
        if out_of_range:
            shift = rng.random(boxes.shape) < 0.05
            boxes = np.where(shift, boxes + rng.choice([-0.1, 0.1], boxes.shape), boxes)
            inverted = rng.random(n_per_model) < 0.02
            boxes[inverted] = boxes[inverted][:, swap]
        scores = scores + (model * n_per_model + np.arange(n_per_model)) * 1e-6
        boxes_list.append(boxes.astype(dtype))
        scores_list.append(scores.astype(dtype))
        labels_list.append(labels.copy())
    return boxes_list, scores_list, labels_list


def ensemble_1d_lists(n_per_model, n_models=3, num_classes=3, seed=0, jitter=0.02, out_of_range=False,
                      dtype=np.float64):
    """Per-model lists for ``weighted_boxes_fusion_1d``: line segments ``(x1, x2)`` in [0, 1].

    Same guarantees as ``ensemble_lists``: coordinates in [0, 1], scores distinct across all rows (also after a
    float32 cast); ``out_of_range`` shifts about 5% of the coordinates outside [0, 1] and inverts about 2% of the
    segments. Returns ``(boxes_list, scores_list, labels_list)``.
    """
    return _ensemble_nd_lists(1, n_per_model, n_models, num_classes, seed, jitter, out_of_range, dtype)


def ensemble_3d_lists(n_per_model, n_models=3, num_classes=3, seed=0, jitter=0.02, out_of_range=False,
                      dtype=np.float64):
    """Per-model lists for ``weighted_boxes_fusion_3d``: boxes ``(x1, y1, z1, x2, y2, z2)`` in [0, 1].

    Same guarantees as ``ensemble_lists`` (see there); an inverted box has its min and max corners swapped.
    """
    return _ensemble_nd_lists(3, n_per_model, n_models, num_classes, seed, jitter, out_of_range, dtype)


def _rotated_corners_flat(cx, cy, w, h, angle_deg):
    """Corners of rotated rectangles as (n, 4, 2), CCW on screen starting at (-w/2, -h/2)."""
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    lx = np.stack([-w / 2, w / 2, w / 2, -w / 2], 1)
    ly = np.stack([-h / 2, -h / 2, h / 2, h / 2], 1)
    x = cx[:, None] + lx * c[:, None] - ly * s[:, None]
    y = cy[:, None] + lx * s[:, None] + ly * c[:, None]
    return np.stack([x, y], 2)


def _oriented_objects(rng, n):
    centers = rng.random((n, 2)) * 0.9 + 0.05
    long_edge = rng.random(n) * 0.07 + 0.02
    short_edge = long_edge * rng.uniform(0.3, 1.0, n)
    angle = rng.uniform(-180.0, 180.0, n)
    return centers, long_edge, short_edge, angle


def ensemble_rotated_lists(n_per_model, n_models=3, num_classes=3, seed=0, jitter=0.02, out_of_range=False,
                           dtype=np.float64):
    """Per-model lists for ``weighted_boxes_fusion_rotated``: boxes ``(cx, cy, w, h, angle_deg)`` in [0, 1].

    The same objects are seen by every model with jittered centers, sizes and angles. Angles span
    [-180, 180) and about 20% of the boxes have ``w < h`` (the same rectangle, ``w``/``h`` swapped and the angle
    rotated by 90 degrees), so the prefilter's le90 normalization is exercised. With ``out_of_range`` about 5% of
    the centers fall outside [0, 1] and about 1% of the widths exceed sqrt(2). Scores are distinct across all rows,
    also after a cast to float32. Returns ``(boxes_list, scores_list, labels_list)``.
    """
    rng = np.random.default_rng(seed)
    centers, long_edge, short_edge, angle = _oriented_objects(rng, n_per_model)
    labels = rng.integers(0, num_classes, n_per_model)
    base = rng.random(n_per_model) * 0.9 + 0.05
    boxes_list, scores_list, labels_list = [], [], []
    for model in range(n_models):
        cxy = centers + rng.normal(0.0, jitter, centers.shape) * long_edge[:, None]
        w = long_edge * (1 + rng.normal(0.0, 0.05, n_per_model))
        h = short_edge * (1 + rng.normal(0.0, 0.05, n_per_model))
        a = angle + rng.normal(0.0, 3.0, n_per_model)
        swap = rng.random(n_per_model) < 0.2
        w, h = np.where(swap, h, w), np.where(swap, w, h)
        a = np.where(swap, a + 90.0, a)
        cxy = np.clip(cxy, 0.0, 1.0)
        if out_of_range:
            shift = rng.random(cxy.shape) < 0.05
            cxy = np.where(shift, cxy + rng.choice([-0.1, 0.1], cxy.shape), cxy)
            w = np.where(rng.random(n_per_model) < 0.01, 1.6, w)
        boxes = np.column_stack([cxy, w, h, a])
        scores = np.clip(base + rng.normal(0.0, 0.05, n_per_model), 0.01, 0.9)
        scores = scores + (model * n_per_model + np.arange(n_per_model)) * 1e-6
        boxes_list.append(boxes.astype(dtype))
        scores_list.append(scores.astype(dtype))
        labels_list.append(labels.copy())
    return boxes_list, scores_list, labels_list


def ensemble_quad_lists(n_per_model, n_models=3, num_classes=3, seed=0, jitter=0.02, out_of_range=False,
                        dtype=np.float64):
    """Per-model lists for ``weighted_boxes_fusion_quadrangle``: ``(n, 8)`` rows ``x1, y1, ..., x4, y4`` in [0, 1].

    Quadrangles are rotated rectangles with every vertex jittered (mildly skewed). Each box starts at a random
    corner and about half of them wind the other way, so the canonical ordering is exercised. With
    ``out_of_range`` about 5% of the coordinates fall outside [0, 1]. Scores are distinct across all rows.
    """
    rng = np.random.default_rng(seed)
    centers, long_edge, short_edge, angle = _oriented_objects(rng, n_per_model)
    labels = rng.integers(0, num_classes, n_per_model)
    base = rng.random(n_per_model) * 0.9 + 0.05
    boxes_list, scores_list, labels_list = [], [], []
    for model in range(n_models):
        corners = _rotated_corners_flat(centers[:, 0], centers[:, 1], long_edge, short_edge, angle)
        corners = corners + rng.normal(0.0, jitter, corners.shape) * long_edge[:, None, None]
        start = rng.integers(0, 4, n_per_model)
        reverse = rng.random(n_per_model) < 0.5
        idx = (start[:, None] + np.arange(4)[None, :]) % 4
        idx = np.where(reverse[:, None], idx[:, ::-1], idx)
        corners = np.take_along_axis(corners, idx[:, :, None], axis=1)
        corners = np.clip(corners, 0.0, 1.0)
        if out_of_range:
            shift = rng.random(corners.shape) < 0.05
            corners = np.where(shift, corners + rng.choice([-0.1, 0.1], corners.shape), corners)
        scores = np.clip(base + rng.normal(0.0, 0.05, n_per_model), 0.01, 0.9)
        scores = scores + (model * n_per_model + np.arange(n_per_model)) * 1e-6
        boxes_list.append(corners.reshape(n_per_model, 8).astype(dtype))
        scores_list.append(scores.astype(dtype))
        labels_list.append(labels.copy())
    return boxes_list, scores_list, labels_list
