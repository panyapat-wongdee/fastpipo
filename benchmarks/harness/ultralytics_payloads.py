"""Helpers of the Ultralytics tiling goldens: synthetic tile payloads, their flattening into FastPiPo's array
layout, and the comparison with ``ultralytics.utils.ops.merge_tiles`` (8.4.222).

The payloads need no model: objects of a full-resolution scene are cut by every window that sees them, so seam
objects appear whole in one window and cut in its neighbors (the fragments the reference's rule is about), objects
larger than a tile are cut on opposite sides everywhere, and boxes touch the image border.
"""

from __future__ import annotations

import numpy as np

torch = __import__("torch")


def scene(rng, shape, n_objects, classes, big_fraction=0.08):
    """Objects of the full image: ``(cx, cy, w, h)`` float64, class ids and base scores."""
    height, width = shape
    w = np.exp(rng.uniform(np.log(14), np.log(160), n_objects))
    h = np.exp(rng.uniform(np.log(14), np.log(160), n_objects))
    big = rng.random(n_objects) < big_fraction
    w[big] = rng.uniform(380, 900, big.sum())
    h[big] = rng.uniform(380, 900, big.sum())
    cx = rng.uniform(0, width, n_objects)
    cy = rng.uniform(0, height, n_objects)
    return cx, cy, w, h, rng.integers(0, classes, n_objects), rng.random(n_objects)


def payloads(rng, windows, shape, *, n_objects=60, kind="xyxy", dtype=None, classes=5, min_visible=0.2, kpt=17,
             objects=None):
    """One payload dict per window, in window coordinates.

    ``kind``: ``"xyxy"``, ``"xywhr"``, ``"pose"`` (xyxy with keypoints), ``"seg_dense"`` (xyxy with a dense mask stack
    per window). Every payload carries ``tag``, the global row number, so the reference's output says which rows it
    kept. ``dtype`` is the float dtype of boxes, scores and classes (default float32). ``objects`` is an optional
    ``(cx, cy, w, h, cls, score)`` scene (the benchmarks pass synthetic datasets) instead of a random one.
    """
    dtype = torch.float32 if dtype is None else dtype
    cx, cy, w, h, cls, base = scene(rng, shape, n_objects, classes) if objects is None else objects
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    out, tag = [], 0
    for wx1, wy1, wx2, wy2 in windows:
        ix1, iy1 = np.maximum(x1, wx1), np.maximum(y1, wy1)
        ix2, iy2 = np.minimum(x2, wx2), np.minimum(y2, wy2)
        visible = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None) / (w * h)
        rows = np.flatnonzero(visible >= min_visible)
        n = rows.size
        box = np.stack([ix1[rows] - wx1, iy1[rows] - wy1, ix2[rows] - wx1, iy2[rows] - wy1], 1)
        conf = np.clip(base[rows] * rng.uniform(0.85, 1.0, n), 1e-4, 1)
        if kind == "xywhr":
            ctr = (box[:, :2] + box[:, 2:]) / 2
            wh = box[:, 2:] - box[:, :2]
            box = np.concatenate([ctr, wh, rng.uniform(-0.8, 0.8, (n, 1))], 1)
        payload = {
            "bboxes": torch.as_tensor(box, dtype=torch.float32).to(dtype),
            "conf": torch.as_tensor(conf, dtype=torch.float32).to(dtype),
            "cls": torch.as_tensor(cls[rows], dtype=torch.float32).to(dtype),
            "tag": torch.arange(tag, tag + n),
        }
        tag += n
        if kind == "pose":
            u = rng.random((n, kpt, 2))
            xy = box[:, None, :2] + u * (box[:, None, 2:] - box[:, None, :2])
            vis = rng.random((n, kpt, 1))
            payload["keypoints"] = torch.as_tensor(np.concatenate([xy, vis], -1), dtype=torch.float32)
        if kind == "seg_dense":
            th, tw = int(wy2 - wy1), int(wx2 - wx1)
            masks = np.zeros((n, th, tw), bool)
            for i, (a, b, c, d) in enumerate(np.round(box).astype(int)):
                masks[i, max(b, 0) : max(d, 0), max(a, 0) : max(c, 0)] = True
            payload["masks"] = torch.as_tensor(masks)
        out.append(payload)
    return out


def flatten(pls, windows, kind="xyxy"):
    """FastPiPo arrays of a payload list: boxes, scores, class_ids, tile_counts, tag, keypoints and mask list."""
    cat = lambda key: torch.cat([p[key] for p in pls]).numpy()  # noqa: E731
    flat = {
        "boxes": cat("bboxes"),
        "scores": cat("conf"),
        "class_ids": cat("cls").astype(np.int64),
        "tile_counts": np.array([len(p["bboxes"]) for p in pls], np.int64),
        "tag": cat("tag"),
    }
    if "keypoints" in pls[0]:
        flat["keypoints"] = cat("keypoints")
    if "masks" in pls[0]:
        flat["masks"] = [p["masks"].numpy() for p in pls]
    return flat


def reference_merge(pls, windows, shape, iou, agnostic, max_det):
    from ultralytics.utils.ops import merge_tiles

    return merge_tiles(pls, [tuple(int(v) for v in w) for w in windows], shape, iou, agnostic, max_det)


def compare(result, ref, flat, *, rotated=False, near=None) -> int:
    """Assert ``result`` (MergeResult) equals the reference dict ``ref``; return the number of ambiguous rows.

    xyxy: bit for bit (rows, order, boxes, scores, classes, keypoints). xywhr: rows keyed by tag; a row on one side
    only or out of order must satisfy ``near(tag)`` (probiou within 1e-5 of the threshold or a fragment decision
    within 1e-4 px), at most 10 % of the rows.
    """
    ref_tag = ref["tag"].numpy()
    our_tag = flat["tag"][result.keep]
    ref_boxes = ref["bboxes"].numpy()
    ref_scores = ref["conf"].numpy()
    ref_cls = ref["cls"].numpy().astype(np.int64)
    if not rotated:
        assert np.array_equal(our_tag, ref_tag), (our_tag.tolist(), ref_tag.tolist())
        assert result.boxes.dtype == np.float32 and np.array_equal(result.boxes, ref_boxes)
        assert np.array_equal(result.scores, ref_scores)
        assert np.array_equal(result.class_ids, ref_cls)
        if "keypoints" in ref:
            assert np.array_equal(result.keypoints, ref["keypoints"].numpy())
        return 0
    ambiguous: set[int] = set()
    for t in set(our_tag.tolist()) ^ set(ref_tag.tolist()):
        assert near is not None and near(t), f"row {t} is on one side only and is not near a decision boundary"
        ambiguous.add(t)
    common_o = [t for t in our_tag.tolist() if t in set(ref_tag.tolist())]
    common_r = [t for t in ref_tag.tolist() if t in set(our_tag.tolist())]
    for a, b in zip(common_o, common_r):
        if a != b:
            for t in (a, b):
                assert near is not None and near(t), f"row {t} is out of order and is not near a decision boundary"
                ambiguous.add(t)
    pos_o = {t: i for i, t in enumerate(our_tag.tolist())}
    pos_r = {t: i for i, t in enumerate(ref_tag.tolist())}
    for t in common_o:
        i, j = pos_o[t], pos_r[t]
        assert np.array_equal(result.boxes[i], ref_boxes[j]) or _close(result.boxes[i], ref_boxes[j]), f"box of {t}"
        assert result.scores[i] == ref_scores[j] and result.class_ids[i] == ref_cls[j]
    total = max(len(our_tag), len(ref_tag), 1)
    assert len(ambiguous) <= 0.1 * total, f"{len(ambiguous)} of {total} rows are ambiguous"
    return len(ambiguous)


def _close(a, b):
    # the shifted xywhr center is one float32 add of the same operands: exact; keep a loose bound for safety
    return bool(np.all(np.abs(a.astype(np.float64) - b) <= 1e-4))


def near_xywhr(flat, windows, shape, threshold, agnostic):
    """``near(tag)``: a row whose probiou with another row of its class is within 1e-5 of the threshold, or whose
    extent is within 1e-4 px of a fragment comparison, or whose score ties with another row (the NumPy cos/sin differ from torch's in the last bits)."""
    from fastpipo._decode_detect import _probiou
    from fastpipo._ultra_tiles import _xywhr_extent

    counts = flat["tile_counts"]
    win = np.asarray(windows, np.float32)
    row_window = np.repeat(np.arange(len(win)), counts)
    boxes = flat["boxes"].astype(np.float32).copy()
    off = win[row_window, :2]
    boxes[:, :2] += off
    ext = _xywhr_extent(boxes)
    cls = flat["class_ids"]
    iou = _probiou(boxes, boxes)
    close_pair = np.abs(iou - np.float32(threshold)) < 1e-5
    np.fill_diagonal(close_pair, False)
    if not agnostic:
        close_pair &= cls[:, None] == cls[None, :]
    pair_rows = close_pair.any(1) | close_pair.any(0)
    edges = np.concatenate([win[:, :2] + 2, win[:, 2:] - 2], 1)  # (T, 4) comparison values
    margin = np.abs(ext[:, None, :] - edges[None]).min((1, 2))
    _, inverse, count = np.unique(flat["scores"], return_inverse=True, return_counts=True)
    tied = count[inverse] > 1  # equal scores: torch's argsort is unstable, ours is stable (documented tie rule)
    near_rows = pair_rows | (margin < 1e-4) | tied
    tags = flat["tag"]
    lookup = {int(t): bool(v) for t, v in zip(tags, near_rows)}
    return lambda t: lookup.get(int(t), True)
