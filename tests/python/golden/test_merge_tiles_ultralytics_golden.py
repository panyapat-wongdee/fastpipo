"""Golden: ``merge_tiles(semantics="ultralytics")`` against ``ultralytics.utils.ops.merge_tiles`` (8.4.222, CPU)."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
tile_windows = pytest.importorskip("ultralytics.data.utils").tile_windows

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
import ultralytics_tiles_reference as utr  # noqa: E402

CASES = [((700, 1000), 320, 0.2), ((700, 1000), 320, 0.5), ((2160, 3840), 640, 0.2), ((1100, 1500), 640, 0.5)]


def _run(shape, tile, overlap, *, kind="xyxy", seed=0, n_objects=None, classes=5, iou=0.7, agnostic=False, max_det=300,
         masks=False, **kw):
    rng = np.random.default_rng(seed)
    windows = tile_windows(shape, tile, overlap)
    n_objects = n_objects or (60 if shape[0] < 1000 else 400)
    pls = utr.payloads(rng, windows, shape, n_objects=n_objects, kind=kind, classes=classes, **kw)
    ref = utr.reference_merge([dict(p) for p in pls], windows, shape, iou, agnostic, max_det)
    flat = utr.flatten(pls, windows)
    tiles = fpp.tile_grid(shape, tile, overlap_ratio=overlap, semantics="ultralytics")
    assert tiles.xyxy.tolist() == [list(w) for w in windows]
    res = fpp.merge_tiles(
        flat["boxes"], flat["scores"], flat["class_ids"], tile_counts=flat["tile_counts"], tiles=tiles,
        threshold=iou, class_agnostic=agnostic, max_det=max_det,
        keypoints=flat.get("keypoints"), masks=flat.get("masks") if masks else None,
    )
    return res, ref, flat, windows, pls


@pytest.mark.parametrize("shape, tile, overlap", CASES)
@pytest.mark.parametrize("agnostic", [False, True], ids=["per_class", "agnostic"])
@pytest.mark.parametrize("iou", [0.5, 0.7])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_xyxy(shape, tile, overlap, agnostic, iou, seed):
    res, ref, flat, *_ = _run(shape, tile, overlap, iou=iou, agnostic=agnostic, seed=seed)
    utr.compare(res, ref, flat)
    assert len(res.keep) > 0


@pytest.mark.parametrize("shape, tile, overlap", CASES)
def test_xyxy_max_det(shape, tile, overlap):
    res, ref, flat, *_ = _run(shape, tile, overlap, max_det=20, n_objects=300)
    assert len(res.keep) == 20 == len(ref["tag"])
    utr.compare(res, ref, flat)


def test_max_det_both_passes():
    # many fragments and a small max_det: the first NMS is already cut, the restored rows push past it again
    for seed in range(6):
        res, ref, flat, *_ = _run((700, 1000), 320, 0.5, max_det=15, n_objects=250, seed=seed, min_visible=0.05)
        utr.compare(res, ref, flat)


def test_object_larger_than_tile():
    rng = np.random.default_rng(3)
    shape, tile = (1200, 1600), 320
    windows = tile_windows(shape, tile, 0.2)
    pls = []
    tag = 0
    for wx1, wy1, wx2, wy2 in windows:  # one 900 x 900 object centred at (800, 600), cut by every window
        box = np.array([[350, 150, 1250, 1050]], np.float64) - [wx1, wy1, wx1, wy1]
        box = np.clip(box, [0, 0, 0, 0], [wx2 - wx1, wy2 - wy1] * 2)
        ok = (box[0, 2] > box[0, 0]) and (box[0, 3] > box[0, 1])
        n = int(ok)
        pls.append({
            "bboxes": torch.tensor(box[:n], dtype=torch.float32), "conf": torch.tensor([0.9 - 0.001 * tag])[:n],
            "cls": torch.zeros(n), "tag": torch.arange(tag, tag + n),
        })
        tag += n
    ref = utr.reference_merge([dict(p) for p in pls], windows, shape, 0.7, False, 300)
    flat = utr.flatten(pls, windows)
    tiles = fpp.tile_grid(shape, tile, semantics="ultralytics")
    res = fpp.merge_tiles(flat["boxes"], flat["scores"], flat["class_ids"], tile_counts=flat["tile_counts"], tiles=tiles)
    utr.compare(res, ref, flat)
    assert len(res.keep) >= 1  # the object is not dropped as a fragment


def test_lone_fragment_other_class():
    # window 0 sees a whole object of class 0; window 1 sees its cut right half as class 1: the class offset keeps
    # it apart, nothing of class 1 covers it, so it comes back
    shape, tile = (200, 600), 320
    windows = tile_windows(shape, tile, 0.2)
    assert len(windows) >= 2
    wx1, wy1, wx2, wy2 = windows[1]
    a = {"bboxes": torch.tensor([[220., 40, 300, 100]]), "conf": torch.tensor([0.9]), "cls": torch.tensor([0.]), "tag": torch.tensor([0])}
    cut_x1 = 220.0 - wx1
    b = {"bboxes": torch.tensor([[cut_x1, 40, 300 - wx1, 100]]), "conf": torch.tensor([0.8]), "cls": torch.tensor([1.]), "tag": torch.tensor([1])}
    pls = [a, b] + [{"bboxes": torch.zeros(0, 4), "conf": torch.zeros(0), "cls": torch.zeros(0), "tag": torch.zeros(0, dtype=torch.long)} for _ in windows[2:]]
    ref = utr.reference_merge([dict(p) for p in pls], windows, shape, 0.7, False, 300)
    flat = utr.flatten(pls, windows)
    tiles = fpp.tile_grid(shape, tile, semantics="ultralytics")
    res = fpp.merge_tiles(flat["boxes"], flat["scores"], flat["class_ids"], tile_counts=flat["tile_counts"], tiles=tiles)
    utr.compare(res, ref, flat)


def test_border_boxes_are_not_fragments():
    shape, tile = (700, 1000), 320
    windows = tile_windows(shape, tile, 0.2)
    pls = []
    for k, (wx1, wy1, wx2, wy2) in enumerate(windows):
        # a box hugging the image border where the window touches it, otherwise nothing
        rows = []
        if wx1 == 0:
            rows.append([0, 10, 30, 50])
        if wx2 == shape[1]:
            rows.append([wx2 - wx1 - 30, 10, wx2 - wx1, 50])
        n = len(rows)
        pls.append({"bboxes": torch.tensor(rows, dtype=torch.float32).reshape(n, 4), "conf": torch.linspace(0.5, 0.9, n + 2)[1:-1] if n else torch.zeros(0),
                    "cls": torch.zeros(n), "tag": torch.arange(100 * k, 100 * k + n)})
    ref = utr.reference_merge([dict(p) for p in pls], windows, shape, 0.7, False, 300)
    flat = utr.flatten(pls, windows)
    tiles = fpp.tile_grid(shape, tile, semantics="ultralytics")
    res = fpp.merge_tiles(flat["boxes"], flat["scores"], flat["class_ids"], tile_counts=flat["tile_counts"], tiles=tiles)
    utr.compare(res, ref, flat)
    assert len(res.keep) == len(ref["tag"]) > 0


def test_pass_through_and_empty():
    shape = (100, 200)
    windows = tile_windows(shape, 640, 0.2)
    assert windows == [(0, 0, 200, 100)]
    b = torch.tensor([[1., 2, 30, 40], [1, 2, 30, 41]])
    pl = {"bboxes": b, "conf": torch.tensor([0.9, 0.8]), "cls": torch.tensor([0., 0.]), "tag": torch.arange(2)}
    ref = utr.reference_merge([dict(pl)], windows, shape, 0.5, False, 1)
    assert len(ref["tag"]) == 2  # no NMS, no max_det
    tiles = fpp.tile_grid(shape, 640, semantics="ultralytics")
    res = fpp.merge_tiles(b.numpy(), pl["conf"].numpy(), [0, 0], tile_counts=[2], tiles=tiles, threshold=0.5, max_det=1)
    assert res.keep.tolist() == [0, 1]


@pytest.mark.parametrize("shape, tile, overlap", CASES[:3])
def test_keypoints(shape, tile, overlap):
    res, ref, flat, *_ = _run(shape, tile, overlap, kind="pose", seed=4)
    utr.compare(res, ref, flat)
    assert res.keypoints.shape[1:] == (17, 3)


@pytest.mark.parametrize("shape, tile, overlap", CASES[:2])
def test_dense_masks(shape, tile, overlap):
    res, ref, flat, windows, pls = _run(shape, tile, overlap, kind="seg_dense", masks=True, seed=5, n_objects=40)
    utr.compare(res, ref, flat)
    rois, mask_list, frame = ref["masks"]
    assert tuple(frame) == shape
    assert isinstance(res.masks, fpp.CropMasks) and res.masks.image_shape == shape
    dense = res.masks.to_dense()
    for i, tag in enumerate(ref["tag"].tolist()):
        row = int(np.flatnonzero(flat["tag"] == tag)[0])
        t = int(np.searchsorted(np.cumsum(flat["tile_counts"]), row, side="right"))
        local = row - (np.cumsum(flat["tile_counts"])[t - 1] if t else 0)
        wx1, wy1, wx2, wy2 = windows[t]
        placed = np.zeros(shape, bool)
        src = pls[t]["masks"][local].numpy()
        placed[wy1:wy2, wx1:wx2] = src
        assert np.array_equal(dense[i], placed)
        # the reference roi is the window moved to the image and clipped
        assert rois[i].tolist()[:4] == [wx1, wy1, wx2, wy2]


def _near_xywhr(flat, windows, shape, threshold, agnostic):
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


@pytest.mark.parametrize("shape, tile, overlap", CASES)
@pytest.mark.parametrize("agnostic", [False, True], ids=["per_class", "agnostic"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_xywhr(shape, tile, overlap, agnostic, seed):
    n = 40 if shape[0] < 1000 else 150
    res, ref, flat, windows, _ = _run(shape, tile, overlap, kind="xywhr", agnostic=agnostic, seed=seed, n_objects=n)
    assert res.boxes.shape[1] == 5
    near = _near_xywhr(flat, windows, shape, 0.7, agnostic)
    amb = utr.compare(res, ref, flat, rotated=True, near=near)
    print(f"ambiguous rows: {amb} of {len(ref['tag'])}")
    assert len(res.keep) > 0
