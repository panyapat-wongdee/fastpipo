import numpy as np
import pytest

import fastpipo as fpp


def tile_masks(n, h, w, seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((n, h, w), bool)
    for i in range(n):
        y, x = rng.integers(0, h // 2), rng.integers(0, w // 2)
        m[i, y : y + rng.integers(3, h // 2), x : x + rng.integers(3, w // 2)] = True
    return m


def boxes_from(masks, offset=(0, 0)):
    out = np.zeros((len(masks), 4), np.float32)
    for i, m in enumerate(masks):
        r, c = np.where(m)
        out[i] = [c.min(), r.min(), c.max(), r.max()] if len(r) else [0, 0, 1, 1]
    return out


def two_tiles():
    a, b = tile_masks(3, 20, 30, 0), tile_masks(2, 20, 30, 1)
    boxes = np.concatenate([boxes_from(a), boxes_from(b)])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5], np.float32)
    return a, b, boxes, scores, np.array([3, 2]), np.array([[0, 0], [15, 0]])


def full_image(a, b, offsets, shape):
    out = np.zeros((len(a) + len(b), *shape), bool)
    for k, (m, (dx, dy)) in enumerate([(a, offsets[0]), (b, offsets[1])]):
        base = 0 if k == 0 else len(a)
        for i in range(len(m)):
            h = min(m.shape[1], shape[0] - dy)
            w = min(m.shape[2], shape[1] - dx)
            if h > 0 and w > 0:
                out[base + i, dy : dy + h, dx : dx + w] = m[i, :h, :w]
    return out


def test_masks_require_image_shape_and_supervision():
    a, b, boxes, scores, counts, offs = two_tiles()
    with pytest.raises(ValueError, match="image_shape"):
        fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b], method="nms")
    with pytest.raises(ValueError, match="FastGreedyNMMPostprocess"):
        fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b], image_shape=(20, 45), semantics="sahi")
    for method in ("nmm", "wbf"):
        with pytest.raises(ValueError):
            fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b], image_shape=(20, 45), method=method)


def test_tile_list_forms():
    a, b, boxes, scores, counts, offs = two_tiles()
    kw = dict(image_shape=(20, 45), method="nms")
    with pytest.raises(ValueError):
        fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a], **kw)
    with pytest.raises(ValueError):
        fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b[:1]], **kw)
    with pytest.raises(ValueError):
        fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b.astype(np.uint8)], **kw)
    ok = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, fpp.CropMasks.from_dense(b)], **kw)
    assert isinstance(ok.masks, fpp.CropMasks)
    tiles = fpp.tile_grid((20, 45), (20, 30), order="hw", semantics="supervision", overlap_px=15)
    with pytest.raises(ValueError, match="tile"):  # a dense tile whose size is not the tile rectangle
        fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=tiles, masks=[a[:, :, :28], b], method="nms")


def test_dense_tiles_give_dense_output_and_match_manual_paste():
    a, b, boxes, scores, counts, offs = two_tiles()
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b], image_shape=(20, 45), method="nms", semantics="supervision")
    full = full_image(a, b, offs, (20, 45))
    assert isinstance(r.masks, np.ndarray) and r.masks.shape == (len(r.keep), 20, 45)
    assert np.array_equal(r.masks, full[r.keep])
    shifted = boxes + np.repeat(np.concatenate([offs, offs], axis=1), counts, axis=0)
    want = fpp.nms(shifted, scores, None, masks=full, semantics="supervision").keep
    assert np.array_equal(r.keep, want)


def test_border_clip():
    a, b, boxes, scores, counts, offs = two_tiles()
    # image is only 40 wide: tile b (offset 15, width 30) is cut at column 40; a tile at 100 is outside
    offs2 = np.array([[0, 0], [100, 0]])
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs2, masks=[a, b], image_shape=(20, 40), method="nms", threshold=1.0)
    assert r.masks.shape[1:] == (20, 40)
    k = list(r.keep)
    for row in k[len(a):]:
        assert not r.masks[k.index(row)].any()  # fully outside: empty
    offs3 = np.array([[0, 0], [15, 0]])
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs3, masks=[a, fpp.CropMasks.from_dense(b)], image_shape=(20, 40), method="nms", threshold=1.0)
    full = full_image(a, b, offs3, (20, 40))
    assert np.array_equal(r.masks.to_dense(), full[r.keep])


def test_nms_returns_kept_masks_and_greedy_nmm_unions():
    a, b, boxes, scores, counts, offs = two_tiles()
    full = full_image(a, b, offs, (20, 45))
    shifted = boxes + np.repeat(np.concatenate([offs, offs], axis=1), counts, axis=0)
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b], image_shape=(20, 45), method="greedy_nmm", threshold=0.2, metric="iou")
    w = fpp.greedy_nmm(shifted, scores, None, masks=full, threshold=0.2, metric="iou", semantics="supervision")
    assert np.array_equal(r.masks, w.masks) and np.array_equal(r.boxes, w.boxes) and np.array_equal(r.scores, w.scores)


def test_soft_nms_returns_moved_masks():
    a, b, boxes, scores, counts, offs = two_tiles()
    full = full_image(a, b, offs, (20, 45))
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=offs, masks=[a, b], image_shape=(20, 45), method="soft_nms", sigma=0.5, metric="iou")
    assert isinstance(r, fpp.SoftNmsResult) and np.array_equal(r.masks, full)
    shifted = boxes + np.repeat(np.concatenate([offs, offs], axis=1), counts, axis=0)
    want = fpp.soft_nms(shifted, scores, masks=full, sigma=0.5, metric="iou")
    assert np.array_equal(r.scores, want.scores)


def test_tiles_object_supplies_image_shape():
    a, b, boxes, scores, counts, _ = two_tiles()
    tiles = fpp.tile_grid((20, 45), (20, 30), order="hw", semantics="supervision", overlap_px=15)
    assert len(tiles) == 2
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=tiles, masks=[a, b], method="nms")
    assert r.masks.shape[1:] == (20, 45)


def test_default_tile_grid_works_with_masks():
    # tile_grid defaults to the SAHI layout; the offsets are the same, and masks need supervision semantics
    a, b, boxes, scores, counts, _ = two_tiles()
    tiles = fpp.tile_grid((20, 45), (20, 30), order="hw", overlap_ratio=0.5)
    assert tiles.semantics == "sahi" and len(tiles) == 2
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=tiles, masks=[a, b], method="nms")
    assert r.masks.shape[1:] == (20, 45)
    with pytest.raises(ValueError, match="FastGreedyNMMPostprocess"):
        fpp.merge_tiles(boxes, scores, None, tile_counts=counts, tiles=tiles, masks=[a, b], method="nms", semantics="sahi")
