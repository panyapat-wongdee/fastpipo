"""`keypoints=` on nms, greedy_nmm and soft_nms, and the point mapping of ImageMeta / BatchMeta."""

import numpy as np
import pytest

import fastpipo as fpp


def boxes_scores(n=60, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 300, (n, 2))
    wh = rng.uniform(20, 120, (n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
    # overlapping clusters so that something is suppressed
    boxes[n // 2:] = boxes[: n - n // 2] + rng.uniform(-6, 6, (n - n // 2, 4)).astype(np.float32)
    scores = rng.permutation(n).astype(np.float32) / n + 0.01
    classes = rng.integers(0, 3, n)
    return boxes, scores, classes


def keypoints_for(n, k=5, d=3, seed=1, dtype=np.float32):
    return np.random.default_rng(seed).uniform(0, 300, (n, k, d)).astype(dtype)


@pytest.mark.parametrize("semantics", ["sahi", "supervision", "torchvision"])
@pytest.mark.parametrize("use_classes", [False, True])
def test_nms_keypoints(semantics, use_classes):
    b, s, c = boxes_scores()
    k = keypoints_for(len(b))
    cls = c if use_classes else None
    plain = fpp.nms(b, s, cls, threshold=0.5, semantics=semantics)
    r = fpp.nms(b, s, cls, threshold=0.5, semantics=semantics, keypoints=k)
    assert np.array_equal(r.keep, plain.keep) and np.array_equal(r.boxes, plain.boxes)
    assert np.array_equal(r.scores, plain.scores)
    assert np.array_equal(r.keypoints, k[r.keep])
    assert plain.keypoints is None


def test_nms_keypoints_follow_max_det():
    b, s, _ = boxes_scores()
    k = keypoints_for(len(b))
    r = fpp.nms(b, s, threshold=0.5, max_det=3, keypoints=k)
    assert r.keypoints.shape == (3, 5, 3) and np.array_equal(r.keypoints, k[r.keep])


def test_nms_keypoints_with_masks_and_obb():
    b, s, _ = boxes_scores(20)
    k = keypoints_for(20, d=2)
    masks = np.zeros((20, 40, 40), bool)
    for i in range(20):
        x, y = (i * 3) % 30, (i * 5) % 30
        masks[i, y : y + 8, x : x + 8] = True
    r = fpp.nms(b, s, threshold=0.5, masks=masks, keypoints=k)
    assert np.array_equal(r.keypoints, k[r.keep]) and r.masks is not None
    obb = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    r = fpp.nms(obb, s, threshold=0.5, keypoints=k)
    assert np.array_equal(r.keypoints, k[r.keep])


@pytest.mark.parametrize("semantics", ["sahi", "supervision"])
def test_greedy_nmm_keeper_keypoints(semantics):
    b, s, c = boxes_scores()
    k = keypoints_for(len(b), dtype=np.float64)
    plain = fpp.greedy_nmm(b, s, c, threshold=0.5, semantics=semantics)
    r = fpp.greedy_nmm(b, s, c, threshold=0.5, semantics=semantics, keypoints=k)
    assert np.array_equal(r.keep, plain.keep) and np.array_equal(r.boxes, plain.boxes)
    assert np.array_equal(r.keypoints, k[r.keep])  # the keeper's row, never merged
    assert r.keypoints.dtype == np.float64


def test_soft_nms_keypoints():
    b, s, c = boxes_scores()
    k = keypoints_for(len(b))
    plain = fpp.soft_nms(b, s, c, score_threshold=0.2)
    r = fpp.soft_nms(b, s, c, score_threshold=0.2, keypoints=k)
    assert np.array_equal(r.keep, plain.keep) and np.array_equal(r.scores, plain.scores)
    assert np.array_equal(r.keypoints, k[r.keep])
    full = fpp.soft_nms(b, s, c, keypoints=k)
    assert full.keypoints.shape[0] == len(b)


@pytest.mark.parametrize("fn", [fpp.nms, fpp.greedy_nmm, fpp.soft_nms])
def test_keypoints_validation(fn):
    b, s, _ = boxes_scores(10)
    with pytest.raises(ValueError, match="keypoints has length 9"):
        fn(b, s, keypoints=keypoints_for(9))
    with pytest.raises(ValueError):
        fn(b, s, keypoints=np.zeros((10, 5)))
    with pytest.raises(ValueError, match="D = 2"):
        fn(b, s, keypoints=np.zeros((10, 5, 4)))
    with pytest.raises(TypeError):
        fn(b, s, None, keypoints=np.array([["a"] * 5] * 10))


@pytest.mark.parametrize("fn", [fpp.nms, fpp.greedy_nmm, fpp.soft_nms])
def test_keypoints_empty(fn):
    r = fn(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), keypoints=np.zeros((0, 17, 3), np.float32))
    assert r.keypoints.shape == (0, 17, 3)
    r = fn([], [], keypoints=np.zeros((0, 17, 3), np.float32))
    assert r.keypoints.shape == (0, 17, 3)


# ---- point mapping ----

META = fpp.ImageMeta(
    orig_shape=(480, 640), resized_shape=(320, 640), scale=(1.0, 2 / 3), crop=(0, 0), pad=(0, 160, 0, 160),
    batch_pad=(0, 0), output_shape=(640, 640),
)


def test_points_equal_boxes_corners():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 640, (30, 2)).astype(np.float32)
    c = rng.uniform(0, 640, (30, 2)).astype(np.float32)
    boxes = np.concatenate([a, c], axis=1)
    want = META.to_original(boxes)
    pts = META.points_to_original(np.stack([a, c], axis=1))
    assert np.array_equal(pts[:, 0], want[:, :2]) and np.array_equal(pts[:, 1], want[:, 2:])
    assert pts.dtype == np.float32
    back = META.points_to_input(pts)
    assert np.allclose(back, np.stack([a, c], axis=1), atol=1e-3)
    assert np.array_equal(back, META.to_input(np.concatenate([pts[:, 0], pts[:, 1]], axis=1)).reshape(30, 2, 2))


@pytest.mark.parametrize("d", [2, 3])
def test_points_third_column_is_copied(d):
    p = np.random.default_rng(1).uniform(0, 640, (4, 17, d)).astype(np.float64)
    out = META.points_to_original(p)
    assert out.shape == p.shape and out.dtype == np.float64
    if d == 3:
        assert np.array_equal(out[..., 2], p[..., 2])
    assert not np.array_equal(out[..., 1], p[..., 1])


def test_points_clip():
    p = np.array([[[-10.0, -10.0, 0.5], [700.0, 700.0, 0.6], [100.0, 100.0, 0.7]]], np.float32)
    out = META.points_to_original(p, clip=True)
    assert out[0, 0, 0] == 0 and out[0, 0, 1] == 0
    assert out[0, 1, 0] == 640 and out[0, 1, 1] == 480
    assert np.array_equal(out[..., 2], p[..., 2])
    assert META.points_to_original(p).min() < 0
    with pytest.raises(TypeError):
        META.points_to_original(p, clip="yes")


def test_points_validation_and_shapes():
    with pytest.raises(ValueError):
        META.points_to_original(np.zeros((3, 1)))
    with pytest.raises(ValueError):
        META.points_to_original(np.full((3, 2), np.nan))
    with pytest.raises(TypeError):
        META.points_to_original(np.zeros((3, 2), np.complex64))
    assert META.points_to_original(np.zeros((0, 17, 3))).shape == (0, 17, 3)
    assert META.points_to_original(np.array([320.0, 320.0])).shape == (2,)  # one point
    assert META.points_to_original(np.zeros((2, 3, 17, 2), np.int32)).dtype == np.float32


def test_batch_points():
    other = fpp.ImageMeta(
        orig_shape=(100, 200), resized_shape=(50, 100), scale=(0.5, 0.5), crop=(0, 0), pad=(10, 0, 10, 0),
        batch_pad=(0, 0), output_shape=(50, 120),
    )
    batch = fpp.BatchMeta([META, other])
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 100, (6, 4, 3)).astype(np.float32)
    idx = np.array([0, 1, 1, 0, 1, 0])
    out = batch.points_to_original(p, image_index=idx)
    for i in range(6):
        m = batch[int(idx[i])]
        assert np.array_equal(out[i], m.points_to_original(p[i]))
    clipped = batch.points_to_original(p * 10, image_index=idx, clip=True)
    for i in range(6):
        assert np.array_equal(clipped[i], batch[int(idx[i])].points_to_original(p[i] * 10, clip=True))
    back = batch.points_to_input(out, image_index=idx)
    assert np.allclose(back, p, atol=1e-3)
    with pytest.raises(ValueError, match="image_index"):
        batch.points_to_original(p)
    one = fpp.BatchMeta([META])
    assert np.array_equal(one.points_to_original(p), META.points_to_original(p))
    with pytest.raises(ValueError):
        batch.points_to_original(p, image_index=[0, 1])
