"""decode_keypoint_rcnn against torchvision 0.26.0 `keypointrcnn_inference` and `resize_keypoints`.

The bicubic upsampling is a C++ reimplementation of torch's CPU kernel: bit-exact on the x86-64 builds the
probe `bicubic` covers (docs/semantics.md). `test_bicubic_kernel_is_bit_exact_here` isolates that claim from the
decoding tests, so a torch build with other fused multiply-add choices fails there alone.
"""

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _core

torch = pytest.importorskip("torch")
tv = pytest.importorskip("torchvision")
from torchvision.models.detection import roi_heads, transform  # noqa: E402
import torch.nn.functional as F  # noqa: E402

NK = 17


def peaks_maps(rng, k, h=56, w=56, nk=NK):
    yy, xx = np.mgrid[0:h, 0:w]
    y0 = rng.uniform(0, h, (k, nk, 1, 1))
    x0 = rng.uniform(0, w, (k, nk, 1, 1))
    amp = rng.uniform(2, 8, (k, nk, 1, 1))
    maps = amp * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / rng.uniform(4, 30, (k, nk, 1, 1)))
    return (maps + rng.normal(0, 0.05, maps.shape)).astype(np.float32)


def boxes_for(rng, k, size, edge_cases=False):
    x1 = rng.uniform(0, size[1] * 0.7, k)
    y1 = rng.uniform(0, size[0] * 0.7, k)
    w = np.exp(rng.uniform(np.log(1), np.log(600), k))
    h = np.exp(rng.uniform(np.log(1), np.log(600), k))
    b = np.stack([x1, y1, x1 + w, y1 + h], 1).astype(np.float32)
    if edge_cases and k >= 4:
        b[0] = [10.0, 10.0, 10.4, 10.7]  # under one pixel
        b[1] = [50.0, 40.0, 30.0, 25.0]  # inverted
        b[2] = [5.5, 6.5, 6.5, 7.5]  # exactly one pixel
        b[3] = [0.0, 0.0, 56.0, 56.0]  # native size
    return b


def detection(boxes):
    n = len(boxes)
    return fpp.DetectionResult(
        boxes=boxes, scores=np.linspace(0.99, 0.1, n).astype(np.float32), class_ids=np.ones(n, np.int64),
        index=np.arange(n, dtype=np.int64),
    )


def reference(maps, boxes_list):
    probs, scores = roi_heads.keypointrcnn_inference(torch.from_numpy(maps), [torch.from_numpy(b) for b in boxes_list])
    return [p.numpy() for p in probs], [s.numpy() for s in scores]


def test_bicubic_kernel_is_bit_exact_here():
    rng = np.random.default_rng(0)
    maps = rng.normal(0, 3, (4, 56, 56)).astype(np.float32)
    bad = 0
    for oh, ow in [(1, 1), (1, 7), (3, 3), (10, 20), (28, 28), (56, 56), (57, 89), (112, 200), (300, 150), (600, 400)]:
        ref = F.interpolate(torch.from_numpy(maps)[:, None], size=(oh, ow), mode="bicubic", align_corners=False)[:, 0]
        ref = ref.numpy().reshape(4, -1)
        pos, val = _core.heatmap_argmax(maps, oh, ow)
        assert np.array_equal(pos, ref.argmax(1)), (oh, ow)
        assert np.array_equal(val.view(np.int32), ref.max(1).view(np.int32)), (oh, ow)
        bad += int(not np.array_equal(pos, ref.argmax(1)))
    assert bad == 0


@pytest.mark.parametrize("sizes", [[(800, 1066)], [(800, 1066), (600, 800)]])
def test_matches_keypointrcnn_inference(sizes):
    rng = np.random.default_rng(3)
    counts = [37, 21][: len(sizes)]
    boxes_list = [boxes_for(rng, k, s, edge_cases=True) for k, s in zip(counts, sizes)]
    maps = peaks_maps(rng, sum(counts))
    ref_pts, ref_scores = reference(maps, boxes_list)
    out = fpp.decode_keypoint_rcnn(maps, [detection(b) for b in boxes_list], sizes)
    for r, p, s in zip(out, ref_pts, ref_scores):
        assert np.array_equal(r.keypoints, p)
        assert np.array_equal(r.keypoint_scores.view(np.int32), s.view(np.int32))


def test_original_sizes_match_resize_keypoints_and_boxes():
    rng = np.random.default_rng(4)
    sizes, originals = [(800, 1066), (600, 800)], [(480, 640), (375, 500)]
    counts = [25, 12]
    boxes_list = [boxes_for(rng, k, s) for k, s in zip(counts, sizes)]
    maps = peaks_maps(rng, sum(counts))
    ref_pts, _ = reference(maps, boxes_list)
    out = fpp.decode_keypoint_rcnn(maps, [detection(b) for b in boxes_list], sizes, original_sizes=originals)
    for r, p, b, s, o in zip(out, ref_pts, boxes_list, sizes, originals):
        want = transform.resize_keypoints(torch.from_numpy(p), list(s), list(o)).numpy()
        assert np.array_equal(r.keypoints, want)
        want_boxes = transform.resize_boxes(torch.from_numpy(b), list(s), list(o)).numpy()
        assert np.array_equal(r.boxes, want_boxes)


def test_other_heatmap_sizes_and_keypoint_counts():
    rng = np.random.default_rng(5)
    for h, w, nk in [(28, 28, 5), (64, 48, 3), (56, 56, 1)]:
        boxes = boxes_for(rng, 9, (500, 700))
        maps = peaks_maps(rng, 9, h, w, nk)
        ref_pts, ref_scores = reference(maps, [boxes])
        (r,) = fpp.decode_keypoint_rcnn(maps, [detection(boxes)], [(500, 700)])
        assert np.array_equal(r.keypoints, ref_pts[0])
        assert np.array_equal(r.keypoint_scores.view(np.int32), ref_scores[0].view(np.int32))
