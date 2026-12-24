"""Guards against quadratic behavior on inputs that once were slow. The limits are several times the
measured time, so they only fail on a real regression."""

import os
import time

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import ensemble_boxes as fpp_eb

pytestmark = [
    pytest.mark.skipif(os.environ.get("CIBUILDWHEEL") == "1", reason="wall-clock guards do not run inside cibuildwheel"),
    # CI runs these serially, after the pytest-xdist run of everything else (`-m wallclock`): with every core busy,
    # their limits would measure the load of the machine.
    pytest.mark.wallclock,
]


def _timed(fn):
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def test_wbf_many_duplicates_is_not_quadratic():
    n = 20000
    box = np.array([[0.1, 0.1, 0.4, 0.5]])
    result, seconds = _timed(
        lambda: fpp_eb.weighted_boxes_fusion([np.tile(box, (n, 1))], [np.linspace(0.9, 0.2, n)], [np.zeros(n)])
    )
    assert len(result[1]) == 1
    assert seconds < 0.3, f"{seconds:.2f} s"


def test_soft_nms_cost_does_not_grow_with_the_number_of_classes():
    """The same boxes split into four times as many classes must not cost much more. Every bucket
    once allocated an array of the size of the whole input (2.4 times slower with 12,000 classes)."""
    rng = np.random.default_rng(0)
    n = 400000
    xy = rng.random((n, 2)) * 0.9
    boxes = np.hstack([xy, xy + 0.01])
    scores = rng.random(n)

    def run(classes):
        ids = np.random.default_rng(1).integers(0, classes, n)
        return min(_timed(lambda: fpp.soft_nms(boxes, scores, ids, semantics="ensemble_boxes"))[1] for _ in range(3))

    few, many = run(3000), run(12000)
    assert many < 1.8 * few, f"3000 classes {few:.2f} s, 12000 classes {many:.2f} s"


def test_fusion_with_one_huge_box_is_not_quadratic():
    rng = np.random.default_rng(1)
    n = 40000
    xy = rng.random((n, 2)) * 0.9
    boxes = np.vstack([np.hstack([xy, xy + 0.005]), [[-5e7, 0.0, 5e7, 1.0]]])
    scores = rng.random(n + 1)
    for semantics in ("ensemble_boxes", "supervision"):
        _, seconds = _timed(lambda: fpp.weighted_boxes_fusion(boxes, scores, None, semantics=semantics))
        assert seconds < 0.4, f"{semantics}: {seconds:.2f} s"


def test_oriented_fusion_cost_does_not_grow_with_the_number_of_labels():
    """Rows were once split by label with one mask per label over all rows (20 s for 100,000 boxes in 50,000
    labels, 1 s after grouping once)."""
    import sys
    from pathlib import Path

    from benchmarks.harness import synthetic

    for make, fuse in ((synthetic.ensemble_rotated_lists, fpp_eb.weighted_boxes_fusion_rotated),
                       (synthetic.ensemble_quad_lists, fpp_eb.weighted_boxes_fusion_quadrangle)):
        boxes, scores, _ = make(20000, 3, seed=1)
        labels = [np.random.default_rng(i).integers(0, 30000, len(b)) for i, b in enumerate(boxes)]
        _, seconds = _timed(lambda: fuse(boxes, scores, labels))
        assert seconds < 6.0, f"{make.__name__}: {seconds:.2f} s"


def _spread_boxes(n, extent, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, extent, (n, 2))
    return np.hstack([xy, xy + rng.uniform(8, 40, (n, 2))]).astype(np.float32), rng.random(n).astype(np.float32)


def test_torchvision_nms_on_many_spread_boxes_is_not_quadratic():
    """Every pair was compared once (0.3 s for the tile merge of 20,000 boxes, 10 ms with the grid)."""
    boxes, scores = _spread_boxes(20000, 2000)
    windows = np.array([[x, y, x + 1000, y + 1000] for y in (0, 1000) for x in (0, 1000)])
    counts = [5000] * 4
    local = boxes.copy()
    local[:, 2:] = np.minimum(local[:, 2:] - local[:, :2], 40)
    local[:, :2] = local[:, :2] % 950 + 5
    local[:, 2:] += local[:, :2]
    _, seconds = _timed(
        lambda: fpp.merge_tiles(local, scores, None, tile_counts=counts, tiles=windows, image_shape=(2000, 2000),
                                semantics="ultralytics")
    )
    assert seconds < 0.1, f"{seconds:.3f} s"


def test_tile_merge_does_not_compare_every_cut_box_with_every_kept_box():
    """Restoring the cut boxes once compared all pairs (0.3 s for these, 2 to 3 ms with the kept boxes sorted)."""
    from fastpipo import _core

    boxes, _ = _spread_boxes(20000, 10000)
    rows = np.arange(20000, dtype=np.int64)
    offsets = np.zeros(20000, np.float32)
    seconds = min(_timed(lambda: _core.lone_fragments(boxes, offsets, rows[:4000], rows[4000:]))[1] for _ in range(3))
    assert seconds < 0.05, f"{seconds:.3f} s"


def test_rtmlib_nms_on_many_spread_boxes_is_not_quadratic():
    from fastpipo import _core

    boxes, scores = _spread_boxes(20000, 4000)
    order = np.argsort(-scores, kind="stable").astype(np.int64)
    kept, seconds = _timed(lambda: _core.rtmlib_nms_f32(boxes, order, 0.45))
    assert len(kept) > 5000
    assert seconds < 0.1, f"{seconds:.3f} s"


def test_ensemble_boxes_nms_of_many_duplicates_builds_no_pair_list():
    """Every overlapping pair was listed first: 32 million pairs for 8,000 copies of one box."""
    n = 8000
    boxes = np.tile(np.array([[0.1, 0.1, 0.4, 0.5]]), (n, 1))
    fpp_eb.nms([boxes[:2]], [np.array([0.9, 0.8])], [np.zeros(2)])  # numba compiles its argsort on the first call
    result, seconds = _timed(lambda: fpp_eb.nms([boxes], [np.linspace(0.9, 0.2, n)], [np.zeros(n)], iou_thr=0.5))
    assert len(result[1]) == 1
    assert seconds < 0.1, f"{seconds:.3f} s"


def test_oks_nms_skips_poses_far_apart():
    """Every pair once took `K` calls of `exp` (0.7 s for 2,000 poses)."""
    rng = np.random.default_rng(0)
    n = 2000
    centers = rng.uniform(0, 8000, (n, 1, 2))
    keypoints = (centers + rng.uniform(-40, 40, (n, 17, 2))).astype(np.float32)
    areas = np.full(n, 6400.0, np.float32)
    kept, seconds = _timed(lambda: fpp.oks_nms(keypoints, rng.random(n), areas=areas, threshold=0.9))
    assert len(kept.keep) > 1900
    assert seconds < 0.25, f"{seconds:.3f} s"


def test_oriented_greedy_nmm_merges_groups_in_batches():
    """Every merged group once ran about twenty small NumPy calls (0.2 s for 10,000 boxes)."""
    rng = np.random.default_rng(0)
    n = 15000
    centers = np.repeat(rng.uniform(0, 12000, (n // 3, 1, 2)), 3, axis=0) + rng.uniform(-1, 1, (n, 1, 2))
    a = np.repeat(rng.uniform(0, np.pi, n // 3), 3)
    half = np.array([[-20.0, -8.0], [20.0, -8.0], [20.0, 8.0], [-20.0, 8.0]])
    rot = np.stack([np.stack([np.cos(a), np.sin(a)], -1), np.stack([-np.sin(a), np.cos(a)], -1)], 1)
    corners = (half @ rot + centers).astype(np.float32)
    result, seconds = _timed(lambda: fpp.greedy_nmm(corners, rng.random(n).astype(np.float32), threshold=0.5))
    assert result.groups.merged.sum() > 4000
    assert seconds < 0.15, f"{seconds:.3f} s"


def _best(fn, repeat=5):
    return min(_timed(fn)[1] for _ in range(repeat))


def _whole_image_meta(h, w, size=640):
    """An image resized to a square model input, without padding or crop."""
    return fpp.ImageMeta((h, w), (size, size), (size / w, size / h), (0, 0), (0, 0, 0, 0), (0, 0), (size, size))


def test_semantic_masks_decide_uniform_regions_without_resizing_every_class():
    """Every class was resized over the whole image, so a map with clear regions cost as much as noise."""
    rng = np.random.default_rng(0)
    centers = rng.uniform(0, 128, (60, 2, 1, 1))
    yy, xx = np.mgrid[:128, :128]
    regions = -np.hypot(yy - centers[:, 0], xx - centers[:, 1]).astype(np.float32)
    noise = rng.normal(size=regions.shape).astype(np.float32)
    meta = _whole_image_meta(1024, 2048)
    fast, slow = (_best(lambda: fpp.semantic_masks(m, meta)) for m in (regions, noise))
    assert fast < 0.5 * slow, f"regions {fast * 1e3:.1f} ms, noise {slow * 1e3:.1f} ms"


def test_dense_masks_of_small_objects_skip_the_background():
    """A dense mask was computed pixel by pixel over the whole image, whatever the size of the object."""
    yy, xx = np.mgrid[:160, :160]
    blob = np.hypot(yy - 80, xx - 80).astype(np.float32)
    small, full = (np.repeat((r - blob)[None], 30, 0) for r in (8, 400))
    meta = _whole_image_meta(1080, 1920)
    fast, slow = (_best(lambda: fpp.resize_masks(m, meta, threshold=0.0)) for m in (small, full))
    assert fast < 0.5 * slow, f"small {fast * 1e3:.1f} ms, full {slow * 1e3:.1f} ms"


def test_nms_of_dense_masks_copies_the_kept_masks_once():
    """The kept masks were written as dense arrays and then copied again to reorder them."""
    n = 60
    masks = np.zeros((n, 1080, 1920), np.bool_)
    for i in range(n):
        masks[i, 10 * i : 10 * i + 8, 20 * i : 20 * i + 16] = True
    boxes = np.array([[20 * i, 10 * i, 20 * i + 16, 10 * i + 8] for i in range(n)], np.float32)
    scores = np.linspace(0.1, 0.9, n).astype(np.float32)
    nms = _best(lambda: fpp.nms(boxes, scores, masks=masks))
    soft = _best(lambda: fpp.soft_nms(boxes, scores, masks=masks, semantics="supervision"))  # copies them once
    copy = _best(lambda: masks[::-1].copy())  # what the second copy cost
    assert nms < soft + 0.5 * copy, f"nms {nms * 1e3:.1f} ms, soft_nms {soft * 1e3:.1f} ms, copy {copy * 1e3:.1f} ms"


def test_model_aware_confidence_does_not_loop_over_clusters():
    """The two `conf_type` rules that look at the models of a cluster ran a few NumPy calls per cluster."""
    rng = np.random.default_rng(0)
    xy = rng.random((3, 7000, 2)) * 0.98
    boxes, scores, labels = np.concatenate([xy, xy + 0.004], 2), rng.random((3, 7000)), np.zeros((3, 7000))

    def run(conf_type):
        return _best(lambda: fpp_eb.weighted_boxes_fusion(list(boxes), list(scores), list(labels), conf_type=conf_type), 3)

    plain = run("avg")
    for conf_type in ("box_and_model_avg", "absent_model_aware_avg"):
        assert run(conf_type) < 2.5 * plain, conf_type


def test_rtmlib_crop_matrices_do_not_loop_over_boxes_in_numpy():
    """Every box once took about thirty small NumPy calls (0.13 s for 2,000 boxes)."""
    pytest.importorskip("cv2")
    boxes, _ = _spread_boxes(2000, 2000)
    seconds = _best(lambda: fpp.TopDownMeta.from_boxes(boxes, input_size=(256, 192), rule="rtmlib"))
    assert seconds < 0.04, f"{seconds:.3f} s"


def test_ssd_softmax_skips_background_rows():
    """The softmax of every anchor was computed, most of which is background."""
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1, (1, 8732, 91)).astype(np.float32)
    background = logits.copy()
    background[:, 50:, 0] += 12
    regression = rng.normal(0, 0.2, (1, 8732, 4)).astype(np.float32)
    anchors, _ = _spread_boxes(8732, 260)

    def run(x):
        return _best(lambda: fpp.decode_ssd(x, regression, anchors, [(300, 300)], score_threshold=0.05))

    fast, slow = run(background), run(logits)
    assert fast < 0.2 * slow, f"background {fast * 1e3:.1f} ms, no background {slow * 1e3:.1f} ms"


def test_torchvision_nms_does_not_loop_over_classes():
    """Above 1,000 boxes every class once went through its own round of small NumPy calls."""
    boxes, scores = _spread_boxes(3000, 6000)
    many = np.arange(3000) % 300
    one = _best(lambda: fpp.nms(boxes, scores, np.zeros(3000, np.int64), semantics="torchvision"))
    seconds = _best(lambda: fpp.nms(boxes, scores, many, semantics="torchvision"))
    assert seconds < 2.5 * one, f"300 classes {seconds * 1e3:.2f} ms, one class {one * 1e3:.2f} ms"


def test_a_large_value_elsewhere_does_not_widen_the_crop_windows():
    """One sentinel pixel (-1e9) must not turn every window into the whole image (about 20 times slower)."""
    size = (1080, 1920)
    m = fpp.ImageMeta(size, size, (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), size)
    x = np.full((40, 160, 160), -5.0, np.float32)
    x[:, 60:80, 60:80] = 5.0
    sentinel = x.copy()
    sentinel[:, 0, 0] = -1e9

    def run(masks):
        return _best(lambda: fpp.resize_masks(masks, m, threshold=0.0, chain="direct", output="crop"), 8)

    with_sentinel, without = run(sentinel), run(x)
    assert with_sentinel < 6 * without, f"with {with_sentinel * 1e3:.2f} ms, without {without * 1e3:.2f} ms"
