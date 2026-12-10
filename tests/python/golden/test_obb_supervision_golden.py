"""OBB `nms` and `greedy_nmm` against supervision 0.32.3, compared bit for bit."""

import numpy as np
import pytest

sv = pytest.importorskip("supervision")

from supervision import OverlapMetric  # noqa: E402
from sv_refs import ref  # noqa: E402

oriented_box_non_max_merge = ref("oriented_box_non_max_merge")
oriented_box_non_max_suppression = ref("oriented_box_non_max_suppression")

import fastpipo as fpp  # noqa: E402
from benchmarks.harness import synthetic  # noqa: E402

METRIC = {"iou": OverlapMetric.IOU, "ios": OverlapMetric.IOS}
CASES = [
    (n, dtype, shift, thr, metric, agnostic)
    for n in (200, 1000)
    for dtype in (np.float32, np.float64)
    for shift in (0.0, 2.0**20)
    for thr in (0.0, 0.3, 0.5, 1.0)
    for metric in ("iou", "ios")
    for agnostic in (False, True)
    if not (n == 1000 and (shift or thr in (0.0, 1.0)))  # keep the matrix affordable
]


def make(n, dtype, shift, reverse=False):
    corners, _, classes = synthetic.obb_clustered(n, num_classes=3, seed=n)
    scores = (np.random.default_rng(n).permutation(n) + 1.0) / (n + 1.0)  # distinct
    corners = (corners + shift).astype(dtype)
    if reverse:
        corners = np.ascontiguousarray(corners[:, ::-1])
    env = np.stack(
        [corners[..., 0].min(-1), corners[..., 1].min(-1), corners[..., 0].max(-1), corners[..., 1].max(-1)], -1
    )
    return corners, env, scores.astype(dtype), classes


def predictions(env, scores, classes):
    return np.column_stack([env, scores, classes]).astype(np.float64)


def detections(corners, env, scores, classes):
    return sv.Detections(
        xyxy=env, confidence=scores, class_id=classes, data={"xyxyxyxy": corners}
    )


@pytest.mark.parametrize("n,dtype,shift,thr,metric,agnostic", CASES)
def test_obb_nms_matches_supervision(n, dtype, shift, thr, metric, agnostic):
    corners, env, scores, classes = make(n, dtype, shift)
    cls_col = np.zeros(n) if agnostic else classes
    ref = oriented_box_non_max_suppression(predictions(env, scores, cls_col), corners, thr, METRIC[metric])
    got = np.sort(fpp.nms(corners, scores, classes, threshold=thr, metric=metric, class_agnostic=agnostic).keep)
    assert np.array_equal(np.nonzero(ref)[0], got)
    # The Detections wrapper agrees as well.
    out = detections(corners, env, scores, classes).with_nms(
        threshold=thr, class_agnostic=agnostic, overlap_metric=METRIC[metric]
    )
    assert np.array_equal(out.data["xyxyxyxy"], corners[got])


def _groups_by_class(corners, env, scores, classes, thr, metric, agnostic):
    cls_col = np.zeros(len(scores)) if agnostic else classes
    return oriented_box_non_max_merge(predictions(env, scores, cls_col), corners, thr, METRIC[metric])


@pytest.mark.parametrize("n,dtype,shift,thr,metric,agnostic", CASES)
def test_obb_greedy_nmm_matches_supervision(n, dtype, shift, thr, metric, agnostic):
    corners, env, scores, classes = make(n, dtype, shift)
    ref_groups = _groups_by_class(corners, env, scores, classes, thr, metric, agnostic)
    ref = detections(corners, env, scores, classes).with_nmm(
        threshold=thr, class_agnostic=agnostic, overlap_metric=METRIC[metric]
    )
    got = fpp.greedy_nmm(
        corners, scores, classes, threshold=thr, metric=metric, class_agnostic=agnostic, weight_boxes=env
    )
    # Groups: keeper first, then members by descending score, in supervision's output order.
    mine = [got.groups.indices[got.groups.indptr[i] : got.groups.indptr[i + 1]].tolist()
            for i in range(len(got.keep))]
    assert mine == [list(map(int, g)) for g in ref_groups]
    assert np.array_equal(got.boxes, ref.data["xyxyxyxy"])
    assert got.boxes.dtype == ref.data["xyxyxyxy"].dtype
    assert np.array_equal(got.xyxy, ref.xyxy)
    assert np.array_equal(got.scores, ref.confidence)
    assert np.array_equal(got.class_ids, ref.class_id)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["iou", "ios"])
def test_obb_winding_matches_supervision(dtype, metric):
    corners, env, scores, classes = make(300, dtype, 0.0, reverse=True)
    ref = detections(corners, env, scores, classes).with_nmm(
        threshold=0.4, class_agnostic=False, overlap_metric=METRIC[metric]
    )
    got = fpp.greedy_nmm(corners, scores, classes, threshold=0.4, metric=metric, weight_boxes=env)
    assert np.array_equal(got.boxes, ref.data["xyxyxyxy"])
    assert np.array_equal(got.xyxy, ref.xyxy)
    assert np.array_equal(got.scores, ref.confidence)
    nms = oriented_box_non_max_suppression(predictions(env, scores, classes), corners, 0.4, METRIC[metric])
    assert np.array_equal(np.nonzero(nms)[0], np.sort(fpp.nms(corners, scores, classes, threshold=0.4, metric=metric).keep))


def test_obb_default_xyxy_is_the_corner_envelope():
    corners, env, scores, classes = make(200, np.float32, 0.0)
    a = fpp.greedy_nmm(corners, scores, classes, threshold=0.3, metric="iou")
    b = fpp.greedy_nmm(corners, scores, classes, threshold=0.3, metric="iou", weight_boxes=env)
    assert np.array_equal(a.boxes, b.boxes) and np.array_equal(a.scores, b.scores)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("offset_dtype", [np.int64, np.int32, np.int16])
def test_obb_merge_tiles_matches_slicer_filter(dtype, offset_dtype):
    try:  # 0.33 moved the module; 0.32.3 has only the old one
        from supervision.detection.shapes.boxes import move_boxes, move_oriented_boxes
    except ImportError:
        from supervision.detection.utils.boxes import move_boxes, move_oriented_boxes

    tiles = fpp.tile_grid((600, 800), 320, overlap_px=100, semantics="supervision")
    rng = np.random.default_rng(11)
    per_tile = []
    counts = []
    for t, (ox, oy) in enumerate(tiles.offsets):
        n = int(rng.integers(0, 90))
        corners, _, classes = synthetic.obb_clustered(max(n, 1), num_classes=3, image_wh=(320, 320), seed=100 + t)
        corners, classes = corners[:n].astype(dtype), classes[:n]
        scores = ((rng.permutation(n) + 1.0) / (n + 1.0)).astype(dtype)
        env = np.stack(
            [corners[..., 0].min(-1), corners[..., 1].min(-1), corners[..., 0].max(-1), corners[..., 1].max(-1)], -1
        ) if n else np.zeros((0, 4), dtype)
        per_tile.append((corners, env, scores, classes))
        counts.append(n)
    # distinct scores across the whole image so that supervision's unstable sort cannot matter
    all_scores = np.concatenate([p[2] for p in per_tile]).astype(np.float64)
    all_scores = (np.random.default_rng(5).permutation(len(all_scores)) + 1.0) / (len(all_scores) + 1.0)
    all_scores = all_scores.astype(dtype)
    pos = 0
    slices = []
    for corners, env, _, classes in per_tile:
        n = len(corners)
        det = sv.Detections(xyxy=env, confidence=all_scores[pos : pos + n], class_id=classes,
                            data={"xyxyxyxy": corners})
        pos += n
        slices.append(det)
    offsets = tiles.offsets.astype(offset_dtype)
    moved = []
    for det, off in zip(slices, offsets):
        det = det.__class__(xyxy=move_boxes(det.xyxy, off), confidence=det.confidence, class_id=det.class_id,
                            data={"xyxyxyxy": move_oriented_boxes(det.data["xyxyxyxy"], off)})
        moved.append(det)
    merged = sv.Detections.merge(moved)
    corners = np.concatenate([p[0] for p in per_tile])
    classes = np.concatenate([p[3] for p in per_tile])

    for method in ("greedy_nmm", "nms"):
        if method == "greedy_nmm":
            ref = merged.with_nmm(threshold=0.4, overlap_metric=OverlapMetric.IOS)
            got = fpp.merge_tiles(corners, all_scores, classes, tile_counts=counts, tiles=offsets, threshold=0.4, metric="ios")
        else:
            ref = merged.with_nms(threshold=0.4, overlap_metric=OverlapMetric.IOU)
            got = fpp.merge_tiles(corners, all_scores, classes, tile_counts=counts, tiles=offsets, threshold=0.4, metric="iou", method="nms")
        if method == "nms":  # supervision's NMS filter keeps input order
            o = np.argsort(got.keep)
        else:
            o = slice(None)
        assert np.array_equal(got.boxes[o], ref.data["xyxyxyxy"]), method
        assert got.boxes.dtype == ref.data["xyxyxyxy"].dtype
        assert np.array_equal(got.xyxy[o], ref.xyxy)
        assert got.scores.dtype == ref.confidence.dtype, method
        assert np.array_equal(got.scores[o], ref.confidence)
        assert np.array_equal(got.class_ids[o], ref.class_id)


def _two_boxes(dtype):
    a = np.array([[0, 0], [40, 0], [40, 10], [0, 10]], dtype=dtype)
    return np.stack([a, a + np.array([1, 0], dtype=dtype)]), np.array([0.9, 0.8], dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_obb_score_dtype_follows_supervision(dtype):
    """Merged groups get float32 scores; the output is float32 when every group merged, else it
    is the promotion with the input dtype (what `Detections.merge` gives)."""
    corners, scores = _two_boxes(dtype)
    for extra in (False, True):  # False: one merged group; True: a merged group and a singleton
        c, s, cl = corners, scores, np.zeros(2, dtype=np.int64)
        if extra:
            far = corners[:1] + np.array([500, 500], dtype=dtype)
            c, s, cl = np.concatenate([corners, far]), np.append(scores, dtype(0.7)), np.zeros(3, dtype=np.int64)
        e = np.stack([c[..., 0].min(-1), c[..., 1].min(-1), c[..., 0].max(-1), c[..., 1].max(-1)], -1)
        ref = sv.Detections(xyxy=e, confidence=s, class_id=cl, data={"xyxyxyxy": c}).with_nmm(
            threshold=0.5, overlap_metric=OverlapMetric.IOU)
        got = fpp.greedy_nmm(c, s, cl, threshold=0.5, metric="iou", weight_boxes=e)
        assert got.scores.dtype == ref.confidence.dtype, (dtype, extra)
        assert np.array_equal(got.scores, ref.confidence)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_obb_nms_score_dtype_is_the_input_dtype(dtype):
    corners, scores = _two_boxes(dtype)
    assert fpp.nms(corners, scores, threshold=0.5).scores.dtype == dtype
