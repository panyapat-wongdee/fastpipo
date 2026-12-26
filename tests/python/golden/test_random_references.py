"""Random inputs through four entry points whose other goldens use hand-made cases: the ensemble-boxes drop-in, YOLO
decoding, keypoint NMS and the tile grid. The seeds are fixed. An error of the reference must be FastPiPo's error."""

import warnings

import numpy as np
import pytest

import fastpipo as fpp

import versions


def outcome(call):
    try:
        return call()
    except Exception as error:  # noqa: BLE001 - the type is what the test compares
        return type(error)


def assert_same(want, got):
    if isinstance(want, type) or isinstance(got, type):
        assert got is want
        return
    assert len(got) == len(want)
    for w, g in zip(want, got, strict=True):
        w, g = np.asarray(w), np.asarray(g)
        assert g.dtype == w.dtype
        np.testing.assert_array_equal(g, w)


def ensemble_lists(rng):
    """The boxes, scores and labels of one to four models; a model may find nothing."""
    centers, lists = rng.uniform(0.2, 0.8, (6, 2)), ([], [], [])
    for _ in range(int(rng.integers(1, 5))):
        n, dtype = int(rng.choice([0, 1, 5, 25])), rng.choice([np.float32, np.float64])
        xy, wh = centers[rng.integers(0, 6, n)] + rng.normal(0, 0.02, (n, 2)), rng.uniform(0.03, 0.2, (n, 2))
        scores = rng.choice([0.3, 0.5, 0.9], n) if rng.random() < 0.3 else rng.random(n)
        row = (np.concatenate([xy - wh / 2, xy + wh / 2], 1).clip(0, 1).astype(dtype), scores.astype(dtype),
               rng.integers(0, 3, n).astype(rng.choice([np.int64, np.float32])))
        as_lists = rng.random() < 0.3
        for values, value in zip(lists, row, strict=True):
            values.append(value.tolist() if as_lists else value)
    return lists


@pytest.mark.parametrize("seed", range(80))
def test_ensemble_boxes(seed):
    reference = pytest.importorskip("ensemble_boxes")
    rng = np.random.default_rng(seed)
    lists = ensemble_lists(rng)
    weights = None if rng.random() < 0.4 else rng.choice([0.5, 1, 2], len(lists[0])).tolist()
    # not 1.0: the reference's experimental WBF then fails on an empty cluster with an IndexError of its own
    thr, skip = float(rng.choice([0, 0.3, 0.55, 0.7])), float(rng.choice([0, 0.1, 0.4]))
    conf_type = str(rng.choice(["avg", "max", "box_and_model_avg", "absent_model_aware_avg"]))
    calls = {
        "weighted_boxes_fusion": dict(iou_thr=thr, skip_box_thr=skip, conf_type=conf_type, allows_overflow=seed % 3 == 0),
        "weighted_boxes_fusion_experimental": dict(iou_thr=thr, skip_box_thr=skip),
        "non_maximum_weighted": dict(iou_thr=thr, skip_box_thr=skip),
        "nms": dict(iou_thr=thr),
        "soft_nms": dict(iou_thr=thr, method=1 + seed % 2, sigma=0.5, thresh=0.001),
    }
    for name, options in calls.items():
        results = []
        for module in (reference, fpp.ensemble_boxes):
            copies = [[v.copy() for v in values] for values in lists]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results.append(outcome(lambda: getattr(module, name)(*copies, weights=weights, **options)))  # noqa: B023
        assert_same(*results)


def yolo_output(rng, classes, rotated=False):
    anchors, extra = int(rng.choice([20, 300])), int(rotated)
    out = np.zeros((int(rng.integers(1, 3)), 4 + classes + extra, anchors), np.float32)
    batch, centers = len(out), rng.uniform(50, 590, (8, 2))
    out[:, :2] = (centers[rng.integers(0, 8, (batch, anchors))] + rng.normal(0, 6, (batch, anchors, 2))).transpose(0, 2, 1)
    out[:, 2:4] = rng.uniform(10, 120, (batch, 2, anchors))
    # distinct scores: the order of tied rows of the reference is not stable
    scores = (rng.permutation(batch * classes * anchors) + 1) / (batch * classes * anchors + 1)
    out[:, 4 : 4 + classes] = (scores.reshape(batch, classes, anchors) ** 3).astype(np.float32)
    if rotated:
        out[:, -1] = rng.uniform(-0.7, 2.3, (batch, anchors))
    return out


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_yolo(seed, rotated):
    torch = pytest.importorskip("torch")
    nms = pytest.importorskip("ultralytics.utils.nms").non_max_suppression
    rng = np.random.default_rng(seed)
    classes = int(rng.choice([1, 3, 20]))
    out = yolo_output(rng, classes, rotated)
    conf, iou, agnostic, multi = float(rng.choice([0.01, 0.25])), float(rng.choice([0.3, 0.7])), bool(seed % 2), seed % 3 == 0
    max_det = int(rng.choice([5, 300]))
    want = nms(torch.from_numpy(out.copy()), nc=classes, conf_thres=conf, iou_thres=iou, agnostic=agnostic,
               multi_label=multi, max_det=max_det, max_time_img=9, rotated=rotated)
    got = fpp.decode_yolo(out, num_classes=classes, score_threshold=conf, iou_threshold=iou, class_agnostic=agnostic,
                          multi_label=multi, max_det=max_det, rotated=rotated)
    assert len(got) == len(want)
    for w, g in zip(want, got, strict=True):
        w = w.numpy()
        np.testing.assert_array_equal(g.scores, w[:, 4])
        np.testing.assert_array_equal(g.class_ids, w[:, 5].astype(np.int64))
        if not rotated:
            np.testing.assert_array_equal(g.boxes, w[:, :4])


@pytest.mark.parametrize("seed", range(60))
def test_key_points(seed):
    sv = pytest.importorskip("supervision")
    rng = np.random.default_rng(seed)
    n = int(rng.choice([1, 4, 30]))
    xy = (rng.uniform(20, 200, (4, 1, 2))[rng.integers(0, 4, n)] + rng.normal(0, 12, (n, 5, 2))).astype(np.float32)
    xy[rng.random((n, 5)) < 0.1] = 0
    fields = dict(xy=xy, class_id=rng.integers(0, 3, n), data={"name": np.array([f"p{i}" for i in range(n)])})
    conf = ((rng.permutation(n) + 1) / (n + 1)).astype(rng.choice([np.float32, np.float64]))
    fields.update(dict(detection_confidence=conf, keypoint_confidence=rng.random((n, 5)).astype(np.float32))
                  if versions.sv_033() else dict(detection_confidence=conf))
    points = sv.KeyPoints(**fields)
    options = dict(threshold=float(rng.choice([0, 0.3, 0.5, 1])), class_agnostic=seed % 2 == 0)
    metric = [sv.OverlapMetric.IOU, sv.OverlapMetric.IOS][seed % 3 == 0]
    want = points.with_nms(**options, overlap_metric=metric)
    got = fpp.supervision.key_points_with_nms(points, **options, overlap_metric=metric)
    assert_same([want.xy, want.detection_confidence, want.class_id, want.data["name"]],
                [got.xy, got.detection_confidence, got.class_id, got.data["name"]])


@pytest.mark.parametrize("seed", range(200))
def test_tile_grid(seed):
    slicing = pytest.importorskip("sahi.slicing")
    rng = np.random.default_rng(seed)
    (h, w), (sh, sw) = rng.integers(1, 3000, 2).tolist(), rng.integers(40, 1200, 2).tolist()
    ratio = [float(v) for v in rng.choice([0, 0.1, 0.2, 0.33, 0.5], 2)]
    want = slicing.get_slice_bboxes(image_height=h, image_width=w, slice_height=sh, slice_width=sw,
                                    overlap_height_ratio=ratio[0], overlap_width_ratio=ratio[1])
    got = fpp.tile_grid((h, w), (sh, sw), order="hw", overlap_ratio=tuple(ratio))
    np.testing.assert_array_equal(got.xyxy, np.array(want))
