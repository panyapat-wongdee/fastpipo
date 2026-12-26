"""Every public function returns the same bits at every thread count (v0.21).

Each case in ``CASES`` builds an input large enough to cross the minimum-work threshold of every parallel section
it reaches, runs it with ``set_num_threads(1)``, ``2``, ``7``, ``64`` and the default, and compares every array of
the result byte for byte with the 1-thread run (``assert_same``: dtype, shape and the raw bytes, so ``-0.0`` and NaN
payloads count). The kernel tasks of v0.21 add their cases here before they add a parallel section.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _core

THREADS = (2, 7, 64, None)  # None: the default
CASES: list[tuple[str, Callable[[], Any]]] = []


def case(name: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    def register(fn: Callable[[], Any]) -> Callable[[], Any]:
        CASES.append((name, fn))
        return fn

    return register


def assert_same(a: Any, b: Any, path: str = "result") -> None:
    """``a`` and ``b`` hold the same arrays, bit for bit, at every level."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), path
        assert a.dtype == b.dtype, f"{path}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{path}: shape {a.shape} != {b.shape}"
        assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes(), f"{path}: values differ"
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            assert_same(a[k], b[k], f"{path}[{k!r}]")
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), path
        for f in dataclasses.fields(a):
            assert_same(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    elif hasattr(a, "__dict__") and not callable(a):
        assert type(a) is type(b), path
        assert_same(vars(a), vars(b), path)
    elif isinstance(a, float) and isinstance(b, float):
        assert np.float64(a).tobytes() == np.float64(b).tobytes(), f"{path}: {a!r} != {b!r}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def _at(threads: int | None, fn: Callable[[], Any]) -> Any:
    if threads is None:
        _core.reset_num_threads()
    else:
        fpp.set_num_threads(threads)
    try:
        return fn()
    finally:
        _core.reset_num_threads()


# ---- inputs ----


def _clustered(n: int, seed: int = 0, extent: float = 4000.0, dtype: type = np.float32):
    """Boxes in clusters of about eight overlapping copies, the shape of tiled detections near seams."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, extent, size=(max(1, n // 8), 2))
    pick = rng.integers(0, len(centres), size=n)
    xy = centres[pick] + rng.normal(0, 4, size=(n, 2))
    wh = rng.uniform(12, 60, size=(n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1).astype(dtype)
    scores = rng.uniform(0.05, 1.0, size=n).astype(dtype)
    classes = rng.integers(0, 5, size=n).astype(np.int64)
    return boxes, scores, classes


def _corners(boxes: np.ndarray, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    t = rng.uniform(0, np.pi / 2, size=len(boxes))
    c, s = np.cos(t), np.sin(t)
    dx = np.stack([-w, w, w, -w], axis=1) / 2
    dy = np.stack([-h, -h, h, h], axis=1) / 2
    x = cx[:, None] + dx * c[:, None] - dy * s[:, None]
    y = cy[:, None] + dx * s[:, None] + dy * c[:, None]
    return np.stack([x, y], axis=2).astype(boxes.dtype)


def _masks(n: int, size: int = 160, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    centres = rng.uniform(20, size - 20, size=(n, 2))
    radii = rng.uniform(8, 30, size=n)
    masks = ((xx[None] - centres[:, 0, None, None]) ** 2 + (yy[None] - centres[:, 1, None, None]) ** 2
             <= radii[:, None, None] ** 2)
    boxes = np.stack([centres[:, 0] - radii, centres[:, 1] - radii, centres[:, 0] + radii,
                      centres[:, 1] + radii], axis=1).astype(np.float32)
    return masks, boxes


def _meta(original: tuple[int, int], size: int = 640) -> fpp.ImageMeta:
    pytest.importorskip("cv2")  # the letterbox resize; the wheel tests run without OpenCV
    pre = fpp.Preprocessor(resize=fpp.Letterbox(size), normalize="unit", input_order="rgb", output_order="rgb")
    _, meta = pre(np.zeros((*original, 3), np.uint8))
    return meta if isinstance(meta, fpp.ImageMeta) else meta[0]


# ---- merging, suppression, fusion ----

for _n in (20000,):
    for _sem in ("sahi", "supervision"):
        for _agn in (False, True):
            def _greedy(n=_n, sem=_sem, agn=_agn):
                b, s, c = _clustered(n)
                return fpp.greedy_nmm(b, s, c, threshold=0.3, semantics=sem, class_agnostic=agn)

            def _nmm(n=_n, sem=_sem, agn=_agn):
                b, s, c = _clustered(n)
                return fpp.nmm(b, s, c, threshold=0.3, semantics=sem, class_agnostic=agn)

            def _nms(n=_n, sem=_sem, agn=_agn):
                b, s, c = _clustered(n)
                return fpp.nms(b, s, c, threshold=0.3, semantics=sem, class_agnostic=agn)

            case(f"greedy_nmm-hbb-{_sem}-agnostic{_agn}")(_greedy)
            if _sem == "sahi":
                case(f"nmm-hbb-{_sem}-agnostic{_agn}")(_nmm)
            case(f"nms-hbb-{_sem}-agnostic{_agn}")(_nms)


for _method in ("greedy_nmm", "nmm", "nms"):
    def _one_bucket(method=_method):
        # One bucket above the in-bucket threshold of the driver (parallel rank sort and rows).
        b, s, _ = _clustered(40000, seed=2, extent=8000)
        return getattr(fpp, method)(b, s, threshold=0.3)

    case(f"{_method}-hbb-one-bucket-40000")(_one_bucket)


@case("greedy_nmm-hbb-float64-ios")
def _greedy_f64():
    b, s, c = _clustered(20000, dtype=np.float64)
    return fpp.greedy_nmm(b, s, c, threshold=0.4, metric="ios")


@case("nmm-hbb-sahi_0_14_1")
def _nmm_recheck():
    b, s, c = _clustered(20000)
    return fpp.nmm(b, s, c, threshold=0.3, semantics="sahi_0_14_1")


@case("greedy_nmm-hbb-sahi_0_15")
def _greedy_recheck():
    b, s, c = _clustered(20000)
    return fpp.greedy_nmm(b, s, c, threshold=0.3, semantics="sahi_0_15")


@case("nms-torchvision")
def _nms_tv():
    b, s, c = _clustered(20000)
    return fpp.nms(b, s, c, threshold=0.5, semantics="torchvision", max_det=3000)


@case("greedy_nmm-obb-weight_boxes")
def _greedy_weight():
    b, s, c = _clustered(8000)
    q = _corners(b)
    return fpp.greedy_nmm(q, s, c, threshold=0.3, weight_boxes=b + 1)


@case("nms-obb")
def _nms_obb():
    b, s, c = _clustered(8000)
    return fpp.nms(_corners(b), s, c, threshold=0.3)


@case("greedy_nmm-obb")
def _greedy_obb():
    b, s, c = _clustered(8000)
    return fpp.greedy_nmm(_corners(b), s, c, threshold=0.3)


@case("soft_nms-hbb")
def _soft():
    b, s, c = _clustered(6000)
    return fpp.soft_nms(b, s, c, sigma=0.5, score_threshold=0.01)


@case("soft_nms-obb")
def _soft_obb():
    b, s, c = _clustered(3000)
    return fpp.soft_nms(_corners(b), s, c, sigma=0.5, score_threshold=0.01)


@case("soft_nms-hbb-supervision_0_32")
def _soft_old():
    b, s, c = _clustered(6000)
    return fpp.soft_nms(b, s, c, sigma=0.5, semantics="supervision_0_32")


for _decay in ("linear", "gaussian"):
    def _soft_eb(decay=_decay):
        b, s, c = _clustered(6000)
        kwargs: dict[str, Any] = {"threshold": 0.3} if decay == "linear" else {}
        return fpp.soft_nms(b / 4000, s, c, decay=decay, sigma=0.5, score_threshold=0.01,
                            semantics="ensemble_boxes", **kwargs)

    case(f"soft_nms-ensemble_boxes-{_decay}")(_soft_eb)


for _sem in ("supervision", "ensemble_boxes"):
    def _wbf(sem=_sem):
        b, s, c = _clustered(20000)
        if sem == "ensemble_boxes":
            b = b / 4100
        return fpp.weighted_boxes_fusion(b, s, c, threshold=0.4, semantics=sem)

    case(f"wbf-{_sem}")(_wbf)


@case("wbf-ensemble_boxes-models")
def _wbf_models():
    b, s, c = _clustered(20000)
    models = np.arange(20000) % 3
    return fpp.weighted_boxes_fusion(b / 4100, s, c, threshold=0.4, semantics="ensemble_boxes",
                                     model_ids=models, model_weights=[1.0, 2.0, 0.5], conf_type="box_and_model_avg")


@case("wbf-seed-clustering")
def _wbf_seed():
    b, s, c = _clustered(20000)
    return fpp.weighted_boxes_fusion(b / 4100, s, c, threshold=0.4, semantics="ensemble_boxes", clustering="seed")


# the kernels of `fastpipo.supervision.with_fusion`, without supervision
@case("sv_wbf-options")
def _sv_wbf_options():
    b, s, c = _clustered(20000)
    models = np.arange(20000) % 3
    return _core.sv_wbf(b.astype(np.float64), s.astype(np.float64), c.astype(np.int64), 0, 0.4, sources=models,
                        factors=np.array([1.0, 0.7, 0.4])[models], can_seed=s > 0.2, uniform=True)


@case("sv_wbf_oriented")
def _sv_wbf_oriented():
    b, s, c = _clustered(8000)
    corners = _corners(b).astype(np.float64).reshape(-1, 8)
    angle = np.arctan2(corners[:, 3] - corners[:, 1], corners[:, 2] - corners[:, 0])
    return _core.sv_wbf_oriented(corners, np.stack([np.cos(angle), np.sin(angle)], 1), False, s.astype(np.float64),
                                 c.astype(np.int64), 0, 0.4)


@case("sv_wbf_masks")
def _sv_wbf_masks():
    masks, boxes = _masks(600)
    crops = fpp.CropMasks.from_dense(masks)
    s = np.random.default_rng(2).random(len(masks))
    return _core.sv_wbf_masks(crops.data.view(np.uint8), crops.indptr, crops.offsets, crops.shapes, *crops.image_shape,
                              boxes.astype(np.float64), s, np.arange(len(masks), dtype=np.int64) % 4, 0, 0.3)


@case("non_maximum_weighted")
def _nmw():
    b, s, c = _clustered(8000)
    return fpp.non_maximum_weighted(b / 4100, s, c, threshold=0.4)


@case("wbf-1d")
def _wbf_1d():
    rng = np.random.default_rng(3)
    start = rng.uniform(0, 1, 20000)
    seg = np.stack([start, np.minimum(1, start + rng.uniform(0.001, 0.05, 20000))], axis=1)
    return fpp.weighted_boxes_fusion(seg, rng.uniform(0.1, 1, 20000), rng.integers(0, 3, 20000), threshold=0.5)


@case("wbf-3d")
def _wbf_3d():
    rng = np.random.default_rng(4)
    lo = rng.uniform(0, 0.9, (20000, 3))
    box = np.stack([lo, np.minimum(1, lo + rng.uniform(0.01, 0.08, (20000, 3)))], axis=1)
    return fpp.weighted_boxes_fusion(box, rng.uniform(0.1, 1, 20000), rng.integers(0, 3, 20000), threshold=0.3)


@case("box_iou-hbb")
def _box_iou():
    b, _, _ = _clustered(3000)
    return fpp.box_iou(b, b[::2])


@case("box_iou-obb")
def _box_iou_obb():
    b, _, _ = _clustered(600)
    q = _corners(b)
    return fpp.box_iou(q, q[::2], metric="ios")


# ---- tiles ----


def _tiled(n_per_tile: int, layout: str):
    if layout == "sahi":
        tiles = fpp.tile_grid((2000, 3000), 640, overlap_ratio=0.2, semantics=layout)
    else:
        tiles = fpp.tile_grid((2000, 3000), 640, overlap_px=128, semantics=layout)
    count = len(tiles.xyxy)
    boxes, scores, classes = _clustered(n_per_tile * count, seed=6, extent=600)
    return boxes, scores, classes, np.full(count, n_per_tile), tiles


for _method in ("greedy_nmm", "nmm", "nms", "soft_nms", "wbf"):
    def _merge_tiles(method=_method):
        layout = "supervision" if method in ("wbf", "soft_nms") else "sahi"
        b, s, c, counts, tiles = _tiled(600 if method == "soft_nms" else 2500, layout)
        kwargs: dict[str, Any] = {"sigma": 0.5} if method == "soft_nms" else {"threshold": 0.3}
        return fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles, method=method, **kwargs)

    case(f"merge_tiles-{_method}")(_merge_tiles)


@case("merge_tiles-ultralytics")
def _merge_tiles_ultra():
    tiles = fpp.tile_grid((2000, 3000), 640, semantics="ultralytics")
    count = len(tiles.xyxy)
    b, s, c = _clustered(1500 * count, seed=7, extent=600)
    return fpp.merge_tiles(b, s, c, tile_counts=np.full(count, 1500), tiles=tiles, semantics="ultralytics")


@case("merge_tile_maps-blend")
def _maps_blend():
    tiles = fpp.tile_grid((1200, 1800), 640, semantics="ultralytics")
    rng = np.random.default_rng(8)
    maps = [rng.random((y2 - y1, x2 - x1)).astype(np.float32) for x1, y1, x2, y2 in tiles.xyxy]
    return fpp.merge_tile_maps(maps, tiles, mode="blend")


# ---- masks ----


@case("mask_iou")
def _mask_iou():
    masks, _ = _masks(300)
    return fpp.mask_iou(masks, masks[::3])


for _op in ("nms", "greedy_nmm", "soft_nms"):
    def _mask_merge(op=_op):
        masks, boxes = _masks(300)
        scores = np.random.default_rng(9).uniform(0.1, 1, 300).astype(np.float32)
        f = getattr(fpp, op)
        kwargs: dict[str, Any] = {"masks": masks}
        if op != "soft_nms":
            kwargs["threshold"] = 0.3
        return f(boxes, scores, **kwargs)

    case(f"{_op}-masks")(_mask_merge)


for _mode in ("bilinear", "nearest", "nearest_cv2"):
    for _out in ("dense", "crop"):
        def _resize(mode=_mode, out=_out):
            meta = _meta((720, 1280))
            rng = np.random.default_rng(10)
            low = rng.normal(0, 1, (64, 160, 160)).astype(np.float32)
            return fpp.resize_masks(low, meta, threshold=0.0, mode=mode, output=out)

        case(f"resize_masks-{_mode}-{_out}")(_resize)


@case("semantic_masks")
def _semantic():
    meta = _meta((720, 1280))
    logits = np.random.default_rng(11).normal(0, 1, (8, 160, 160)).astype(np.float32)
    return fpp.semantic_masks(logits, meta)


@case("masks_from_prototypes")
def _protos():
    meta = _meta((720, 1280))
    rng = np.random.default_rng(12)
    protos = rng.normal(0, 1, (32, 160, 160)).astype(np.float32)
    coef = rng.normal(0, 1, (256, 32)).astype(np.float32)
    xy = rng.uniform(0, 600, (256, 2))
    boxes = np.concatenate([xy, xy + rng.uniform(10, 200, (256, 2))], axis=1).astype(np.float32)
    return [fpp.masks_from_prototypes(protos, coef, boxes, meta, output=o) for o in ("dense", "crop")]


@case("paste_masks")
def _paste():
    rng = np.random.default_rng(13)
    masks = rng.random((256, 28, 28)).astype(np.float32)
    xy = rng.uniform(0, 900, (256, 2))
    boxes = np.concatenate([xy, xy + rng.uniform(10, 300, (256, 2))], axis=1).astype(np.float32)
    return [fpp.paste_masks(masks, boxes, (720, 1280), threshold=0.5, output=o) for o in ("dense", "crop")]


@case("classify")
def _classify():
    logits = np.random.default_rng(14).normal(0, 2, (512, 1000)).astype(np.float32)
    return [fpp.classify(logits, activation=a, top_k=5) for a in ("softmax", "sigmoid")]


# ---- decoding ----


def _yolo(batch: int = 8, anchors: int = 8400, classes: int = 80, extra: int = 0, seed: int = 15):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 640, (batch, 2, anchors))
    wh = rng.uniform(4, 120, (batch, 2, anchors))
    scores = rng.uniform(0, 1, (batch, classes, anchors)) ** 6
    parts = [xy, wh, scores]
    if extra:
        parts.append(rng.uniform(0, 640, (batch, extra, anchors)))
    return np.concatenate(parts, axis=1).astype(np.float32)


@case("decode_yolo")
def _decode_yolo():
    return fpp.decode_yolo(_yolo(), score_threshold=0.1)


@case("decode_yolo-multi_label-agnostic")
def _decode_yolo_multi():
    return fpp.decode_yolo(_yolo(), score_threshold=0.2, multi_label=True, class_agnostic=True)


@case("decode_yolo-pose")
def _decode_yolo_pose():
    return fpp.decode_yolo(_yolo(classes=1, extra=51), score_threshold=0.1, keypoint_shape=(17, 3))


@case("decode_yolo-obb")
def _decode_yolo_obb():
    pred = _yolo(classes=15, extra=1)
    pred[:, -1] = np.random.default_rng(16).uniform(-0.7, 0.7, pred[:, -1].shape)
    return fpp.decode_yolo(pred, score_threshold=0.1, rotated=True)


@case("decode_end2end")
def _decode_e2e():
    rng = np.random.default_rng(17)
    xy = rng.uniform(0, 600, (16, 300, 2))
    pred = np.concatenate([xy, xy + 30, rng.uniform(0, 1, (16, 300, 1)), rng.integers(0, 80, (16, 300, 1))],
                          axis=2).astype(np.float32)
    return fpp.decode_end2end(pred, score_threshold=0.2)


@case("decode_detr")
def _decode_detr():
    rng = np.random.default_rng(18)
    logits = rng.normal(0, 2, (16, 300, 92)).astype(np.float32)
    boxes = rng.uniform(0.1, 0.9, (16, 300, 4)).astype(np.float32)
    return fpp.decode_detr(logits, boxes, score_threshold=0.3, target_sizes=[(480, 640)] * 16)


@case("decode_detr_topk")
def _decode_detr_topk():
    rng = np.random.default_rng(19)
    logits = rng.normal(-2, 2, (16, 300, 80)).astype(np.float32)
    boxes = rng.uniform(0.1, 0.9, (16, 300, 4)).astype(np.float32)
    return fpp.decode_detr_topk(logits, boxes, score_threshold=0.3, top_k=100, target_sizes=[(480, 640)] * 16)


def _anchors(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 600, (n, 2))
    return np.concatenate([xy, xy + rng.uniform(8, 120, (n, 2))], axis=1).astype(np.float32)


@case("decode_retinanet")
def _decode_retina():
    rng = np.random.default_rng(20)
    n = 20000
    logits = rng.normal(-4, 2, (4, n, 91)).astype(np.float32)
    reg = rng.normal(0, 0.2, (4, n, 4)).astype(np.float32)
    return fpp.decode_retinanet(logits, reg, _anchors(n, 21), [15000, 5000], [(640, 640)] * 4)


@case("decode_fcos")
def _decode_fcos():
    rng = np.random.default_rng(22)
    n = 20000
    logits = rng.normal(-4, 2, (4, n, 91)).astype(np.float32)
    reg = rng.uniform(0, 2, (4, n, 4)).astype(np.float32)
    ctr = rng.normal(0, 1, (4, n, 1)).astype(np.float32)
    return fpp.decode_fcos(logits, reg, ctr, _anchors(n, 23), [15000, 5000], [(640, 640)] * 4)


@case("decode_ssd")
def _decode_ssd():
    rng = np.random.default_rng(24)
    n = 8732
    logits = rng.normal(0, 2, (4, n, 91)).astype(np.float32)
    reg = rng.normal(0, 0.2, (4, n, 4)).astype(np.float32)
    return fpp.decode_ssd(logits, reg, _anchors(n, 25), [(300, 300)] * 4)


@case("decode_faster_rcnn")
def _decode_frcnn():
    rng = np.random.default_rng(26)
    proposals = [_anchors(1000, 27 + i) for i in range(4)]
    logits = rng.normal(0, 2, (4000, 91)).astype(np.float32)
    reg = rng.normal(0, 0.2, (4000, 91 * 4)).astype(np.float32)
    return fpp.decode_faster_rcnn(logits, reg, proposals, [(640, 640)] * 4)


@case("decode_keypoint_rcnn")
def _decode_kprcnn():
    rng = np.random.default_rng(31)
    dets = []
    for i in range(4):
        boxes = _anchors(64, 32 + i)
        dets.append(fpp.DetectionResult(boxes=boxes, scores=np.linspace(0.9, 0.5, 64).astype(np.float32),
                                        class_ids=np.ones(64, np.int64), index=np.arange(64, dtype=np.int64)))
    maps = rng.normal(0, 1, (256, 17, 56, 56)).astype(np.float32)
    return fpp.decode_keypoint_rcnn(maps, dets, [(640, 640)] * 4)


@case("decode_rtmo")
def _decode_rtmo():
    rng = np.random.default_rng(36)
    b, n, k = 4, 2000, 17
    xy = rng.uniform(0, 600, (b, n, 2))
    det = np.concatenate([xy, xy + rng.uniform(20, 120, (b, n, 2)), rng.uniform(0, 1, (b, n, 1))],
                         axis=2).astype(np.float32)
    pose = np.concatenate([rng.uniform(0, 600, (b, n, k, 2)), rng.uniform(0, 1, (b, n, k, 1))],
                          axis=3).astype(np.float32)
    return fpp.decode_rtmo(det, pose, threshold=0.45, score_threshold=0.3)


# ---- keypoints and pose ----


def _keypoints(n: int, k: int = 17, seed: int = 37):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, 1500, (max(1, n // 6), 2))
    pick = rng.integers(0, len(centres), n)
    xy = centres[pick, None, :] + rng.normal(0, 25, (n, k, 2))
    vis = rng.uniform(0, 1, (n, k, 1))
    return np.concatenate([xy, vis], axis=2).astype(np.float32), rng.uniform(0.1, 1, n).astype(np.float32)


@case("oks_nms")
def _oks():
    kp, s = _keypoints(4000)
    return fpp.oks_nms(kp, s, threshold=0.5)


@case("soft_oks_nms")
def _soft_oks():
    kp, s = _keypoints(1500)
    return fpp.soft_oks_nms(kp, s, max_det=None)


@case("greedy_nmm-keypoints-oks")
def _greedy_kp():
    kp, s = _keypoints(4000)
    lo = kp[..., :2].min(axis=1)
    hi = kp[..., :2].max(axis=1) + 1
    boxes = np.concatenate([lo, hi], axis=1)
    return fpp.greedy_nmm(boxes, s, threshold=0.5, keypoints=kp)


def _top_down_meta(rule: str, n: int = 256):
    boxes = _anchors(n, 38)
    return fpp.TopDownMeta.from_boxes(boxes, input_size=(256, 192), rule=rule)


@case("decode_simcc")
def _simcc():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(39)
    meta = _top_down_meta("rtmlib")
    x = rng.random((256, 17, 384)).astype(np.float32)
    y = rng.random((256, 17, 512)).astype(np.float32)
    return fpp.decode_simcc(x, y, meta)


for _rule in ("rtmlib", "transformers"):
    def _vitpose(rule=_rule):
        if rule == "rtmlib":
            pytest.importorskip("cv2")
        rng = np.random.default_rng(40)
        maps = rng.random((128, 17, 64, 48)).astype(np.float32)
        return fpp.decode_vitpose(maps, _top_down_meta(rule, 128))

    case(f"decode_vitpose-{_rule}")(_vitpose)


@case("top_down_crop")
def _crop():
    pytest.importorskip("cv2")
    image = np.random.default_rng(41).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    return fpp.top_down_crop(image, _anchors(64, 42), input_size=(256, 192), rule="rtmlib")


# ---- preprocessing ----


for _workers in (1, 4):
    for _dtype in ("float32", "float16", "uint8"):
        def _pre(workers=_workers, dtype=_dtype):
            if dtype != "uint8":
                pytest.importorskip("cv2")  # the letterbox resize
            rng = np.random.default_rng(43)
            images = [rng.integers(0, 255, (480 + 16 * i, 640, 3), dtype=np.uint8) for i in range(16)]
            resize = fpp.Letterbox(640) if dtype != "uint8" else fpp.NoResize()
            if dtype == "uint8":
                images = [im[:480] for im in images]
            pre = fpp.Preprocessor(resize=resize, normalize="imagenet" if dtype != "uint8" else "none",
                                   input_order="bgr", output_order="rgb", dtype=dtype, workers=workers)
            return pre(images)

        case(f"Preprocessor-workers{_workers}-{_dtype}")(_pre)


# ---- cases above the 12,000-box thresholds of the soft-NMS, fusion and OBB paths (v0.21 review) ----


@case("soft_nms-hbb-14000")
def _soft_large():
    b, s, c = _clustered(14000, extent=12000)
    return fpp.soft_nms(b, s, c, sigma=0.5, score_threshold=0.01)


@case("soft_nms-ensemble_boxes-14000")
def _soft_eb_large():
    b, s, c = _clustered(14000, extent=12000)
    return fpp.soft_nms(b / 12100, s, c, sigma=0.5, score_threshold=0.01, semantics="ensemble_boxes")


@case("non_maximum_weighted-14000")
def _nmw_large():
    b, s, c = _clustered(14000, extent=12000)
    return fpp.non_maximum_weighted(b / 12100, s, c, threshold=0.4)


@case("nms-obb-14000")
def _nms_obb_large():
    b, s, c = _clustered(14000, extent=12000)
    return fpp.nms(_corners(b), s, c, threshold=0.3)


@case("greedy_nmm-obb-20000-agnostic")
def _greedy_obb_large():
    b, s, c = _clustered(20000, extent=12000)
    return fpp.greedy_nmm(_corners(b), s, c, threshold=0.3, class_agnostic=True)


@case("soft_nms-obb-14000")
def _soft_obb_large():
    b, s, c = _clustered(14000, extent=12000)
    return fpp.soft_nms(_corners(b), s, c, sigma=0.5, score_threshold=0.01)


# ---- the test ----


@pytest.mark.parametrize(("name", "fn"), CASES, ids=[name for name, _ in CASES])
def test_every_thread_count_returns_the_bits_of_one_thread(name, fn):
    expected = _at(1, fn)
    for threads in THREADS:
        assert_same(_at(threads, fn), expected, f"{name} at {threads or 'default'} threads")


# ---- exceptions ----


@pytest.mark.parametrize("threads", (1, 2, 7, None))
def test_nan_in_the_last_box_raises_the_same_error_at_every_thread_count(threads):
    b, s, c = _clustered(20000)
    b[-1, 2] = np.nan
    messages = []
    for fn in (fpp.greedy_nmm, fpp.nms, fpp.soft_nms, fpp.weighted_boxes_fusion):
        with pytest.raises(ValueError) as err:
            _at(threads, lambda f=fn: f(b, s, c))
        messages.append(str(err.value))
    with pytest.raises(ValueError) as one:
        fpp.greedy_nmm(b, s, c)
    assert messages[0] == str(one.value)


@pytest.mark.parametrize("threads", (1, 7))
def test_a_raising_call_leaves_out_untouched(threads):
    b, _, _ = _clustered(3000)
    bad = b.copy()
    bad[-1, 0] = np.inf
    out = np.full((3000, 3000), 7.0, np.float32)
    with pytest.raises(ValueError):
        _at(threads, lambda: fpp.box_iou(b, bad, out=out))
    assert np.all(out == 7.0)

