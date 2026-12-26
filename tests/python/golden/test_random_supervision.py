"""Random ``sv.Detections`` through the supervision adapter: every field of the result, not only the boxes.

The other goldens vary boxes, thresholds and dtypes; these also vary what travels with a row: the dtype and size of the
class ids, tracker ids, ``data`` columns of every kind (strings, objects, lists, 2-D arrays, corners), ``metadata`` and
masks. The seeds are fixed. Confidences are distinct, because supervision's order of tied rows is unstable
(``docs/semantics.md``). An error of supervision must be the adapter's error, with the same text.
"""

import copy
import warnings

import numpy as np
import pytest

pytest.importorskip("supervision")

import supervision as sv  # noqa: E402

import fastpipo.supervision as fsv  # noqa: E402
from supervision import CompactMask, OverlapMetric  # noqa: E402

import versions  # noqa: E402

SEEDS = range(60)
SIDE = 96


def _boxes(rng, n):
    """Clusters of boxes, so that groups of several rows form; some rows have no area."""
    centres = rng.uniform(20, SIDE - 20, (max(1, n // 5), 2))
    xy = centres[rng.integers(0, len(centres), n)] + rng.normal(0, 3, (n, 2))
    wh = rng.uniform(6, 24, (n, 2))
    if rng.random() < 0.2:
        wh[rng.random(n) < 0.1] = 0
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1).clip(0, SIDE)
    return boxes.round() if rng.random() < 0.3 else boxes


def _corners(rng, boxes, dtype):
    centre, half = (boxes[:, :2] + boxes[:, 2:]) / 2, (boxes[:, 2:] - boxes[:, :2]) / 2
    angle = rng.uniform(-0.6, 0.6, len(boxes))
    unit = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)[None] * half[:, None]
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    turned = np.stack([unit[..., 0] * c - unit[..., 1] * s, unit[..., 0] * s + unit[..., 1] * c], -1)
    return (turned + centre[:, None]).astype(dtype)


def _masks(rng, boxes):
    masks = np.zeros((len(boxes), SIDE, SIDE), bool)
    for mask, (x1, y1, x2, y2) in zip(masks, boxes.round().astype(int)):
        mask[y1:y2, x1:x2] = rng.random((y2 - y1, x2 - x1)) < rng.choice([0.6, 1.0])
    return masks


def _class_ids(rng, n):
    kind = rng.integers(0, 5)
    if kind == 0:
        return rng.integers(0, 3, n).astype(rng.choice([np.int8, np.uint8, np.int32, np.int64]))
    if kind == 1:
        return rng.choice([-7, -1, 0, 2], n)
    if kind == 2:
        return rng.choice([2**24, 2**24 + 1, 2**31 + 5], n).astype(np.int64)  # float32 cannot tell the first two apart
    if kind == 3:
        return np.zeros(n, np.int64)
    return rng.integers(0, 80, n)


def _data(rng, n):
    columns = {
        "class_name": lambda: np.array([rng.choice(["car", "van", "a longer name"]) for _ in range(n)], dtype=str),
        "note": lambda: np.array([{"row": i} if i % 2 else None for i in range(n)], dtype=object),
        "area_id": lambda: rng.permutation(n),
        "flags": lambda: rng.random((n, 3)) < 0.5,
        "embedding": lambda: rng.normal(size=(n, 4)).astype(np.float16),
        "listed": lambda: [f"row {i}" for i in range(n)],
        "when": lambda: np.arange(n).astype("datetime64[s]"),
    }
    return {name: columns[name]() for name in rng.permutation(list(columns)).tolist()[: rng.integers(0, len(columns) + 1)]}


def make(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.choice([1, 2, 7, 25, 60]))
    dtype = rng.choice([np.float32, np.float64])
    boxes = _boxes(rng, n)
    kw = {"xyxy": boxes.astype(dtype)}
    kw["confidence"] = ((rng.permutation(n) + 1) / (n + 1)).astype(dtype if rng.random() < 0.8 else np.float64)
    if rng.random() < 0.9:
        kw["class_id"] = _class_ids(rng, n)
    if rng.random() < 0.5:
        kw["tracker_id"] = rng.permutation(n) + 100
    kw["data"] = _data(rng, n)
    kind = rng.choice(["box", "box", "oriented", "dense", "compact"])
    if kind == "oriented":
        corners = _corners(rng, boxes, dtype)
        kw["data"]["xyxyxyxy"] = corners
        kw["xyxy"] = np.concatenate([corners.min(1), corners.max(1)], 1)
        if rng.random() < 0.4:  # the oriented boxes of Inference have a merge rule of their own in supervision 0.33
            kw["data"]["native_obb"] = np.full(n, True) if rng.random() < 0.7 else rng.random(n) < 0.5
            kw["data"]["heading"] = np.full(n, bool(rng.random() < 0.5))
    elif kind != "box":
        masks = _masks(rng, boxes)
        kw["mask"] = CompactMask.from_dense(masks, kw["xyxy"], (SIDE, SIDE)) if kind == "compact" else masks
    if rng.random() < 0.5:
        kw["metadata"] = {"source": "camera 1", "size": np.array([SIDE, SIDE]), "tags": ["a", "b"]}
    options = {"class_agnostic": bool(rng.random() < 0.4) or "class_id" not in kw and rng.random() < 0.8,
               "overlap_metric": OverlapMetric.from_value(str(rng.choice(["IOU", "IOS"])))}
    if versions.sv_033() and rng.random() < 0.3:
        options["overlap_on"] = str(rng.choice(["box", "mask"]))
    return sv.Detections(**kw), options, float(rng.choice([0.0, 0.1, 0.3, 0.5, 0.75, 1.0]))


def _same_value(a, b, where):
    assert type(a) is type(b), (where, type(a), type(b))
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, (where, a.dtype, b.dtype, a.shape, b.shape)
        assert np.array_equal(a, b), where
    elif isinstance(a, CompactMask):
        assert a.image_shape == b.image_shape and len(a) == len(b)
        assert np.array_equal(a.offsets, b.offsets) and np.array_equal(a._crop_shapes, b._crop_shapes)
        assert all(np.array_equal(x, y) for x, y in zip(a._rles, b._rles)), where
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where  # not their order: supervision merges the names through a set
        for key in a:
            _same_value(a[key], b[key], f"{where}[{key!r}]")
    else:
        assert a == b, where


def assert_same(want, got):
    for name in ("xyxy", "confidence", "class_id", "tracker_id", "mask", "data", "metadata"):
        _same_value(getattr(want, name), getattr(got, name), name)


def _outcome(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return call()
        except Exception as e:  # noqa: BLE001 - compared with the reference's below
            return e


def compare(detections, want_call, got_call):
    before = copy.deepcopy(detections)
    want, got = _outcome(want_call), _outcome(got_call)
    if isinstance(want, Exception) or isinstance(got, Exception):
        assert type(want) is type(got) and str(want) == str(got), (want, got)
        return None
    assert_same(want, got)
    assert_same(before, detections)  # the input is not changed
    return got


@pytest.mark.parametrize("method", ["with_nms", "with_nmm", "with_soft_nms"])
@pytest.mark.parametrize("seed", SEEDS)
def test_methods_match_supervision(seed, method):
    detections, options, threshold = make(seed)
    if method == "with_soft_nms":
        if not versions.sv_033():
            options.pop("overlap_metric")
        options |= {"sigma": max(threshold, 0.05), "score_threshold": None if seed % 2 else 0.2}
    else:
        options["threshold"] = threshold
    compare(detections, lambda: getattr(detections, method)(**options), lambda: getattr(fsv, method)(detections, **options))


def test_the_seeds_cover_what_the_module_promises():
    kinds, merged = set(), 0
    for seed in SEEDS:
        detections, options, threshold = make(seed)
        kinds |= {type(detections.mask).__name__, *detections.data, detections.xyxy.dtype.name}
        kinds.add("no class" if detections.class_id is None else detections.class_id.dtype.name)
        got = _outcome(lambda d=detections, t=threshold, o=options: fsv.with_nmm(d, t, **o))
        merged += not isinstance(got, Exception) and len(got) < len(detections)
    assert {"ndarray", "CompactMask", "NoneType", "xyxyxyxy", "note", "listed", "when", "flags", "class_name", "float32",
            "float64", "no class", "int64", "native_obb"} <= kinds
    assert merged > len(SEEDS) // 3
