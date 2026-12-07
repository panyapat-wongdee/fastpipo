"""Every index, group and class id array a public entry point returns is int64.

NumPy 1.26 on Windows has a 32-bit default integer, so an array built without an explicit dtype is
int32 there and int64 on Linux. These tests pass on Linux for a correct build; they are the guard
that keeps the Windows NumPy 1.26 job green.
"""

import dataclasses

import numpy as np
import pytest

import fastpipo as fpp

BOXES = np.array(
    [[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30], [21, 21, 30, 30], [5, 5, 9, 9], [40, 40, 50, 50]],
    dtype=np.float32,
)
SCORES = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float32)
CLASSES = np.array([0, 0, 1, 1, 0, 2], dtype=np.int32)
OBB = np.stack(
    [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32) for x1, y1, x2, y2 in BOXES]
)
MASKS = np.zeros((6, 8, 8), dtype=bool)
MASKS[:, 2:6, 2:6] = True
MASKS[2:, 3:7, 3:7] = True
TILES = np.array([[0, 0], [30, 0]])
COUNTS = np.array([3, 3])


def _integer_arrays(obj, path="result"):
    """Yield (path, array) for every integer ndarray reachable through dataclass fields."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "iu":
            yield path, obj
    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if not f.name.startswith("_"):
                yield from _integer_arrays(getattr(obj, f.name), f"{path}.{f.name}")
    elif isinstance(obj, (tuple, list)):
        for i, item in enumerate(obj):
            yield from _integer_arrays(item, f"{path}[{i}]")


CALLS = {
    "nms": lambda c: fpp.nms(BOXES, SCORES, c),
    "nms_agnostic": lambda c: fpp.nms(BOXES, SCORES, c, class_agnostic=True),
    "greedy_nmm": lambda c: fpp.greedy_nmm(BOXES, SCORES, c),
    "nmm": lambda c: fpp.nmm(BOXES, SCORES, c),
    "nms_obb": lambda c: fpp.nms(OBB, SCORES, c),
    "greedy_nmm_obb": lambda c: fpp.greedy_nmm(OBB, SCORES, c),
    "nms_masks": lambda c: fpp.nms(BOXES, SCORES, c, masks=MASKS),
    "greedy_nmm_masks": lambda c: fpp.greedy_nmm(BOXES, SCORES, c, masks=MASKS),
    "soft_nms": lambda c: fpp.soft_nms(BOXES, SCORES, c, score_threshold=0.1),
    "soft_nms_masks": lambda c: fpp.soft_nms(BOXES, SCORES, c, score_threshold=0.1, masks=MASKS),
    "wbf": lambda c: fpp.weighted_boxes_fusion(BOXES, SCORES, c),
    "wbf_absent_model": lambda c: fpp.weighted_boxes_fusion(
        BOXES, SCORES, c, semantics="ensemble_boxes", conf_type="absent_model_aware_avg",
        model_ids=np.array([0, 1, 0, 1, 0, 1]),
    ),
    "wbf_3d": lambda c: fpp.weighted_boxes_fusion(_boxes_3d(), SCORES, c),
    "nmw": lambda c: fpp.non_maximum_weighted(BOXES, SCORES, c),
    "nmw_models": lambda c: fpp.non_maximum_weighted(BOXES, SCORES, c, model_ids=np.array([0, 1, 0, 1, 0, 1])),
}
for _method in ("nms", "nmm", "greedy_nmm", "soft_nms", "wbf"):
    CALLS[f"merge_tiles_{_method}"] = lambda c, m=_method: fpp.merge_tiles(
        BOXES, SCORES, c, tile_counts=COUNTS, tiles=TILES, method=m
    )


def _boxes_3d():
    lo = np.array([[0, 0, 0], [1, 1, 1], [20, 20, 20], [21, 21, 21], [5, 5, 5], [40, 40, 40]], dtype=np.float32)
    return np.stack([lo, lo + 10], axis=1)


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("with_classes", [True, False], ids=["classes", "no_classes"])
def test_result_integers_are_int64(name, with_classes):
    result = CALLS[name](CLASSES if with_classes else None)
    found = list(_integer_arrays(result))
    assert found or name.startswith(("soft", "merge_tiles_soft")), "no integer arrays were checked"
    for path, array in found:
        assert array.dtype == np.int64, f"{name}: {path} is {array.dtype}"


def test_merge_tiles_masks_integers_are_int64():
    result = fpp.merge_tiles(
        BOXES, SCORES, CLASSES, tile_counts=COUNTS, tiles=TILES, method="nms",
        masks=[MASKS[:3], MASKS[3:]], image_shape=(8, 38),
    )
    for path, array in _integer_arrays(result):
        assert array.dtype == np.int64, f"{path} is {array.dtype}"


def test_classify_indices_are_int64():
    result = fpp.classify(np.random.default_rng(0).random((3, 10), dtype=np.float32), activation="none", top_k=3)
    assert result.indices.dtype == np.int64
    multi = result.above(0.0)
    assert multi.indptr.dtype == multi.indices.dtype == np.int64


def test_sahi_index_array_is_int64():
    predictions = np.concatenate([BOXES, SCORES[:, None], CLASSES[:, None].astype(np.float32)], axis=1)
    assert fpp.sahi.nms(predictions).dtype == np.int64


def test_sahi_greedy_nmm_groups_are_int64():
    predictions = np.concatenate([BOXES, SCORES[:, None], CLASSES[:, None].astype(np.float32)], axis=1)
    result = fpp.sahi.greedy_nmm(predictions)
    for path, array in _integer_arrays(result):
        assert array.dtype == np.int64, f"{path} is {array.dtype}"


def test_supervision_dtypes_match_the_reference():
    sv = pytest.importorskip("supervision")
    detections = sv.Detections(
        xyxy=BOXES.copy(), confidence=SCORES.copy(), class_id=CLASSES.astype(np.int64), tracker_id=None
    )
    for name in ("with_nms", "with_nmm"):
        ours = getattr(fpp.supervision, name)(detections, 0.5)
        reference = detections.with_nms(0.5) if name == "with_nms" else detections.with_nmm(0.5)
        assert ours.class_id.dtype == reference.class_id.dtype
        assert ours.xyxy.dtype == reference.xyxy.dtype
        assert ours.confidence.dtype == reference.confidence.dtype


def test_ensemble_boxes_dtypes_match_the_reference():
    reference = pytest.importorskip("ensemble_boxes")
    unit = BOXES / 50.0
    args = ([unit[:3], unit[3:]], [SCORES[:3], SCORES[3:]], [CLASSES[:3], CLASSES[3:]])
    for name in ("weighted_boxes_fusion", "nms"):
        ours_fn, ref_fn = getattr(fpp.ensemble_boxes, name), getattr(reference, name)
        ours = ours_fn(*args)
        theirs = ref_fn(*args)
        for a, b in zip(ours, theirs):
            assert a.dtype == b.dtype, f"{name}: {a.dtype} != {b.dtype}"
