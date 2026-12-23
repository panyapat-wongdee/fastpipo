"""Phase 2 must use SAHI's float64 coordinates, not their float32 rounding (bit-exact merge).

SAHI rounds ObjectPrediction coordinates to float32 for phase 1 but merges the float64 values, and until 0.15.0
re-checked members against the grown box with them. The case below was found by random search: tile-coordinate
float32 boxes shifted by an integer offset, where the float64 re-check merges the third box and a
float32 re-check would drop it.
"""

import numpy as np
import pytest

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
import fastpipo.sahi as fsahi  # noqa: E402
import sahi_reference as ref  # noqa: E402
import versions  # noqa: E402
from test_adapter_sahi import as_arrays  # noqa: E402

IMAGE_HW = (3000, 4000)
TILE = np.array(
    [
        [253.54649353027344, 385.13909912109375, 276.4296875, 424.1120910644531],
        [253.54649353027344, 385.13909912109375, 281.61248779296875, 424.1120910644531],
        [253.54649353027344, 385.13909912109375, 273.9465637207031, 425.67041015625],
    ],
    dtype=np.float32,
)
SCORES = np.array([0.9, 0.8, 0.7], dtype=np.float32)
OFFSETS = np.array([[3584, 2560]])
THRESHOLD = 0.7063324451446533


def sahi_inputs():
    preds, kept = ref.to_sahi_predictions(TILE, SCORES, np.zeros(3, np.int64), [3], OFFSETS, IMAGE_HW)
    assert kept.tolist() == [0, 1, 2]
    arr = ref.predictions_to_array(preds)
    assert ref.ambiguous_pairs(arr, "iou", THRESHOLD, True, near=False).shape[0] == 0  # no phase 1 split
    return preds, arr


def float32_phase2_would_drop_the_third_box(arr):
    r = fpp.greedy_nmm(arr[:, :4], arr[:, 4], threshold=THRESHOLD, metric="iou", semantics="sahi_0_15")
    return r.groups.merged.tolist() == [True, True, False]


def test_the_case_separates_float32_and_float64_phase2(backend):
    preds, arr = sahi_inputs()
    assert float32_phase2_would_drop_the_third_box(arr)
    boxes, _, _, _ = as_arrays(ref.sahi_post("greedy_nmm", preds, "iou", THRESHOLD, True))
    assert len(boxes) == 1 and boxes[0, 3] == 2560 + float(TILE[2, 3])  # SAHI merged the third box


@pytest.mark.parametrize("method", ["greedy_nmm", "nmm"])
def test_merge_tiles_is_bit_exact(method, backend):
    preds, _ = sahi_inputs()
    expected = ref.sahi_post(method, preds, "iou", THRESHOLD, True)
    r = fpp.merge_tiles(TILE, SCORES, None, tile_counts=[3], tiles=OFFSETS, image_shape=IMAGE_HW, method=method, threshold=THRESHOLD, metric="iou", class_agnostic=True, semantics=versions.sahi_semantics())
    b, s, _, _ = as_arrays(expected)
    assert r.groups.merged.tolist() == [True, True, True]
    assert np.array_equal(r.boxes, b) and np.array_equal(r.scores, s)


@pytest.mark.parametrize("cls", [fsahi.FastGreedyNMMPostprocess, fsahi.FastNMMPostprocess])
def test_postprocess_classes_are_bit_exact(cls, backend):
    preds, _ = sahi_inputs()
    method = "nmm" if cls is fsahi.FastNMMPostprocess else "greedy_nmm"
    expected = ref.sahi_post(method, preds, "iou", THRESHOLD, True)
    mine = cls(match_threshold=THRESHOLD, match_metric="IOU", class_agnostic=True)(preds)
    assert [p.bbox.to_xyxy() for p in mine] == [p.bbox.to_xyxy() for p in expected]
    assert [p.score.value for p in mine] == [p.score.value for p in expected]


def test_scores_not_exact_in_float32_follow_sahi(backend):
    """Phase 2 picks the max score and the class from the float64 scores, as SAHI does."""
    from sahi.prediction import ObjectPrediction

    # Scores that round to the same float32 but differ in float64: SAHI ranks them as equal in phase
    # 1 (float32 array) and then compares the float64 values in phase 2.
    hi, lo = 0.7000000001, 0.7000000002
    assert np.float32(hi) == np.float32(lo)
    preds = [
        ObjectPrediction(bbox=[0, 0, 10, 10], category_id=1, category_name="a", score=hi),
        ObjectPrediction(bbox=[0, 0, 10, 10.5], category_id=2, category_name="b", score=lo),
    ]
    expected = ref.sahi_post("greedy_nmm", preds, "iou", 0.5, True)
    mine = fsahi.FastGreedyNMMPostprocess(match_threshold=0.5, match_metric="IOU", class_agnostic=True)(preds)
    assert [(p.bbox.to_xyxy(), p.score.value, p.category.id) for p in mine] == [
        (p.bbox.to_xyxy(), p.score.value, p.category.id) for p in expected
    ]


def test_random_shifted_tiles_are_bit_exact(backend):
    """Many float32 tile boxes with offsets: every output box and score equals SAHI's."""
    rng = np.random.default_rng(11)
    rows, counts, offsets = [], [], []
    for ty in range(0, 2600, 410):
        for tx in range(0, 3600, 410):
            k = 40
            xy = rng.uniform(0, 470, (k, 2))
            b = np.concatenate([xy, xy + rng.uniform(8, 40, (k, 2))], 1)
            b[k // 2 :] = b[: k - k // 2] + rng.normal(0, 1.5, (k - k // 2, 4))  # near-duplicates
            b = np.clip(b, 0, 511)
            rows.append(b)
            counts.append(k)
            offsets.append([tx, ty])
    boxes = np.concatenate(rows).astype(np.float32)
    boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 1)
    scores = rng.uniform(0.1, 0.95, len(boxes)).astype(np.float32)
    classes = rng.integers(0, 2, len(boxes))
    offsets = np.array(offsets)
    preds, kept = ref.to_sahi_predictions(boxes, scores, classes, counts, offsets, IMAGE_HW)
    arr = ref.predictions_to_array(preds)
    for metric in ("iou", "ios"):
        clean = ref.ambiguous_pairs(arr, metric, 0.5, False, near=False).shape[0] == 0
        if not clean:
            continue  # a phase 1 split between SAHI's backends; covered elsewhere
        for method in ("greedy_nmm", "nmm"):
            expected = ref.sahi_post(method, preds, metric, 0.5, False)
            b, s, c, _ = as_arrays(expected)
            r = fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offsets, image_shape=IMAGE_HW, method=method, threshold=0.5, metric=metric, semantics=versions.sahi_semantics())
            assert np.array_equal(r.boxes, b) and np.array_equal(r.scores, s) and np.array_equal(r.class_ids, c)
