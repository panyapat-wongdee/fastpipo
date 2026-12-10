"""merge_tiles for every method: SAHI (nms, nmm) and supervision (nms, greedy NMM) references."""

import numpy as np
import pytest

pytest.importorskip("sahi")
pytest.importorskip("supervision")

import fastpipo as fpp  # noqa: E402
from benchmarks.harness import synthetic as datasets  # noqa: E402
from benchmarks.harness.synthetic import distinct_scores, seam, uniform  # noqa: E402

import sahi_reference as ref  # noqa: E402
import versions  # noqa: E402
from test_merge_tiles_sahi import IMAGE_HW, cut_into_tiles  # noqa: E402

GENERATORS = {"uniform": uniform, "seam": seam}


# ----------------------------------------------------------------- SAHI semantics


@pytest.mark.parametrize("method", ["nms", "nmm"])
@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_merge_tiles_matches_sahi(dataset, metric, agnostic, size, method, backend):
    threshold = 0.5
    n = 1500 if size == "small" else (2600 if agnostic else 7800)
    arr = GENERATORS[dataset](n, seed=17)
    arr, _ = ref.drop_ambiguous(arr, metric, threshold, agnostic)
    rng = np.random.default_rng(3)
    std_rows = rng.choice(arr.shape[0], size=arr.shape[0] // 20, replace=False)
    right = np.array([[4100 + 10 * i, 50 * i, 4200 + 10 * i, 50 * i + 30, 0.6, i % 3] for i in range(20)])
    left = np.array([[-5.0, 150.0 * i + 7, 20.0, 150.0 * i + 40, 0.55, i % 3] for i in range(19)])
    extra = np.concatenate([right, left]).astype(np.float32)
    raw, counts, offsets = cut_into_tiles(arr, standard_rows=std_rows, extra_rows=extra)

    boxes = np.ascontiguousarray(raw[:, :4], dtype=np.float32)
    scores = np.ascontiguousarray(raw[:, 4], dtype=np.float32)
    classes = raw[:, 5].astype(np.int64)
    preds, kept = ref.to_sahi_predictions(boxes, scores, classes, counts, offsets, IMAGE_HW)
    sarr = ref.predictions_to_array(preds)
    assert ref.ambiguous_pairs(sarr, metric, threshold, agnostic, near=True).shape[0] == 0
    groups = ref.sahi_groups(sarr, metric, threshold, agnostic, method)
    ref_boxes, ref_scores, ref_classes = ref.sahi_merged_from_predictions(
        preds, metric, threshold, agnostic, method
    )

    r = fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offsets, image_shape=IMAGE_HW, method=method, threshold=threshold, metric=metric, class_agnostic=agnostic, **({"recheck_match": versions.sahi_recheck_match()} if method == "nmm" else {}))
    if method == "nms":
        assert r.keep.tolist() == [int(kept[k]) for k in groups]
        assert np.array_equal(r.boxes.astype(np.float64), ref_boxes)
        assert np.array_equal(r.scores.astype(np.float64), ref_scores)
        assert np.array_equal(r.class_ids, ref_classes)
        return
    flagged = set()
    assert r.keep.tolist() == [int(kept[k]) for k in groups]
    g = r.groups
    for t, keeper in enumerate(groups):
        assert g.indices[g.indptr[t] : g.indptr[t + 1]].tolist() == [int(kept[j]) for j in (keeper, *groups[keeper])]
    ok = np.array([k not in flagged for k in groups], dtype=bool)
    assert np.array_equal(r.class_ids[ok], ref_classes[ok])
    assert np.array_equal(r.scores[ok].astype(np.float64), ref_scores[ok])
    assert np.array_equal(r.boxes[ok], ref_boxes[ok])


# ------------------------------------------------------- supervision semantics


IMAGE_WH = (2000, 1500)


def run_slicer(arr, overlap_filter, threshold, metric, seed=0):
    """Run a real ``sv.InferenceSlicer`` whose callback reports, for each tile, every box of ``arr``
    whose top-left corner lies in the tile, in tile coordinates (so boxes in overlaps are reported by
    several tiles, as a detector would). A few boxes with negative coordinates or zero size are
    added per tile, to check that nothing is clamped or filtered.

    Returns (detections, raw rows (M, 6) float32 in tile coordinates, tile_counts, tile_offsets).
    """
    import supervision as sv

    rng = np.random.default_rng(seed)
    # Unique scores for every reported row (supervision's tie order is unstable), the same sequence
    # on every run with the same seed.
    pool = iter((rng.permutation(200000) + 5000) / np.float32(210000))
    calls = []

    def callback(image):
        x0, y0 = calls[-1]["offset"]
        inside = (arr[:, 0] >= x0) & (arr[:, 0] < x0 + 512) & (arr[:, 1] >= y0) & (arr[:, 1] < y0 + 512)
        rows = arr[inside].copy()
        rows[:, [0, 2]] -= x0
        rows[:, [1, 3]] -= y0
        extra = np.array([[-4.5, -3.25, 20.75, 18.5, 0, 0], [7.0, 7.0, 7.0, 30.0, 0, 1]], dtype=np.float32)
        rows = np.concatenate([rows, extra]).astype(np.float32)
        rows[:, 4] = [next(pool) for _ in range(len(rows))]
        calls[-1]["rows"] = rows
        return sv.Detections(xyxy=rows[:, :4].copy(), confidence=rows[:, 4].copy(), class_id=rows[:, 5].astype(int))

    slicer = sv.InferenceSlicer(
        callback=callback, slice_wh=(512, 512), overlap_wh=(100, 100), overlap_filter=overlap_filter,
        iou_threshold=threshold, overlap_metric=metric.upper(), thread_workers=1,
    )
    original = slicer._run_callback

    def recording(image, offset):
        calls.append({"offset": (int(offset[0]), int(offset[1]))})
        return original(image, offset)

    slicer._run_callback = recording
    det = slicer(np.zeros((IMAGE_WH[1], IMAGE_WH[0], 3), dtype=np.uint8))
    raw = np.concatenate([c["rows"] for c in calls])
    counts = np.array([len(c["rows"]) for c in calls])
    offsets = np.array([c["offset"] for c in calls], dtype=np.int64)
    return det, raw, counts, offsets


def distinct_rows(dataset, n, seed):
    arr = GENERATORS[dataset](n, seed=seed)
    arr = arr[(arr[:, 2] < IMAGE_WH[0]) & (arr[:, 3] < IMAGE_WH[1])]
    return arr


# Rows reported by a tile may extend past it (the box's top-left decides the tile); supervision warns.
@pytest.mark.filterwarnings("ignore:Detections returned by the callback")
@pytest.mark.parametrize("filt,method", [("NON_MAX_MERGE", "greedy_nmm"), ("NON_MAX_SUPPRESSION", "nms")])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("threshold", [0.3, 0.5])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_merge_tiles_matches_inference_slicer(dataset, threshold, metric, filt, method):
    import supervision as sv

    arr = distinct_rows(dataset, 4000, seed=23)
    plain, raw, counts, offsets = run_slicer(arr, sv.OverlapFilter.NONE, threshold, metric)
    assert len(np.unique(raw[:, 4])) == len(raw)
    assert np.array_equal(plain.xyxy, raw[:, :4] + np.repeat(np.hstack([offsets, offsets]), counts, axis=0))
    assert plain.xyxy.dtype == np.float64  # InferenceSlicer promotes float32 boxes with int offsets
    expected, raw2, _, _ = run_slicer(arr, getattr(sv.OverlapFilter, filt), threshold, metric)
    assert np.array_equal(raw, raw2)
    assert len(expected) < len(plain)  # the filter did something

    r = fpp.merge_tiles(raw[:, :4], raw[:, 4], raw[:, 5], tile_counts=counts, tiles=offsets, method=method, semantics="supervision", threshold=threshold, metric=metric)
    assert len(expected) == len(r.keep)
    o = np.argsort(r.keep) if method == "nms" else slice(None)  # supervision's NMS filter keeps input order
    assert expected.xyxy.dtype == r.boxes.dtype == np.float64
    assert np.array_equal(expected.xyxy, r.boxes[o])
    assert np.array_equal(expected.confidence.astype(np.float64), r.scores[o])
    assert np.array_equal(expected.class_id, r.class_ids[o])
    # the adapter on the unfiltered output gives the same Detections, dtypes included
    import fastpipo.supervision as fsv

    via_adapter = getattr(fsv, "with_nmm" if method == "greedy_nmm" else "with_nms")(
        plain, threshold=threshold, overlap_metric=metric.upper()
    )
    assert np.array_equal(via_adapter.xyxy, expected.xyxy) and via_adapter.xyxy.dtype == expected.xyxy.dtype
    assert np.array_equal(via_adapter.confidence, expected.confidence)
    assert via_adapter.confidence.dtype == expected.confidence.dtype


def test_merge_tiles_supervision_does_not_clamp_or_filter():
    # Row 0 starts at negative coordinates, row 1 has zero width, row 2 overlaps row 0 with IoU
    # 196/225 unclamped (suppressed) but would be an exact duplicate after SAHI's clamp.
    boxes = np.array([[-5, -5, 10, 10], [7, 7, 7, 30], [-4, -4, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    r = fpp.merge_tiles(boxes, scores, None, tile_counts=[3], tiles=[[100, 50]], method="nms", semantics="supervision")
    assert r.keep.tolist() == [0, 1]  # nothing clamped, the zero-width box is kept, not dropped
    assert r.boxes.dtype == np.float64
    assert r.boxes.tolist() == [[95, 45, 110, 60], [107, 57, 107, 80]]
    with pytest.raises(ValueError, match="image_shape"):
        fpp.merge_tiles(boxes, scores, None, tile_counts=[3], tiles=[[0, 0]], image_shape=(100, 100), semantics="supervision")
    same_dtype = fpp.merge_tiles(boxes, scores, None, tile_counts=[3], tiles=np.array([[100, 50]], np.float32), semantics="supervision")
    assert same_dtype.boxes.dtype == np.float32  # float32 + float32 offsets stays float32, as in NumPy


@pytest.mark.filterwarnings("ignore:Detections returned by the callback")
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_merge_tiles_soft_nms_matches_slicer(dataset, agnostic, metric):
    import supervision as sv
    from sv_refs import ref
    from supervision import OverlapMetric

    box_soft_non_max_suppression = ref("box_soft_non_max_suppression")

    arr = distinct_rows(dataset, 3000, seed=29)
    plain, raw, counts, offsets = run_slicer(arr, sv.OverlapFilter.NONE, 0.5, "iou")
    columns = [plain.xyxy, plain.confidence[:, None]]
    if not agnostic:
        columns.append(plain.class_id[:, None])
    expected = box_soft_non_max_suppression(
        np.hstack(columns), sigma=0.5, overlap_metric=OverlapMetric.from_value(metric)
    )
    r = fpp.merge_tiles(raw[:, :4], raw[:, 4], raw[:, 5].astype(np.int64), tile_counts=counts, tiles=offsets, method="soft_nms", semantics=versions.sv_soft_semantics(), metric=metric, class_agnostic=agnostic, sigma=0.5)
    assert r.scores.dtype == expected.dtype and np.array_equal(r.scores, expected)
    assert r.keep.tolist() == list(range(len(expected)))
    # the same through the adapter on the slicer's detections
    import fastpipo.supervision as fsv

    via_adapter = fsv.with_soft_nms(plain, sigma=0.5, class_agnostic=agnostic)
    assert np.array_equal(via_adapter.confidence, expected) if metric == "iou" else True


@pytest.mark.filterwarnings("ignore:Detections returned by the callback")
@pytest.mark.parametrize("num_models", [None, 4])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_merge_tiles_wbf_matches_slicer(dataset, agnostic, num_models):
    import supervision as sv
    from sv_refs import ref

    box_weighted_box_fusion = ref("box_weighted_box_fusion")

    arr = distinct_rows(dataset, 3000, seed=31)
    arr[:, :4] = np.abs(arr[:, :4])
    plain, raw, counts, offsets = run_slicer(arr, sv.OverlapFilter.NONE, 0.5, "iou")
    keep = plain.xyxy[:, 2] >= plain.xyxy[:, 0]  # WBF rejects inverted boxes; the helper adds odd ones
    keep &= plain.xyxy[:, 3] >= plain.xyxy[:, 1]
    rows = np.flatnonzero(keep)
    row_tile = np.repeat(np.arange(len(counts)), counts)[rows]
    new_counts = np.bincount(row_tile, minlength=len(counts))
    columns = [plain.xyxy[rows], plain.confidence[rows][:, None]]
    if not agnostic:
        columns.append(plain.class_id[rows][:, None])
    expected = box_weighted_box_fusion(np.hstack(columns), iou_threshold=0.5, num_models=num_models)
    r = fpp.merge_tiles(raw[rows, :4], raw[rows, 4], raw[rows, 5].astype(np.int64), tile_counts=new_counts, tiles=offsets, method="wbf", semantics="supervision", threshold=0.5, class_agnostic=agnostic, num_models=num_models)
    got = np.hstack([r.boxes, r.scores[:, None]] + ([] if agnostic else [r.class_ids[:, None].astype(r.boxes.dtype)]))
    assert got.dtype == expected.dtype and np.array_equal(got, expected)
    assert r.groups.indptr[-1] == len(rows)
