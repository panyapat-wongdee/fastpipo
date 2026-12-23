"""Golden tests: fpp.merge_tiles vs SAHI's clamp / filter / shift / GreedyNMMPostprocess path."""

import numpy as np
import pytest

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
from benchmarks.harness.synthetic import seam, uniform  # noqa: E402
from sahi.slicing import get_slice_bboxes  # noqa: E402

import sahi_reference as ref  # noqa: E402
import versions  # noqa: E402

IMAGE_HW = (3000, 4000)
GENERATORS = {"uniform": uniform, "seam": seam}


def cut_into_tiles(arr, slice_size=512, overlap=0.2, standard_rows=None, extra_rows=None):
    """Turn full-image boxes into raw per-tile outputs.

    Each box goes to the first SAHI-layout tile that contains its top-left corner, in tile
    coordinates. ``standard_rows`` (row indices of ``arr``) are repeated in full-image
    coordinates as a last tile with offset (0, 0). ``extra_rows`` (an ``(m, 6)`` array in
    tile coordinates) is appended to that last tile as-is.
    """
    h, w = IMAGE_HW
    tiles = get_slice_bboxes(
        image_height=h, image_width=w, slice_height=slice_size, slice_width=slice_size,
        overlap_height_ratio=overlap, overlap_width_ratio=overlap,
    )
    tile_of = np.full(arr.shape[0], -1)
    for t, (x0, y0, x1, y1) in enumerate(tiles):
        inside = (tile_of < 0) & (arr[:, 0] >= x0) & (arr[:, 0] < x1) & (arr[:, 1] >= y0) & (arr[:, 1] < y1)
        tile_of[inside] = t
    assert (tile_of >= 0).all()
    order = np.argsort(tile_of, kind="stable")
    rows = arr[order].copy()
    offsets = np.array([[t[0], t[1]] for t in tiles], dtype=np.int64)
    rows[:, [0, 2]] -= offsets[tile_of[order]][:, [0]]
    rows[:, [1, 3]] -= offsets[tile_of[order]][:, [1]]
    counts = np.bincount(tile_of, minlength=len(tiles))
    if standard_rows is not None or extra_rows is not None:
        std = [] if standard_rows is None else [arr[standard_rows]]
        if extra_rows is not None:
            std.append(extra_rows)
        std = np.concatenate(std)
        rows = np.concatenate([rows, std])
        counts = np.append(counts, len(std))
        offsets = np.vstack([offsets, [0, 0]])
    return rows, counts, offsets


def compare_tiles(raw, counts, offsets, metric, threshold, agnostic, record_property=None, exact_ties_ok=False):
    boxes = np.ascontiguousarray(raw[:, :4], dtype=np.float32)
    scores = np.ascontiguousarray(raw[:, 4], dtype=np.float32)
    classes = raw[:, 5].astype(np.int64)

    preds, kept = ref.to_sahi_predictions(boxes, scores, classes, counts, offsets, IMAGE_HW)
    arr = ref.predictions_to_array(preds)
    # Precondition: no pair near the threshold, unless the case deliberately uses exact ties
    # (float32 and float64 agree on those, so only decision splits are rejected).
    pairs = ref.ambiguous_pairs(arr, metric, threshold, agnostic, near=not exact_ties_ok)
    assert pairs.shape[0] == 0, "harness precondition"
    groups = ref.sahi_groups(arr, metric, threshold, agnostic)
    ref_boxes, ref_scores, ref_classes = ref.sahi_merged_from_predictions(preds, metric, threshold, agnostic)
    flagged = set()  # phase 2 uses SAHI's float64 coordinates: every keeper must match exactly

    r = fpp.merge_tiles(boxes, scores, classes, tile_counts=counts, tiles=offsets, image_shape=IMAGE_HW, threshold=threshold, metric=metric, class_agnostic=agnostic, semantics=versions.sahi_semantics())

    # SAHI indices refer to `preds`; map them back to input rows.
    assert r.keep.tolist() == [int(kept[k]) for k in groups]
    g = r.groups
    for t, keeper in enumerate(groups):
        assert g.indices[g.indptr[t] : g.indptr[t + 1]].tolist() == [int(kept[j]) for j in (keeper, *groups[keeper])]
    assert r.boxes.shape == ref_boxes.shape

    ok = np.array([k not in flagged for k in groups], dtype=bool)
    assert np.array_equal(r.class_ids[ok], ref_classes[ok])
    assert np.array_equal(r.scores[ok].astype(np.float64), ref_scores[ok])
    assert r.boxes.dtype == np.float64 and r.scores.dtype == np.float64
    assert np.array_equal(r.boxes[ok], ref_boxes[ok])
    exact = bool(np.array_equal(r.boxes[ok], ref_boxes[ok].astype(np.float32)))
    if record_property:
        record_property("keepers", len(r.keep))
        record_property("dropped_rows", int(raw.shape[0] - kept.size))
        record_property("boxes_bit_exact", exact)
        record_property("ambiguous_phase2_keepers", len(flagged))
    return exact


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("agnostic", [False, True], ids=["aware", "agnostic"])
@pytest.mark.parametrize("metric", ["iou", "ios"])
@pytest.mark.parametrize("dataset", ["uniform", "seam"])
def test_merge_tiles_matches_sahi(dataset, metric, agnostic, size, backend, record_property):
    threshold = 0.5
    n = 1500 if size == "small" else (2600 if agnostic else 7800)
    arr = GENERATORS[dataset](n, seed=17)
    arr, dropped = ref.drop_ambiguous(arr, metric, threshold, agnostic)
    record_property("ambiguous_phase1_dropped", dropped)

    rng = np.random.default_rng(3)
    std_rows = rng.choice(arr.shape[0], size=arr.shape[0] // 20, replace=False)  # standard prediction
    # boxes the clamp and validity filter must handle, in the last tile (offset 0, 0):
    # entirely right of the image edge (dropped), and starting at negative coordinates (clamped)
    right = np.array([[4100 + 10 * i, 50 * i, 4200 + 10 * i, 50 * i + 30, 0.6, i % 3] for i in range(20)])
    left = np.array([[-5.0, 150.0 * i + 7, 20.0, 150.0 * i + 40, 0.55, i % 3] for i in range(19)])
    extra = np.concatenate([right, left]).astype(np.float32)

    raw, counts, offsets = cut_into_tiles(arr, standard_rows=std_rows, extra_rows=extra)
    record_property("backend", backend)
    compare_tiles(raw, counts, offsets, metric, threshold, agnostic, record_property)


def test_clamp_and_filter_match_sahi_on_a_handmade_case(backend):
    # Tile 0 at (0, 0), tile 1 at (3500, 2500), standard tile at (0, 0) listed last.
    raw = np.array(
        [
            [10, 10, 60, 60, 0.9, 0],  # normal
            [-20, 10, 40, 60, 0.8, 0],  # clamped at x = 0
            [4050, 10, 4100, 60, 0.7, 0],  # entirely past the right edge: dropped
            [400, 400, 450, 450, 0.9, 1],  # tile 1: lands at (3900, 2900)
            [450, 450, 700, 700, 0.6, 1],  # tile 1: not clamped in tile coordinates, ends past the image after the shift (SAHI quirk)
            [20, 20, 70, 70, 0.5, 0],  # standard tile, overlaps the first row
        ],
        dtype=np.float32,
    )
    counts, offsets = np.array([3, 2, 1]), np.array([[0, 0], [3500, 2500], [0, 0]])
    # rows 0 and 1 have IoU exactly 0.5: a tie that must match (equality matches)
    compare_tiles(raw, counts, offsets, "iou", 0.5, False, exact_ties_ok=True)
    compare_tiles(raw, counts, offsets, "ios", 0.3, True, exact_ties_ok=True)
