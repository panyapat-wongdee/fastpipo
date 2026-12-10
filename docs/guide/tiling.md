# Tiled detection

Tiled inference (slicing a large image, running the model on each tile, and merging the results)
produces thousands of overlapping boxes on dense scenes. SAHI and supervision merge them in Python
and NumPy. On a GPU, where the model itself is fast, that merge step is a visible part of the
total time.

FastPiPo does the merge in C++ on arrays. Its results are bit-identical to the reference
libraries: keepers, their order, group members, classes, scores and merged boxes (see "Precision" in the
[semantics overview](../semantics.md#overview) for the one case where SAHI's own backends disagree). The golden tests check this on both SAHI
backends, on supervision, and on real VisDrone detections.

Ultralytics' built-in tiling (`model.predict(tile=...)`) has its own merge, which FastPiPo reproduces exactly (see [Ultralytics tiling](ultralytics-tiling.md)) so that
the layout and the merge are available as arrays, without Ultralytics, in your own runtime.

## Arrays (the fast path)

Take the model's per-tile outputs as arrays and merge them without creating Python objects.

```python
import numpy as np
import fastpipo as fpp

# Per-tile detections in tile coordinates, rows of all tiles concatenated.
boxes = np.array([[5, 0, 15, 10], [0, 0, 10, 10], [100, 100, 110, 110]], dtype=np.float32)
scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
class_ids = np.array([0, 0, 1])
tile_counts = [1, 2]                  # rows per tile
tile_offsets = [[0, 0], [5, 0]]       # (x, y) of each tile in the full image

result = fpp.merge_tiles(
    boxes, scores, class_ids, tile_counts=tile_counts, tiles=tile_offsets,
    image_shape=(3000, 4000), method="greedy_nmm", threshold=0.5, metric="ios",
)
result.boxes, result.scores, result.class_ids   # merged detections (class_ids is None without class ids)
result.keep                                      # input row of each kept box
result.groups                                    # members per kept box, the keeper first (CSR arrays)
```

`merge_tiles` applies SAHI's clamp, filter and offset steps, then merges; with SAHI semantics the
result boxes and scores are float64, like SAHI's `ObjectPrediction` values. With
`semantics="supervision"` it shifts boxes the way `sv.InferenceSlicer` does instead (no clamp, no
filter, NumPy type promotion). If your boxes are already in full-image coordinates, call the
functions directly:

```python
fpp.nms(boxes, scores, class_ids, threshold=0.5, metric="iou")      # a MergeResult; .keep are the kept indices
fpp.greedy_nmm(boxes, scores, class_ids, threshold=0.5, metric="ios")
fpp.nmm(boxes, scores, class_ids, threshold=0.5, metric="ios")       # transitive NMM (SAHI's NMM)
fpp.nmm(boxes, scores, class_ids, recheck_match=False)              # NMM as in SAHI 0.14.2 (PR #1524)
```

float32 and float64 C-contiguous arrays are used without a copy. Boxes are `(N, 4)` xyxy.
`class_agnostic=True` ignores class ids. `fpp.sahi.nms/greedy_nmm/nmm` take SAHI's `(N, 6)` arrays.

## Cutting tiles without SAHI or supervision

`fpp.tile_grid` computes the tile layout of SAHI (`semantics="sahi"`, overlap as a ratio) or of
`sv.InferenceSlicer` (`semantics="supervision"`, overlap in pixels) exactly, `fpp.crop_tiles` returns
views of the image, and `merge_tiles` takes the layout directly (offsets, semantics and image shape
come from it):

```python
tiles = fpp.tile_grid(image.shape[:2], 512, overlap_ratio=0.2).with_full_image()
crops = fpp.crop_tiles(image, tiles)          # views, no copy; the last one is the whole image
# ... run your model on each crop; concatenate boxes, scores, class_ids; count rows per crop ...
result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles)

tiles = fpp.tile_grid(image.shape[:2], 512, overlap_px=100, semantics="supervision")
# a pair (tile size or overlap) needs order="hw" or order="wh"; scalars do not
tiles = fpp.tile_grid(image.shape[:2], (512, 384), overlap_px=(100, 80), order="wh", semantics="supervision")
```

Call `with_full_image()` only for more than one tile: SAHI skips its full-image pass when there is a
single slice, and `InferenceSlicer` has no full-image pass at all. Only tile positions match the references. `crop_tiles` does no channel conversion, so pass an
HWC image (or `layout="chw"`). `tile_size=None` selects SAHI's automatic resolution. Tile cutting
takes about 0.1 to 0.3 ms per image; it is not where the time goes ([`benchmarks/results/v0.2/`](https://github.com/panyapat-wongdee/fastpipo/tree/4feadc5/benchmarks/results/v0.2/)).

## SAHI drop-in classes

```python
import fastpipo.sahi
from sahi.predict import get_sliced_prediction

fastpipo.sahi.register()          # replaces GREEDYNMM, NMM and NMS in SAHI's lookup table
result = get_sliced_prediction(image, detection_model, postprocess_type="GREEDYNMM")
fastpipo.sahi.unregister()        # restores SAHI's classes
```

Or use `FastGreedyNMMPostprocess`, `FastNMMPostprocess` and `FastNMSPostprocess` directly. They
build `ObjectPrediction` objects only for output boxes and hand predictions with masks to SAHI.
`register()` is explicit; importing FastPiPo changes nothing.

## supervision

```python
import fastpipo.supervision as fsv

merged = fsv.with_nmm(detections, threshold=0.5, overlap_metric="IOS")
kept = fsv.with_nms(detections, threshold=0.5)
```

These take the same arguments as `Detections.with_nmm` and `with_nms` and return the same
`Detections` (tracker ids, `data` columns and metadata of the winners included), also for oriented
boxes (`data["xyxyxyxy"]`). Masks (dense or `CompactMask`) are handled natively since v0.8. Integer boxes and
corners, mixed float dtypes and other unusual inputs are passed to supervision's own method.

With `InferenceSlicer`, turn its own filter off and merge afterwards:

```python
import supervision as sv
import fastpipo.supervision as fsv

slicer = sv.InferenceSlicer(callback=callback, slice_wh=(512, 512), overlap_wh=(100, 100),
                            overlap_filter=sv.OverlapFilter.NONE)
detections = fsv.with_nmm(slicer(image), threshold=0.5, overlap_metric="IOS")
# same result as InferenceSlicer(..., overlap_filter=sv.OverlapFilter.NON_MAX_MERGE,
#                                iou_threshold=0.5, overlap_metric="IOS")(image)
```

FastPiPo orders equal scores deterministically (SAHI's tie rule); supervision uses an unstable
sort, so the two agree whenever scores are distinct.

The same module has `with_soft_nms` (Gaussian soft-NMS of `Detections`, also for oriented boxes, with an
optional `score_threshold`) and array versions of supervision's `box_soft_non_max_suppression`,
`oriented_box_soft_non_max_suppression` and `box_weighted_box_fusion`; `fpp.merge_tiles(..., method="soft_nms")` and `method="wbf"` do the
same on per-tile arrays.

## Notebook

[tiled-detection](../examples/tiled-detection.ipynb): a photo on 640 px tiles with yolo26n, merged on your own runtime, inside SAHI and after supervision's slicer, each checked against the reference.

## API reference

- [Tiling](../api/tiling.md)
- [Merging, suppression and fusion](../api/merge.md)
- [SAHI adapter](../api/sahi.md)
- [supervision adapter](../api/supervision.md)
