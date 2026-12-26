# Tiled detection

Tiled inference runs the model on overlapping tiles of a large image and merges the per-tile boxes. On dense scenes
that merge, done in Python by SAHI and supervision, is a visible part of the time when the model runs on a GPU.
FastPiPo merges in C++ on arrays and returns the same keepers, order, groups, classes, scores and boxes as the
reference, bit for bit (one exception, where SAHI's own backends disagree, is under "Precision" in the
[semantics overview](../semantics.md#overview)).

## Arrays (the fast path)

Concatenate the boxes of every tile, in tile coordinates, and give the row count of each tile:

```python
import numpy as np
import fastpipo as fpp

boxes = np.array([[5, 0, 15, 10], [0, 0, 10, 10], [100, 100, 110, 110]], dtype=np.float32)
scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
class_ids = np.array([0, 0, 1])

result = fpp.merge_tiles(
    boxes, scores, class_ids, tile_counts=[1, 2], tiles=[[0, 0], [5, 0]],   # rows per tile, (x, y) of each tile
    image_shape=(3000, 4000), method="greedy_nmm", threshold=0.5, metric="ios",
)
result.boxes, result.scores, result.class_ids   # merged detections (class_ids is None without class ids)
result.keep                                      # input row of each kept box
result.groups                                    # members of each kept box, keeper first (CSR arrays)
```

- With the default `semantics="sahi"`, `merge_tiles` clamps, filters and shifts as SAHI does; boxes and scores come
  back as float64, like SAHI's `ObjectPrediction` values.
- `semantics="supervision"` shifts as `sv.InferenceSlicer` does (no clamp, no filter, NumPy type promotion).
- `class_agnostic=True` ignores class ids. float32 and float64 C-contiguous arrays are not copied.

Boxes already in full-image coordinates go to the functions directly:

```python
fpp.nms(boxes, scores, class_ids, threshold=0.5, metric="iou")      # MergeResult; .keep are the kept rows
fpp.greedy_nmm(boxes, scores, class_ids, threshold=0.5, metric="ios")
fpp.nmm(boxes, scores, class_ids, threshold=0.5, metric="ios")       # transitive NMM
fpp.nmm(boxes, scores, class_ids, semantics="sahi_0_15")            # the rule of SAHI 0.15.0 (default: 0.16.0)
```

`fpp.sahi.nms`, `greedy_nmm` and `nmm` take SAHI's `(N, 6)` prediction arrays.

## Cutting tiles

`fpp.tile_grid` computes the tile layout of SAHI (overlap as a ratio) or of `sv.InferenceSlicer` (overlap in pixels),
`fpp.crop_tiles` returns views of the image, and `merge_tiles` takes the layout as `tiles=`:

```python
tiles = fpp.tile_grid(image.shape[:2], 512, overlap_ratio=0.2).with_full_image()
crops = fpp.crop_tiles(image, tiles)          # views, no copy; the last one is the whole image
# ... run the model on each crop; concatenate boxes, scores, class_ids; count rows per crop ...
result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles)

tiles = fpp.tile_grid(image.shape[:2], (512, 384), overlap_px=(100, 80), order="wh", semantics="supervision")
```

- A pair (tile size or overlap) needs `order="hw"` or `order="wh"`; `tile_size=None` is SAHI's automatic size.
- Call `with_full_image()` only for more than one tile: SAHI skips its full-image pass for a single tile, and
  `InferenceSlicer` has none.
- Only the tile positions match the references: `crop_tiles` converts no channels (pass HWC, or `layout="chw"`).
- Cutting takes 0.13 to 0.42 ms per image from 1080p to 8K ([benchmark page](../benchmarks.md),
  `tiling.tile_grid_crop.synthetic`).

## SAHI

```python
import fastpipo.sahi
from sahi.predict import get_sliced_prediction

fastpipo.sahi.register()          # replaces GREEDYNMM, NMM and NMS in SAHI's lookup table
result = get_sliced_prediction(image, detection_model, postprocess_type="GREEDYNMM")
fastpipo.sahi.unregister()        # restores SAHI's classes
```

`FastGreedyNMMPostprocess`, `FastNMMPostprocess` and `FastNMSPostprocess` can also be used directly. They create
`ObjectPrediction` objects only for the output and hand predictions with masks to SAHI. Importing FastPiPo changes
nothing in SAHI until `register()` is called.

## supervision

Turn the slicer's own filter off and merge afterwards:

```python
import supervision as sv
import fastpipo.supervision as fsv

slicer = sv.InferenceSlicer(callback=callback, slice_wh=(512, 512), overlap_wh=(100, 100),
                            overlap_filter=sv.OverlapFilter.NONE)
detections = fsv.with_nmm(slicer(image), threshold=0.5, overlap_metric="IOS")
# equals InferenceSlicer(..., overlap_filter=sv.OverlapFilter.NON_MAX_MERGE, iou_threshold=0.5, overlap_metric="IOS")
```

- `fsv.with_nms`, `with_nmm`, `with_soft_nms` and `with_fusion` take the arguments of the `Detections` methods and return the same
  `Detections` (tracker ids, `data` and metadata included), also for oriented boxes and masks.
- Integer boxes, mixed float dtypes and other unusual inputs are passed to supervision's own method.
- supervision sorts equal scores unstably; FastPiPo uses SAHI's tie rule, so the two agree whenever scores are
  distinct.
- The module also has array versions of `box_soft_non_max_suppression`, `oriented_box_soft_non_max_suppression` and
  `box_weighted_box_fusion`; `fpp.merge_tiles(..., method="soft_nms")` and `method="wbf"` work on per-tile arrays.

## See also

- Notebook: [tiled-detection](../examples/tiled-detection.ipynb), a photo on 640 px tiles with yolo26n, merged on
  your own runtime, inside SAHI and after supervision's slicer.
- [Ultralytics tiling](ultralytics-tiling.md) for the layout and merge of `model.predict(tile=...)`.
- API: [tiling](../api/tiling.md), [merging](../api/merge.md), [SAHI adapter](../api/sahi.md),
  [supervision adapter](../api/supervision.md).
