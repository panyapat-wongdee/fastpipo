# Input rules and API conventions

These rules hold for the native API (`fpp.*`). The drop-ins for SAHI, supervision and ensemble-boxes keep their
library's own handling. Details are in [semantics](../semantics.md#input-validation-of-the-native-api-v09).

## Inputs

- Box shape picks the geometry: `(N, 4)` is xyxy, `(N, 4, 2)` oriented corners; `(N, 2)` segments and `(N, 2, 3)` 3D
  boxes work with `weighted_boxes_fusion` only.
- float32 and float64 C-contiguous boxes are used without a copy; other dtypes become float32, and non-contiguous
  or byte-swapped input is copied. Scores take the dtype of the boxes. Class ids are integers, integer-valued floats or `None`.
- An empty array or list means no detections and returns an empty result.
- NaN or inf raises `ValueError`; an inverted box (x2 < x1) counts as zero area.
- Complex, bool, string and object arrays raise `TypeError`, and so does a boolean option that is not `True` or
  `False`.

## Arguments

- The overlap threshold is always `threshold`, in [0, 1].
- `metric=None` and `semantics=None` pick the default for the function and box shape: greedy NMM and NMM merge on IoS
  with SAHI's rule, everything else uses IoU.
- A wrong Python type raises `TypeError` (`threshold="0.5"`); a right type with a wrong value raises `ValueError`.
- `merge_tiles` takes `tile_counts=` and `tiles=` as keywords; an argument the method does not use raises `TypeError`.
  `tile_grid` pairs need `order="hw"` or `order="wh"`.

## Results

- Every merge function returns `boxes`, `scores`, `class_ids` (`None` when none were given), `keep` and `groups`; in
  `groups` the keeper is the first member of its row. `nms` returns a `MergeResult` too.
- Row order: `greedy_nmm` and `nmm` by ascending class id, `nms` by score across classes (SAHI's `batched_nms`),
  `soft_nms.keep` in input order, fusion results by score.
- Results compare by identity, not by value.
- The package ships `py.typed` and a stub for the extension. Code written for 0.9 or older: see the
  [migration table](../../CHANGELOG.md#migration-from-09).

## See also

- [API reference](../api/index.md).
