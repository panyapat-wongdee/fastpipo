# Input rules and API conventions

Boxes and scores are numeric arrays or lists of numbers (`TypeError` for complex, bool, string and object arrays), an empty
list means no detections, NaN or inf raises `ValueError`, and boolean options such as `class_agnostic` must be `True` or
`False` (`TypeError` otherwise). The drop-ins for SAHI, supervision and ensemble-boxes keep the library's own handling. Details:
[docs/semantics.md](../semantics.md).

## API conventions (0.10)

- Every merge function returns a result with `boxes`, `scores`, `class_ids` (`None` when you gave none), `keep` and
  `groups`. In `groups` the keeper is always the first member of its row. `nms` returns a `MergeResult` too (`.keep` is
  the index array). Results compare by identity, not by value.
- Rows: `greedy_nmm` and `nmm` list class buckets by ascending class id, `nms` follows SAHI's `batched_nms` (score
  descending across classes), `soft_nms.keep` is in input order, fusion results are sorted by score.
- One threshold name (`threshold`), always in [0, 1]. `metric=None` and `semantics=None` pick the default of the function
  and of the box shape (greedy NMM and NMM merge on IoS with SAHI semantics, everything else on IoU).
- A wrong Python type raises `TypeError` (`threshold="0.5"`, `metric=3`); a right type with a wrong value raises
  `ValueError`.
- `merge_tiles` takes `tile_counts=` and `tiles=` as keywords; a parameter the method does not use raises `TypeError`.
  `tile_grid` pairs need `order="hw"` or `order="wh"`.
- The package ships `py.typed` and a stub for the extension. The migration table from 0.9 is in the [changelog](../../CHANGELOG.md#migration-from-09).

## API reference

- [API reference index](../api/index.md)
