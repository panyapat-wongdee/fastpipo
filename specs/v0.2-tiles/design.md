# Design: v0.2 — tile cutting utilities

## Intent

`fpp.merge_tiles` takes per-tile detections plus `tile_offsets`, but FastPiPo cannot produce those offsets. The only
array-native example (`benchmarks/python/array_native_sliced.py`) gets them from `sahi.slicing.slice_image`, so a user
who wants the array-native path still needs SAHI installed or must reimplement its tiling. v0.2 closes that gap: compute
the tile layout of SAHI or supervision exactly, hand out crops of the image, and feed the offsets straight into
`merge_tiles`. With v0.2, a SAHI-free and supervision-free tiled pipeline is: tiles from FastPiPo, inference by the user,
merge by FastPiPo.

Why exact: FastPiPo's promise is "same result as SAHI". A tile shifted by one pixel changes what the model sees, so the
detections differ and users cannot compare against their old pipeline. The golden tests would also lose their meaning.

## Goals

- Tile layouts identical to SAHI 0.14.1 `get_slice_bboxes` (including `auto_slice_resolution`) and to supervision 0.32.3
  `InferenceSlicer._generate_offset`, selected by `semantics="sahi"` (default) or `"supervision"`, as in `merge_tiles`.
- Offsets in exactly the form `merge_tiles` accepts, with no conversion by the user.
- Crops as zero-copy views of the input image.
- Golden tests against both references; semantics written down in `docs/semantics.md`.
- Release 0.2.0, including the two release items already logged in `docs/decisions.md` (musllinux wheels, TestPyPI
  rehearsal).

## Non-goals

- Speed as a selling point. Day 2 measured the `slice` stage at 0.11 ms and 0.14 ms of 58 ms and 185 ms per image
  (`benchmarks/results/spike_day2/array_native_breakdown.json`). v0.2 measures its own functions once and records the
  numbers; there is no speed gate.
- Resize, letterbox, normalization, color conversion, or batching tiles into one array (fused preprocessing is v0.4 and
  cuttable; tile sizes can differ at image edges, so stacking is not always possible).
- Running inference or calling a model (out of scope for v1).
- Reading files, PIL images, EXIF handling, or rasterio windowed datasets. Input is an array the user already holds.
- A C++ implementation. Tile counts are tens to hundreds and the work is integer arithmetic; Python is enough, and the
  Python API would not change if the code later moved to C++.
- Slicing COCO annotations (`slice_coco`, `min_area_ratio`) or exporting tiles to disk.
- Running the full-image prediction (`perform_standard_pred`). `Tiles.with_full_image()` only appends the tile so the
  user's full-image detections can be merged (see API).

## Anti-goals

- Any tile layout (the `xyxy` rectangles and their order) that differs from the reference for any valid input of the
  reference, even on edge cases (image smaller than a tile, zero overlap, auto resolution). A mismatch is a bug, not a
  documented difference. This covers tile positions only: SAHI's channel conversions in `read_image_as_pil` (CHW to HWC,
  grayscale or 1-channel to 3 channels, RGBA to RGB) are preprocessing and are not reproduced (developer decision).
- A new required dependency. SAHI and supervision stay test-only; the tiling code imports neither.

## Constraints

- Python 3.10+, NumPy 1.26 and 2.x, no new dependencies.
- Code lives in the Python package; benchmark code in `benchmarks/python/`.
- Image shapes follow the project convention `(height, width)`, as `merge_tiles(full_shape=...)` does.
- All files in English. Update `.kiro/steering/structure.md` when files are added.

## Approaches

| Approach | Trade-off | Outcome |
| --- | --- | --- |
| A. Python/NumPy in the package | Smallest; exact match is easiest because the integer and float arithmetic is the same Python arithmetic the references use; C++ users cannot call it | **Chosen by the developer** |
| B. C++ core plus a binding | C++ users get it; no measurable speed gain (0.1 ms today); two layers of code and tests; must replicate Python's `int(ratio * size)` rounding | Rejected |
| C. Call SAHI or supervision lazily | Zero risk of mismatch, but users still need those libraries, which defeats the purpose | Rejected |

## Reference behavior (to be re-verified against the installed pinned versions)

The rules below were read from the SAHI and supervision sources at the pinned tags. The builder re-reads the installed
`sahi==0.14.1` and `supervision==0.32.3` (installed in the `fastpipo-spike` conda environment, not in the default
Python) before writing code and records any difference.

### SAHI `get_slice_bboxes(image_height, image_width, slice_height, slice_width, auto_slice_resolution, overlap_height_ratio, overlap_width_ratio)`

- If both slice sizes are given: ratios ≥ 1.0 raise; `None` ratios mean 0.2; `y_overlap = int(ratio_h * slice_height)`,
  `x_overlap = int(ratio_w * slice_width)`. Otherwise, if `auto_slice_resolution`, sizes and overlaps come from
  `get_auto_slice_params(height, width)`; otherwise it raises.
- Row-major loop (rows outer, columns inner). In each step `x_max = x_min + slice_width`, `y_max = y_min + slice_height`;
  if either exceeds the image, both are clamped to the image and the start is moved back:
  `x_min = max(0, x_max - slice_width)`, `y_min = max(0, y_max - slice_height)`. The next column starts at
  `x_max - x_overlap`; the next row at `y_max - y_overlap`. The loops stop once `x_max` / `y_max` reach the image size.
- Port the loop literally, including the in-loop mutation of `y_min` in the last row.
- `get_auto_slice_params`: `factor` = largest `n` with `2**n < height * width` (computed as in `calc_resolution_factor`);
  `factor <= 18` low (one tile of the whole image, overlap = tile size), `18 < factor < 21` medium,
  `21 <= factor < 24` high, else ultra-high; orientation from width vs height; split counts and ratios from
  `calc_ratio_and_slice` and `calc_slice_and_overlap_params` (`slice_height = height // split_col`,
  `slice_width = width // split_row`, overlaps `int(size * ratio)`). Note the source's branch conditions overlap at
  exactly 18 and 21; port them as written.
- `slice_image` rejects images with zero height or width and crops `image[y1:y2, x1:x2]` (a view of the array it read).

### supervision `InferenceSlicer._generate_offset(resolution_wh, slice_wh, overlap_wh)`

- Sizes and overlaps are integer pixels, given as `(width, height)`; an `int` means both. Overlaps must be ≥ 0 and
  smaller than the slice size (`_validate_overlap`); sizes are validated by `_normalize_slice_wh`.
- Per axis: if `image_size <= slice_size`, starts are `[0]`. If `stride == slice_size` (zero overlap), starts are
  `arange(0, image_size, stride)` and edge tiles are smaller. Otherwise starts are `arange(0, image_size - slice_size,
  stride)` plus `image_size - slice_size` if it is not already last.
- Tiles are `meshgrid(x_starts, y_starts)` (rows outer), ends `clip(start + size, 0, image_size)`.
- Crops come from `supervision.utils.image.crop_image(image, xyxy)`; the builder checks whether it is a plain slice view.

## Design

### API (developer-approved direction; names are the designer's call)

```python
tiles = fpp.tile_grid(image.shape[:2], 512, overlap_ratio=0.2)          # semantics="sahi" by default
crops = fpp.crop_tiles(image, tiles)                                    # list of views
# ... user runs the model on crops, concatenates boxes/scores/class_ids, counts per tile ...
result = fpp.merge_tiles(boxes, scores, class_ids, counts, tiles)      # semantics and full_shape from tiles
```

- `image_shape`: exactly `(height, width)`, two positive integers. A longer tuple raises `ValueError`, so a CHW
  `image.shape` cannot be misread as `(C, H)`.
- `tile_size`: `int` (square) or `(height, width)`. `None` is allowed only with `semantics="sahi"` and means SAHI's
  `auto_slice_resolution`.
- Overlap units are explicit so a value cannot be read in the wrong unit: `semantics="sahi"` takes `overlap_ratio`
  (float or `(h, w)`, default 0.2, as SAHI); `semantics="supervision"` takes `overlap_px` (int or `(h, w)`, default 100,
  as `InferenceSlicer`). Passing the other unit raises `ValueError` naming the right parameter. Overlap is ignored, as in
  SAHI, when `tile_size=None`.
- Returns a small immutable result `Tiles` with `xyxy` `(T, 4)` int64 (`x1, y1, x2, y2`, row-major order as the
  reference), `offsets` `(T, 2)` int64 (`xyxy[:, :2]`, the `tile_offsets` of `merge_tiles`), and `image_shape`
  `(height, width)`, `semantics` (the layout rule used), and `has_full_image` (bool). `len(tiles)` is T.
- `tiles.with_full_image()` returns a new `Tiles` with one more tile `(0, 0, width, height)` appended last, matching
  SAHI's `perform_standard_pred` order and what `merge_tiles` already expects. Calling it twice raises.
- `crop_tiles` returns a list of views `image[y1:y2, x1:x2]` for `layout="hwc"` (or 2-D `HW`) and
  `image[..., y1:y2, x1:x2]` for `layout="chw"`. It uses only basic slicing, so it also works on torch or CuPy tensors
  without importing them. It checks that the image's spatial shape equals `tiles.image_shape`.

### `merge_tiles` accepts `Tiles` (developer decision; changes the v0.1 API, backward compatible)

- `tile_offsets` may be a `Tiles`. Then the offsets are `tiles.offsets`, and `len(tile_counts)` must equal `len(tiles)`.
- `semantics` default changes from `"sahi"` to `None`: `None` means `tiles.semantics` when a `Tiles` is given, otherwise
  `"sahi"`, so every v0.1 call behaves as before. An explicit `semantics` is still honored (tiling one way and merging
  the other is a valid choice).
- `full_shape` is filled in from `tiles.image_shape` when the resolved semantics is `"sahi"` and left `None` for
  `"supervision"`. Passing `full_shape` together with a `Tiles` raises `ValueError` (the shape is already in `tiles`).
- `fpp.sahi` / `fpp.supervision` adapters are unchanged.
- Add a `docs/decisions.md` row for this API change.

### Validation

- Follow the reference's errors for values the reference rejects (ratio ≥ 1, overlap ≥ tile size, negative overlap,
  zero-sized image) with `ValueError`.
- Also reject values the references accept but that make no sense, and record each in `docs/semantics.md` as a
  FastPiPo restriction: non-positive tile sizes, negative ratios, non-integer pixel values, non-finite numbers. These are
  inputs where the reference loops forever, leaves gaps, or fails later.

### Files

- `python/fastpipo/_tiling.py`: `Tiles`, `tile_grid`, `crop_tiles`, the two layout rules, SAHI's auto parameters.
- `python/fastpipo/_tiles.py`: `merge_tiles` accepts `Tiles` (above).
- `python/fastpipo/__init__.py`: export `Tiles`, `tile_grid`, `crop_tiles`; version 0.2.0 (`pyproject.toml` too).
- `docs/semantics.md`: a "Tile layout" section with both rules, the FastPiPo restrictions, and the statement that
  `crop_tiles` does not convert channels as SAHI's `slice_image` does.
- `docs/architecture.md`, README (SAHI-free array-native example, including the full-image tile), CHANGELOG,
  `.kiro/steering/structure.md`, `docs/decisions.md` rows for the decisions made here.

### Tests

- `tests/python/test_tiling_cases.py` and `test_tiling_validation.py`: hand-checked layouts, edge cases, errors, crop
  views (`np.shares_memory`), `layout="chw"`, `with_full_image`, `merge_tiles` with `Tiles` for both semantics
  (equal to the same call with explicit offsets, semantics and `full_shape`), explicit semantics override, the
  `full_shape`-plus-`Tiles` error, and unchanged v0.1 behavior when `semantics` is omitted without `Tiles`.
- `tests/python/golden/test_tiling_golden.py`: hypothesis over image sizes 1–10,000 per side, tile sizes, ratios and
  pixel overlaps, comparing `xyxy` exactly against `sahi.slicing.get_slice_bboxes` and
  `InferenceSlicer._generate_offset` (a private method, acceptable because the version is pinned); a sweep over image
  sizes that hits every auto-resolution branch and both boundary factors; crops equal to `slice_image(...).images` and
  `crop_image` for 3-channel HWC uint8 input only (the case where SAHI converts nothing).

### Benchmark (record only)

- `benchmarks/python/bench_tiling.py`: `tile_grid` + `crop_tiles` against SAHI `slice_image` (numpy input) and
  supervision `_generate_offset` + `crop_image`, on the step 0 image sizes and the 2×2 / 4×4 mosaics. Median and p95,
  machine and versions, in `benchmarks/results/v0.2/README.md`. No pass/fail threshold.

### Release 0.2.0

- Remove the `*-musllinux_*` skip in `pyproject.toml` (decision of 1 Dec 2026).
- Before tagging: run `release.yml` with `target=testpypi` on version 0.2.0 or `0.2.0.dev1`, install from TestPyPI,
  then tag (decision of 1 Dec 2026). The developer pushes and tags; CI results are seen only after the push.

## Left to the builder

- Internal structure of `_tiling.py`, the exact `Tiles` type (frozen dataclass or NamedTuple), error message wording.
- Hypothesis strategy bounds beyond those above, as long as test time stays reasonable in CI.
- Whether `array_native_sliced.py` gains an option to use `fpp.tile_grid` (not required).
