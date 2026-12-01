# Implementation plan: v0.2 — tile cutting utilities

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fpp.tile_grid` / `fpp.crop_tiles` / `fpp.Tiles` reproduce SAHI 0.14.1 and supervision 0.32.3 tile layouts
exactly, and `fpp.merge_tiles` accepts a `Tiles`, so a tiled pipeline needs neither library. Release as 0.2.0.

**Architecture:** Pure Python/NumPy in a new module `python/fastpipo/_tiling.py`; no C++ changes. `merge_tiles` in
`_tiles.py` gains a `Tiles` branch that resolves offsets, semantics and `full_shape` before its existing code runs.

**Tech Stack:** Python 3.10+, NumPy 1.26/2.x, pytest, hypothesis; references `sahi==0.14.1`, `supervision==0.32.3`.

**Spec:** `.kiro/specs/v0.2-tiles/design.md` (approved). Read it before every task.

## Global Constraints

- Work in `~/miniforge3/envs/fastpipo-spike` (`~/miniforge3/envs/fastpipo-spike/bin/python -m pytest ...`); fastpipo is
  installed there in editable mode. SAHI and supervision are installed only there.
- Commit after each task with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`.
  Never change git config, never push, never tag. Check the diff for secrets before committing.
- The full suite (`tests/python`, 2481 passed and 8 skipped at the start, about 9 minutes) must pass after every task.
- No new runtime dependencies; `_tiling.py` must not import sahi or supervision.
- Shapes and sizes in the public API are `(height, width)`; supervision's `(width, height)` appears only inside the
  supervision layout code.
- When a reference behaves differently from the design's "Reference behavior" section, stop, write a minimal
  reproduction, and update `design.md` and `docs/semantics.md` before changing code.
- English only. Do not add tests beyond those listed here (project rule: tests only when the spec includes them).

## Review Focus

1. Image smaller than the tile on one axis only (e.g. 300 × 2000 with tile 512): one row of full-width-clamped tiles,
   identical to each reference. Pinned in Task 1 and Task 2 (`test_one_axis_smaller_than_tile`).
2. `image_shape` entries that are NumPy integers (`np.int64(1080)`) or a `torch.Size`-like tuple of ints are accepted;
   `bool` and floats (even integer-valued) are rejected. Pinned in Task 1 (`test_image_shape_integer_types`).
3. `crop_tiles` on an image whose spatial shape differs from `tiles.image_shape` (a resized image, or CHW passed with
   `layout="hwc"`) raises `ValueError` naming both shapes. Pinned in Task 3 (`test_crop_shape_mismatch`).
4. `Tiles` is not mutable through its arrays: writing to `tiles.xyxy` or `tiles.offsets` raises `ValueError` (NumPy
   read-only). Pinned in Task 1 (`test_tiles_read_only`).
5. `merge_tiles` with a supervision `Tiles` and float32 boxes returns float64, exactly like the explicit-offsets call
   (int64 offsets promote, as `InferenceSlicer` does). Pinned in Task 4 (`test_tiles_supervision_dtype`).

---

### Task 1: `Tiles` and the SAHI layout

**Files:**
- Create: `python/fastpipo/_tiling.py`
- Modify: `python/fastpipo/__init__.py` (export `Tiles`, `tile_grid`; `crop_tiles` added in Task 3)
- Modify: `docs/semantics.md` (new section "Tile layout", SAHI part)
- Test: `tests/python/test_tiling_cases.py`, `tests/python/test_tiling_validation.py`,
  `tests/python/golden/test_tiling_golden.py`

**Interfaces:**
- Produces:
  - `class Tiles` (frozen dataclass): `xyxy: np.ndarray` `(T, 4)` int64 read-only; `image_shape: tuple[int, int]`;
    `semantics: str` (`"sahi"` or `"supervision"`); `has_full_image: bool = False`; property `offsets` → `(T, 2)` int64
    read-only view `xyxy[:, :2]`; `__len__` → T. `with_full_image()` is added in Task 3.
  - `tile_grid(image_shape, tile_size=None, *, overlap_ratio=None, overlap_px=None, semantics="sahi") -> Tiles`
  - `_sahi_auto_params(height: int, width: int) -> tuple[int, int, int, int, str]` returning
    `(x_overlap, y_overlap, slice_width, slice_height, resolution)` with `resolution` in
    `{"low", "medium", "high", "ultra-high"}` (the label lets tests prove branch coverage).

- [ ] **Step 1: Verify the reference.** Read `sahi/slicing.py` in the installed sahi 0.14.1 (`get_slice_bboxes`,
  `get_auto_slice_params` and its helpers, `slice_image`, and `read_image_as_pil` in `sahi/utils/cv.py`). Compare with
  the design's SAHI rules. Expected: identical; otherwise follow the Global Constraints stop rule.

- [ ] **Step 2: Write the failing tests.**
  - `test_tiling_cases.py`:
    - `test_sahi_basic`: `tile_grid((1000, 1000), 512, overlap_ratio=0.2).xyxy.tolist() == [[0,0,512,512],[410,0,922,512],[488,0,1000,512],[0,410,512,922],[410,410,922,922],[488,410,1000,922],[0,488,512,1000],[410,488,922,1000],[488,488,1000,1000]]`.
      Before using this list, confirm it once against `get_slice_bboxes(1000, 1000, 512, 512, True, 0.2, 0.2)`. If
      they differ, the reference wins and this list is corrected.
    - `test_sahi_rectangular_tile`: `tile_size=(256, 512)` maps to `slice_height=256, slice_width=512`, and
      `overlap_ratio=(0.1, 0.3)` maps to height 0.1 and width 0.3 (assert against hand-computed rows for a
      600 × 900 image, confirmed once against the reference).
    - `test_one_axis_smaller_than_tile`: `tile_grid((300, 2000), 512)` gives every row `y1 == 0, y2 == 300`.
    - `test_tile_larger_than_image`: `tile_grid((100, 80), 512).xyxy.tolist() == [[0, 0, 80, 100]]`.
    - `test_offsets_and_len`: `offsets` equals `xyxy[:, :2]`, dtype int64, `len(tiles) == xyxy.shape[0]`,
      `tiles.image_shape == (1000, 1000)`, `tiles.semantics == "sahi"`, `tiles.has_full_image is False`.
    - `test_tiles_read_only`: assigning `tiles.xyxy[0, 0] = 1` and `tiles.offsets[0, 0] = 1` raise `ValueError`.
    - `test_image_shape_integer_types`: `(np.int64(1000), np.int32(1000))` gives the same result as `(1000, 1000)`.
  - `test_tiling_validation.py`, each raising `ValueError`:
    - `image_shape` of length 3 (`(3, 1000, 1000)`), zero or negative entries, floats (`1000.0`), `True`.
    - `tile_size` of 0, -1, `(512,)`, `512.0`.
    - `overlap_ratio` of 1.0, 1.5, -0.1, `nan`, `inf`.
    - `overlap_px=10` with `semantics="sahi"`: the message contains `"overlap_ratio"`.
    - an unknown `semantics` value, e.g. `"yolo"`.
  - `test_tiling_validation.py`, other: `tile_size=None` with `overlap_ratio=0.5` is accepted and the overlap is
    ignored. The result equals `tile_size=None` without an overlap.
  - `golden/test_tiling_golden.py` (sahi part):
    - `test_sahi_layout_matches`: hypothesis with height and width in 1–10,000, a square or rectangular tile with each
      side in 16–4,096, and ratios in [0, 0.95] on a 0.01 grid plus 0.2. Use `assume` to cap the estimated tile count
      `ceil(H / stride_h) * ceil(W / stride_w) <= 10_000`, where `stride = size - int(ratio * size)`. Assert
      `tile_grid(...).xyxy.tolist() == get_slice_bboxes(H, W, slice_h, slice_w, True, ratio_h, ratio_w)`.
    - `test_sahi_auto_matches`: for every n in 14..28, every pixel count in `2**n - 1`, `2**n` and `2**n + 1`, and
      aspect ratios 1:1, 2:1 and 1:2, compute integer `(H, W)` with `H * W` near that count. Assert `tile_grid((H, W))`
      equals `get_slice_bboxes(H, W, None, None, True)`.
    - `test_sahi_auto_branches`: across that sweep, the set of `_sahi_auto_params(...)[4]` is all four labels, and the
      sweep includes images with factor exactly 18 and exactly 21.

- [ ] **Step 3: Run them and confirm they fail.** Run
  `~/miniforge3/envs/fastpipo-spike/bin/python -m pytest tests/python/test_tiling_cases.py tests/python/test_tiling_validation.py tests/python/golden/test_tiling_golden.py -q`.
  Expected: an ImportError or AttributeError on `tile_grid`.

- [ ] **Step 4: Implement `Tiles`, `tile_grid` (sahi branch) and `_sahi_auto_params` in `_tiling.py`.**
  - Port SAHI's while-loop and auto-parameter functions literally, using Python ints and floats (`int(ratio * size)`),
    not NumPy.
  - Default `overlap_ratio` is 0.2. Integer checks accept `int` and `np.integer` and reject `bool`.
  - Build `xyxy` with `np.array(..., dtype=np.int64)`; for zero tiles use shape `(0, 4)`. Set
    `flags.writeable = False` before storing it.
  - Leave the supervision branch raising `NotImplementedError` until Task 2. Export from `__init__.py`.

- [ ] **Step 5: Document.** Add to `docs/semantics.md` the section "## Tile layout" with the subsection "### SAHI
  `[verified from sahi 0.14.1: slicing.py]`". It states the rules from the design and lists the FastPiPo restrictions:
  non-positive sizes, negative or non-finite ratios, and non-integer values raise `ValueError`.

- [ ] **Step 6: Run the new tests and then the full suite.** Expected: all pass, with the counts at the start plus the
  new tests.

- [ ] **Step 7: Commit** with the message `feat: tile_grid with SAHI tile layout`.

### Task 2: supervision layout

**Files:**
- Modify: `python/fastpipo/_tiling.py`, `docs/semantics.md`
- Test: `tests/python/test_tiling_cases.py`, `tests/python/test_tiling_validation.py`,
  `tests/python/golden/test_tiling_golden.py`

**Interfaces:**
- Consumes: `Tiles` and `tile_grid` from Task 1.
- Produces: `tile_grid(..., semantics="supervision")` (no new names).

- [ ] **Step 1: Verify the reference.** Read the installed supervision 0.32.3 `InferenceSlicer._generate_offset`,
  `_normalize_slice_wh`, `_normalize_overlap_wh` and `_validate_overlap`, and compare with the design. Check
  `supervision.utils.image.crop_image` for NumPy input: it rounds and clips the coordinates. Confirm that for in-bounds
  integer boxes it returns `image[y1:y2, x1:x2]` and note whether that is a view. Record the finding in `semantics.md`
  in Step 5.

- [ ] **Step 2: Write the failing tests.**
  - Cases:
    - `test_supervision_basic`: `tile_grid((1000, 1000), 512, overlap_px=100, semantics="supervision")` gives x starts
      and y starts `[0, 412, 488]`, rows outer. Confirm once against `_generate_offset((1000, 1000), (512, 512), (100, 100))`.
    - `test_supervision_zero_overlap_edges`: with `overlap_px=0` on 1000 × 1000 and tile 512, the last column is
      `x1 = 512, x2 = 1000`. The edge tile is smaller and does not move back.
    - `test_supervision_default_overlap`: when `overlap_px` is omitted, the result equals `overlap_px=100`.
    - `test_one_axis_smaller_than_tile` (supervision variant): `(300, 2000)`.
    - `test_supervision_rectangular`: `tile_size=(256, 512)` and `overlap_px=(10, 50)` map to `slice_wh=(512, 256)`
      and `overlap_wh=(50, 10)`.
  - Validation (`ValueError`):
    - `tile_size=None`.
    - `overlap_ratio=0.2` with supervision: the message contains `"overlap_px"`.
    - `overlap_px` of -1, `10.5` or `512` (not smaller than the tile).
    - `tile_size=64` with the default overlap of 100, which supervision also rejects.
  - Golden: `test_supervision_layout_matches` uses hypothesis with image sides in 1–10,000, tile sides in 16–4,096 and
    overlap in 0 to tile − 1 per axis, with the same tile-count cap as Task 1. It asserts
    `tile_grid(...).xyxy.tolist() == InferenceSlicer._generate_offset((W, H), (tw, th), (ow, oh)).tolist()`.

- [ ] **Step 3: Run them and confirm they fail** with `NotImplementedError`.

- [ ] **Step 4: Implement the supervision branch.** Follow `_compute_axis_starts`, `meshgrid` with rows outer, and
  `clip`. The default `overlap_px` is 100.

- [ ] **Step 5: Document.** Add "### supervision `[verified from supervision 0.32.3: detection/tools/inference_slicer.py]`"
  under "Tile layout", including the zero-overlap edge rule and the `crop_image` finding.

- [ ] **Step 6: Run the new tests and then the full suite.** Expected: all pass.

- [ ] **Step 7: Commit** with the message `feat: tile_grid with supervision tile layout`.

### Task 3: `crop_tiles` and `Tiles.with_full_image`

**Files:**
- Modify: `python/fastpipo/_tiling.py`, `python/fastpipo/__init__.py` (export `crop_tiles`), `docs/semantics.md`
- Test: `tests/python/test_tiling_cases.py`, `tests/python/test_tiling_validation.py`,
  `tests/python/golden/test_tiling_golden.py`

**Interfaces:**
- Consumes: `Tiles`, `tile_grid`.
- Produces: `crop_tiles(image, tiles: Tiles, *, layout: str = "hwc") -> list`; `Tiles.with_full_image() -> Tiles`.

- [ ] **Step 1: Write the failing tests.**
  - Cases:
    - `test_crop_views`: for a uint8 `(1000, 1000, 3)` image, every crop equals `image[y1:y2, x1:x2]` and
      `np.shares_memory(crop, image)`.
    - `test_crop_hw`: a 2-D image gives 2-D crops.
    - `test_crop_chw`: an image of shape `(2, 3, 1000, 1000)` with `layout="chw"` gives crops `image[..., y1:y2, x1:x2]`.
    - `test_with_full_image`: on a SAHI 1000 × 1000 grid, the result has T + 1 rows, the last row is
      `[0, 0, 1000, 1000]`, `has_full_image is True`, and `semantics` and `image_shape` are unchanged. The original
      `Tiles` is unchanged. The last crop from `crop_tiles` is the whole image.
  - Validation (`ValueError`):
    - `test_crop_shape_mismatch`: a `(500, 500, 3)` image with tiles built for `(1000, 1000)`, and a CHW
      `(3, 1000, 1000)` image with `layout="hwc"`. The message contains both shapes.
    - An unknown `layout`.
    - Calling `with_full_image()` twice.
  - Golden:
    - `test_crops_match_sahi`: for a random uint8 HWC 3-channel image of shape (h, w) in {(720, 1280), (1000, 1000),
      (300, 2000)}, tile 512 and ratio 0.2, `[np.asarray(c) for c in crop_tiles(...)]` equals
      `slice_image(image, slice_height=512, slice_width=512, overlap_height_ratio=0.2, overlap_width_ratio=0.2).images`
      element by element (`np.array_equal`).
    - `test_crops_match_supervision`: for the same images, overlap 100 px, each crop equals
      `crop_image(image, xyxy)`.

- [ ] **Step 2: Run them and confirm they fail.**

- [ ] **Step 3: Implement.**
  - `crop_tiles` uses only basic slicing with Python ints, so torch and CuPy tensors work. It reads the spatial shape
    from `image.shape[:2]` (hwc, or a 2-D image) or `image.shape[-2:]` (chw).
  - `with_full_image` uses `dataclasses.replace` with a new read-only `xyxy`.
  - Docstring of `with_full_image`: SAHI's `get_sliced_prediction` runs the full-image pass only when there is more
    than one slice, so to match SAHI, do not call it on a single-tile `Tiles`.

- [ ] **Step 4: Document.** In `semantics.md` "Tile layout", state that `crop_tiles` returns views and does not convert
  channels the way SAHI's `read_image_as_pil` does (CHW to HWC, grayscale or 1-channel to 3 channels, RGBA to RGB). This
  is a developer decision.

- [ ] **Step 5: Run the new tests and then the full suite.** Expected: all pass.

- [ ] **Step 6: Commit** with the message `feat: crop_tiles and Tiles.with_full_image`.

### Task 4: `merge_tiles` accepts `Tiles`

**Files:**
- Modify: `python/fastpipo/_tiles.py` (`merge_tiles` signature, the start of the body, and the docstring)
- Modify: `docs/decisions.md` (new row)
- Test: `tests/python/test_merge_tiles.py`

**Interfaces:**
- Consumes: `Tiles` (import from `._tiling`).
- Produces: `merge_tiles(boxes, scores, class_ids, tile_counts, tile_offsets, *, full_shape=None, threshold=0.5, method="greedy_nmm", metric=None, class_agnostic=False, semantics=None, recheck_match=True) -> MergeResult`,
  where `tile_offsets` is a `(T, 2)` array or a `Tiles`.

- [ ] **Step 1: Write the failing tests** in `test_merge_tiles.py`. Use random boxes with per-tile counts on a
  `tile_grid((1000, 1000), 512)` grid.
  - `test_tiles_sahi_equals_explicit`: `merge_tiles(..., counts, tiles)` equals
    `merge_tiles(..., counts, tiles.offsets, full_shape=(1000, 1000), semantics="sahi")`. Compare boxes, scores,
    class_ids, keep and groups with `np.array_equal`. Repeat for each method (`greedy_nmm`, `nmm`, `nms`).
  - `test_tiles_supervision_equals_explicit`: the same comparison for a supervision `Tiles` against
    `semantics="supervision"` with no `full_shape`, for the methods supervision allows.
  - `test_tiles_supervision_dtype`: with float32 boxes and a supervision `Tiles`, `result.boxes.dtype == np.float64`,
    the same as the explicit call.
  - `test_tiles_semantics_override`: a supervision `Tiles` with `semantics="sahi"` equals the explicit SAHI call with
    `full_shape=tiles.image_shape`.
  - `test_tiles_with_full_image`: `tiles.with_full_image()` with T + 1 counts equals the explicit call with the
    appended `(0, 0)` offset.
  - `test_tiles_full_shape_error`: a `Tiles` plus `full_shape=(1000, 1000)` raises `ValueError`.
  - `test_tiles_count_mismatch`: `len(tile_counts) != len(tiles)` raises `ValueError`.
  - `test_default_semantics_unchanged`: without a `Tiles` and without `semantics`, the result equals
    `semantics="sahi"`.

- [ ] **Step 2: Run them and confirm they fail.**

- [ ] **Step 3: Implement.**
  - At the top of `merge_tiles`, if `tile_offsets` is a `Tiles`: reject `full_shape`, resolve `semantics` (None means
    `tiles.semantics`), set `full_shape = tiles.image_shape` when the resolved semantics is `"sahi"`, and set
    `tile_offsets = tiles.offsets`.
  - Otherwise, `semantics=None` means `"sahi"`.
  - Keep everything below unchanged.
  - Update the docstring to describe the `Tiles` form and show the three-line pipeline from the design.

- [ ] **Step 4: Log the decision.** Add a row to `docs/decisions.md` dated the day of the change:
  - Topic: "`merge_tiles` accepts `Tiles`".
  - Decision: semantics default `None` (from `Tiles`, else `"sahi"`), `full_shape` from `Tiles` for sahi,
    `full_shape` plus `Tiles` rejected, explicit semantics honored.
  - Rationale: developer request; backward compatible.

- [ ] **Step 5: Run the new tests and then the full suite.** Expected: all pass, and no existing test changed.

- [ ] **Step 6: Commit** with the message `feat: merge_tiles accepts Tiles`.

### Task 5: Benchmark (record only)

**Files:**
- Create: `benchmarks/python/bench_tiling.py`, `benchmarks/results/v0.2/README.md`, `benchmarks/results/v0.2/tiling.json`

**Interfaces:**
- Consumes: `fpp.tile_grid`, `fpp.crop_tiles`; the timing and machine-info helpers in `bench_common.py`, which the
  builder reads first.

- [ ] **Step 1: Implement `bench_tiling.py`.**
  - Arguments: `--shape HxW` (repeatable; default `1080x1920`, `2160x3840`, `4320x7680`), `--repeat`, `--out`.
  - For each shape, build a uint8 HWC 3-channel array and time three variants on it, all with tile 512:
    - FastPiPo: `tile_grid` + `crop_tiles`, SAHI layout with ratio 0.2, and supervision layout with 102 px.
    - SAHI: `slice_image(array, ...)`, plus reading `.images`.
    - supervision: `_generate_offset` + `crop_image` for each tile.
  - Report median and p95 in ms.

- [ ] **Step 2: Run it.** Use `~/miniforge3/envs/fastpipo-spike/bin/python benchmarks/python/bench_tiling.py --out benchmarks/results/v0.2/tiling.json`.
  Expected: the JSON is written and contains every shape and variant.

- [ ] **Step 3: Write the results README.**
  - Include a table, the machine, library versions and thread count.
  - State that there is no speed claim or gate.
  - Label the numbers as single-machine, as the tech rules require.

- [ ] **Step 4: Commit** with the message `bench: tile cutting timings`.

### Task 6: Release 0.2.0 preparation and docs

**Files:**
- Modify: `pyproject.toml` (version `0.2.0`; remove `"*-musllinux_*"` from `skip`, keeping `"cp31?t-*"`),
  `python/fastpipo/__init__.py` (`__version__ = "0.2.0"`), `CHANGELOG.md`, `README.md`, `docs/architecture.md`,
  `.kiro/steering/structure.md`, `.kiro/steering/product.md` (mark v0.2 implemented)
- Test: the full suite

- [ ] **Step 1: Write the docs.**
  - README:
    - In "Arrays (the fast path)", add a SAHI-free example: `tile_grid`, `crop_tiles`, the user's model,
      `with_full_image`, then `merge_tiles(..., tiles)`. Also show the supervision variant.
    - Update "Roadmap".
  - CHANGELOG: add a `0.2.0` section listing the new functions, the `merge_tiles` change, the crop channel note, and
    musllinux wheels.
  - `architecture.md`: add one paragraph on `_tiling.py`.
  - `docs/decisions.md`: add rows for:
    - Approach A, pure Python.
    - The separate `overlap_ratio` / `overlap_px` parameters.
    - `image_shape` limited to exactly `(height, width)`.
    - `crop_tiles` returns views without channel conversion, with golden crops on 3-channel HWC only.
    - `with_full_image`.
    - musllinux wheels added in 0.2.0.
  - `structure.md`: add `_tiling.py`, the tests and the bench files to the tree.
  - Search for leftover "0.1.0" strings that describe the current version (not history) and update them.

- [ ] **Step 2: Bump the version and remove the musllinux skip.** Check that the version check in `release.yml` reads
  the version the same way as before.

- [ ] **Step 3: Verify.**
  - Run the full suite.
  - Reinstall editable (`pip install -e . --no-build-isolation` or the project's documented command) and check that
    `python -c "import fastpipo; print(fastpipo.__version__)"` prints `0.2.0`.
  - Expected: all pass.

- [ ] **Step 4: Commit** with the message `release: prepare 0.2.0`.

- [ ] **Step 5: Hand off to the developer. This step is not done by the agent.**
  - Push.
  - Check CI, including the new musllinux wheel builds.
  - Run `release.yml` manually with `target=testpypi`. TestPyPI already holds 0.1.0, so use 0.2.0, or `0.2.0.dev1`
    if a second rehearsal is needed.
  - Install from TestPyPI, then push tag `v0.2.0`.
