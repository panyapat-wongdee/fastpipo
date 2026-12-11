# Implementation plan: v0.3 — oriented bounding boxes (OBB)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fpp.nms`, `fpp.greedy_nmm`, `fpp.merge_tiles` and `fastpipo.supervision.with_nms` / `with_nmm` accept
`(N, 4, 2)` oriented boxes and reproduce supervision 0.32.3 bit for bit; release as 0.3.0.

**Architecture:**
- A new `ObbGeometry<T>` in the C++ core ports supervision's polygon overlap exactly. The shared driver
  (`src/core/merge.cpp`) runs NMS and greedy NMM phase 1 on it, using the grid on corner envelopes.
- Python merges the corners, `xyxy` and score of each multi-member group with the same NumPy calls supervision makes.

**Tech Stack:** C++17, nanobind, Catch2, Python 3.10+, NumPy 1.26/2.x, pytest, hypothesis; reference
`supervision==0.32.3`.

**Spec:** `.kiro/specs/v0.3-obb/design.md` (approved 2 Dec 2026). Read it, especially "Reference behavior" and
"Exactness plan", before every task.

## Global Constraints

- Environment: `~/miniforge3/envs/fastpipo-spike/bin/python`, with fastpipo installed editable and supervision 0.32.3
  installed there.
- Rebuild after C++ changes: `~/miniforge3/envs/fastpipo-spike/bin/python -m pip install -e . --no-build-isolation -q`.
- C++ tests:
  `cmake -S . -B build/cpp -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF && cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure`.
- Full Python suite: `~/miniforge3/envs/fastpipo-spike/bin/python -m pytest -q -p no:cacheprovider tests/python`.
  - It must pass after every task that changes code.
  - The HBB tests must pass unchanged; never edit an HBB expectation to make OBB work.
- Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`.
  - Never change git config, push or tag.
  - Check the diff for secrets.
- No new runtime dependency (no shapely, no OpenCV).
- Core C++ includes no Python headers.
- `-ffp-contract=off` (already in `CMakeLists.txt`) must stay.
- SAHI semantics on OBB raises `ValueError` naming `semantics="supervision"` or "pass the axis-aligned envelopes".
- `fpp.nmm` on OBB raises.
- `(N, 8)` input is not accepted.
- Convexity is not checked.
- Exactness:
  - Golden comparisons use `np.array_equal` (dtype included), with no tolerance and no near-threshold exemption.
  - Scores are distinct per bucket (`datasets.distinct_scores`), because supervision sorts with an unstable `argsort`.
- Copying supervision code is allowed only with its MIT notice. Prefer reimplementing the documented operation sequence.
- DOTA images, labels and model weights are never committed. Results cite DOTA (Xia et al., CVPR 2018) and state its
  academic-use-only license.
- English only. Add only the tests listed here.

## Review Focus

1. **Equal envelopes, different rotation.** Two boxes with identical envelopes but rotated ±30° in opposite directions
   (an X shape) overlap far less than their envelopes. NMS must keep both at IoU 0.5, as supervision does. Pinned in
   Task 3 (`test_obb_x_shape_not_suppressed`).
2. **Large origins.** Boxes near x = 2^20 px in float32: the pair-origin translation must give the same bits as
   supervision. Pinned in Task 1 (golden metric sweep includes origins up to 2^20) and Task 3 (`large_origin` dataset).
3. **Zero-area quads.** All four corners equal, or collinear corners: overlap 0. They never merge and never suppress,
   and they come back unchanged. Pinned in Task 3 (`test_obb_degenerate_quads`).
4. **Corner order.** Clockwise and counter-clockwise corner lists of the same rectangle give the same supervision
   results. The clip orientation sign handles it, but the merged-corner angle depends on the first edge. Pinned in
   Task 3 (`test_obb_winding_matches_supervision`).
5. **Mixed dtypes in the adapter.** float64 `confidence` with float32 corners must delegate, because rounding the
   scores could reorder them. Pinned in Task 5 (`test_obb_mixed_dtype_delegates`).

---

### Task 1: `ObbGeometry` and its overlap metric

**Files:**
- Create: `include/fastpipo/geometry/obb.hpp`
- Modify: `src/bindings/module.cpp` (private test entry `_obb_metric_f32` / `_obb_metric_f64`)
- Create: `tests/cpp/test_obb.cpp`
- Modify: `tests/cpp/CMakeLists.txt` (add `test_obb.cpp`)
- Create: `tests/python/golden/test_obb_metric_golden.py`
- Modify: `benchmarks/datasets/synthetic.py` (add `obb_clustered`)

**Interfaces:**
- Produces:
  - `template <typename T> class ObbGeometry` in namespace `fastpipo`, with:
    - `static constexpr std::size_t kStride = 8;`
    - `using SvMetric = double;`
    - `explicit ObbGeometry(const T* corners, std::size_t n)`: corners are `n * 8` values, `(x0, y0, ..., x3, y3)` per
      box. It precomputes the envelopes and float64 areas.
    - `const T* grid_boxes() const`: `n * 4` envelopes `(min x, min y, max x, max y)` in T.
    - `bool overlaps(i, j) const`: strict envelope overlap (`min(x2) > max(x1) && min(y2) > max(y1)`).
    - `double area(i) const`
    - `double metric_sv(std::size_t subject, std::size_t clip, Metric m) const`: supervision's overlap with that
      operand order, clipped to `[0, 1]`; 0 when the envelopes do not overlap.
    - `static void tie_key(const T* box, T out[4])`: the envelope.
  - `HbbGeometry<T>` gains `using SvMetric = float;`, `const T* grid_boxes() const` (returns the boxes), and
    `static void tie_key(const T* box, T out[4])` (copies the box). The existing members are unchanged.
  - `_core._obb_metric_f32(subject, clip, metric) -> ndarray[float64]` and `_obb_metric_f64(...)`. Both take
    `(P, 4, 2)` arrays, compute pair p with `subject[p]` as subject, and are private and test-only.
  - `benchmarks/datasets/synthetic.py`:
    `obb_clustered(n, num_classes=3, image_wh=(4000, 3000), seed=0) -> tuple[corners (n, 4, 2) float64, scores (n,), class_ids (n,)]`.
    It generates rotated rectangles in clusters with duplicates and jitter, angles uniform in [−90°, 90°] plus exact
    0°, 45° and 90° cases, and sizes 8–200 px.

- [ ] **Step 1: Re-verify the reference.** Read the installed supervision 0.32.3 `_polygon_areas`, `_aabb_envelopes`,
  `_overlapping_envelope_pairs`, `_oriented_box_pair_intersections`, `oriented_box_iou_batch`,
  `_intersect_convex_convex`, `_contour_area` and `_cross`, and compare them with the design.
  - Also determine empirically, against `_polygon_areas`, the exact float64 summation order NumPy uses for
    `cross.sum(axis=1)` over 4 terms. Do not assume left to right.
  - Expected: the design matches. Otherwise follow the stop rule: write a minimal reproduction, update `design.md`,
    then continue.

- [ ] **Step 2: Write the failing C++ tests** in `tests/cpp/test_obb.cpp`.
  - Two identical axis-aligned 10 × 10 squares give IoU 1.0.
  - A square `[0,10]²` against `[5,15]×[0,10]` gives IoU exactly `50.0 / 150.0`.
  - A square rotated 45° centred inside a larger axis-aligned square gives IoS 1.0, and IoU equals its area divided by
    the large area.
  - Disjoint envelopes give 0 and `overlaps == false`.
  - Edge-touching squares give 0.
  - A degenerate quad (four equal points) gives area 0 and metric 0.
  - `grid_boxes()` returns the envelopes.

- [ ] **Step 3: Write the failing golden test** `test_obb_metric_golden.py::test_metric_matches_supervision`.
  - Use hypothesis or `obb_clustered` pairs (n = 300), float32 and float64, with origins shifted by
    {0, 1000.5, 2^20}, and IoU and IoS.
  - For every pair `(a, b)`, assert that `_core._obb_metric_*(a, b, m)` equals
    `oriented_box_iou_batch(A, B, m)[p, q]` bit for bit, where A and B are **different** array objects (no
    self-comparison shortcut, so A is the subject).
  - Add a second test for the self-comparison order: `oriented_box_iou_batch(X, X)` with the same object, row < col,
    equals `_obb_metric(X[row], X[col])`.

- [ ] **Step 4: Run both and confirm they fail.** Expected: compile errors or missing symbols.

- [ ] **Step 5: Implement `ObbGeometry`** following the design's "Overlap" rules exactly.
  - Per-box origin = envelope min in T. The local polygon is `float(corner − origin)`, with the subtraction in T.
  - Per pair: `pair_origin = min(origin_s, origin_c)` in T, `offset = float(origin − pair_origin)` in T, then
    `poly = local + offset` in float arithmetic.
  - Clip with Sutherland–Hodgman in double, with the orientation sign from the clip polygon's signed area.
  - On a crossing, add `prev + f * dir`, with the multiply and the add as separate operations (FMA is off).
  - Drop consecutive duplicates and a closing duplicate. Compute the area with the `cv2.contourArea` term order and a
    sequential sum.
  - Box areas follow `_polygon_areas`, with the summation order found in Step 1.
  - Use no heap allocation per pair: fixed buffers (at most 8 vertices after 4 clips of a quad; size them at 16).

- [ ] **Step 6: Add the private bindings and the `obb_clustered` generator; rebuild.**

- [ ] **Step 7: Run the C++ tests and the golden metric tests.** Expected: all pass.

- [ ] **Step 8: Run the full Python suite.** Expected: all pass.

- [ ] **Step 9: Commit** with the message `feat(core): ObbGeometry with supervision's polygon overlap`.

### Task 2: driver support for OBB (NMS and greedy NMM, supervision semantics)

**Files:**
- Modify: `src/core/merge.cpp`, `include/fastpipo/merge.hpp`, `src/bindings/module.cpp`
- Test: `tests/cpp/test_merge.cpp`

**Interfaces:**
- Consumes: `ObbGeometry<T>` and the `HbbGeometry` additions from Task 1.
- Produces:
  - `merge<ObbGeometry<T>, T>` instantiated for float and double. `MergeResult<T>::boxes` holds `K * kStride` values.
  - For OBB greedy NMM, the result holds the keepers' own corners and scores; members are flagged `merged = 1`.
    Python replaces the merged rows (Task 3).
  - `merge` throws `std::invalid_argument` for OBB with `Semantics::Sahi` or `Method::Nmm`, or with `Phase2Input`.
  - `_core.run_obb_f32` / `run_obb_f64` have the same arguments as `run_f32` minus `recheck_members` and the phase 2
    pair. `boxes` is `(N, 4, 2)` C-contiguous. They return
    `(boxes (K, 4, 2), scores, class_ids, keep, indptr, indices, merged)`.

- [ ] **Step 1: Write the failing C++ tests** in `test_merge.cpp`.
  - An OBB NMS on 3 rotated boxes: A and B overlap with IoU > 0.5 and C is in the X shape against A. Expected keep is
    {A, C} in ascending input order.
  - OBB greedy NMM on the same boxes gives groups `[A: B]`, `[C]`.
  - OBB with `Semantics::Sahi` throws, and so does `Method::Nmm`.
  - Brute force and the grid agree on 500 `obb_clustered`-like boxes generated in C++ (or loaded from a fixed array).

- [ ] **Step 2: Run and confirm they fail.**

- [ ] **Step 3: Generalize the driver without changing HBB behavior.**
  - **Stride.** Every place that copies 4 box values (`nms_phase2`, `reorder_rows`, the phase 2 output) uses
    `Geometry::kStride`.
  - **Rank.** The tie-break is score descending, then `Geometry::tie_key` ascending, then input index.
  - **Grid.** Build the grid from `geom.grid_boxes()`. Disable the area-ratio filter for OBB (ledger it as a ruling:
    correctness first).
  - **supervision greedy NMM match.** Call `geom.metric_sv(q, p, m)`, with the candidate as subject and the keeper as
    clip (HBB `metric_sv` is bit-symmetric, so its results do not change). Compare `m >= static_cast<SvMetric>(thr)` and
    `m > 0`.
  - **supervision NMS match.** Call `geom.metric_sv(p, q, m)` and compare `static_cast<double>(m) > threshold`.
  - **OBB greedy NMM phase 2.** Emit the keeper rows with members flagged as merged and no box or score computation.
  - **Construction.** `ObbGeometry` takes `n`, so construct the geometry through a small helper, or give `HbbGeometry`
    an ignored `n` parameter.

- [ ] **Step 4: Add the bindings and rebuild. Run the C++ tests.** Expected: all pass.

- [ ] **Step 5: Run the full Python suite.** Expected: all pass, with HBB unchanged.

- [ ] **Step 6: Commit** with the message `feat(core): NMS and greedy NMM on oriented boxes`.

### Task 3: Python API for OBB (`nms`, `nms_result`, `greedy_nmm`)

**Files:**
- Modify: `python/fastpipo/_api.py`, `python/fastpipo/_result.py`
- Create: `python/fastpipo/_obb.py` (corner merge in NumPy)
- Modify: `docs/semantics.md` (new section `semantics="supervision"` on OBB)
- Test: `tests/python/test_obb_cases.py`, `tests/python/test_obb_validation.py`,
  `tests/python/golden/test_obb_supervision_golden.py`, `tests/python/property/test_obb_properties.py`

**Interfaces:**
- Consumes: `_core.run_obb_f32/f64` (Task 2), `datasets.obb_clustered` (Task 1).
- Produces:
  - `MergeResult` gains `xyxy: np.ndarray | None = None`: `(K, 4)` for OBB results, None for HBB.
  - `nms`, `nms_result`, `greedy_nmm` and `nmm` take `semantics=None`. It resolves to `"sahi"` for `(N, 4)` and
    `"supervision"` for `(N, 4, 2)`. An explicit value is validated as before.
  - `greedy_nmm(..., xyxy=None)`: OBB only. It is `(N, 4)` score weights; the default is the corner envelopes.
  - `_obb.merge_groups(corners, xyxy, scores, result) -> MergeResult`: fills the merged rows of a core result.
- Errors (`ValueError`):
  - OBB with `semantics="sahi"`: the message contains `semantics='supervision'` and `axis-aligned envelopes`.
  - `nmm` with OBB.
  - `xyxy=` with HBB boxes, or with the wrong shape, or non-finite.
  - The shape error for anything that is neither `(N, 4)` nor `(N, 4, 2)` lists both shapes.

- [ ] **Step 1: Write the failing tests.**
  - `test_obb_cases.py`:
    - `test_obb_x_shape_not_suppressed`: two 100 × 20 rectangles sharing a centre, rotated +30° and −30°, scores 0.9
      and 0.8. `fpp.nms(..., threshold=0.5)` keeps both, `fpp.nms` on their envelopes keeps one, and
      `fpp.greedy_nmm(..., metric="iou")` gives two singleton groups.
    - `test_obb_degenerate_quads`: a point quad and a collinear quad among normal boxes are never members and never
      suppress. The output rows are unchanged.
    - `test_obb_semantics_default`: `fpp.nms(obb, s)` equals `fpp.nms(obb, s, semantics="supervision")`, and an HBB
      call without semantics equals `semantics="sahi"`.
    - `test_obb_result_shapes`: `greedy_nmm` gives `boxes.shape == (K, 4, 2)` and `xyxy.shape == (K, 4)`, and
      `xyxy` equals the corner envelope for every row. HBB results have `xyxy is None`.
    - `test_obb_empty`: N = 0 gives an empty result with boxes shape `(0, 4, 2)`.
  - `test_obb_validation.py`: the errors listed above, and NaN in the corners.
  - `golden/test_obb_supervision_golden.py`: `obb_clustered` with n ∈ {200, 1000}, float32 and float64, thresholds
    {0.0, 0.3, 0.5, 1.0}, IoU and IoS, class-aware and class-agnostic, plus a `large_origin` variant (all corners
    + 2^20). Scores distinct per bucket.
    - `test_obb_nms_matches_supervision`: the mask from `oriented_box_non_max_suppression(predictions, corners, thr, metric)`
      equals the `fpp.nms` keep set.
    - `test_obb_greedy_nmm_matches_supervision`: for groups from `oriented_box_non_max_merge`, merged through
      `_merge_detection_group` on single-row `Detections` (`xyxy` = envelopes, `data["xyxyxyxy"]` = corners), compare
      against `fpp.greedy_nmm`. Corners, `xyxy`, scores and classes must be `array_equal` per group, in supervision's
      output order.
    - `test_obb_winding_matches_supervision`: the same data with the corner order reversed (counter-clockwise).
  - `property/test_obb_properties.py`:
    - The NMS output is a subset of the input.
    - Greedy NMM groups are disjoint and cover every input index once.
    - `pair_search="grid"` equals `"brute_force"`.
    - A random input permutation gives the same result after tie-break sorting.

- [ ] **Step 2: Run them and confirm they fail.**

- [ ] **Step 3: Implement.**
  - **Input.** `_prepare_boxes` returns OBB arrays (`(N, 4, 2)`, the same dtype and contiguity policy), and
    `_merge_impl` dispatches to `run_obb_*`.
  - **Group merge.** `_obb.merge_groups` loops over groups with more than one member, in group order
    `[keeper, members...]` (core order equals supervision's on distinct scores), and computes:
    - Score: `areas` from the weight `xyxy` rows exactly as `_merge_detection_group` does (widen to
      `promote_types(dtype, float64)`, `w * h`). Then `float(np.dot(areas, conf64) / total)` cast to float32, or the
      keeper's score when `total <= 0`.
    - Corners: the `_merge_obb_corners` operation sequence (translate by the winner's first corner in float64, scalar
      `float(np.arctan2(...))`, `np.cos` / `np.sin` on Python floats, `(M, 2) @ (2, 2)` matmuls, add the origin back,
      `astype(input dtype)`).
    - `xyxy`: the min/max of the merged corners.

    Keep a per-group loop. Measure batching only if the benchmark in Task 6 shows the loop matters, and then only if it
    stays bit-identical.
  - **Scores dtype.** Result scores are in the boxes dtype, as for HBB.

- [ ] **Step 4: Document** the OBB rules, the two differences (tie order, integer corners) and the corner merge in
  NumPy in `docs/semantics.md`, section `## semantics="supervision" on OBB (verified on supervision 0.32.3)`.

- [ ] **Step 5: Run the new tests, then the full suite.** Expected: all pass.

- [ ] **Step 6: Commit** with the message `feat: NMS and greedy NMM on oriented boxes (supervision semantics)`.

### Task 4: `merge_tiles` on OBB

**Files:**
- Modify: `python/fastpipo/_tiles.py`
- Test: `tests/python/test_merge_tiles.py`, `tests/python/golden/test_obb_supervision_golden.py`

**Interfaces:**
- Consumes: the OBB path of `_merge_impl` (Task 3); `Tiles` (v0.2).
- Produces: `merge_tiles(boxes=(N, 4, 2), ...)` with `method` in {`"greedy_nmm"`, `"nms"`}.
  - It shifts corners by the per-row offsets with NumPy promotion: `result_type(boxes, offsets)`, float64 if that is
    not a float type.
  - Resolution with `semantics=None`: a `Tiles` gives its semantics, otherwise `"supervision"`. A resolved `"sahi"`
    raises the Task 3 error.
  - `full_shape` raises.

- [ ] **Step 1: Write the failing tests.**
  - `test_merge_tiles.py::test_obb_tiles_equals_shifted_call`: `merge_tiles(corners, s, c, counts, tiles)` with a
    supervision `Tiles` equals `fpp.greedy_nmm(shifted, s, c, semantics="supervision")`, where `shifted` uses float32
    corners plus int64 offsets, so the dtype is float64.
  - `test_obb_tiles_sahi_raises`: a sahi `Tiles` with OBB boxes raises.
  - `test_obb_full_shape_raises`.
  - Golden `test_obb_merge_tiles_matches_slicer_filter`:
    - Synthetic per-slice OBB `Detections` for a `tile_grid(..., semantics="supervision")` layout.
    - Reference: move each slice with supervision's `move_oriented_boxes` / `move_boxes`, concatenate with
      `Detections.merge`, then call `with_nmm` and `with_nms`.
    - FastPiPo: `merge_tiles` on the same raw arrays.
    - Corners, scores and classes must be equal.

- [ ] **Step 2: Run and confirm they fail.**

- [ ] **Step 3: Implement** in `_tiles.py`, in the existing supervision branch, with an OBB dispatch on the boxes
  shape.

- [ ] **Step 4: Run the new tests, then the full suite.** Expected: all pass.

- [ ] **Step 5: Commit** with the message `feat: merge_tiles on oriented boxes`.

### Task 5: supervision adapter on OBB

**Files:**
- Modify: `python/fastpipo/supervision.py`
- Test: `tests/python/golden/test_adapter_supervision.py`

**Interfaces:**
- Consumes: `fpp.nms` / `fpp.greedy_nmm` OBB (Task 3).
- Produces: `with_nms` / `with_nmm` handle `Detections` with `data["xyxyxyxy"]` when all of these hold:
  - the corners are `(N, 4, 2)` float32/float64
  - the `xyxy` and `confidence` dtype rules of the existing `_fast_path` hold, with the corners dtype in place of
    `xyxy` for the confidence rule
  - integer class ids, or class-agnostic
  - no mask

  Otherwise they delegate.

  `with_nmm` output:
  - rows `detections[r.keep]`
  - for merged groups: `xyxy`, `data["xyxyxyxy"]` and `confidence` from the result
  - dtypes as supervision's `Detections.merge` gives them (mirror the existing confidence-dtype rule for `xyxy` and the
    corners)

- [ ] **Step 1: Write the failing tests** in `test_adapter_supervision.py`.
  - `test_obb_with_nms_matches` and `test_obb_with_nmm_matches`: `obb_clustered`, n = 500, float32 and float64, IoU
    and IoS, class-aware and class-agnostic, with extra `data` columns and tracker ids. Compare `fpp.supervision.with_*`
    with `Detections.with_*` field by field, dtypes included.
  - `test_obb_inference_slicer`: a real `InferenceSlicer(callback=..., overlap_filter=NONE)` whose callback returns
    synthetic OBB `Detections` per slice, then `fpp.supervision.with_nmm`. It must equal `InferenceSlicer` with
    `overlap_filter=NON_MAX_MERGE`, and likewise for NMS.
  - `test_obb_mixed_dtype_delegates`: float64 confidence with float32 corners gives a result equal to supervision's
    (the delegated path).

- [ ] **Step 2: Run and confirm they fail.**

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run the new tests, then the full suite.** Expected: all pass.

- [ ] **Step 5: Commit** with the message `feat(supervision): OBB with_nms and with_nmm`.

### Task 6: OBB benchmarks (three levels)

**Files:**
- Create: `benchmarks/python/bench_obb.py`, `benchmarks/results/v0.3/README.md`, `benchmarks/results/v0.3/*.json`

**Interfaces:**
- Consumes: `obb_step0.py` helpers (image loading, mosaics, `predict_tiles`); `bench_common.interleaved`,
  `summarize`, `start_report`, `write_report`, `cuda_sync`.

- [ ] **Step 1: Prepare the data** (outside the repo).
  - Check that `~/datasets/DOTAv1/images/val` exists. It comes from Ultralytics' `DOTAv1.zip`, which is downloaded and
    unzipped in `~/datasets`. If it is missing, resume with
    `curl -L -C - -o ~/datasets/DOTAv1.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip`
    and unzip it.
  - Run a capture pass of `yolo26n-obb` over every val image with the step 0 settings: tile 512, `overlap_px=102`,
    imgsz 640, conf 0.1, batch 8, GPU. Rank the images by raw box count and keep the 6 densest.
  - Save the raw arrays to an ignored work directory, never to the repo. Record the image names and counts in the
    results.

- [ ] **Step 2: Implement `bench_obb.py`** with `--data`, `--dota-val`, `--model`, `--repeats` and `--out`. On DOTA8,
  its mosaics, and the 6 densest val images, it times these three levels, interleaved, median and p95:
  - Kernel: `fpp.nms` / `fpp.greedy_nmm` on the raw corners against `oriented_box_non_max_suppression` /
    `oriented_box_non_max_merge`.
  - Full postprocess: `fpp.supervision.with_nms` / `with_nmm` against `Detections.with_nms` / `with_nmm`.
  - End to end: `InferenceSlicer(overlap_filter=NONE)` plus the adapter, against `InferenceSlicer` with its own filter.
    Both use the same callback (`yolo26n-obb`), threshold 0.5 and IoU.

  Also time the Python corner merge alone (`_obb.merge_groups`) so its share is visible.

- [ ] **Step 3: Run it.** Write the JSON to `benchmarks/results/v0.3/obb.json`. Expected: every image and every level
  present.

- [ ] **Step 4: Write the README.**
  - Include the tables, box counts, machine, library versions and thread counts.
  - Add the DOTA citation and license line.
  - Label the results single-machine.
  - State that correctness is the v0.3 gate and speed is reported only.

- [ ] **Step 5: Commit** with the message `bench: OBB three-level benchmarks vs supervision`.

### Task 7: release 0.3.0 preparation and docs

**Files:**
- Modify: `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp` (version 0.3.0),
  `tests/python/test_greedy_nmm_validation.py` (`test_version`), `CITATION.cff` (version and date), `CHANGELOG.md`,
  `README.md`, `docs/architecture.md`, `docs/decisions.md`, `.kiro/steering/structure.md`, `.kiro/steering/product.md`

- [ ] **Step 1: Write the docs.**
  - README: an OBB example (`fpp.greedy_nmm(corners, scores, class_ids)` and the supervision adapter), the v0.3
    numbers with their limits and the DOTA license line, and the Roadmap.
  - CHANGELOG `0.3.0`: OBB NMS and greedy NMM, `merge_tiles` on OBB, adapter OBB, the `semantics=None` default,
    `MergeResult.xyxy`, and the errors.
  - `architecture.md`: `ObbGeometry`, the operand order, and the corner merge in Python.
  - `decisions.md` rows:
    - SAHI semantics on OBB raises.
    - The `semantics=None` default.
    - Corner merge in NumPy (the arctan2 and matmul findings).
    - No `(N, 8)` format.
    - No convexity check.
    - The area filter off for OBB.
  - `structure.md`: the new files.
  - `product.md`: v0.3 implemented.

- [ ] **Step 2: Bump the version** to 0.3.0 in the files listed. Check the `release.yml` version check reads the
  version the same way.

- [ ] **Step 3: Verify.**
  - Rebuild (editable) and run the C++ tests and the full Python suite.
  - Check that `python -c "import fastpipo; print(fastpipo.__version__, fastpipo._core.version())"` prints `0.3.0 0.3.0`.

- [ ] **Step 4: Commit** with the message `release: prepare 0.3.0`.

- [ ] **Step 5: Hand off to the developer. This step is not done by the agent.**
  - Push and check CI, including the sanitizer job on the new C++ code and `test-arm`. Bit-exactness on aarch64 is the
    first real check of FMA-off for OBB.
  - Run the TestPyPI rehearsal with 0.3.0, install the package from TestPyPI, then push tag `v0.3.0`.
