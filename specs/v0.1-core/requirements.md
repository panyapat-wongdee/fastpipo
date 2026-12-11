# Requirements: v0.1 — complete HBB merging, adapters, tests and CI

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

## Introduction

The spike passed its gate (`benchmarks/results/spike_day2/README.md`). v0.1 turns the spike into a usable first release for horizontal boxes (plan §8, scope revised 30 Nov 2026):

- the remaining algorithms: NMS and transitive NMM in sahi mode, NMS and greedy NMM in supervision mode;
- a multi-level grid that removes the mixed-scale slowdown found on day 2;
- `merge_tiles` for all methods, SAHI drop-in classes for GREEDYNMM, NMM and NMS, and a supervision adapter;
- golden tests against SAHI 0.14.1 and supervision 0.32.3, hypothesis property tests, Catch2 C++ tests;
- initial CI, README, architecture document, changelog, version 0.1.0.

Semantics are taken from `.kiro/steering/merge-semantics.md`, which was re-verified against the installed SAHI 0.14.1 and supervision 0.32.3 sources on 30 Nov 2026. The facts this spec depends on:

- **SAHI NMS** keeps, per bucket in rank order, each unsuppressed box and suppresses every later box with metric ≥ threshold. `batched_nms` re-sorts all keepers by score descending with Python's stable sort over (class ascending, rank). Threshold ≤ 0 keeps only the first box of each bucket.
- **SAHI NMM** (transitive): in rank order, an unassigned box becomes a keeper and an assigned box extends its keeper's group. The current box claims every unassigned box with metric ≥ threshold that it dominates (lower score, or an exact duplicate: same score and same four coordinates). Claimed boxes are appended in ascending input index order. Phase 2 is the greedy NMM phase 2, so a member that joined only through another member is dropped when it fails the re-check against the grown keeper box. PR #1524 would change that; it is still open.
- **SAHI path selection** for NMS and NMM: dense matrix below 2,000 boxes per bucket; at or above 2,000, CSR sparse when the mean degree is low and streaming when it is high (NMM streams above mean degree 40, NMS and greedy NMM above 150); numba NMS takes the sparse path only at mean degree ≤ 12. Measured on the synthetic sets: NMM streaming is reached by `mixed_scale` at 7,800 boxes and `clustered` at 20,000; NMS/greedy streaming is not reached by any current set.
- **supervision 0.32.3**: metric in float64 rounded to float32; areas not clamped; threshold must be in [0, 1]. NMS suppresses with `float64(m32) > thr` (strict) and returns a mask in input order. Its "NMM" is greedy grouping: the top remaining box takes all remaining boxes with `m32 >= float32(thr)` and `m32 > 0`, no chaining, no re-check. Merged score is `dot(areas, scores) / sum(areas)` in float64 cast to float32 (keeper's score when the total area ≤ 0); box is the union; class, tracker id and data come from the keeper. Equal scores are ordered by an unstable `argsort`.

## Glossary

- **Bucket**: the boxes merged together: one class (class-aware) or all boxes (class-agnostic or no class ids).
- **Rank order**: score descending, then x1, y1, x2, y2 ascending, then input index ascending.
- **Method**: `nms`, `greedy_nmm`, or `nmm` (transitive).
- **Semantics**: `"sahi"` (default) or `"supervision"`.
- **Reference**: the library function a FastPiPo function must equal: SAHI 0.14.1 (numpy and numba backends) or supervision 0.32.3.
- **Distinct-score input**: an input whose scores are pairwise different within every bucket. supervision references are only defined on such inputs, because supervision's tie order is unstable.

## Requirements

### Requirement 1: NMS

**User story:** As a user, I want NMS with the same API style as greedy NMM, so that I can switch methods without changing data handling.

#### Acceptance criteria

1. The package SHALL provide `fpp.nms(boxes, scores, class_ids=None, *, threshold=0.5, metric="iou", class_agnostic=False, semantics="sahi")` returning a 1-D int64 array of kept input indices.
2. WHEN `semantics="sahi"` THEN the kept set and its order SHALL equal SAHI 0.14.1 `batched_nms` (class-aware) or `nms` (class-agnostic or no class ids) on the same `(N, 6)` float32 data, for both the numpy and numba backends, including threshold ≤ 0.
3. WHEN `semantics="supervision"` THEN the kept set SHALL equal supervision's `box_non_max_suppression` / `Detections.with_nms` on distinct-score input, and the returned indices SHALL be in ascending input order (supervision returns a mask in input order).
4. Input validation, dtype policy, empty input, NaN/inf rejection, `(N, 4, 2)` `NotImplementedError` and debug logging SHALL follow `fpp.greedy_nmm` (day 1 Requirements 2 and 3).
5. `fpp.sahi.nms(predictions, *, threshold=0.5, metric="iou", class_agnostic=False)` SHALL accept SAHI's `(N, 6)` array.

### Requirement 2: Transitive NMM (sahi mode)

**User story:** As a SAHI user of `postprocess_type="NMM"`, I want identical results faster.

#### Acceptance criteria

1. The package SHALL provide `fpp.nmm(boxes, scores, class_ids=None, *, threshold=0.5, metric="ios", class_agnostic=False, semantics="sahi")` returning the same result type as `fpp.greedy_nmm`.
2. Keepers, their order, and each keeper's members as an ordered list SHALL equal SAHI 0.14.1 `batched_nmm` / `nmm` for both backends and for all three SAHI paths (dense, CSR sparse, streaming).
3. Merged boxes, scores and classes SHALL equal SAHI's `NMMPostprocess` with the day 1 tolerances (classes exact, scores bit-exact, boxes within max(1e-5 relative, 1e-3 px), bit-exactness recorded). Members dropped by SAHI's phase 2 SHALL have `merged=False` and SHALL NOT appear in the output, as in SAHI 0.14.1.
4. The SAHI PR #1524 example (`[0,0,10,10] 0.9`, `[5,0,15,10] 0.8`, `[10,0,20,10] 0.7`, IoU 0.3) SHALL produce SAHI 0.14.1's result `[[0, 0, 15, 10]]`, and a test SHALL document that the third box is dropped.
5. WHEN `semantics="supervision"` THEN `fpp.nmm` SHALL raise `ValueError` saying supervision has no transitive NMM and pointing to `greedy_nmm(semantics="supervision")`.
6. `fpp.sahi.nmm(predictions, ...)` SHALL accept SAHI's `(N, 6)` array.

### Requirement 3: supervision semantics for greedy NMM

**User story:** As a supervision user, I want `with_nmm` results from FastPiPo.

#### Acceptance criteria

1. `fpp.greedy_nmm(..., semantics="supervision")` SHALL be implemented (day 1 raised `NotImplementedError`).
2. On distinct-score input, groups (keeper first, then members) and their order SHALL equal supervision's `box_non_max_merge`, and merged boxes, scores and classes SHALL equal `Detections.with_nmm`: classes exact, boxes bit-exact, scores within 1e-6 absolute (plan §7.1), dtypes equal.
3. The metric SHALL be computed in float64 from the input values and rounded to float32 before comparison, for both float32 and float64 input. The match rule SHALL be `m32 >= float32(threshold)` and `m32 > 0`.
4. Every group member SHALL be merged (`groups.merged` all True). Output boxes SHALL use the input dtype promoted to at least float32; output scores SHALL be float32 for groups of two or more boxes and the input score for singletons, as supervision returns.
5. WHEN `semantics="supervision"` and threshold is outside [0, 1] THEN every function SHALL raise `ValueError`, as supervision does.
6. Inverted boxes SHALL count as zero area in every semantics. supervision computes a negative area for them; this difference SHALL be documented and inverted boxes SHALL be excluded from supervision golden tests.

### Requirement 4: Multi-level grid

**User story:** As a user with boxes of very different sizes, I want merging to stay fast.

#### Acceptance criteria

1. The uniform grid with an overflow list SHALL be replaced by a multi-level grid in which every eligible box is stored at the finest level where it covers at most a bounded number of cells, and queries visit every level. No box SHALL need a scan over all later boxes, except when the input has fewer boxes than a small constant where brute force is used.
2. Results SHALL be identical to brute-force enumeration for every method and semantics (extends day 1 Requirement 6.4), checked by the existing grid-vs-brute-force tests extended to all methods and to hypothesis-generated inputs.
3. Memory SHALL stay O(N + cells) per bucket, with total cells bounded by a constant times N.
4. On the day 2 sets with IoS and IoU at 20,000 boxes, `fpp.greedy_nmm` with the new grid SHALL NOT be slower than with the day 1 grid by more than 10% on `uniform`, `seam`, `clustered` and `real`, and SHALL be at least 3× faster on `mixed_scale` with IoU (day 1 grid: 52 ms). These are single-machine targets measured with the day 2 protocol; a miss SHALL be reported with numbers, not hidden.

### Requirement 5: `merge_tiles` for every method

**User story:** As a user of the array-native path, I want the same pipeline for NMS and NMM, because SAHI switches to NMS at low confidence.

#### Acceptance criteria

1. `fpp.merge_tiles` SHALL accept `method="greedy_nmm"` (default), `"nmm"`, or `"nms"`, and `semantics` as the matching function does.
2. For `method="nms"`, the result SHALL be a merge result whose boxes, scores and classes are the kept input rows (shifted), and whose groups list, per keeper, the boxes it suppressed first, with `merged=False`.
3. All day 2 `merge_tiles` guarantees (clamp, filter, shift, index mapping) SHALL hold for every method.

### Requirement 6: SAHI drop-in classes

**User story:** As a SAHI user, I want one call that makes `get_sliced_prediction` use FastPiPo for every postprocess type it supports.

#### Acceptance criteria

1. `fpp.sahi` SHALL provide `FastNMSPostprocess` and `FastNMMPostprocess` next to `FastGreedyNMMPostprocess`, with SAHI's constructor signature, the same output order and objects as SAHI's classes (original objects for unmerged keepers; NMS returns the kept input objects), and the same mask delegation rule.
2. `fpp.sahi.register()` SHALL install the three classes into `sahi.predict.POSTPROCESS_NAME_TO_CLASS` under `GREEDYNMM`, `NMM` and `NMS`, and return the previous entries. `fpp.sahi.unregister(previous)` SHALL restore them. LSNMS SHALL stay untouched.
3. With the classes registered, `get_sliced_prediction` SHALL return the same predictions as without them, for GREEDYNMM, NMM and NMS, including SAHI's own switch to NMS/IoU at confidence below 0.1.
4. Importing `fastpipo` or `fastpipo.sahi` SHALL still not import `sahi`.

### Requirement 7: supervision adapter

**User story:** As a supervision user, I want a function that replaces `Detections.with_nms` and `with_nmm`.

#### Acceptance criteria

1. A module `fastpipo.supervision` SHALL provide `with_nms(detections, threshold=0.5, class_agnostic=False, overlap_metric="IOU")` and `with_nmm(...)` with supervision's parameter names, returning `sv.Detections` equal to `detections.with_nms(...)` / `with_nmm(...)` on distinct-score input: same xyxy (values and dtype), confidence (NMS exact; NMM within 1e-6, dtype equal), class_id, tracker_id, data and metadata, and the same order.
2. `overlap_metric` SHALL accept supervision's `OverlapMetric` enum or the strings `"IOU"`/`"IOS"`.
3. WHEN detections have masks, oriented-box data, or non-float boxes THEN the call SHALL be delegated to supervision's own method.
4. Error behavior SHALL match supervision for empty detections (returned unchanged), missing confidence, and missing class ids when not class-agnostic.
5. Importing `fastpipo` SHALL NOT import `supervision`; `fastpipo.supervision` imports it lazily inside the functions.
6. The README SHALL show how to use it with `InferenceSlicer` (`overlap_filter=NONE`, then `fpp.supervision.with_nmm`) and SHALL say that FastPiPo orders equal scores deterministically, unlike supervision.

### Requirement 8: Golden tests

**User story:** As the developer, I want proof of equality with both references across their code paths.

#### Acceptance criteria

1. SAHI golden tests SHALL cover NMS and NMM like day 1 covered greedy NMM: uniform, seam, clustered, mixed-scale; IoU and IoS; class-aware and class-agnostic; thresholds 0.5 and one other in (0, 1); below and above 2,000 boxes per bucket; numpy and numba; plus threshold 0 and 1, exact duplicates, equal scores, zero-area boxes, and the NMM tie rule (equal scores without duplicates do not claim each other).
2. The harness SHALL record which SAHI path each case takes (dense, CSR sparse, streaming, numba sparse), using SAHI's own predicates, and a test SHALL fail if any path of any method is never exercised. A dataset reaching the NMS/greedy streaming path (mean degree above 150) SHALL be added for that purpose.
3. SAHI postprocess-class tests SHALL compare `NMSPostprocess` and `NMMPostprocess` with the FastPiPo classes, and `get_sliced_prediction` with and without `fpp.sahi.register()` on one VisDrone image when the weights and data are available (skipped otherwise).
4. supervision golden tests SHALL compare `box_non_max_suppression`, `box_non_max_merge`, `Detections.with_nms` and `with_nmm` with FastPiPo on distinct-score versions of all four synthetic sets, float32 and float64 boxes, IoU and IoS, class-aware and class-agnostic, thresholds 0, 0.3, 0.5, 1.0, plus extra `data` columns and tracker ids.
5. Ambiguity handling SHALL extend the day 1 rules: pairs whose float32/float64 decisions differ or that lie within 1e-6 of the threshold are dropped from main datasets or reported, for each semantics' own precision rule.
6. All day 1 and day 2 tests SHALL keep passing.

### Requirement 9: Property tests

**User story:** As the developer, I want invariants checked on inputs nobody thought of.

#### Acceptance criteria

1. hypothesis tests SHALL generate boxes with mixed scales, duplicates, touching edges, zero-area and inverted boxes, 1–3 classes, and score ties, and check for every method and semantics: grid equals brute force; NMS output is a subset of the input with no two kept boxes of one bucket matching (sahi: metric < thr; supervision: metric ≤ thr); greedy NMM and NMM phase 1 groups partition the bucket (every box is a keeper or a member of exactly one keeper); outputs are independent of input order on distinct-score, distinct-box inputs (after mapping indices back).
2. Property tests SHALL be deterministic in CI (`derandomize=True` profile) and bounded in time (under 60 s total on the development machine).

### Requirement 10: C++ unit tests

1. Catch2 v3 tests in `tests/cpp/` SHALL cover HBB metrics (including zero and negative denominators, operation-order cases), the grid's candidate superset property against brute force, and each method on a hand-checked case.
2. They SHALL build with `-DFASTPIPO_BUILD_TESTS=ON` and run with `ctest`, and SHALL NOT be built by `pip install`.
3. They SHALL pass under AddressSanitizer and UndefinedBehaviorSanitizer.

### Requirement 11: CI

1. A GitHub Actions workflow SHALL, on push and pull request: build and run the Python test suite on `ubuntu-24.04` with Python 3.10 and 3.12 and NumPy 1.26 and the latest 2.x allowed by numba; run it on `ubuntu-24.04-arm` with Python 3.12; and build and run the C++ tests with ASan and UBSan.
2. Reference versions SHALL be pinned through `requirements-test.txt` (sahi 0.14.1, supervision 0.32.3).
3. The workflow SHALL not need secrets and SHALL not upload artifacts other than test reports.
4. Because the developer pushes, the workflow cannot be run before handoff. Every command it runs SHALL first be run locally where the platform allows, and the handoff SHALL say which jobs are unverified.

### Requirement 12: Documentation and release preparation

1. README SHALL describe the problem, installation from source, the array-native path, the SAHI drop-in, the supervision adapter, semantics differences, and a short benchmark table linking to the day 2 results, with the limits stated there (gain only for dense images and fast inference).
2. `docs/architecture.md` SHALL describe the layers (core, bindings, Python API, adapters), the algorithm structure (buckets, rank, candidates, phase 1, phase 2), the grid, and where each semantics rule lives.
3. `CHANGELOG.md` SHALL have a 0.1.0 entry. The version SHALL become 0.1.0 in `pyproject.toml`, `__init__.py` and the C++ module.
4. `python -m build --sdist` SHALL produce an sdist that installs and passes the tests in a fresh environment. Publishing to PyPI is the developer's action and out of scope.
5. `.kiro/steering/structure.md`, the plan (§8 status, §16) and `.kiro/steering/product.md` SHALL match the result.

### Requirement 13: Benchmarks

1. `bench_postprocess.py` SHALL add NMS (vs SAHI numba `NMSPostprocess` and `batched_nms`, powerboxes `rtree_nms` class-agnostic IoU, torchvision `batched_nms`), NMM (vs SAHI numba `NMMPostprocess` and `batched_nmm`), and supervision (`with_nms`, `with_nmm` vs `fpp.supervision`) with the day 2 protocol, including the equivalence check before timing.
2. Results SHALL go to `benchmarks/results/v0.1/` with a README, generated tables, and the new grid's before/after numbers (Requirement 4.4). Numbers are labeled single-machine.
3. The greedy NMM level 2 gate numbers SHALL be re-measured to confirm no regression below the day 2 gate (adapter ≥ 2× on real and seam N ≥ 1,000, ≥ 1× on clustered).

### Requirement 14: Scope limits

1. v0.1 SHALL NOT implement OBB, masks, tile cutting, fused preprocessing, `out=` buffers, multithreading, wheels, or publishing.
2. Semantics SHALL NOT diverge from the pinned references except as documented in `merge-semantics.md` (tie order in supervision mode, inverted boxes, phase 2 starting from float32-rounded shifted boxes in `merge_tiles`).

## Addendum (30 Nov 2026, after the first v0.1 implementation)

### Requirement 15: Optional SAHI PR #1524 behavior for NMM

**User story:** As a SAHI user, I want the transitive-merge fix proposed in SAHI PR #1524 available now, and FastPiPo to follow SAHI automatically if a release adopts it.

PR #1524 (open, checked 30 Nov 2026) changes only `_apply_merge` for `NMMPostprocess`: every member listed by the NMM backend is merged with `merge_object_prediction_pair` (union box, max score, class of the higher score, the member's class on a tie), with no `has_match` re-check. Phase 1 and greedy NMM are unchanged.

1. `fpp.nmm`, `fpp.sahi.nmm` and `fpp.merge_tiles(method="nmm")` SHALL accept `recheck_match: bool = True`. `True` is SAHI 0.14.1; `False` is PR #1524. With `False`, every member SHALL have `merged=True`.
2. `recheck_match=False` with any other method SHALL raise `ValueError` (no reference defines it).
3. `FastNMMPostprocess(..., recheck_match=None)` SHALL follow the installed SAHI: `NMMPostprocess._recheck_match` if that attribute exists (the PR adds it), else `True`. `fpp.sahi.register(nmm_recheck_match=None)` SHALL install a class with that default, or force `True`/`False`.
4. Golden tests SHALL compare `recheck_match=False` with SAHI's own `NMMPostprocess` run with the PR's rule (SAHI 0.14.1 code with `has_match` replaced by "always match", which is exactly the PR's `not recheck_match or has_match(...)`), on the Requirement 8.1 matrix and both backends, plus the PR's own example.

### Requirement 16: `merge_tiles` with supervision semantics follows `InferenceSlicer`

Verified on supervision 0.32.3: `InferenceSlicer` moves each slice's boxes with `xyxy + offset` (NumPy promotion: float32 boxes with integer offsets become float64), concatenates the slices in order, and neither clamps nor filters boxes.

1. WHEN `semantics="supervision"` THEN `merge_tiles` SHALL NOT clamp or drop boxes, SHALL shift in `np.result_type(boxes dtype, offsets dtype)` as supervision does, and SHALL raise `ValueError` if `full_shape` is given.
2. A golden test SHALL run a real `InferenceSlicer` (fake callback, `overlap_filter=NONE`, `NON_MAX_MERGE`, `NON_MAX_SUPPRESSION`) and compare `merge_tiles` and `fpp.supervision` against it, boxes and dtypes included.

### Requirement 17: Remaining v0.1 gaps

1. A test SHALL pin the PR #1524 example under SAHI 0.14.1 semantics (Requirement 2.4: result `[[0, 0, 15, 10]]`).
2. The README SHALL show `InferenceSlicer(overlap_filter=NONE)` followed by `fpp.supervision.with_nmm` in code (Requirement 7.6).
3. Level 3 for supervision: `bench_supervision.py` SHALL time `InferenceSlicer` with its own filter against `InferenceSlicer(overlap_filter=NONE)` plus `fpp.supervision`, on the day 2 images and configs, after checking that the outputs are equal. Results go to `benchmarks/results/v0.1/`.
