# Requirements: Spike day 1 — greedy NMM (sahi mode) in C++

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

## Introduction

Spike day 1 from the plan §8. Build the first working FastPiPo core: SAHI-style greedy NMM for horizontal boxes in C++17 with a spatial grid, minimal nanobind bindings, and golden tests that prove results match SAHI 0.14.1 exactly on the uniform and seam datasets.

Day 2 (array-native merge path with tile offsets, SAHI adapter, three-level benchmarks, supervision measurement) builds on this and is out of scope here.

Semantics source of truth: plan §4.1 and `.kiro/steering/merge-semantics.md`, re-checked against the installed SAHI 0.14.1 source on 30 Nov 2026. Key facts used below:

- SAHI phase 1 receives an `(N, 6)` float32 array. Its numpy backend computes metrics in float32. Its numba dense path casts to float64 first. Its sparse/streaming paths (N ≥ 2,000 per class, threshold > 0) compute in float32 and enumerate only intersecting pairs.
- SAHI phase 2 (`_apply_merge`) works on `ObjectPrediction` coordinates as Python floats (float64), with no zero-denominator guard.
- `ObjectPrediction` clamps coordinates to ≥ 0 and forces `x2 ≥ x1`, `y2 ≥ y1`, so SAHI never sees negative or inverted boxes.

## Glossary

- **Keeper**: a box that is not absorbed by a higher-ranked box in phase 1. Every keeper produces one output box.
- **Members**: the boxes absorbed by a keeper in phase 1, in rank order.
- **Rank order**: score descending, then x1, y1, x2, y2 ascending, then original index ascending.
- **Grown box**: the keeper's box after merging members so far in phase 2 (union of boxes).
- **Ambiguous pair**: a pair whose metric lies within 1e-6 of the threshold, or whose match decision differs between float32 and float64 evaluation.

## Requirements

### Requirement 1: Build and install

**User story:** As the developer, I want `pip install .` to build the C++ core and Python package, so that the spike runs in the existing `fastpipo-spike` environment without manual steps.

#### Acceptance criteria

1. WHEN `pip install .` (or `pip install -e .` with scikit-build-core editable mode) runs in a Python 3.10+ environment with a C++17 compiler THEN the build SHALL produce an importable `fastpipo` package with a compiled `fastpipo._core` extension.
2. The build SHALL use scikit-build-core, CMake ≥ 3.20, and nanobind 3.x, with no dependency on the NumPy C API.
3. The C++ core SHALL be a CMake library target `fastpipo` with alias `fastpipo::fastpipo`, and SHALL NOT include Python or nanobind headers.
4. The core SHALL be compiled without fast-math and with floating-point contraction disabled (`-ffp-contract=off` on GCC/Clang, `/fp:precise` on MSVC), so float results do not depend on FMA availability.
5. `import fastpipo as fpp` SHALL expose `fpp.__version__` equal to `0.0.1.dev0`.

### Requirement 2: Python API for greedy NMM

**User story:** As a user, I want one function that merges detections given as NumPy arrays and returns merged arrays, so that I never need Python objects per box.

#### Acceptance criteria

1. The package SHALL provide `fpp.greedy_nmm(boxes, scores, class_ids=None, *, threshold=0.5, metric="ios", class_agnostic=False, semantics="sahi")`.
2. WHEN called THEN it SHALL return a result object with:
   - `boxes` of shape `(K, 4)`, `scores` of shape `(K,)`, and `class_ids` of shape `(K,)` (int64), holding the merged output in output order;
   - `keep` of shape `(K,)` (int64), the input index of each output's keeper;
   - `groups`, with CSR arrays `indptr` (shape `(K+1,)`, int64) and `indices` (int64) listing each keeper's phase 1 members in rank order, and `merged` (bool, same length as `indices`) marking which members phase 2 actually merged.
3. `boxes` and `scores` of the result SHALL use the same dtype as the input boxes after dtype conversion (Requirement 3).
4. `metric` SHALL accept `"iou"` and `"ios"`, case-insensitive. Any other value SHALL raise `ValueError`.
5. WHEN `semantics` is `"supervision"` THEN the function SHALL raise `NotImplementedError` with a message saying supervision mode is planned for v0.1. Any other unknown value SHALL raise `ValueError`.
6. WHEN `boxes` has shape `(N, 4, 2)` THEN the function SHALL raise `NotImplementedError` with a message saying oriented boxes are planned for v0.3. Any other shape except `(N, 4)` SHALL raise `ValueError`.
7. WHEN `class_ids` is None THEN all boxes SHALL be treated as one class, with output `class_ids` all zero.
8. WHEN `class_agnostic` is True THEN grouping SHALL ignore classes, and output classes SHALL follow phase 2 rules (Requirement 5).
9. Parameter names SHALL NOT assume the xyxy layout, so OBB input can use the same function later.
10. The C++ computation SHALL run with the GIL released.
11. The package SHALL also provide `fpp.sahi.greedy_nmm(predictions, *, threshold=0.5, metric="ios", class_agnostic=False)` that accepts SAHI's `(N, 6)` `[x1, y1, x2, y2, score, class_id]` array and returns the same result object.

### Requirement 3: Input dtype, layout, and validation

**User story:** As a user, I want predictable handling of dtypes and bad input, so that results are reproducible and errors are clear.

#### Acceptance criteria

1. WHEN `boxes` is float32 or float64 and C-contiguous THEN it SHALL be passed to C++ without a copy.
2. WHEN `boxes` has another dtype THEN it SHALL be converted to float32. WHEN it is not C-contiguous THEN it SHALL be copied to a contiguous array. Each copy SHALL emit one `logging` debug message on the `fastpipo` logger naming the argument and the reason.
3. `scores` SHALL have shape `(N,)` and SHALL be converted to the boxes dtype.
4. `class_ids` SHALL accept int32/int64 or integer-valued floats of shape `(N,)`. Non-integer float values SHALL raise `ValueError`.
5. WHEN N is 0 THEN the function SHALL return an empty result with correctly shaped and typed arrays (`indptr == [0]`).
6. WHEN `boxes` or `scores` contain NaN or ±inf THEN the function SHALL raise `ValueError`.
7. WHEN a box is inverted (`x2 < x1` or `y2 < y1`) THEN its area SHALL count as zero. It SHALL never match another box when threshold > 0.
8. WHEN array lengths differ between `boxes`, `scores`, and `class_ids` THEN the function SHALL raise `ValueError`.
9. WHEN `threshold` is NaN THEN the function SHALL raise `ValueError`.

### Requirement 4: Phase 1 grouping matches SAHI

**User story:** As a SAHI user, I want the same groups SAHI produces, so that switching to FastPiPo does not change my results.

#### Acceptance criteria

1. Phase 1 SHALL run per class in ascending class-id order, or once over all boxes when class-agnostic or when `class_ids` is None.
2. Within a class, boxes SHALL be visited in rank order. Each box not yet suppressed SHALL become a keeper. Its members SHALL be every later, unsuppressed box in the same class whose metric with the keeper's original box is ≥ threshold. Members SHALL then be suppressed. There SHALL be no chaining.
3. The phase 1 metric SHALL be computed in the boxes dtype with this exact operation order:
   - `inter = max(0, min(x2a, x2b) - max(x1a, x1b)) * max(0, min(y2a, y2b) - max(y1a, y1b))`
   - `area = max(0, x2 - x1) * max(0, y2 - y1)`
   - IoU: `inter / ((area_a + area_b) - inter)`; IoS: `inter / min(area_a, area_b)`
   - the metric is 0 when the denominator is ≤ 0.
4. A pair SHALL match when `metric >= threshold`, with the threshold converted to the boxes dtype first. This matches NumPy 2 comparing a float32 array against a Python float in float32.
5. WHEN threshold ≤ 0 THEN every pair in a class SHALL match, as in SAHI, so the first keeper in rank order absorbs every other box of its class. The grid SHALL be bypassed in this case.
6. Results SHALL NOT depend on whether the grid or brute-force pair enumeration is used.

### Requirement 5: Phase 2 merging matches SAHI

**User story:** As a SAHI user, I want merged boxes, scores, and classes identical to SAHI's `_apply_merge`, including its dropped-box behavior.

#### Acceptance criteria

1. Keepers SHALL be processed in output order: classes in ascending class-id order, keepers in rank order within each class. In class-agnostic mode, keepers are in rank order.
2. For each keeper, the grown box `B` SHALL start as the keeper's box, the score `s` as its score, and the class `c` as its class. Each member `j` in rank order SHALL be checked with `metric(B, box_j) >= threshold`.
3. Phase 2 SHALL compute in float64 regardless of input dtype, with SAHI's formulas: `inter = max(0, min(x2) - max(x1)) * max(0, min(y2) - max(y1))`, IoU `inter / ((area_B + area_j) - inter)`, IoS `inter / min(area_B, area_j)`. Areas SHALL use `max(0, x2 - x1) * max(0, y2 - y1)`, which equals SAHI's `(x2 - x1) * (y2 - y1)` for every box SAHI accepts. WHEN the denominator is ≤ 0 THEN the pair SHALL NOT match (SAHI produces NaN for a zero denominator, and `NaN >= threshold` is false).
4. WHEN member `j` matches THEN `c` SHALL become `c` if `s > score_j`, otherwise `class_j`; `B` SHALL become the union `(min x1, min y1, max x2, max y2)`; `s` SHALL become `max(s, score_j)`.
5. WHEN member `j` does not match THEN it SHALL be dropped: not merged and not output. `groups.merged` SHALL be False for it.
6. The output SHALL contain one row per keeper: `(B, s, c)`, with `B` and `s` cast back to the boxes dtype.
7. WHEN SAHI's A/B/C example is given (A=[0,0,10,10] 0.9, B=[0,0,20,10] 0.8, C=[0,0,8,10] 0.7, IoU, threshold 0.5, one class) THEN the output SHALL be one box [0,0,20,10] with score 0.9, and C SHALL be marked not merged.

### Requirement 6: Spatial grid

**User story:** As a user with thousands of boxes, I want the grouping step to avoid comparing every pair.

#### Acceptance criteria

1. WHEN threshold > 0 THEN phase 1 SHALL find candidate pairs through a uniform grid that returns every box whose rectangle has positive-area overlap with the query box. Pairs with zero intersection cannot reach a positive threshold.
2. The grid SHALL be built per class (or once when class-agnostic). It SHALL use an automatic cell size and a bound on total cell count, so memory stays O(N + cells) and no single box is inserted into more than a bounded number of cells. Boxes exceeding that bound SHALL go to an overflow list that every query scans.
3. Each candidate SHALL be evaluated at most once per query.
4. A private hook SHALL allow tests to force brute-force enumeration, and results SHALL be identical to the grid path for every input (Requirement 4.6).

### Requirement 7: Golden tests against SAHI

**User story:** As the developer, I want automated proof that FastPiPo matches SAHI, so that the decision gate's "golden tests match 100%" criterion is measurable.

#### Acceptance criteria

1. Deterministic generators for the **uniform** and **seam** datasets SHALL live in `benchmarks/datasets/` and take a seed, box count, class count, and image size.
   - The seam generator SHALL simulate tiled inference: objects cut by tile boundaries with 2–4 partial duplicate boxes and jittered scores.
   - All coordinates SHALL be exactly representable in float32 (multiples of 1/64 px), and all coordinates SHALL be non-negative with `x2 ≥ x1` and `y2 ≥ y1`, as SAHI requires.
2. Golden tests SHALL run SAHI 0.14.1 `GreedyNMMPostprocess` (via `ObjectPrediction`) and `batched_greedy_nmm` / `greedy_nmm` with both the numpy and numba backends, selected through `set_postprocess_backend`.
3. Golden tests SHALL cover IoU and IoS, class-aware and class-agnostic, thresholds 0.5 and one other value in (0, 1), and these per-class sizes: below 2,000 (dense path) and at least 2,000 (sparse/streaming path for numpy).
4. Pass criteria per plan §7.1:
   - keepers and their output order: 100% match;
   - members per keeper: 100% match, compared as ordered lists;
   - merged classes: 100% match;
   - merged scores: bit-exact;
   - merged boxes: within max(1e-5 relative, 1e-3 px absolute) for float32 input. Also report whether they are bit-exact.
5. The test harness SHALL detect ambiguous pairs in phase 1 (float32 vs float64, or |metric − threshold| < 1e-6) and phase 2. Main datasets SHALL be generated or filtered to contain none. If any remain, they SHALL be reported separately and not counted as failures.
6. Special-case tests SHALL cover the A/B/C example, multiple equal scores, exact duplicate boxes, zero-area boxes, threshold 1.0, threshold 0, and empty input.
7. Golden tests SHALL be skipped, not failed, when `sahi` is not installed. Test requirements SHALL pin `sahi==0.14.1`.

### Requirement 8: Scope limits

1. Day 1 SHALL NOT implement NMS, transitive NMM, supervision semantics, OBB, tile offsets, adapters, benchmarks, CI, or wheels.
2. Day 1 SHALL NOT add C++ unit tests. Correctness is checked from Python against SAHI and against the brute-force path.
3. AGPL-3.0 code or weights SHALL NOT be added to the repo.
