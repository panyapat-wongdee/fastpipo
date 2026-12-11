# Requirements: Spike day 2 — array-native merge path, SAHI adapter, three-level benchmarks

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

## Introduction

Spike day 2 from the plan §8. Day 1 delivered `fpp.greedy_nmm` (C++ core, grid, golden tests against SAHI 0.14.1). Day 2 turns it into the product position decided after step 0 (plan §1): merging tiled detections from per-tile arrays plus tile offsets, without Python objects. It then measures that position against warmed-up SAHI numba at three levels and records the decision gate result.

Day 2 delivers:

- (a) `fpp.merge_tiles`, the array-native merge path, and an array-native sliced-prediction script for level 3;
- (b) a minimal SAHI-compatible postprocess class that builds `ObjectPrediction` only for output boxes;
- (c) benchmarks at kernel, full-postprocess, and end-to-end level on five box sets, the step 0 images, and the mosaics;
- (d) a measurement of supervision's `InferenceSlicer`;
- (e) torchvision `batched_nms` as a labeled reference point.

Gate criteria (plan §8 item 3, set before measuring and not to be changed after seeing results):

1. Golden tests match 100% (day 1 status: met on the uniform and seam sets).
2. Level 2: full postprocess at least 2× faster than warmed-up SAHI numba at 1,000+ boxes on the real and seam sets, and no slower on the clustered set.
3. Level 3: array-native path at least 1.3× faster end-to-end than SAHI with numba on the densest step 0 image and the 2×2 mosaic (GPU, imgsz 640, batch 8, conf 0.1).

Facts from SAHI 0.14.1 that this spec depends on (read from the installed source on 30 Nov 2026):

- `UltralyticsDetectionModel.perform_batch_inference` stores `result.boxes.data` per image as a `(n, 6)` tensor on the model's device (`[x1, y1, x2, y2, conf, cls]`, float32) in `_original_predictions`. `perform_inference` calls it with one image.
- In `get_sliced_prediction`, each slice's model output becomes `ObjectPrediction` objects. The box is clamped with `max(0, coord)` and then `min(full_shape, coord)` while still in slice coordinates, where `full_shape` is the full image's (height, width). A box that does not satisfy `x1 < x2` and `y1 < y2` after clamping is ignored. `ObjectAnnotation` repeats the same clamp. The box is then shifted by the slice's integer starting pixel (x, y) in `get_shifted_object_prediction`, which adds in float64, and `object_prediction_list_to_numpy` rounds the sum to float32. Both operands are float32 values, and float64 has more than 2 × 24 + 2 significand bits, so this double rounding equals one correctly rounded float32 addition.
- SAHI's numba kernels are compiled with `@njit(cache=True)` and no `parallel=True`, so the baseline is single-threaded, like FastPiPo in day 2.
- Slice predictions are appended in slice order. When there is more than one slice and `perform_standard_pred=True`, the full-image prediction (offset 0, 0) is appended last. Insertion order is the final tie-break of the ranking, so the array path must keep this order.
- `get_sliced_prediction` builds the postprocess object from `sahi.predict.POSTPROCESS_NAME_TO_CLASS[postprocess_type]` with keyword arguments `match_threshold`, `match_metric`, `class_agnostic`, then calls it with the list of `ObjectPrediction`.
- When a keeper has no merged member, SAHI returns the original `ObjectPrediction` object unchanged. Otherwise it builds a new one from the merged box, score, and category of the higher-scored prediction.
- With a confidence threshold below 0.1, SAHI switches to NMS/IoU unless `force_postprocess_type` is set. Day 2 measures at conf 0.1, so the switch does not trigger.

## Glossary

- **Tile**: one slice of the image sent to the model. The standard full-image prediction counts as one more tile with offset (0, 0).
- **Raw outputs**: the per-tile model output rows `[x1, y1, x2, y2, score, class_id]` in tile coordinates, before any SAHI conversion.
- **Array-native path**: raw outputs and tile offsets in, merged full-image arrays out, with no Python object per box.
- **Baseline**: SAHI 0.14.1 with `set_postprocess_backend("numba")`, warmed up. "vs auto" means SAHI's default backend selection (torchvision on GPU) and is always reported separately.
- **Levels**: 1 = grouping kernel only, 2 = full postprocess, 3 = end-to-end sliced prediction.

## Requirements

### Requirement 1: `fpp.merge_tiles` array-native merge

**User story:** As a user running tiled inference on GPU, I want to pass per-tile model outputs and tile offsets and get merged full-image arrays back in one call, so that no Python object is created per box.

#### Acceptance criteria

1. The package SHALL provide `fpp.merge_tiles(boxes, scores, class_ids, tile_counts, tile_offsets, *, full_shape=None, threshold=0.5, metric="ios", class_agnostic=False, semantics="sahi")` returning the same `GreedyNmmResult` as `fpp.greedy_nmm`.
2. `boxes` SHALL have shape `(N, 4)` in tile coordinates (xyxy), the rows of all tiles concatenated in tile order. `tile_counts` SHALL have shape `(T,)` with non-negative integers that sum to N. `tile_offsets` SHALL have shape `(T, 2)` holding each tile's `(x, y)` starting pixel. Tile `t` owns rows `sum(tile_counts[:t]) : sum(tile_counts[:t+1])`.
3. `scores`, `class_ids`, dtype handling, empty input, NaN/inf rejection, `metric`, `semantics`, `threshold`, `class_agnostic`, and the `(N, 4, 2)` `NotImplementedError` SHALL follow the rules of `fpp.greedy_nmm` (day 1 Requirements 2 and 3).
4. Length mismatches (`tile_counts` sum vs N, `tile_offsets` rows vs T) and negative counts SHALL raise `ValueError` naming the arguments.
5. WHEN `full_shape=(height, width)` is given THEN each box SHALL be processed in this order, matching SAHI: clamp coordinates to ≥ 0, clamp x to ≤ width and y to ≤ height (in tile coordinates, as SAHI does), drop the box if not `x1 < x2` and `y1 < y2`, then add the tile offset. WHEN `full_shape` is None THEN the upper clamp SHALL be skipped but the lower clamp, the validity filter, and the shift SHALL still apply. (SAHI with no full shape clamps to each tile's own size, which `merge_tiles` does not know. This case is not a SAHI pipeline and is documented as a difference.)
6. The shift SHALL be one addition in the boxes dtype. Offsets SHALL be finite and integer-valued, with magnitude at most 2^24 for float32 boxes (so each offset is exactly a float32 value) and at most 2^53 for float64 boxes. Otherwise `ValueError`.
7. Box order SHALL be preserved: the merge SHALL treat row order of the concatenated input as the original index order, so ties resolve as in SAHI.
8. `keep` and `groups.indices` SHALL refer to rows of the original input, even when rows were dropped by the validity filter. Dropped rows SHALL NOT appear in any output.
9. The result SHALL equal the following SAHI-based construction on the same raw outputs: build `ObjectPrediction` per kept row with `shift_amount` and `full_shape` as SAHI's Ultralytics wrapper does, call `get_shifted_object_prediction`, then run `GreedyNMMPostprocess`. Keepers, order, members, classes: exact. Scores: bit-exact. Boxes: within max(1e-5 relative, 1e-3 px absolute), and bit-exact after the float32 cast on the day 1 style datasets.
10. WHEN the validity filter drops no row THEN the function SHALL NOT allocate an index map.

### Requirement 2: Minimal SAHI-compatible postprocess class

**User story:** As a SAHI user, I want to plug FastPiPo in without changing my own code, so that I get the compatibility-level gain.

#### Acceptance criteria

1. `fpp.sahi` SHALL provide a class `FastGreedyNMMPostprocess(match_threshold=0.5, match_metric="IOU", class_agnostic=True)` callable with `list[ObjectPrediction]` and returning `list[ObjectPrediction]`. It SHALL be usable by assigning it to `sahi.predict.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"]`. Importing `fpp.sahi` SHALL NOT import the `sahi` package; SAHI classes are imported lazily inside the call.
2. The class SHALL convert the input list to one `(N, 6)` float32 array, call `fpp.sahi.greedy_nmm`, and build new `ObjectPrediction` objects only for keepers that had at least one merged member. Keepers with no merged member SHALL be returned as the original input objects.
3. A merged output SHALL use the box, score, and class id of the merge result, the category name taken from the input predictions with that class id, the keeper's `shift_amount`, and `full_shape=None`, matching `merge_object_prediction_pair`.
4. The output list order SHALL equal SAHI's `GreedyNMMPostprocess` output order.
5. The class SHALL NOT modify the input list or its objects.
6. WHEN any input prediction has a mask THEN the call SHALL be delegated to SAHI's own `GreedyNMMPostprocess` with the same arguments, because masks are out of scope.
7. WHEN the input has fewer than two predictions THEN the input SHALL be returned as a new list without calling C++.
8. Golden tests SHALL compare the class against `GreedyNMMPostprocess` on the day 1 uniform and seam datasets (both SAHI backends, IoU and IoS, class-aware and class-agnostic, below and above 2,000 boxes per class) using the criteria of Requirement 1.9, plus the A/B/C case and an input with masks that checks delegation.

### Requirement 3: Additional datasets

**User story:** As the developer, I want the clustered and mixed-scale sets from plan §7.3, so that the grid's weak cases are measured and tested.

#### Acceptance criteria

1. `benchmarks/datasets/synthetic.py` SHALL provide `clustered(n, num_classes=3, image_wh=(4000, 3000), seed=0)` and `mixed_scale(n, num_classes=3, image_wh=(4000, 3000), seed=0)`, with the same output format and determinism rules as `uniform` and `seam` (day 1 Requirement 7.1).
2. `clustered` SHALL place at least 80% of the boxes inside a few dense regions that together cover at most 5% of the image area, so most grid cells hold many boxes.
3. `mixed_scale` SHALL draw box sizes log-uniformly over at least a 100× range, so a visible share of boxes covers many grid cells and reaches the overflow list.
4. Golden tests SHALL compare `fpp.greedy_nmm` against SAHI (numpy and numba) on both sets for IoU and IoS, class-aware and class-agnostic, threshold 0.5, at 1,500 and about 7,800 boxes, using the day 1 harness and its ambiguity rules.

### Requirement 4: Array-native sliced prediction (benchmark script)

**User story:** As the developer, I want an end-to-end array-native pipeline comparable to `get_sliced_prediction`, so that level 3 measures the real gain.

#### Acceptance criteria

1. `benchmarks/python/array_native_sliced.py` SHALL provide a function that takes an image, a SAHI `UltralyticsDetectionModel`, slice size, overlap ratio, batch size, and merge options, and returns merged arrays. It SHALL use SAHI's `slice_image` for slicing and the same model object, image size, confidence, and device as the SAHI call it is compared with.
2. It SHALL run inference per batch with `perform_batch_inference`, read the model's raw outputs, concatenate per-tile outputs on the device, and transfer them to the CPU once per image. It SHALL NOT call `convert_original_predictions` or create `ObjectPrediction`.
3. WHEN the image has more than one slice THEN it SHALL append the standard full-image prediction last (offset 0, 0), as `get_sliced_prediction` does with `perform_standard_pred=True`.
4. Input handling SHALL match `get_sliced_prediction`: the image is passed as the same decoded RGB `ndarray` the SAHI variants receive, and the standard prediction uses `read_image_as_pil(original_image, return_arr=True)` and `perform_inference(np.ascontiguousarray(...))` as `get_prediction` does.
5. The function SHALL call `fpp.merge_tiles` with `full_shape` set as SAHI sets it, and SHALL expose the per-tile raw arrays and offsets (`return_raw=True`) for equivalence checks and for the real box sets.
6. An equivalence check SHALL feed the same raw arrays to the array-native merge and to a SAHI reconstruction (Requirement 1.9) for each step 0 image and mosaic. It SHALL report keeper count, member agreement, and ambiguous pairs, and fail on any mismatch not explained by an ambiguous pair. It SHALL NOT compare two separate inference runs, because GPU nondeterminism can change raw outputs.

### Requirement 5: Benchmark protocol

**User story:** As the developer, I want one protocol for every measurement, so that numbers are comparable and honest.

#### Acceptance criteria

1. Every benchmark SHALL select SAHI's numba backend explicitly with `set_postprocess_backend("numba")` for the baseline headline, SHALL warm up the baseline and FastPiPo with at least 3 untimed calls on the same input before timing, and SHALL exclude JIT compile time. "vs auto" and the SAHI numpy backend SHALL be reported as separate, labeled columns where the benchmark includes them.
2. Timed calls of the baseline and the candidate SHALL alternate (A, B, A, B, ...) to reduce drift on this shared machine, with at least 30 timed calls each for levels 1 and 2 and at least 20 for level 3 (same counts as step 0).
3. Results SHALL report median and p95 per variant, and the ratio of medians. WHEN p95 exceeds 3× the median THEN the run SHALL be flagged, and for level 3 SHALL be repeated once as in step 0.
4. Noise band for every gate ratio: WHEN a ratio is at least 0.95× its threshold but below it THEN the case SHALL be rerun once, both runs SHALL be kept, and a case still below the threshold SHALL be reported as "within noise" for the developer to decide. It SHALL NOT be reported as a pass.
5. Each result file SHALL record machine specs, load average at start and end, library versions (sahi, numba, numpy, torch, torchvision, ultralytics, supervision, fastpipo and its git commit), thread counts (`NUMBA_NUM_THREADS`, torch threads), GPU index, and the full configuration.
6. Before timing any variant pair, the benchmark SHALL check that the candidate's output equals the baseline's within Requirement 1.9, using the day 1 golden helpers. A mismatch not explained by an ambiguous pair SHALL abort that run.
7. Input lists for level 2 SHALL be copied per timed call if SAHI mutates them, and the benchmark SHALL verify that repeated calls return identical output.
8. Numbers SHALL be labeled as single-machine measurements. The report SHALL NOT present synthetic results as final or as real-data evidence.
9. Model weights (AGPL-3.0) and raw box dumps SHALL stay outside the repository.
10. The README SHALL state that SAHI's numba baseline and FastPiPo are both single-threaded (verified from `@njit(cache=True)` without `parallel`), and SHALL record torch's thread count for the torchvision CPU reference.
11. WHEN the untimed warm-up call of a baseline takes more than 60 s or raises `MemoryError` THEN the case SHALL be recorded as "baseline infeasible" with the reason and measured duration, its timed runs SHALL be skipped, FastPiPo's time SHALL still be reported, and the case SHALL NOT count toward the gate. (numba code cannot be interrupted by a signal, so the limit is checked after the call returns.)

### Requirement 6: Levels 1 and 2 on five box sets

**User story:** As the developer, I want kernel and full-postprocess comparisons across box counts and distributions, so that the level 2 gate is evaluated.

#### Acceptance criteria

1. Sets SHALL be `uniform`, `seam`, `clustered`, `mixed_scale` at sizes 500, 1,000, 2,000, 5,000, and 20,000 boxes, plus `real`: the raw outputs of the step 0 images (three single images, 2×2 and 4×4 mosaics) captured with the VisDrone-fine-tuned model at GPU, imgsz 640, batch 8, conf 0.1, and shifted to full-image coordinates.
2. Config SHALL be IoS, threshold 0.5, class-aware, which is `get_sliced_prediction`'s default.
3. **Level 1 (kernel):** SAHI `batched_greedy_nmm` on the `(N, 6)` array (phase 1 only) versus `fpp.greedy_nmm` (phase 1 and phase 2) on the same data. The report SHALL label that FastPiPo does more work in this comparison.
4. **Level 2 (full postprocess):** SAHI `GreedyNMMPostprocess.__call__` on a list of `ObjectPrediction` versus `FastGreedyNMMPostprocess` on the same list, and also versus `fpp.sahi.greedy_nmm` on the array (array in, arrays out). The two FastPiPo variants SHALL be labeled: adapter (objects in, objects out) and array (array in, arrays out).
5. The level 2 gate verdict SHALL be computed from the adapter variant against SAHI numba, using ratio of medians: pass when ≥ 2.0 for every `real` and `seam` case with N ≥ 1,000, and ≥ 1.0 for every `clustered` case, with the noise band of Requirement 5.4.
6. The report SHALL show the array variant separately, because it is the level 2 view of the array-native path.
7. For `real`, the `(N, 6)` array and the `ObjectPrediction` list SHALL be the ones SAHI's postprocess would receive: the captured raw outputs passed through the SAHI reconstruction (clamp, filter, shift), then `object_prediction_list_to_numpy`. For the synthetic sets, the list SHALL be built from the array with shift (0, 0) and no full shape.

### Requirement 7: Level 3 end-to-end

**User story:** As the developer, I want the end-to-end ratio on the dense GPU configuration, so that the level 3 gate is evaluated.

#### Acceptance criteria

1. Level 3 SHALL compare, on the same process and model object, interleaved: (a) `get_sliced_prediction` with the numba backend, (b) the same with `FastGreedyNMMPostprocess` plugged in, (c) the array-native path, and (d) `get_sliced_prediction` with SAHI's auto backend (labeled "vs auto").
2. Images SHALL be the step 0 densest 1360×765 image and the 2×2 mosaic (the gate images), plus the median image, the 1920×1080 image, and the 4×4 mosaic for context.
3. Config SHALL be GPU0, imgsz 640, batch size 8, conf 0.1, slice 512, overlap 0.2, GREEDYNMM, IoS, 0.5, class-aware, `perform_standard_pred=True`, 3 warm-up and 20 timed calls. A second config with imgsz 1280, batch 1, conf 0.25 SHALL be reported for context on the two gate images.
4. The report SHALL give total time, the share spent in merge, and the ratio of medians (a)/(c) as the level 3 headline, with (a)/(b) as the drop-in result.
5. The level 3 gate verdict SHALL be pass when (a)/(c) ≥ 1.3 on both gate images in the first config.
6. The report SHALL state how close the result is to the step 0 ceilings (2.10× and 1.61× for the gate images).
7. The report SHALL list where array-native saves time (no `convert_original_predictions`, one device-to-host transfer per image, no `ObjectPrediction`), so the gain is attributed correctly.

### Requirement 8: supervision `InferenceSlicer` measurement

**User story:** As the developer, I want to know how much of supervision's tiled inference is merging, so that I can decide whether a supervision adapter is worth building.

#### Acceptance criteria

1. The benchmark SHALL run `supervision==0.32.3` (installed in the spike env on 30 Nov 2026) `InferenceSlicer` on the gate images with the same Ultralytics model object, imgsz, conf, and device, `slice_wh=(512, 512)`, `overlap_wh=(102, 102)` (SAHI's `int(0.2 × 512)`), `thread_workers=1`, and `batch_size` 1 and 8, with `overlap_filter` set to `NON_MAX_SUPPRESSION` (default, IoU 0.5) and to `NON_MAX_MERGE` with `overlap_metric` IOS, threshold 0.5.
2. It SHALL report the share of total time spent in the merge step, measured by wrapping the instance's `_merge_slice_detections` (concatenation) and `_apply_overlap_filter` (NMS/NMM) separately, the box count entering the filter, and the end-to-end ceiling if the filter cost were zero. supervision tiles differently from SAHI and runs no full-image pass, so box counts are not comparable and SHALL be reported as such.
3. It SHALL also time `fpp.greedy_nmm` on the same boxes and label it as different semantics (SAHI greedy NMM, not supervision NMM). The report SHALL NOT claim a supervision speedup, because supervision semantics are not implemented in day 2.
4. WHEN the installed `InferenceSlicer` API differs from the assumptions in this spec THEN the implementer SHALL read the installed source and adapt, and record the differences.

### Requirement 9: torchvision `batched_nms` reference point

**User story:** As the developer, I want to know how much more merging costs than plain NMS, so that "merging vs NMS" is quantified without calling NMS a competitor.

#### Acceptance criteria

1. The benchmark SHALL time torchvision `batched_nms` (IoU 0.5) on the same boxes as levels 1 and 2, on CPU and on GPU0, next to `fpp.greedy_nmm` (IoU 0.5 and IoS 0.5 variants).
2. GPU timings SHALL synchronize before and after, and SHALL report separately (a) boxes already on the GPU and (b) including host-to-device and device-to-host transfer.
3. Every table row SHALL be labeled "different algorithm (NMS)". The report SHALL NOT present it as a baseline for the gate.
4. powerboxes and lsnms SHALL NOT be added in day 2, because FastPiPo has no NMS yet. They join the benchmark when NMS exists.

### Requirement 10: Results, gate verdict, and records

**User story:** As the developer, I want one place that states the measured results and the gate outcome, so that I can make the continue/stop decision.

#### Acceptance criteria

1. Results SHALL be written to `benchmarks/results/spike_day2/` as JSON per benchmark plus a `README.md` with setup, tables, the three gate criteria with measured values, caveats, and reproduction commands. A `run_day2.sh` SHALL reproduce everything with environment variables like `run_step0.sh`.
2. The README SHALL state each gate criterion as pass, fail, or within noise, with the numbers, and SHALL NOT change the criteria in this spec after seeing results.
3. The decision on whether to continue, change the pitch, or stop SHALL be left to the developer. The README SHALL give a recommendation with reasons but SHALL NOT edit the gate.
4. After the verdict, the plan (§7.3 results, §8 day 2 status, §16 decision log) and `.kiro/steering/product.md` (roadmap, selling point) SHALL be updated to match, and `.kiro/steering/structure.md` SHALL be checked.
5. WHEN a gate criterion fails by a margin that one bounded optimization could close THEN one profiling-driven optimization pass MAY be done (Task 9), with the stop rule defined in the design. The README SHALL report numbers before and after.

### Requirement 11: Scope limits

1. Day 2 SHALL NOT implement NMS, transitive NMM, supervision semantics, OBB, tile cutting utilities, a supervision adapter, wheels, CI, or C++ unit tests.
2. Day 2 SHALL NOT change SAHI-mode semantics from day 1. Any C++ change SHALL keep all day 1 tests passing.
3. Day 2 SHALL NOT commit weights, raw detection dumps, or images. Mosaics and dumps live under the work directory outside the repository.
4. The shift and clamp SHALL stay in Python/NumPy unless the level 3 profile shows them as a measurable share of the array-native time. A C++ fused version is a follow-up, not day 2.
