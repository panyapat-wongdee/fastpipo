# Implementation plan: v0.6 — 3D and 1D weighted box fusion

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fastpipo.ensemble_boxes.weighted_boxes_fusion_3d` / `_1d` and `fpp.weighted_boxes_fusion` on `(N, 2, 3)` /
`(N, 2)` reproduce ensemble-boxes 1.0.11 bit for bit; three-level benchmarks with MONAI (3D) and ActionFormer (1D);
version 0.6.0, not released.

**Architecture:** As the v0.4 HBB WBF.
- One C++ call per function clusters every label and computes the fused rows in the reference's storage dtype.
- Python does the input handling (drop-in prefilter, or native validation), the visit order (tie rule), the
  confidence rescale with the reference's own NumPy expressions, the warnings replay and the final sort.
- The v0.4 `eb_fuse` is not touched; the new rules live in `fusion_nd.{hpp,cpp}` and `python/fastpipo/_fusion_nd.py`.

**Tech Stack:** C++17, nanobind, Catch2, Python 3.10+, NumPy 1.26/2.x, numba (reference only), pytest, hypothesis;
reference `ensemble-boxes==1.0.11` (already pinned). Benchmarks only: MONAI, ActionFormer (clone, not vendored).

**Spec:** `.kiro/specs/v0.6-fusion-3d-1d/design.md` (approved 4 Dec 2026). Read it before every task, especially
"Reference behavior". Where the spec and the installed reference code disagree, the code wins: fix the spec in the
same commit.

## Global Constraints

- Environment: `~/miniforge3/envs/fastpipo-spike/bin/python` (prepend its `bin` to `PATH`; the system cmake is 3.16).
  NumPy 1.26 check: venv `/tmp/np126`, install with `/tmp/np126/bin/python -m pip install --no-build-isolation .`
  (not editable).
- Rebuild after C++ changes: `python -m pip install -e . --no-build-isolation -q`.
- C++ tests: `cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure`; sanitizers:
  `cmake --build build/asan -j && ./build/asan/tests/cpp/fastpipo_tests`.
- Full Python suite: `python -m pytest -q -p no:cacheprovider tests/python` (about 14 min; do not use `-q -q`). It
  must pass after every task that changes code, on NumPy 2.x; Tasks 3, 4 and 8 also on `/tmp/np126`.
- Keep existing tests unchanged. The only allowed edits:
  - `test_ensemble_boxes_validation.py::test_eb_forwarder_without_reference_v06` (deleted with the forwarders)
  - `golden/test_ensemble_boxes_dropin.py::test_eb_forwarder_signatures_match` (the two names move to `IMPLEMENTED`)
  - `golden/test_ensemble_boxes_dropin.py::test_eb_forwarders_call_reference` (deleted)
  - `test_greedy_nmm_validation.py:13` (version)
  List them in the commit message.
- Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. Never change
  git config, push or tag. Check the diff for secrets.
- Core C++ includes no Python headers; `-ffp-contract=off` stays PUBLIC. Release the GIL in the new bindings.
- Golden comparisons: `np.array_equal` with the dtype checked, no tolerance; weighted scores distinct per label, else
  `assert_same_modulo_ties` (`tests/python/golden/ensemble_reference.py`). Warnings compared by category, message and
  count (`warnings.catch_warnings(record=True)` with `simplefilter("always")`).
- Copying ensemble-boxes code only with its MIT notice (`fastpipo/ensemble_boxes.py` already carries it). Never copy
  ActionFormer or MONAI code into the repo; import them from clones outside it.
- No model weight, dataset file or clone in the repo; everything under `~/datasets/`. English only. Add only the tests
  listed here.

## Review Focus

1. **Labels above 2**24.** A joined cluster stores its label in float32, and both references then compare it with the
   new box's float64 label: 3D skips the cluster, 1D sets its IoU to -1 (which still takes part in `argmax`, so it can
   win when `iou_thr < -1`). Pinned in Tasks 2 and 3: `test_*_large_labels_match`.
2. **Zero total score** (zero scores with `skip_box_thr=0.0`, or a zero weight). NaN/inf fused rows, the
   `RuntimeWarning` text and count, the 3D NaN cluster with IoU 0 that joins at `iou_thr < 0`, the 1D NaN that wins
   `argmax`. Pinned in Tasks 2 and 3: `test_*_zero_score_matches[thr]` with `thr in (0.55, -0.5)`.
3. **The weights' own dtype** (float32, int, float16, and `weights.sum() == 0`), through `float(score) * weights[t]`
   and the rescale. Reuse v0.4's `_weights_array`, `_checked_weights` and `_row_scores`. Pinned in Tasks 2 and 3:
   `test_*_weight_dtypes_match`, run on both NumPy versions.
4. **3D output dtype.** float32 only when every cluster of every label was joined, float64 as soon as one singleton
   exists anywhere. Pinned in Task 3: `test_3d_output_dtype_matches[all_joined|one_singleton|two_labels_mixed]`.
5. **List input and the zero-size warning text.** `box_part` is formatted with `str()`, so a Python list row and a
   NumPy row give different messages. Pinned in Tasks 2 and 3: `test_*_zero_size_warning_text_matches[list|array]`.

---

### Task 1: Step 0 probes and the exact rules

**Files:**
- Create: `benchmarks/python/v0_6_step0.py`, `benchmarks/results/v0.6_step0/{step0.json,README.md}`
- Modify: `.github/workflows/ci.yml` (probe step in `test` and `test-arm`), `docs/semantics.md` (new section
  "v0.6 reference rules")

**Interfaces:**
- Produces: `python benchmarks/python/v0_6_step0.py [--probe NAME ...] [--out PATH]`, non-zero exit on failure;
  probes `numba_types`, `numba_nan`, `iou_1d`, `rescale_3d`, `dtype_3d`, `division_warnings`; the rules in
  `docs/semantics.md` that Tasks 2 and 3 implement.

- [ ] **Step 1: Write the probes**, following `v0_5_step0.py` (same `versions()`, `PROBES`, JSON layout):
  - `numba_types`: `bb_intersection_over_union_3d.inspect_types()` for (float32, float64) and (float64, float64)
    arguments; record the type of every intermediate. Then 200,000 random pairs plus near-threshold pairs (IoU within
    1e-7 of 0.55) and touching boxes: compare the numba result with a Python oracle written with `np.float32` /
    `np.float64` scalars in the recorded types and operation order. Any bit difference fails (it would mean FMA or a
    different order).
  - `numba_nan`: the numba results of `max(0, x)`, `max(a, b)`, `min(a, b)` with NaN in each position, float32 and
    float64, through a tiny `@jit(nopython=True)` wrapper; and the IoU with NaN in every coordinate of `A` and of `B`.
    Record the rule as a table.
  - `iou_1d`: `bb_iou_array` of the reference against a scalar float64 expression `inter / ((la + lb) - inter)` on
    random and touching segments.
  - `rescale_3d`: the 3D rescale expression on `np.float32` and `np.float64` row scores with weights float64, float32,
    float16, int64; record the result dtype and the bits after storing into a float32 / float64 row.
  - `dtype_3d`: the reference output dtype for (all clusters joined), (one singleton), (two labels, one all joined).
  - `division_warnings`: for a zero-total-score cluster, the warnings (category, message, count) of one `get_weighted_box`
    call in 3D and 1D, and of the rescale division with `weights.sum() == 0`.
- [ ] **Step 2: Run** `python benchmarks/python/v0_6_step0.py --out benchmarks/results/v0.6_step0/step0.json` and
  `/tmp/np126/bin/python benchmarks/python/v0_6_step0.py`. Expected: exit 0 on both. Write the README with the tables.
- [ ] **Step 3: Write "v0.6 reference rules"** in `docs/semantics.md`: the numba types and NaN table, the 1D IoU
  order, the rescale dtype rule, the output dtype rule, the warning list. Correct the design where a probe disagrees.
- [ ] **Step 4: Add the CI step** `python benchmarks/python/v0_6_step0.py` to `test` and `test-arm`, after the v0.5
  probe step.
- [ ] **Step 5: Commit** `step0: v0.6 probes (numba types and NaN rule, 1D IoU, 3D rescale and dtype, warnings)`.

### Task 2: 1D core, native `(N, 2)` and `weighted_boxes_fusion_1d`

**Files:**
- Create: `include/fastpipo/algorithms/fusion_nd.hpp`, `src/core/fusion_nd.cpp`, `tests/cpp/test_fusion_nd.cpp`,
  `python/fastpipo/_fusion_nd.py`, `tests/python/golden/test_wbf_1d_golden.py`
- Modify: `CMakeLists.txt` (source), `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp`,
  `python/fastpipo/_fusion.py` (dispatch), `python/fastpipo/ensemble_boxes.py`, `benchmarks/datasets/synthetic.py`

**Interfaces:**
- Produces (C++, `namespace fastpipo`):
  ```cpp
  struct EbFusionNd {
      std::vector<double> boxes;              // K * 2 * D (D = 1 or 3), reference row order x1.., x2..
      std::vector<double> scores;             // K, score before rescale, in the row's storage dtype
      std::vector<double> weights;            // K, weight sum (1D); 0 for 3D
      std::vector<std::uint8_t> joined;       // K, 1 if the row is a float32 get_weighted_box row
      std::vector<double> zero_conf_terms;    // per join with conf == 0: the 2*D float32 sums, then conf
      std::vector<std::int64_t> zero_conf_cluster;  // cluster index of each such join
      std::vector<std::int64_t> class_ids, indptr, indices;  // per cluster; CSR members in join order
  };
  EbFusionNd eb_fuse_1d(const double* boxes, const double* scores, const double* weights,
                        const std::int64_t* class_ids, const std::int64_t* order, std::size_t n, double thr,
                        bool conf_max, bool f32_division, PairSearch search = PairSearch::Auto);
  ```
  `order` as in v0.4 `eb_fuse` (labels contiguous in output order, each in visit order).
- Produces (binding): `_core.eb_fuse_nd(dim: int, boxes (n, 2*dim) f64, scores, weights, class_ids i64, order i64,
  thr, conf_max, f32_division, pair_search=0) -> (boxes, scores, weights, joined, zero_terms, zero_cluster,
  class_ids, indptr, indices)`; `dim=3` raises until Task 3.
- Produces (Python, `_fusion_nd.py`):
  - `fuse_rows(dim, coords, s_eff, w_eff, labels, ids, weights, thr, conf_type, allows_overflow, pair_search=0)
    -> (fused (K, 2*dim) in storage values, scores (K,), labels_out (K,) int64, joined (K,) bool, indptr, indices)`,
    clusters in output order (after rescale and final sort), with the warnings replayed. Shared by native and drop-in.
  - `weighted_boxes_fusion_nd(boxes, scores, class_ids, *, iou_threshold, metric, num_models, conf_type, model_ids,
    model_weights, allows_overflow, clustering) -> FusionResult` for `(N, 2)` and `(N, 2, 3)`.
  - `_tie_order_nd(coords, score, *leading)`: like `_fusion._tie_order` over `coords.shape[1]` columns.
- Produces (synthetic): `ensemble_1d_lists(n_per_model, n_models=3, num_classes=3, seed=0, jitter=0.02,
  out_of_range=False, dtype=np.float64)` and, for Task 3, `ensemble_3d_lists(...)` with the same signature and
  guarantees as `ensemble_lists` (coordinates in [0, 1], distinct scores also after a float32 cast,
  `out_of_range` adds ~5% clamped and ~2% inverted rows).

- [ ] **Step 1: Write the failing golden tests** in `test_wbf_1d_golden.py`, each comparing
  `fastpipo.ensemble_boxes.weighted_boxes_fusion_1d` with the reference (boxes, scores, labels with dtypes, and
  warnings):
  - `test_1d_matches[conf_type][allows_overflow][weights None|random][skip 0.0|0.3][out_of_range][size (300,3)|(2000,2)]`
  - `test_1d_large_labels_match[thr 0.55|-2.0]` (labels `2**24 + 1`, `2**53 + 1`)
  - `test_1d_zero_score_matches[thr 0.55|-0.5]`, `test_1d_weight_dtypes_match[float32|int64|float16|zero_sum]`
  - `test_1d_zero_size_warning_text_matches[list|array]`, `test_1d_unknown_conf_type_raises` (`ValueError`, the
    reference's exit text), `test_1d_length_mismatch_raises`, `test_1d_nan_raises`, `test_1d_empty` (`(0, 2)`)
  - `test_1d_native_matches_dropin[conf_type]`: `fpp.weighted_boxes_fusion(b.reshape(-1, 2), ...)` on prefiltered
    in-range input equals the drop-in (boxes, scores; exact int64 class ids) and `semantics=None` resolves to
    `"ensemble_boxes"`; `semantics="supervision"` raises `ValueError`
  - `test_1d_pair_search_identical[0|1|2]`
- [ ] **Step 2: Run** `pytest tests/python/golden/test_wbf_1d_golden.py -q`. Expected: FAIL (still forwards).
- [ ] **Step 3: Implement `eb_fuse_1d`** with the 1D rule of the spec and "v0.6 reference rules": float32 accumulators
  as `eb_fuse`'s `Acc`; IoU `inter / ((la + lb) - inter)`; a cluster whose stored label differs (joined and
  `double(float(label)) != double(label)`) gets -1; first maximum wins, first NaN wins, then `best <= thr` means no
  match; record `zero_conf_terms` for every join with `conf == 0`. Index for `thr >= 0` and finite rows (builder's
  type); results identical for every `pair_search`.
- [ ] **Step 4: Catch2 tests** in `test_fusion_nd.cpp`: two overlapping segments fuse to the weighted mean rounded to
  float32; a singleton keeps its float64 row; the large-label rule; brute force equals the index on 1,000 random
  segments.
- [ ] **Step 5: Implement the Python side.**
  - `_fusion_nd.fuse_rows`: rescale with `_fusion._eb_rescale` on the float64 table (the 1D rule is the HBB rule)
    when no denominator is zero; otherwise run the reference's per-cluster scalar expressions, so the warnings say
    `"... in scalar divide"` once per division as the reference's do (`test_1d_weight_dtypes_match[zero_sum]`);
    replay each zero-conf join with `np.array(terms[:2], np.float32) /= np.float64(terms[2])`; final order
    `_tie_order_nd(fused, scores)`; labels of joined clusters through float32 for the drop-in.
  - `_fusion.weighted_boxes_fusion`: `semantics=None` default; resolve per shape; `(N, 2)` and `(N, 2, 3)` go to
    `_fusion_nd.weighted_boxes_fusion_nd` (deferred import); native checks: `metric="iou"`, `num_models is None`,
    `clustering="sequential"`, finite input, `conf_type` in the four types (1D) or `{"avg", "max"}` (3D).
  - `ensemble_boxes.weighted_boxes_fusion_1d`: prefilter with the reference's checks, swap, clamp x1 then x2, zero
    length skip with `"Zero length line segment skipped: {}.".format(box_part)`, rows
    `[label, score * w, w, t, x1, x2]` via `_row_scores`; then `fuse_rows(1, ...)`; empty
    `np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,))`. Move the name to `IMPLEMENTED` in the drop-in test and delete
    its forwarder.
- [ ] **Step 6: Run** the golden file, the C++ tests and the full suite. Expected: PASS.
- [ ] **Step 7: Commit** `feat: 1D weighted box fusion (native (N, 2) and weighted_boxes_fusion_1d), bit-exact against ensemble-boxes 1.0.11`.

### Task 3: 3D core, native `(N, 2, 3)` and `weighted_boxes_fusion_3d`

**Files:**
- Modify: `include/fastpipo/algorithms/fusion_nd.hpp`, `src/core/fusion_nd.cpp`, `tests/cpp/test_fusion_nd.cpp`,
  `src/bindings/module.cpp`, `python/fastpipo/_fusion_nd.py`, `python/fastpipo/ensemble_boxes.py`,
  `tests/python/test_ensemble_boxes_validation.py`, `tests/python/golden/test_ensemble_boxes_dropin.py`
- Test: `tests/python/golden/test_wbf_3d_golden.py`

**Interfaces:**
- Consumes: Task 2's `EbFusionNd`, `_core.eb_fuse_nd`, `fuse_rows`, `weighted_boxes_fusion_nd`.
- Produces: `EbFusionNd eb_fuse_3d(const double* boxes, const double* scores, const std::int64_t* class_ids,
  const std::int64_t* order, std::size_t n, double thr, bool conf_max, bool f32_division,
  PairSearch search = PairSearch::Auto);` and `_core.eb_fuse_nd(3, ...)` (weights ignored).

- [ ] **Step 1: Write the failing golden tests** in `test_wbf_3d_golden.py`, as Task 2 for `weighted_boxes_fusion_3d`:
  - `test_3d_matches[conf_type avg|max][allows_overflow][weights][skip][out_of_range][size (300,3)|(2000,2)]`
  - `test_3d_large_labels_match`, `test_3d_zero_score_matches[thr 0.55|-0.5]`,
    `test_3d_weight_dtypes_match[float32|int64|float16|zero_sum]`
  - `test_3d_output_dtype_matches[all_joined|one_singleton|two_labels_mixed]`
  - `test_3d_zero_size_warning_text_matches[list|array]`, `test_3d_swap_and_clamp_warnings_match` (warning order x, y,
    z swaps then x1, x2, y1, y2, z1, z2 clamps)
  - `test_3d_unknown_conf_type_falls_back_to_avg` (drop-in: no exception, result equal to the reference;
    native: `ValueError`), `test_3d_native_rejects_box_and_model_avg`
  - `test_3d_native_matches_dropin[avg|max]`: on `b.reshape(-1, 2, 3)`, result boxes shape `(K, 2, 3)`
  - `test_3d_pair_search_identical[0|1|2]`, `test_3d_negative_threshold_matches`
- [ ] **Step 2: Run** `pytest tests/python/golden/test_wbf_3d_golden.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `eb_fuse_3d`**: IoU with the types and NaN rule of "v0.6 reference rules" (float32 volume
  for joined clusters, `interVol == 0` returns 0.0, helpers that mirror numba's `min`/`max`); loop in cluster order,
  skip a mismatched stored label, `iou > best` with `best = thr`; float32 accumulators; `zero_conf_terms` as in 1D.
  Index on the `x, y` envelope for `thr >= 0` and finite rows.
- [ ] **Step 4: Catch2 tests**: the float32-volume case where a float64 volume would change the match (construct
  from the probe's near-threshold pairs), the NaN-cluster-joins case at `thr = -0.5`, brute force equals the index.
- [ ] **Step 5: Implement the Python side.**
  - `fuse_rows(3, ...)`: the 3D rescale per cluster with scalar expressions on the stored row score
    (`np.float32` if joined, else `np.float64`): `v * min(ws, n) / ws` or `v * n / ws` with `ws = weights.sum()`,
    stored back in the row's dtype; `'max'` uses the same formula. Replay zero-conf joins with
    `np.array(terms[:6], np.float32) /= np.float64(terms[6])`. Drop-in output dtype float32 iff every cluster is
    joined, else float64.
  - `ensemble_boxes.weighted_boxes_fusion_3d`: unknown `conf_type` becomes `'avg'` silently; prefilter as the spec;
    rows `[label, score * w, x1, y1, z1, x2, y2, z2]`; empty `np.zeros((0, 6)), ...`.
  - Delete `_forwarder` and the v0.6 forwarder tests listed in Global Constraints.
- [ ] **Step 6: Run** the golden file, C++ tests, ASan, the full suite on NumPy 2.x and on `/tmp/np126` (golden files
  of Tasks 2 and 3). Expected: PASS.
- [ ] **Step 7: Commit** `feat: 3D weighted box fusion (native (N, 2, 3) and weighted_boxes_fusion_3d), bit-exact against ensemble-boxes 1.0.11`.

### Task 4: Shape errors in the other functions and property tests

**Files:**
- Modify: `python/fastpipo/_api.py`, `python/fastpipo/_soft_nms.py`, `python/fastpipo/_fusion.py`
  (`non_maximum_weighted`), `python/fastpipo/_tiles.py`
- Test: `tests/python/test_wbf_cases.py` (new tests appended), `tests/python/property/test_fusion_nd.py`

**Interfaces:**
- Produces: `_api._reject_nd(boxes, name)`, raising
  `NotImplementedError(f"{name} does not support 1D (N, 2) or 3D (N, 2, 3) boxes; only weighted_boxes_fusion does")`;
  the `(N, 6)` message of `weighted_boxes_fusion`: the existing `"boxes must have shape (N, 4) or (N, 4, 2), got ..."`
  plus `"; reshape 3D boxes (x1, y1, z1, x2, y2, z2) to (N, 2, 3)"`.

- [ ] **Step 1: Write the failing tests** in `test_wbf_cases.py`:
  `test_nd_shapes_rejected[nms|nms_result|greedy_nmm|nmm|soft_nms|non_maximum_weighted|merge_tiles][(3,2)|(3,2,3)]`
  (`NotImplementedError`, message names `weighted_boxes_fusion`), `test_wbf_n6_hint` (`ValueError` matching
  `reshape 3D boxes`), `test_wbf_default_semantics_unchanged_for_hbb` (default equals `semantics="supervision"` on
  `ensemble_lists` data). Property tests in `test_fusion_nd.py` (hypothesis, both dims): clusters partition the input;
  results do not depend on input order after `_tie_order_nd`; `pair_search` 1 and 2 agree.
- [ ] **Step 2: Run** them. Expected: the rejection tests FAIL (`ValueError`), the property tests PASS.
- [ ] **Step 3: Implement** `_reject_nd` and call it first in each function; the `(N, 6)` hint in
  `weighted_boxes_fusion`.
- [ ] **Step 4: Run** the full suite. Expected: PASS (`test_obb_validation.py` shape tests unchanged).
- [ ] **Step 5: Commit** `feat: 1D and 3D shapes raise NotImplementedError outside weighted_boxes_fusion; property tests`.

### Task 5: Benchmarks, levels 1 and 2

**Files:**
- Create: `benchmarks/python/bench_v0_6.py`, `benchmarks/python/summarize_v0_6.py`

**Interfaces:**
- Produces: `bench_v0_6.py [--sizes ...] [--repeats N] [--skip-e2e] [--only 3d|1d] [--out PATH]` writing the v0.5
  JSON layout (`kernel`, `postprocess`, `e2e_3d`, `e2e_1d`); `summarize_v0_6.py PATH` printing the Markdown tables.
  Tasks 6 and 7 add the `e2e_*` parts.

- [ ] **Step 1: Write the script** following `bench_v0_5.py`: check equality with the reference before timing;
  level 1 (3D: one `find_matching_box` scan of the reference over K clusters against `eb_fuse_3d` on one label with
  the same clusters; 1D: `find_matching_line_segment_quickly` against the 1D core, same shape); level 2 drop-in
  against `ensemble_boxes` on `ensemble_3d_lists` / `ensemble_1d_lists` with 1,000, 3,000, 10,000 boxes, skipping a
  reference call over 60 s; native path timed too.
- [ ] **Step 2: Run** `python benchmarks/python/bench_v0_6.py --skip-e2e --out /tmp/v0_6_l12.json` and the summary.
  Expected: every equality check passes; tables print.
- [ ] **Step 3: Commit** `bench: v0.6 levels 1 and 2 (3D and 1D WBF)`.

### Task 6: Level 3a, 3D: MONAI lung nodule detection on LUNA16

**Files:**
- Modify: `benchmarks/python/bench_v0_6.py` (`e2e_3d`), `requirements-bench.txt` (MONAI and its readers, pinned)

- [ ] **Step 1: Check terms** of the `lung_nodule_ct_detection` bundle (Apache-2.0 per its card), LUNA16 and
  LIDC-IDRI. Record them for the README. If a term forbids benchmarking by this project, stop and report to the
  developer.
- [ ] **Step 2: Download** outside the repo: the bundle (`python -m monai.bundle download lung_nodule_ct_detection
  --bundle_dir ~/datasets/models/monai`), the fold-0 data split json, and the LUNA16 subset that holds the fold-0
  validation scans (original mhd/raw, `whether_raw_luna16=true`) into `~/datasets/luna16/`. Record sizes, URLs and
  checksums.
- [ ] **Step 3: Add `e2e_3d`**: load the bundle's detector with its `inference.json` settings; per scan, inference
  on the original and on flips along x, y, z; boxes in image (voxel) coordinates as `x1, y1, z1, x2, y2, z2`, flipped
  boxes mapped back, normalized by the volume size; rank the fold-0 scans by raw box count once (cached in
  `~/datasets/work_v0.6/`) and time the densest `--top` (default 6). Variants, timed interleaved: inference only,
  `+ ensemble_boxes.weighted_boxes_fusion_3d`, `+ fastpipo` drop-in, `+ fpp.weighted_boxes_fusion` native, and fusion
  alone (ref / FastPiPo). Equality check before timing.
- [ ] **Step 4: Run** `python benchmarks/python/bench_v0_6.py --only 3d --out /tmp/v0_6_3d.json`. Expected: equality
  passes; numbers recorded.
- [ ] **Step 5: Commit** `bench: v0.6 level 3a (MONAI lung nodule TTA, 3D WBF)`.

### Task 7: Level 3b, 1D: ActionFormer on THUMOS14

**Files:**
- Modify: `benchmarks/python/bench_v0_6.py` (`e2e_1d`), `requirements-bench.txt` (only what the ActionFormer inference
  needs, pinned)

- [ ] **Step 1: Check terms** of the ActionFormer repository and checkpoint (MIT per its repository) and of the
  THUMOS14 features and annotations. Stop and report if a term forbids this use.
- [ ] **Step 2: Prepare** outside the repo: clone `happyharrycn/actionformer_release` at a recorded commit into
  `~/datasets/work_v0.6/actionformer_release`, build its extension per its `INSTALL.md`, download `thumos.tar.gz`
  (check the md5 `375f76ffbf7447af1035e694971ec9b2`) and the THUMOS14 I3D checkpoint.
- [ ] **Step 3: Add `e2e_1d`**: import the model from the clone (`sys.path`), load `configs/thumos_i3d.yaml` and the
  checkpoint, run the forward pass on the test-video features and take the candidate segments before ActionFormer's
  NMS step (per video: segments in seconds, scores, labels), normalized by the video duration. Rank videos by
  candidate count once and time the densest `--top`. Variants, interleaved: inference only, `+ ensemble_boxes
  .weighted_boxes_fusion_1d`, `+ fastpipo` drop-in, `+ native`, fusion alone, and ActionFormer's own soft-NMS on the
  same candidates as a labeled reference point (a different algorithm). Equality check before timing.
- [ ] **Step 4: Run** `python benchmarks/python/bench_v0_6.py --only 1d --out /tmp/v0_6_1d.json`. Expected: equality
  passes.
- [ ] **Step 5: Run the whole benchmark** into `benchmarks/results/v0.6/v0_6.json`, write
  `benchmarks/results/v0.6/README.md` as the v0.5 one (question, what was timed, tables from the summary, findings,
  limits including the near-1× 3D end-to-end gain, versions, dataset credits and license notes, reproduce steps).
- [ ] **Step 6: Commit** `bench: v0.6 level 3b (ActionFormer THUMOS14, 1D WBF) and results`.

### Task 8: Docs, decisions and version 0.6.0

**Files:**
- Modify: `docs/semantics.md`, `docs/architecture.md`, `docs/decisions.md`, `.kiro/steering/{product,structure,tech}.md`,
  `README.md`, `CHANGELOG.md`, `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`,
  `CITATION.cff`, `python/fastpipo/ensemble_boxes.py` (module docstring), `tests/python/test_greedy_nmm_validation.py:13`

- [ ] **Step 1: Docs**: `semantics.md` native 3D/1D rules and the drop-in differences; `architecture.md` the
  `fusion_nd` core; `decisions.md` rows for: native 3D/1D with `(N, 2, 3)` / `(N, 2)` and `semantics=None`;
  `NotImplementedError` in the other functions (was `ValueError`); 3D unknown `conf_type` (drop-in falls back
  silently, native raises); the end-to-end models and datasets; any plan B from Task 1. Steering: product scope
  (3D and 1D WBF), structure (new files), tech (shape dispatch list). README feature list, performance rows from
  `benchmarks/results/v0.6/`, roadmap; CHANGELOG 0.6.0 (unreleased, held with 0.3.0 to 0.5.0).
- [ ] **Step 2: Version 0.6.0** in the five places and the version test.
- [ ] **Step 3: Verify**: full suite on NumPy 2.x and `/tmp/np126`, ctest, ASan, the step 0 probe. Expected: all pass.
- [ ] **Step 4: Commit** `release: prepare 0.6.0 (unreleased; held with 0.3.0 to 0.5.0)`.
