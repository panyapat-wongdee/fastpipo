# Implementation plan: reference tie order for the remaining ensemble-boxes drop-ins

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `non_maximum_weighted`, `weighted_boxes_fusion_experimental`, `weighted_boxes_fusion_rotated`,
`weighted_boxes_fusion_quadrangle` and `nms` / `nms_method(method=3)` of `fastpipo.ensemble_boxes` match
ensemble-boxes 1.0.11 bit for bit with tied scores, as WBF 1D/3D/HBB already do.

**Architecture:** Python computes the reference's visit and final orders with the reference's own `argsort` calls on
arrays of the reference's dtype and hands them to the existing C++ cores; NMS uses an `argsort` compiled by numba,
imported lazily. The native API is not touched.

**Tech Stack:** Python 3.10+, NumPy 1.26/2.x, numba (optional, lazy), C++17 core, nanobind, pytest, Catch2.

**Spec:** `.kiro/specs/v0.6-tie-order/design.md` (decided by the developer, 5 Dec 2026). Reference sources:
`~/miniforge3/envs/fastpipo-spike/lib/python3.12/site-packages/ensemble_boxes/`.

## Global Constraints

- Environment: prepend `~/miniforge3/envs/fastpipo-spike/bin` to `PATH`. Rebuild after C++ changes:
  `python -m pip install -e . --no-build-isolation -q`. NumPy 1.26 check: `/tmp/np126/bin/python -m pip install
  --no-build-isolation . -q`, then run the golden files with `/tmp/np126/bin/python -m pytest`.
- Full suite: `python -m pytest -q -p no:cacheprovider tests/python` (about 15 min) after every task that changes code;
  on `/tmp/np126` after Tasks 3 and 4. C++: `cmake --build build/cpp -j && ctest --test-dir build/cpp`, ASan:
  `cmake --build build/asan -j && ./build/asan/tests/cpp/fastpipo_tests`.
- Native functions (`fpp.*`) keep FastPiPo's tie rule; their results must not change.
- New golden tests compare strictly: `assert_same_run(ref, got, ties=False)` from
  `tests/python/golden/ensemble_reference.py` (arrays bit for bit with dtypes, and warnings by category, text, order).
- Existing tests stay unchanged. All new tie tests go in `tests/python/golden/test_eb_ties_golden.py`.
- numba is never a runtime dependency: import it inside a function, fall back to FastPiPo's tie rule when the import
  fails.
- Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. No push, no
  tag. English only.

## Review Focus

1. **NMS without numba**: the drop-in must still return a valid NMS (the result for distinct scores unchanged) and
   not raise. Pinned in Task 3: `test_nms_without_numba_falls_back`.
2. **NMS score dtypes**: numba's argsort runs on the reference's score dtype (float32 or float64; weighted scores are
   float64); float16 boxes keep raising `NotImplementedError("float16")`. Pinned in Task 3:
   `test_nms_tied_scores_match[float32|float64][weights None|[2, 1]]`.
3. **Experimental WBF with non-integer labels and ties**: one global sort before the split by `np.unique` of the
   float labels, so labels 1.2 and 1.7 stay apart and keep the global order. Pinned in Task 1:
   `test_experimental_tied_scores_float_labels_match`.
4. **Zero scores kept by `skip_box_thr=0.0`** (all tied at 0, NaN clusters) in rotated and quadrangle fusion: with the
   reference's order the NaN rows and their warnings must match strictly. Pinned in Task 2:
   `test_rotated_zero_scores_match`, `test_quadrangle_zero_scores_match`.
5. **NMW with equal model weights and interleaved labels**: `weights / max(weights)` makes many weighted scores equal,
   and labels in first-seen (not ascending) order. Pinned in Task 1: `test_nmw_tied_scores_interleaved_labels_match`.

---

### Task 1: NMW and experimental WBF

**Files:**
- Modify: `python/fastpipo/_fusion.py` (`_eb_nmw_rows`, `_eb_seed`), `python/fastpipo/ensemble_boxes.py`
  (`non_maximum_weighted`, `weighted_boxes_fusion_experimental`)
- Create: `tests/python/golden/test_eb_ties_golden.py`

**Interfaces:**
- Consumes: `_reference_visit_order(labels, s_eff, columns)`, `_reference_final_order(scores, columns, float32_table)`
  (existing, `_fusion.py`).
- Produces: `_eb_nmw_rows(b, s_eff, c, thr, with_class, reference_order=False)` and
  `_eb_seed(..., with_class, reference_order=False)`; the drop-in passes `reference_order=True`. The test helper
  `_both(name, *args, **kwargs)` in `test_eb_ties_golden.py` (calls `getattr(eb, name)` and `getattr(fpp_eb, name)`
  through `run_recorded` and checks `assert_same_run(..., ties=False)`), reused by Tasks 2 and 3.

- [ ] **Step 1: Write the failing tests** in `test_eb_ties_golden.py`, inputs from `synthetic.ensemble_lists(n, m, seed=3)`
  with scores rounded by `np.round(s, decimals)` and `skip_box_thr=0.05` (no zero scores):
  - `test_nmw_tied_scores_match[decimals 1|2][size (300,3)|(2000,2)][weights None|first_double]`, where
    `first_double` is `[2.0] + [1.0] * (models - 1)`
  - `test_nmw_tied_scores_interleaved_labels_match`: labels `[3, 0, 3, 1, 0, ...]` (first-seen order 3, 0, 1),
    `weights=[1, 1]`, scores rounded to 1 decimal
  - `test_experimental_tied_scores_match[decimals 1|2][conf_type avg|max|box_and_model_avg|absent_model_aware_avg]`
  - `test_experimental_tied_scores_float_labels_match`: labels drawn from `[1.2, 1.7, 3.0]`
- [ ] **Step 2: Run** `pytest tests/python/golden/test_eb_ties_golden.py -q`. Expected: FAIL on most cases (tie order).
- [ ] **Step 3: Implement.** NMW with `reference_order`: visit order `_reference_visit_order(c, s_eff, 6)`, final order
  `_reference_final_order(row_scores, 6, True)` (NMW rows are float32). Experimental with `reference_order`: global order
  `s_eff.argsort()[::-1]` (`s_eff` is `data[:, 1]` in the reference's dtype), final order
  `overall[:, 1].argsort()[::-1]` (float32 table). Pass `reference_order=True` from both drop-in functions.
- [ ] **Step 4: Run** the new file, `tests/python/golden/test_ensemble_boxes_dropin.py`,
  `tests/python/golden/test_wbf_eb_golden.py`, then the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `fix: NMW and experimental WBF drop-ins order tied scores as ensemble-boxes does`.

### Task 2: rotated and quadrangle fusion

**Files:**
- Modify: `python/fastpipo/_oriented_fusion.py` (`fuse`), `python/fastpipo/ensemble_boxes.py`
  (`weighted_boxes_fusion_rotated`, `weighted_boxes_fusion_quadrangle`)
- Test: `tests/python/golden/test_eb_ties_golden.py`

**Interfaces:**
- Consumes: Task 1's `_both`; `_reference_visit_order`, `_reference_final_order`.
- Produces: `fuse(shape, rows, labels, weights, thr, conf_type, allows_overflow, pair_search=0, reference_order=False)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_rotated_tied_scores_match[decimals 1|2][conf_type avg|max|box_and_model_avg|absent_model_aware_avg]` and
    `test_quadrangle_tied_scores_match[...]`, inputs `synthetic.ensemble_rotated_lists(300, 3, seed=3)` /
    `ensemble_quad_lists(300, 3, seed=3)`, scores rounded, `skip_box_thr=0.05`
  - `test_rotated_zero_scores_match`, `test_quadrangle_zero_scores_match`: 40 boxes per model, every score `0.0`,
    `skip_box_thr=0.0`, `iou_thr=0.55`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** With `reference_order`: replace the visit order by
  `_reference_visit_order(labels, rows[:, 1], width)` and the final order by
  `_reference_final_order(overall[:, 1], width, False)` (both reference tables are float64); the rest of `fuse`
  (envelopes, corners, per-label slicing) follows the new order unchanged. The drop-ins pass `reference_order=True`.
- [ ] **Step 4: Run** the new file, `test_wbf_rotated_golden.py`, `test_wbf_quadrangle_golden.py`,
  `test_wbf_oriented_edges_golden.py`, `tests/python/property/test_oriented_fusion_index.py`, then the full suite.
  Expected: PASS.
- [ ] **Step 5: Commit** `fix: rotated and quadrangle WBF drop-ins order tied scores as ensemble-boxes does`.

### Task 3: NMS (`method=3`)

**Files:**
- Modify: `include/fastpipo/algorithms/soft_nms.hpp`, `src/core/soft_nms.cpp` (`eb_nms`), `src/bindings/module.cpp`
  (`eb_nms_py`), `python/fastpipo/ensemble_boxes.py` (`nms_method`), `tests/cpp/test_soft_nms.cpp`
- Test: `tests/python/golden/test_eb_ties_golden.py`

**Interfaces:**
- Consumes: Task 1's `_both`.
- Produces: C++ `eb_nms(boxes, scores, class_ids, n, iou_thr, search = Auto, const std::int64_t* order = nullptr)`:
  with `order`, every input index once, buckets in ascending class id, each in visit order (rank = position); without
  it, today's FastPiPo rule. Binding `_core.eb_nms_f32/_f64(..., pair_search=0, order=None)`. Python
  `_numba_argsort(values) -> np.ndarray | None` in `ensemble_boxes.py`: the result of a numba-jitted
  `values.argsort()`, compiled once per dtype and cached in a module dict; `None` when numba cannot be imported (log
  `"numba not available; nms ties follow FastPiPo's rule"` at debug level once).

- [ ] **Step 1: Write the failing tests:**
  - Catch2 `eb_nms follows an explicit order among tied boxes`: three identical boxes, equal scores, order `{2, 0, 1}`
    keeps `{2}`; without an order keeps `{0}`.
  - `test_nms_tied_scores_match[dtype float32|float64][weights None|[2, 1]]` and
    `test_nms_method3_tied_scores_match[iou_thr 0.3|0.5]`: `synthetic.ensemble_lists(1000, 2, seed=3, dtype=...)`,
    scores rounded to 2 decimals, through `_both("nms", ...)` / `_both("nms_method", ..., method=3)`.
  - `test_nms_without_numba_falls_back`: `monkeypatch.setitem(sys.modules, "numba", None)` and clear the cache of
    `_numba_argsort`; on distinct scores the result equals the reference's; on tied scores it returns without error.
  - `test_soft_nms_ties_unchanged[method 1|2]`: tied scores through `_both("soft_nms", ...)` (pins that soft-NMS
    already matches; expected to PASS before and after).
- [ ] **Step 2: Run** them. Expected: the Catch2 test does not compile (no `order` parameter); the NMS golden tests
  FAIL; the soft-NMS test PASSES.
- [ ] **Step 3: Implement.** In `eb_nms`, when `order` is given use it instead of the internal stable sort (validate
  in the binding that it is a permutation and that buckets are contiguous in ascending class id). In `nms_method`
  (`method == 3`): for each label in `np.unique` order, `idx = np.flatnonzero(codes == k)`,
  `idx[_numba_argsort(scores[idx])[::-1]]` with `scores` in the dtype the reference sorts (the drop-in's scores; float64
  where the drop-in converts integer scores); concatenate and pass as `order`. Without numba pass no order.
- [ ] **Step 4: Run** C++ tests, ASan, the new file, `test_ensemble_boxes_dropin.py`, `test_soft_nms_golden.py`, the
  full suite on NumPy 2.x and the golden files on `/tmp/np126`. Expected: PASS.
- [ ] **Step 5: Commit** `fix: NMS drop-in orders tied scores with numba's argsort, as ensemble-boxes does`.

### Task 4: docs, benchmarks

**Files:**
- Modify: `docs/semantics.md` (tie bullets of the v0.4, v0.5 and v0.6 "Documented differences", and the v0.4
  "How FastPiPo applies these rules"), `docs/decisions.md`, `README.md` (section 4 "ensemble-boxes drop-in" and the
  performance rows if they move), `CHANGELOG.md` (0.6.0 Changed), `benchmarks/results/v0.4/{README.md,v0_4.json}`,
  `benchmarks/results/v0.5/{README.md,v0_5.json}`, `.kiro/steering/product.md` (quoted ranges, if they move)

- [ ] **Step 1: Docs.** State that every ensemble-boxes drop-in that sorts now follows the reference's order (NumPy's
  `argsort`, numba's for NMS, exact on the same machine and library versions; NMS without numba falls back to
  FastPiPo's rule); correct the earlier statement that soft-NMS used FastPiPo's tie rule (its loop selects with
  `argmax`, which FastPiPo always followed). One decision row: "All sorting drop-ins follow the reference's tie order",
  with the numba fallback and why numba stays optional. Native API unchanged.
- [ ] **Step 2: Re-run** `python benchmarks/python/bench_v0_4.py --out /tmp/v0_4.json` and
  `python benchmarks/python/bench_v0_5.py --out /tmp/v0_5.json` (all levels; the reference checks run first). Expected:
  every agreement check passes. Copy the JSON over the committed files (home paths replaced by `~`), update the tables
  and the quoted ranges in the results READMEs, `README.md` and `product.md` where they change.
- [ ] **Step 3: Verify** the full suite on NumPy 2.x and `/tmp/np126`, ctest, ASan. Expected: all pass.
- [ ] **Step 4: Commit** `docs, bench: tie order of the ensemble-boxes drop-ins; re-run v0.4 and v0.5 benchmarks`.
