# Implementation plan: v0.1 — complete HBB merging, adapters, tests and CI

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

Work in `~/miniforge3/envs/fastpipo-spike`. GPU work uses GPU0 only. Commit after each top-level task as "Panyapat Wongdee" with `git -c user.name=... -c user.email=... commit`; never change git config, never push. Keep weights, images and raw dumps outside the repository. Read `.kiro/steering/merge-semantics.md` before touching any algorithm. The full suite (425 passed at the start) must pass after every task.

When a reference behaves differently from this spec, stop, record the observed behavior with a minimal reproduction, and update `merge-semantics.md` and the spec before changing code.

- [x] 1. Core generalization (no behavior change)
  - [x] 1.1 Add `Method`, `Semantics`, `MergeOptions`, `MergeResult` (with the `GreedyNmmResult` alias) to `types.hpp`. Move bucketing, ranking and candidate enumeration from `greedy_nmm.cpp` into a shared driver (`src/core/merge.cpp`), with greedy NMM sahi as the only method wired in.
  - [x] 1.2 Add `_core.run_f32/run_f64` and switch `_api.py` to them; keep `greedy_nmm_f32/f64` working. Rename the Python result class to `MergeResult` with the alias.
  - [x] 1.3 Full suite passes unchanged; spot-check that greedy NMM timings on `uniform_20000` and `real_visdrone_mosaic_4x4` are within 5% of day 2.
  - _Requirements: 14.2_

- [x] 2. Multi-level grid
  - [x] 2.1 Replace the overflow list with levels as in design "Multi-level grid"; brute force for m < 64 under `Auto`.
  - [x] 2.2 Extend `tests/python/property/test_pair_search.py` and the clustered/mixed-scale grid test to cover buckets of 1–63 boxes and large-box-heavy inputs; all must equal brute force.
  - [x] 2.3 Measure greedy NMM IoU and IoS at 20,000 boxes on all day 2 sets with the day 2 protocol, before and after, and keep the numbers for the v0.1 benchmark README (Requirement 4.4).
  - _Requirements: 4.1–4.4_

- [x] 3. NMS
  - [x] 3.1 Implement NMS phase 1, the sahi and supervision decisions, `metric_sv`, NMS output ordering, and suppressor groups.
  - [x] 3.2 Python: `fpp.nms`, `fpp.sahi.nms`, supervision threshold range check, `merge_tiles(method="nms")`.
  - [x] 3.3 Unit tests without references: hand-checked cases (strict vs non-strict equality, threshold 0 and 1, class buckets, output order across classes with equal scores), validation.
  - _Requirements: 1.1–1.5, 3.5, 5.1–5.3_

- [x] 4. Transitive NMM (sahi)
  - [x] 4.1 Implement NMM phase 1 with the dominance rule and input-index claim order, reusing sahi phase 2.
  - [x] 4.2 Python: `fpp.nmm`, `fpp.sahi.nmm`, `merge_tiles(method="nmm")`, the supervision `ValueError`.
  - [x] 4.3 Hand-checked tests: the PR #1524 chain, equal-score non-duplicates not claiming each other, exact duplicates claimed, claim order by input index, threshold 0.
  - _Requirements: 2.1–2.6, 5.1_

- [x] 5. supervision greedy NMM
  - [x] 5.1 Implement the supervision phase 2 (union, area-weighted score in double, keeper class) and enable `semantics="supervision"` in `greedy_nmm` and `merge_tiles`.
  - [x] 5.2 Hand-checked tests: weighted score, zero total area fallback, singleton score unchanged, `m32 > 0` rule at threshold 0.
  - _Requirements: 3.1–3.6_

- [x] 6. Reference harness and golden tests
  - [x] 6.1 Add `dense_cluster` and `distinct_scores` to the datasets, and the reference runners, `sahi_path`, and semantics-aware ambiguity checks to `bench_common.py`.
  - [x] 6.2 SAHI golden tests for NMS and NMM (`tests/python/golden/test_nms_sahi.py`, `test_nmm_sahi.py`) over the Requirement 8.1 matrix, plus boundary and tie cases, plus postprocess-class comparisons.
  - [x] 6.3 `test_sahi_path_coverage.py` (Requirement 8.2). If a path is not reached, add a dataset size or the `dense_cluster` set until it is.
  - [x] 6.4 supervision golden tests (`test_supervision_golden.py`) per Requirement 8.4, comparing function-level results and `Detections` outputs including dtypes.
  - [x] 6.5 `merge_tiles` golden tests extended to `nmm` and `nms`, sahi semantics, and greedy NMM supervision semantics against `InferenceSlicer`-style concatenation (shift then supervision `with_nmm`).
  - _Requirements: 2.2–2.4, 3.2, 5.3, 8.1–8.6_

- [x] 7. Adapters
  - [x] 7.1 SAHI: shared base class, `FastNMMPostprocess`, `FastNMSPostprocess`, `register()` / `unregister()`; golden tests against `NMMPostprocess` / `NMSPostprocess`; a `get_sliced_prediction` equality test with `register()` for GREEDYNMM, NMM, NMS and for confidence 0.05 (SAHI's NMS switch), skipped when the VisDrone image or weights are missing (paths from `VISDRONE_DIR` / `VD_MODEL` environment variables).
  - [x] 7.2 supervision: `fastpipo/supervision.py` per design; golden tests for `with_nms` and `with_nmm` with extra `data` columns, tracker ids, metadata, float32 and float64 boxes, mask delegation, error cases, and a no-import test.
  - _Requirements: 6.1–6.4, 7.1–7.6_

- [x] 8. Property tests
  - [x] 8.1 Add `hypothesis` to `requirements-test.txt` and install it. Write `tests/python/property/test_invariants.py` per Requirement 9 with a `derandomize=True` CI profile registered in `tests/python/conftest.py`. Keep the run under 60 s.
  - _Requirements: 9.1, 9.2_

- [x] 9. C++ tests
  - [x] 9.1 Add `option(FASTPIPO_BUILD_TESTS OFF)`, `tests/cpp/CMakeLists.txt` with Catch2 v3 via `FetchContent` at a pinned release tag, and tests per Requirement 10.1.
  - [x] 9.2 Build and run them normally and with `-fsanitize=address,undefined`; both must pass with no sanitizer reports. Confirm `pip install .` does not build them.
  - _Requirements: 10.1–10.3_

- [x] 10. CI and formatting
  - [x] 10.1 Write `.github/workflows/ci.yml` per design. Run each job's commands locally where possible: Python 3.12 with NumPy 1.26 and with the latest 2.x in fresh venvs, Python 3.10 in a temporary conda env created with `~/miniforge3/bin/conda create -p /tmp/fpp-py310 python=3.10` (delete it afterwards), and the sanitizer job. The ARM job cannot run here; say so in the handoff.
  - [x] 10.2 Add `.clang-format`, apply it to `include/` and `src/` in a separate commit with no other changes, and rerun the suite.
  - _Requirements: 11.1–11.4_

- [x] 11. Benchmarks
  - [x] 11.1 Extend `bench_postprocess.py` with the NMS, NMM and supervision variants (Requirement 13.1), install `powerboxes==0.3.1` in the env and add it to `requirements-bench.txt`. powerboxes is class-agnostic IoU NMS: compare it on class-agnostic runs only and check its kept set against SAHI's before timing.
  - [x] 11.2 Run levels 1 and 2 on all sets with the day 2 protocol, write `benchmarks/results/v0.1/` (JSON, generated tables, README with the grid before/after, the greedy NMM gate re-check, and caveats).
  - _Requirements: 4.4, 13.1–13.3_

- [x] 12. Documentation and release preparation
  - [x] 12.1 Rewrite `README.md`, add `docs/architecture.md` and `CHANGELOG.md`, bump the version to 0.1.0 in `pyproject.toml`, `python/fastpipo/__init__.py` and `src/bindings/module.cpp`.
  - [x] 12.2 Build an sdist with `python -m build --sdist`, install it in a fresh venv, run the test suite against it.
  - [x] 12.3 Update `.kiro/steering/structure.md`, plan §8 (v0.1 status), §16 (decisions taken during implementation), and `.kiro/steering/product.md`. Run the secret and forbidden-file checks from day 2, confirm `git status` is clean, and report results, unverified items (CI jobs), and any spec deviations to the developer.
  - _Requirements: 12.1–12.5_

## Addendum tasks (Requirements 15–17)

- [x] 13. PR #1524 option: `MergeOptions::recheck_members`, `recheck_match` in the Python API, `FastNMMPostprocess(recheck_match=None)` following the installed SAHI, `register(nmm_recheck_match=None)`, the reference runner, golden and hand-checked tests, docs.
- [x] 14. `merge_tiles(semantics="supervision")` follows `InferenceSlicer` (no clamp or filter, shift with NumPy promotion); golden test with a real `InferenceSlicer`.
- [x] 15. Requirement 17.1 and 17.2: PR example test under 0.14.1 semantics; README `InferenceSlicer` snippet.
- [x] 16. Level 3 for supervision (`bench_supervision.py`), results and README section in `benchmarks/results/v0.1/`.
- [x] 17. Independent review of the whole v0.1 diff; fix confirmed findings; full verification (Python suite, C++ normal and sanitizers, sdist), docs and plan updated.
