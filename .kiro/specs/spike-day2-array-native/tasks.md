# Implementation plan: Spike day 2 — array-native merge path, SAHI adapter, three-level benchmarks

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

Work in `~/miniforge3/envs/fastpipo-spike` (Python 3.12). Use GPU0 (`CUDA_VISIBLE_DEVICES=0`) for every GPU run. Commit after each top-level task as "Panyapat Wongdee" using `git -c user.name=... -c user.email=... commit`. Do not modify git config, and do not push. Keep weights, mosaics, raw dumps, and images outside the repository (`WORK_DIR=/tmp/fastpipo-day2`). Do not add tests beyond those listed here.

Read `.kiro/steering/merge-semantics.md` first. Day 1 tests (287 passing) must keep passing after every task.

Gate criteria are fixed in `requirements.md`. Do not change them after seeing results.

- [x] 1. `fpp.merge_tiles`
  - [x] 1.1 In `_api.py`, factor option validation into `_check_options(semantics, metric, threshold)` and the validated core call into `_run_core(b, s, c, metric_code, threshold, agnostic, pair_code)`. `_greedy_nmm_impl` keeps its behavior and error messages. Run the day 1 suite.
    - _Requirements: 1.3_
  - [x] 1.2 Write `python/fastpipo/_tiles.py` as specified in design "Pipeline", export `merge_tiles` from `__init__.py`.
    - _Requirements: 1.1, 1.2, 1.4–1.8, 1.10_
  - [x] 1.3 Write `tests/python/test_merge_tiles.py`: hand-checked shift, clamp with `full_shape`, validity filter (dropped rows never appear, `keep` and `groups.indices` refer to original rows), tile order as tie-break, empty tiles in `tile_counts`, all rows dropped, mismatched lengths, negative counts, non-integer and oversized offsets, NaN input, float64 input, `(N, 4, 2)` raising `NotImplementedError`, and no index map when nothing is dropped (check `keep` identity with `greedy_nmm` on pre-shifted boxes).
    - _Requirements: 1.3–1.8, 1.10_
  - [x] 1.4 Add `benchmarks/python/bench_common.py` with the SAHI helpers moved from `tests/python/golden/sahi_reference.py` (`to_object_predictions`, ambiguity helpers, `sahi_groups`, `sahi_merged`) plus `to_sahi_predictions(raw boxes, scores, class ids, tile_counts, tile_offsets, full_shape)` that builds `ObjectPrediction` like SAHI's Ultralytics wrapper (clamp, validity filter, `shift_amount`, `full_shape`) and applies `get_shifted_object_prediction`. Make `sahi_reference.py` re-export from it, so day 1 golden tests keep importing the same names. `supervision==0.32.3` is already installed in the env (it added scipy, av, defusedxml, pyDeprecate and left numpy at 2.5.4); add it, `torch`, `torchvision`, and `ultralytics` at their installed versions to `requirements-bench.txt`.
    - _Requirements: 1.9, 5.5_
  - [x] 1.5 Write `tests/python/golden/test_merge_tiles_sahi.py`: generate per-tile raw outputs by assigning each box of the uniform and seam datasets to a SAHI-layout tile (slice 512, overlap 0.2, from `sahi.slicing.get_slice_bboxes`) that contains its top-left corner and subtracting that tile's offset (1/64 px quantization keeps the values exact), run `merge_tiles` and the SAHI reconstruction on both backends, IoU and IoS, class-aware and class-agnostic, below and above 2,000 boxes per class, plus a case with boxes beyond the tile edge that the clamp and validity filter must remove, plus a case with an extra standard-prediction tile (offset 0, 0) listed last. Use the day 1 pass criteria.
    - _Requirements: 1.5, 1.7, 1.9_
  - Commit after 1.5 passes.

- [x] 2. SAHI-compatible postprocess class
  - [x] 2.1 Implement `FastGreedyNMMPostprocess` in `python/fastpipo/sahi.py` as specified in design (attribute extraction reads `p.bbox.box`). Importing `fastpipo.sahi` must still not import `sahi`.
    - _Requirements: 2.1–2.7_
  - [x] 2.2 Write `tests/python/golden/test_adapter_sahi.py` per Requirement 2.8: compare against `GreedyNMMPostprocess` on both backends over the day 1 matrix (a reduced matrix is fine: both datasets, both metrics, class-aware and agnostic, 1,500 and about 7,800 boxes, threshold 0.5), the A/B/C case, unchanged objects returned for keepers with no merged member (identity check), no mutation of the input list, and delegation when a prediction has a mask. Add a test that `import fastpipo.sahi` does not add `sahi` to `sys.modules` (run in a subprocess).
    - _Requirements: 2.1–2.8_
  - Commit.

- [x] 3. Clustered and mixed-scale datasets
  - [x] 3.1 Add `clustered()` and `mixed_scale()` to `benchmarks/datasets/synthetic.py` and `benchmarks/datasets/__init__.py` as specified. Check determinism, non-negative and non-inverted boxes, 1/64 quantization, and exact row count at 500 to 20,000. Check that `clustered` puts at least 80% of boxes in regions covering at most 5% of the image, and print the share of `mixed_scale` boxes that the day 1 grid sends to its overflow list.
    - _Requirements: 3.1–3.3_
  - [x] 3.2 Write `tests/python/golden/test_new_datasets_sahi.py` per Requirement 3.4 (use `drop_ambiguous`; assert the dropped count is below 5% of N). If SAHI is too slow on `clustered` at 7,800 boxes, reduce that size to 4,000 and note it in the test.
    - _Requirements: 3.4_
  - Commit.

- [x] 4. Array-native sliced prediction
  - [x] 4.1 Write `benchmarks/python/array_native_sliced.py` with `sliced_merge` as specified in design. Before writing, read the installed `get_sliced_prediction`, `get_prediction`, and `UltralyticsDetectionModel.perform_batch_inference`/`perform_inference` to copy model arguments and the standard-prediction step exactly. On one image, verify that the number of raw rows left after the clamp and validity filter equals the length of the `ObjectPrediction` list that `get_sliced_prediction` passes to its postprocess (capture it by plugging in a postprocess class that records its input).
    - _Requirements: 4.1–4.4_
  - [x] 4.2 Add the equivalence check (design "Equivalence check") as `python array_native_sliced.py --check IMAGE...` and run it on the gate images and both mosaics. It must report keeper count, member agreement, ambiguous pairs, and exit non-zero on an unexplained mismatch.
    - _Requirements: 4.5_
  - [x] 4.3 Add the `--breakdown` instrumented mode (slice, inference, concat and transfer, merge).
    - _Requirements: 7.7_
  - Commit.

- [x] 5. Levels 1 and 2 harness and real sets
  - [x] 5.1 Finish `bench_common.py`: `interleaved`, `summarize`, `env_info`, `write_json`, `check_equal`, and the baseline feasibility guard, as in design "Benchmark harness". Both baselines are single-threaded (verified: `@njit(cache=True)`, no `parallel`); record that and torch's thread count (Requirement 5.10).
    - _Requirements: 5.1–5.7, 5.10, 5.11_
  - [x] 5.2 Write `benchmarks/python/capture_raw.py`: for each gate image and the context images, run the VisDrone-fine-tuned model per tile (GPU0, imgsz 640, batch 8, conf 0.1, slice 512, overlap 0.2) through `sliced_merge(..., return_raw=True)` from Task 4, and save raw arrays and offsets as `.npz` under `WORK_DIR`.
    - _Requirements: 4.4, 6.1_
  - [x] 5.3 Write `benchmarks/python/bench_postprocess.py` for levels 1 and 2, including the torchvision `batched_nms` reference variants, five sets (`uniform`, `seam`, `clustered`, `mixed_scale`, `real`) at 500, 1,000, 2,000, 5,000, 20,000 boxes, IoS 0.5 class-aware, with the equivalence check before timing and the feasibility guard. Smoke test with N=1,000 and `--repeats 3`.
    - _Requirements: 5.1–5.8, 5.11, 6.1–6.7, 9.1–9.3_
  - Commit.

- [x] 6. Level 3 benchmark
  - [x] 6.1 Write `benchmarks/python/bench_end_to_end.py` with the four interleaved variants (`sahi_numba`, `sahi_adapter`, `array_native`, `sahi_auto`), the two configs from Requirement 7.3, the p95 rerun rule, and JSON output with the full environment. Restore SAHI's backend and `POSTPROCESS_NAME_TO_CLASS` in `finally`. Smoke test on the median image with `--repeats 3`.
    - _Requirements: 5.1–5.5, 7.1–7.4_
  - Commit.

- [x] 7. supervision measurement
  - [x] 7.1 Write `benchmarks/python/bench_supervision.py` per design (API already verified against 0.32.3) and Requirement 8, smoke test on the median image. Record any further API surprises in the README draft.
    - _Requirements: 8.1–8.4_
  - Commit.

- [x] 8. Full runs, results, and verdict
  - [x] 8.1 Write `benchmarks/python/run_day2.sh` (variables `PYTHON`, `VISDRONE_DIR`, `VD_MODEL`, `GPU`, `WORK_DIR`, like `run_step0.sh`) that rebuilds the mosaics, captures raw arrays, runs levels 1 and 2, level 3, and supervision, and writes JSON to `benchmarks/results/spike_day2/`.
    - _Requirements: 10.1_
  - [x] 8.2 Run it on GPU0. Check the load average first and note it. Level 1 and 2 runs are CPU-bound, so run them when the machine is quiet if possible. Keep all JSON.
    - _Requirements: 5.2–5.5, 6, 7, 8_
  - [x] 8.3 Write `benchmarks/results/spike_day2/README.md` per design "Results and verdict": setup, tables per level, attribution of the level 3 gain (Requirement 7.7), distance from the step 0 ceilings, the gate table with pass/fail/within-noise, caveats, and a recommendation that leaves the decision to the developer. Do not edit the criteria.
    - _Requirements: 7.4–7.7, 10.1–10.3_
  - Commit.

- [x] 9. Optimization pass (only if a gate row fails) — not needed: every gate row passed
  - [x] 9.1 If a gate row failed, profile the failing case (cProfile for Python, `perf` or timing instrumentation for C++), pick from the design's candidate list, and make at most two changes under the stop rule. Run the full test suite after each change. Rerun only the failed benchmark and record before and after in the README. If nothing failed, skip this task and note "not needed" in the README.
    - _Requirements: 10.5_
  - Commit.

- [x] 10. Records and handoff
  - [x] 10.1 Update the plan (§7.3 day 2 results, §8 day 2 status and gate verdict, §16 decision log rows) and `.kiro/steering/product.md` (roadmap, selling point if the verdict changes it). Check `.kiro/steering/structure.md` against the new files and update it.
    - _Requirements: 10.4_
  - [x] 10.2 Run `pytest tests/python -q` and report the pass count. Confirm `git status` is clean, no weights or dumps are tracked, and no secrets are present. Report the gate verdict, the main numbers, and the recommendation to the developer, and wait for the decision.
    - _Requirements: 10.2, 10.3, 11.3_
