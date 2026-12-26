# v0.25 Implementation Plan

**Spec:** `specs/v0.25-benchmarks/design.md`

## Global Constraints

- No result changes except where the reference's does; no golden test is loosened; `docs/decisions.md` is append-only.
- CHANGELOG 0.25.0 undated. No push, tag or release unless the developer asks.

## Task 1: benchmarks on Colab — done 25 Dec 2026
## Task 2: compact masks — done 25 Dec 2026
## Task 3: 3D benchmark — done 26 Dec 2026

## Task 4: SAHI 0.18.0 and Ultralytics 8.4.259 — done 26 Dec 2026

- [x] Pins, CI and documents; the drop-in reads `match_metric` as SAHI 0.18.0 does. Before the move: the SAHI tests on 0.17.0 and
      0.18.0, 3,658 passed on each; the Ultralytics tests on 8.4.259, 766 passed.

## Task 5: supervision 0.36 — done 26 Dec 2026

- [x] `tests/python/golden/supervision_036.py` and `test_supervision_removals.py`. All 20 test files that use supervision passed
      without what is announced for removal; the adapter tests also passed on supervision's `develop` branch (c25ee59).

## Task 6: randomized goldens — done 26 Dec 2026

- [x] `test_random_sahi.py` and `test_random_supervision.py`. Beyond the fixed seeds: 35,952 calls of the SAHI classes on both
      backends and more than 10,000 calls of the supervision functions, no difference but the order of the `data` names, which
      supervision takes from a set. Each of the two bugs of 0.23 put back makes them fail.
- [x] Found on the way: dense masks in a `np.ma.MaskedArray` (fixed).

## Task 7: benchmark of supervision's box filters — done 26 Dec 2026

- [x] `merge.supervision_filters.synthetic` in the `quick` suite. Published since Task 13.

## Task 8: NumPy 2.6.0rc1 — done 26 Dec 2026

- [x] The full suite on it without numba, ensemble-boxes and the model runtimes: 5,748 passed, 1,268 skipped.
- [ ] When NumPy 2.6.0 and a numba that supports it are out: raise the CI cap (not in this version).

## Task 9: `with_fusion`, phase 1 — done 26 Dec 2026

- [x] `test_adapter_supervision_fusion.py` first (59 failed), then `with_fusion` for plain boxes.
- [x] `test_random_references.py`; Catch2 3.16.1; `actions/upload-pages-artifact` 5.0.1; the comment of `requirements-bench.txt`.

## Task 10: `with_fusion`, phase 2 — done 26 Dec 2026

- [x] Goldens for every option on boxes, oriented boxes and masks; about 7,200 more random calls with OpenBLAS's Prescott and
      default kernels and with 4 threads, no difference.
- [x] C++: `src/core/sv_fusion.cpp`, one clustering loop for the three geometries; thread-equality cases; the benchmark
      `fusion.with_fusion.synthetic`.

## Task 11: pose, phase 3 — done 26 Dec 2026

- [x] Flip testing (`average_flipped_heatmaps`, `average_flipped_simcc`) against mmpose 1.3.2 and transformers.
- [x] 3D SimCC (`decode_simcc_3d`) against rtmlib 0.0.16. The RTMW3D head has no flip test, so z is not flipped.

## Task 12: audit of the whole project — done 26 Dec 2026

- [x] Fixed, each with a test that failed first: `with_fusion` on oriented boxes with unequal source weights and extreme scores
      (supervision sums them as exact fractions); `clustering="seed"` of the native WBF with `conf_type="max"`, a box without
      area or a threshold of 1 (`IndexError`); `crop_tiles` on input of another type (`AttributeError`).
- [x] A C++ thread test for the fusion of oriented boxes and masks (TSan sees only the C++ tests); the binding `rtmlib_nms_f64`,
      which nothing used, is gone; a stale path in `docs/semantics.md`.
- [x] Without a finding: about 117,000 random calls of the SAHI classes against SAHI 0.18.0, random and mutated input to the
      public functions (no crash, no other exception type), the pose functions at 1 and 4 threads, every call in the documents
      against the signatures, the source distribution, the pins of CI, and the suite on Python 3.11 with NumPy 1.26 (8,328 passed).
- [x] After the fixes: the full suite on the newest pins, 9,126 passed, 15 skipped; 18 wall-clock tests; 291 C++ tests; the
      changed areas on the previous pins; format, mypy, documentation. TSan was not run locally (its runtime is incomplete there).

## Task 13: speed review of the whole project — done 26 Dec 2026

- [x] Every public function profiled for its share of Python and C++ time, and the drop-ins also on lists of 6, 30 and 100 boxes.
      Changed: the list "Faster, with the same results" of the CHANGELOG. The old and the new package return the same digests on
      random calls (boxes, scores, groups, warnings and errors) of the ensemble-boxes drop-in, seed clustering, the
      supervision adapter and `near_pairs`; each new kernel has a Catch2 case.
- [x] Tried and dropped: a vectorized test of every pair in `near_pairs` (no gain; binning the points along x is what helped).
- [x] Left as they are: NMS and greedy NMM, oriented merges, `box_iou`, mask crops and the resize, where the kernels take
      nearly all of the time. On lists of about 6 boxes ensemble-boxes itself is still as fast or faster than its drop-in (a
      fraction of a millisecond per call); from about 30 boxes the drop-in is faster.
- [x] After it: the full suite on the newest pins, 9,126 passed, 15 skipped; 18 wall-clock tests; 299 C++ tests; Python 3.11
      with NumPy 1.26, 8,337 passed; the changed areas on the previous pins, 2,678 passed; format, clang-tidy on the changed
      files, mypy, documentation. No new parallel section.
- [x] Measured again on Colab, 26 Dec 2026, one VM: the 23 benchmarks that time code changed since the first run, no error and every
      compared case equal. LUNA16 stays (the change is under a millisecond of a call of 158 s). Every claim updated. One got
      slower: the kernel of supervision's WBF rule on plain boxes, 7% to 12% from 5,000 boxes, the price of one loop for every geometry and option
      (phase 2).

## Task 14: checks

- [x] Locally, after phase 3: the full suite with the model runtimes, 9,109 passed, 15 skipped; 18 wall-clock tests; the
      supervision goldens on supervision 0.32.3 and without what 0.36 removes; the C++ tests (290), those of fusion, masks and
      oriented boxes also with ASan and UBSan; clang-format, clang-tidy on the changed files, mypy, `mkdocs build --strict`,
      generated pages. The mask and oriented kernels are as fast as before the row helpers moved.
- [x] After the push: every check of `fc8213b` passed (CI run 51939844704; the sanitizers and the Windows wheel ran on `16d9ae2`,
      which has the same package code). The macOS wheel job found eight tests of the Colab driver that needed a git checkout;
      they bring their own repository now.
- [x] Release workflow without publishing on `fc8213b` (run 51945520602): every wheel built and tested, goldens on the
      Linux x86-64, Windows and macOS wheels. Nothing was uploaded to TestPyPI.
