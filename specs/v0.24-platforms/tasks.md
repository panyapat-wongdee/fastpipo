# v0.24 Implementation Plan

**Goal:** Support Python 3.15, test NumPy 2.6 before its release, drop Python 3.10, move the build tools, and stop
the required-check names from changing with each NumPy cap. Since 23 Dec 2026 also: follow the merge rule of SAHI 0.16.0.

**Spec:** `specs/v0.24-platforms/design.md`

## Global Constraints

- No change to any result, default or public signature in Tasks 1 to 5 (Tasks 6 and 7, added 23 Dec 2026, change some); every golden test passes unchanged and is never loosened.
- `docs/decisions.md` append-only; CHANGELOG 0.24.0 undated (`## 0.24.0 - unreleased`); `AGENTS.md` < 32,768 bytes.
- No push, tag or release unless the developer asks. Commit identity: Panyapat Wongdee <panyapat_wongdee@hotmail.com>,
  no `Co-Authored-By` trailer.

## Task 1: version 0.24.0 — done 22 Dec 2026

- [x] Version 0.24.0 in every file `tests/python/test_repo_versions.py` checks; CHANGELOG section; roadmap in
      `AGENTS.md` and `docs/guide/index.md`; decision-log rows.

## Task 2: Python 3.11 to 3.15 (findings 1 and 2) — done locally 22 Dec 2026

- [x] `requires-python = ">=3.11"`, classifiers 3.11 to 3.15, cibuildwheel `cp311-*` to `cp315-*`, CMake
      `find_package(Python 3.11 ...)`; README, `CONTRIBUTING.md`, `AGENTS.md` and `docs/architecture.md`.
- [x] CI: `test` legs py3.11 × NumPy 1.26 and py3.11 to 3.15 × NumPy 2.x; `test-platform` Windows py3.11 × NumPy 1.26.
- [x] Locally, the full suite with the mmpose and rtmlib wheels on Python 3.15 (NumPy 2.x) and on Python 3.11 with
      NumPy 1.26, the CI install steps unchanged. 22 Dec 2026: Python 3.15.3, NumPy 2.5.5: 6,658 passed, 175 skipped;
      Python 3.11.18, NumPy 1.26.4: 6,657 passed, 176 skipped; the wallclock guards passed on both.

## Task 3: NumPy 2.6 and check names (findings 3 and 4) — done locally 22 Dec 2026

- [x] Locally, the full suite on NumPy 2.6.0rc1 (Python 3.12) without numba and ensemble-boxes. 22 Dec 2026: 4,972
      passed, 1,024 skipped (the numba and ensemble-boxes goldens). One wallclock guard (oriented fusion with many
      labels, limit 6 s) failed while two other full runs loaded the machine; alone it passed three times, the four
      guards passed, and the fusion took 0.9 s on both NumPy 2.6.0rc1 and 2.5.5.
- [x] `upstream.yml` job `numpy-pre`: the pinned references on the newest NumPy with pre-releases, without numba and
      ensemble-boxes (it imports numba).
- [x] The `test` check names give the NumPy series; `tests/python/test_workflows.py` follows. The cap stays `<2.6`.

## Task 4: build tools (finding 5) — done locally 22 Dec 2026

- [x] scikit-build-core 1.2.1 in `requirements-build.txt`; cibuildwheel 4.4.0 by commit SHA in `ci.yml` and
      `release.yml` (`git ls-remote`, annotated tag dereferenced).
- [x] Local build and `tools/check_dist.py` on a wheel and the sdist built with the new pins. 22 Dec 2026: `python -m
      build` with scikit-build-core 1.2.1, a wheel from the sdist, `twine check --strict`, `abi3audit --strict` and
      `check_dist.py` passed; the metadata says `Requires-Python: >=3.11` and lists 3.11 to 3.15. cibuildwheel 4.4.0
      `--print-build-identifiers` lists cp311 to cp315 on every platform, no cp310 and no free-threaded build (no
      container engine here to build the Linux wheels).

## Task 5: checks and CI

- [x] Docs, workflow and agent-file tests; `mkdocs build --strict`; `gen_api --check`. 22 Dec 2026, the 0.24.0 build
      on Python 3.12, NumPy 2.5.5: 6,658 passed, 175 skipped; wallclock 4 passed. No package source changed but the
      version strings, so mypy was not rerun.
- [x] After the push (developer): every CI job passes, the wheel jobs included (`wheel-platform` runs on a build
      change). CI run 51029943978 on 297e3b1: 20 of 20 jobs passed (both macOS arm64 jobs got no runner on attempt
      1 and passed on attempt 3). py3.15 / NumPy 2.x 6,659 passed, 174 skipped; py3.11 / NumPy 1.26 6,658 passed,
      175 skipped; py3.11 / NumPy 2.x 6,659 passed, 174 skipped; Windows py3.11 / NumPy 1.26 6,656 passed, 177
      skipped; macOS arm64 6,657 passed, 176 skipped; the wheel jobs built and checked
      `fastpipo-0.24.0-cp312-abi3-macosx_11_0_arm64.whl` and the Windows wheel with cibuildwheel 4.4.0. Notebooks and
      CodeQL passed.
- [x] Developer: change the required checks of `main` as listed in the design ("Required checks of `main`").
      Done 22 Dec 2026: 19 required checks, each a job of CI run 51029943978 that passed.
- [x] Developer, when releasing: the TestPyPI rehearsal builds cp311 and cp312-abi3 wheels (12 wheels and the sdist,
      was 18 and the sdist) and tests the abi3 wheel on 3.15.
      Done 22 Dec 2026: Release run 51070900274 on `46442f8` published 12 wheels and the sdist to TestPyPI (no cp310,
      Requires-Python >=3.11). cibuildwheel tested every wheel on 3.11 to 3.15, reusing the abi3 wheel for 3.13 to
      3.15 (1,833 to 1,835 passed each); the golden tests on the built abi3 wheel passed on Linux (7,338 passed),
      Windows and macOS arm64 (6,657 passed each).

## Task 6: fixes from the pre-release audit (findings 6 to 8) — done locally 23 Dec 2026

- [x] `with_nmm` hands native Inference oriented boxes to supervision
      (`tests/python/golden/test_adapter_supervision_native_obb.py`). Random groups of native, ordinary and mixed rows
      against supervision 0.34.1: 0 of 8,681 calls differ, `ValueError` texts included.
- [x] The SAHI merge classes take id and name from the prediction SAHI picks
      (`tests/python/golden/test_adapter_sahi_categories.py`). Random boxes with large ids, several names for one id and
      tied scores: 0 of 86,222 calls differ from SAHI 0.15.0, 0 of 35,006 from SAHI 0.14.1. Old and new code timed
      alternately on 500 to 5,000 synthetic boxes: about 1% slower (at most 3%; at most 4% when every score is the same).
- [x] Speed claims against supervision limited to 0.33.1; known differences and reference versions in
      `docs/semantics.md`; CHANGELOG, roadmap and decision log.
- [x] Checks on Python 3.12, NumPy 2.5.5: 6,676 passed, 175 skipped; wallclock 4 passed; golden and reference tests on
      SAHI 0.14.1 and supervision 0.32.3 4,266 passed, 173 skipped (torch, Ultralytics and transformers not installed);
      mypy, `gen_api --check`, the benchmark page checks and `mkdocs build --strict` passed.

## Task 7: SAHI 0.16.0 and the second audit (findings 9 to 12) — done locally 23 Dec 2026

- [x] `semantics="sahi"` is the 0.16.0 rule in the core, the native API and `fastpipo.sahi`; `"sahi_0_15"` and
      `"sahi_0_14_1"` keep the older ones; the drop-ins follow the installed SAHI; `recheck_match` removed
      (`tests/python/test_sahi_rules.py`, `tests/python/golden/test_sahi_rule_options.py`).
- [x] Random scenes with tied scores, duplicates, large category ids and thresholds from 0 to 0.7: 0 of 41,268 (SAHI
      0.16.0), 39,794 (0.15.0) and 29,378 (0.14.1) drop-in calls differ, and 0 of 74,127, 72,045 and 63,335
      `merge_tiles` calls.
- [x] NMW on boxes without area and big-endian input (`test_nmw_zero_area.py`, `test_byte_order.py`).
- [x] Pins moved; `golden-legacy` also runs the SAHI goldens on 0.15.0.
- [x] Checks. Python 3.12, NumPy 2.5.5: unit tests 2,447 passed, 8 skipped; golden and reference tests on the new pins
      (torch, Ultralytics and transformers included) 5,147 passed, 10 skipped; wallclock 4 passed. SAHI goldens on 0.15.0
      2,883 passed. SAHI 0.14.1 and supervision 0.32.3 4,822 passed, 173 skipped (no torch). Python 3.11, NumPy 1.26.4:
      6,907 passed, 179 skipped. C++ tests passed, the merge tests also with ASan and UBSan. clang-format, clang-tidy,
      mypy, `gen_api --check` and `mkdocs build --strict` passed; four notebooks printed their stored output.
- [x] Speed, old and new build alternately on 100 to 20,000 synthetic boxes: no measurable change.

## Task 8: fixes from the third audit — done locally 23 Dec 2026

Every fix has a test that failed before it.

- [x] Thread pool: a worker that a section left out could take part twice in the next one, so a call hung, crashed or
      returned early (v0.21 to v0.23, more than one thread only). Found when the unit tests hung in `greedy_nmm`. The old
      pool hung within seconds to tens of seconds in a stress test with 4 threads; the fixed one ran 12 million sections
      with 4 and 8 threads, every item done exactly once (`tests/cpp/test_parallel.cpp`).
- [x] `Preprocessor(workers=N)` in a child forked after its first use (`test_preprocess_cases.py`).
- [x] `ResizeCrop` that cuts off one pixel, in the three mask decoders (`test_decode_outside.py`).
- [x] Annotations that rejected valid values; mypy also checks `tests/python/typed_user_code.py`.
- [x] `TypeError` for non-numeric logits, maps, prototypes and `weight_boxes` (`test_v09_validation.py`); `classify`
      independent of the memory layout; big-endian `merge_tile_maps` and `weight_boxes`; `paste_masks` with a one-image
      `BatchMeta`; the error text of `merge_tiles(masks=)`.
- [x] The guide warns about `cv2.warpAffine` of OpenCV 5.1.0 called from several threads.
- [x] Checks. Python 3.12, NumPy 2.5.5: unit tests 2,490 passed, 5 skipped; goldens on the new pins 5,133 passed, 10
      skipped; wallclock 4 passed. SAHI goldens on 0.15.0 2,990 passed, 8 skipped. SAHI 0.14.1 and supervision 0.32.3
      4,822 passed, 173 skipped (no torch). Python 3.11, NumPy 1.26.4: 6,936 passed, 176 skipped. C++ tests passed.
      clang-format, clang-tidy (`parallel.cpp`), mypy, `gen_api --check` and `mkdocs build --strict` passed. ASan and
      ThreadSanitizer were not run locally on the new pool; the `cpp-sanitizers` job runs them.

## Task 9: fixes from the fourth audit — done locally 23 Dec 2026

The audit found no serious bug. Every fix has a test that failed before it.

- [x] `with_nmm` and `greedy_nmm` with masks or oriented boxes: the score dtype when a merged group has no box area
      (`test_adapter_supervision_masks.py`, `test_mask_merge_cases.py`, `test_obb_cases.py`).
- [x] The C++ entry points that take an `order` or `rank` check it (`tests/cpp/test_checks.cpp`). `rtmlib_nms` is now defined
      in its source file, where it can use the internal checks.
- [x] `docs/guide/threads.md`: Python 3.11 and 3.12 abort when they exit while a daemon thread is in a call.
- [x] Audit, on `679e544`: ThreadSanitizer on the C++ tests and ASan + UBSan on the C++ and Python tests (7,536 passed)
      reported nothing. Random comparisons with SAHI 0.14.1, 0.15.0 and 0.16.0, supervision 0.32.3 and 0.34.2,
      ensemble-boxes, Ultralytics and torchvision found only the score dtype above and documented differences. All nine
      notebooks ran.
- [x] Checks after the fixes. Python 3.12, NumPy 2.5.5: unit tests and goldens on the new pins, SAHI goldens on 0.15.0
      (2,990 passed, 8 skipped), wallclock tests. Goldens on SAHI 0.14.1 and supervision 0.32.3. Python 3.11, NumPy 1.26.4:
      the full suite. C++: 251 test cases. The rtmlib and mmpose tests ran separately in each environment. All passed.
      clang-format, clang-tidy (changed files), mypy, `gen_api --check` and `mkdocs build --strict` passed.

## Task 10: faster kernels with the same bits — done locally 24 Dec 2026

Algorithmic changes have a test that failed before them; the others have one that compares the new path with the old one.

- [x] NMS that skips pairs that cannot pass the threshold: `tv_nms`, `rtmlib_nms`, `oks_nms`, `eb_nms` and the rotated NMS
      (`near_pairs`), each compared with its full search (`tests/cpp/test_*_nms.cpp`, `test_near_pairs.cpp`,
      `tests/python/test_batched_paths.py`).
- [x] `sv_reselect` with one heap per group of connected boxes; pair lists filtered before the sort.
- [x] AVX2 rows in `heatmap_argmax` and `gaussian_reflect`, compared with the baseline loops.
- [x] NumPy paths that loop over groups, clusters or pixels: oriented merge, 3D rescale, transformers crop borders, and the
      ranking of `classify`.
- [x] Measured and left out: `mask_nmm` passes and the Python layer of supervision-style `merge_tiles` (decision log).
- [x] Old and new builds on the same input: identical bits on 9,000 NMS, 8,100 merge, 500 soft-NMS and 360 heatmap and blur
      results. Best of three alternating runs on a shared machine: no kernel more than 1 µs slower on 10 to 100 boxes.
- [x] Real data: merging the tiles of the two VisDrone mosaics of `ultralytics.e2e.mosaic` through the test shim (CPU, one
      thread) went from 3.5 to 2.6 ms (1,258 rows) and from 9.2 to 5.9 ms (2,788 rows), with Ultralytics' result.
- [x] Checks. Python 3.12, NumPy 2.5.5: 7,663 passed, 15 skipped; wallclock 9 passed. SAHI goldens on 0.15.0: 1,946
      passed, 8 skipped. SAHI 0.14.1 and supervision 0.32.3: 4,828 passed, 173 skipped (no torch). Python 3.11, NumPy
      1.26.4: goldens 4,506 passed, 168 skipped, and the unit tests. C++: 268 test cases, also with ASan and UBSan.
      clang-format, clang-tidy (changed files), mypy, `gen_api --check` and `mkdocs build --strict` passed.
      ThreadSanitizer was not run locally; the `cpp-sanitizers` job runs it.

## Task 11: faster masks, tile maps, pairwise IoU and decoders with the same bits — done locally 24 Dec 2026

Each kernel has a test that compares it with its plain version, ties, signed zeros and values next to a threshold included.

- [x] Masks: row kernels of the bilinear resize on every x86-64 compiler, source rows resized once, windows found on the
      source map also when it is resized twice, crop outputs without a dense mask in between (`test_masks.cpp`,
      `test_crop_windows.py`).
- [x] `box_iou` four pairs at a time, `merge_tile_maps` in C++ (float16 blends stay in NumPy), and `lone_fragments` with the
      kept boxes sorted by their top edge (`test_pairwise.cpp`, `test_tile_maps.cpp`, `test_tile_fragments.cpp`).
- [x] `decode_vitpose` (transformers rule) blurs only the pixels the refinement reads; `decode_ssd` transposes the scores
      once; `scan_topk` keeps a bounded list; `heatmap_argmax` skips rows that cannot hold the maximum. A bound made too
      tight on purpose fails `test_heatmaps.cpp`.
- [x] Score order: scores alone are sorted, tied rows go through the other keys (`test_score_order.py`). The pairs of the
      supervision soft-NMS are computed four at a time.
- [x] The preprocessing guide recommends one reused `out=` array.
- [x] Measured and left out: the ensemble-boxes rule of `soft_nms`, a packed grid, `decode_yolo` (decision log).
- [x] Old and new builds on the same random input: 4,600 results of 23 functions and options and 19 groups of mask and IoU
      results have identical bits.
- [x] Checks. Python 3.12, NumPy 2.5.5: 7,764 passed, 15 skipped; wallclock 10 passed. SAHI goldens on 0.15.0: 2,990
      passed, 8 skipped. SAHI 0.14.1 and supervision 0.32.3: 4,842 passed, 173 skipped (no torch). Python 3.11, NumPy
      1.26.4: 7,077 passed, 176 skipped. C++: 280 test cases, also with ASan and UBSan. clang-format, clang-tidy (changed
      files), mypy, `gen_api --check` and `mkdocs build --strict` passed. ThreadSanitizer, Windows, macOS and ARM run in CI
      only.

## Task 12: score order, regions and NumPy paths with the same bits — done locally 24 Dec 2026

- [x] Score order: a radix sort behind `nms`, `nmm`, `greedy_nmm`, the torchvision NMS, supervision's WBF and the NMS of
      ensemble-boxes; class ids counted instead of sorted (`test_score_order.cpp`, against `std::sort`).
- [x] Masks: `semantic_masks` decided per block, dense masks written inside their window, crops appended without zeroed
      growth, NMS on dense masks copied once (`test_masks.cpp`, guards in `test_performance_guards.py` that failed before).
- [x] NumPy paths: ensemble-boxes preparation and rescale, 3D and 1D order, corner envelopes, rtmlib crop geometry, softmax
      rows (`test_batched_paths.py`, against the loops they replaced).
- [x] Errors made on purpose (a tighter softmax bound, the argmax bound without its absolute slack, a window one row short,
      a mask not cleared) each fail a test. No test needs the relative slack of the argmax bound.
- [x] `test_a_large_value_elsewhere_does_not_widen_the_windows` compared crops with dense masks, which are now nearly as
      fast, and failed once on a busy machine. It now compares crops with and without the large value, with the other
      wall-clock guards (its first version used `time.thread_time`, which has steps of 16 ms on Windows, and failed there).
- [x] Measured and left out: the compacting single-class NMS, a 32-bit grid, an AVX2 finite check (decision log).
- [x] Old and new builds on the same random input: 5,520 results of the kernels and decoders and 4,500 of the drop-ins,
      oriented boxes, masks and crops have identical bits.
- [x] Checks. Python 3.12, NumPy 2.5.5: 7,840 passed, 15 skipped; wallclock 17 passed. SAHI goldens on 0.15.0: 2,990
      passed, 8 skipped. SAHI 0.14.1 and supervision 0.32.3: 4,842 passed, 173 skipped (no torch). Python 3.11, NumPy
      1.26.4: 7,153 passed, 176 skipped. C++: 285 test cases, also with ASan and UBSan. clang-format, clang-tidy (changed
      files), mypy, `gen_api --check` and `mkdocs build --strict` passed. ThreadSanitizer, Windows, macOS and ARM run in CI
      only.

## Task 13: class-wise NMS of the decoders in one call — done locally 24 Dec 2026

- [x] `tv_nms_by_class` replaces the Python loop over the classes above 1,000 boxes (`test_tv_nms.cpp` against one NMS per
      class, `test_batched_paths.py` against the loop it replaced, a guard that failed before).
- [x] No size from 5 boxes in one class to 30,000 in 80 classes became slower by more than the noise.
- [x] Checks. Python 3.12, NumPy 2.5.5: 7,848 passed, 15 skipped; wallclock 18 passed. SAHI goldens on 0.15.0: 2,990
      passed, 8 skipped. SAHI 0.14.1 and supervision 0.32.3: 4,842 passed, 173 skipped (no torch). Python 3.11, NumPy
      1.26.4: 7,161 passed, 176 skipped. C++: 286 test cases, also with ASan and UBSan. The 10,020 random results of
      Task 12 have identical bits. clang-format, clang-tidy (changed files), mypy, `gen_api --check` and
      `mkdocs build --strict` passed. ThreadSanitizer, Windows, macOS and ARM run in CI only.

## Task 14: what the first CI run of the faster kernels found — 24 Dec 2026

- [x] Merged oriented scores differed from supervision in the last bit on CPUs that OpenBLAS does not know (golden test on
      Windows, NumPy 1.26): rows of odd groups started 8 bytes off. Reproduced with `OPENBLAS_CORETYPE=Prescott`, tested in
      `test_batched_paths.py`, fixed in `_obb.py`.
- [x] Two wall-clock guards failed on Windows without a slowdown: one used a clock with steps of 16 ms, the other a limit
      without room for the platform.
- [x] Checks with `OPENBLAS_CORETYPE=Prescott`: Python 3.12 goldens 5,153 passed; Python 3.11, NumPy 1.26.4: 7,163 passed.
      On the normal kernel: unit tests 2,697 passed, goldens with oriented boxes 1,445 passed, wallclock 18 passed, and the
      10,020 random results of Task 12 have identical bits.

## Release (developer)

- [ ] After the push (developer): every required check passes on the new commit. Run 51029943978 does not cover it.
- [ ] Developer, when releasing: repeat the TestPyPI rehearsal on the new commit; the one in Task 5 built `46442f8`.
      TestPyPI already has the 0.24.0 files and the workflow skips existing files, so the rerun checks the builds and
      the tests, but TestPyPI keeps serving the files of `46442f8`.
