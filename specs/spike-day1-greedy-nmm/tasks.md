# Implementation plan: Spike day 1 — greedy NMM (sahi mode)

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

Work in the existing environment `~/miniforge3/envs/fastpipo-spike` (Python 3.12, sahi 0.14.1, numba 0.68.1, numpy 2.5.4, GCC 9.4). Commit after each top-level task as "Panyapat Wongdee" using `git -c user.name=... -c user.email=... commit`. Do not modify git config, and do not push.

- [x] 1. Build skeleton
  - [x] 1.1 Add `pyproject.toml` and `CMakeLists.txt` as specified in design "Build configuration": the `fastpipo` STATIC core target with alias `fastpipo::fastpipo`, `-ffp-contract=off` or `/fp:precise`, C++17 without extensions, and a nanobind `_core` module with `STABLE_ABI NB_STATIC`.
    - _Requirements: 1.1, 1.2, 1.3, 1.4_
  - [x] 1.2 Add `python/fastpipo/__init__.py` with `__version__ = "0.0.1.dev0"`, and a placeholder `src/bindings/module.cpp` exposing `_core.version()`. Install with `pip install scikit-build-core nanobind ninja cmake` and `pip install --no-build-isolation -ve .`, then confirm `python -c "import fastpipo, fastpipo._core"` works.
    - _Requirements: 1.1, 1.5_

- [x] 2. C++ core
  - [x] 2.1 Write `include/fastpipo/types.hpp` (Metric, PairSearch, GreedyNmmOptions, GreedyNmmResult<T>).
    - _Requirements: 2.2_
  - [x] 2.2 Write `include/fastpipo/geometry/hbb.hpp` with `HbbGeometry<T>`: `area`, `overlaps`, `metric` in T, `metric64` and `unite` in double, using the exact operation order in the design table.
    - _Requirements: 3.7, 4.3, 5.3, 5.4_
  - [x] 2.3 Write `include/fastpipo/spatial/grid.hpp` with `UniformGrid<T>`: eligibility filter, cell sizing with the `cols * rows <= max(1, 4m)` bound, CSR cell storage, an overflow list for boxes covering more than 16 cells, and a stamp-deduplicated query.
    - _Requirements: 6.1, 6.2, 6.3_
  - [x] 2.4 Write `include/fastpipo/algorithms/greedy_nmm.hpp` and `src/core/greedy_nmm.cpp`: class buckets in ascending id order, rank sort with key (score desc, x1, y1, x2, y2, index), phase 1 with grid or brute force, phase 2 in float64, CSR output, and explicit instantiation for float and double.
    - _Requirements: 4.1, 4.2, 4.4, 4.5, 5.1, 5.2, 5.4, 5.5, 5.6, 6.4_

- [x] 3. Bindings and Python API
  - [x] 3.1 Implement `src/bindings/module.cpp`: `greedy_nmm_f32` and `greedy_nmm_f64` taking nanobind ndarrays, computing under `gil_scoped_release`, and returning capsule-owned NumPy arrays.
    - _Requirements: 1.3, 2.10, 3.1_
  - [x] 3.2 Implement `python/fastpipo/_result.py` (`Groups`, `GreedyNmmResult`) and `python/fastpipo/_api.py` (`greedy_nmm`, `_greedy_nmm_impl` with `pair_search`), following the validation order, dtype policy, debug logging, and empty-input handling in the design.
    - _Requirements: 2.1–2.9, 3.1–3.9_
  - [x] 3.3 Implement `python/fastpipo/sahi.py` (`greedy_nmm(predictions, ...)` for `(N, 6)` arrays, without importing `sahi`), and export it from `__init__.py` as `fpp.sahi`.
    - _Requirements: 2.11_

- [x] 4. Test datasets
  - [x] 4.1 Implement `benchmarks/datasets/synthetic.py` with `uniform()` and `seam()` as specified: deterministic by seed, 1/64 px quantization, non-negative and non-inverted boxes, float32 output with exactly n rows. Add `benchmarks/__init__.py` and `benchmarks/datasets/__init__.py` so tests can import them.
    - _Requirements: 7.1_

- [x] 5. Tests without SAHI
  - [x] 5.1 Write `tests/python/test_greedy_nmm_cases.py`: A/B/C (one box [0,0,20,10], score 0.9, C not merged), equal scores ordered by x1, y1, x2, y2, exact duplicates ordered by index, zero-area boxes, threshold 1.0, threshold 0 (match-all), class-tie rule, class-agnostic class selection, and float64 input.
    - _Requirements: 4.5, 5.4, 5.5, 5.7, 7.6_
  - [x] 5.2 Write `tests/python/test_greedy_nmm_validation.py`: empty input shapes and dtypes, NaN/inf, NaN threshold, wrong shapes, `(N, 4, 2)` and `semantics="supervision"` raising `NotImplementedError`, int and non-contiguous box inputs with the debug log captured via `caplog`, non-integer float class ids, length mismatch, and zero-copy for float32/float64 C-contiguous input.
    - _Requirements: 2.4–2.7, 3.1–3.9_
  - [x] 5.3 Write `tests/python/property/test_pair_search.py`: for at least 50 seeds of adversarial inputs, assert every result array is identical between `pair_search="grid"` and `"brute_force"`. Inputs must cover mixed scales (overflow path), edge-touching boxes, zero-area and inverted boxes, exact duplicates, a single dense cluster, and 1–3 classes.
    - _Requirements: 4.6, 6.4_

- [x] 6. Golden tests against SAHI
  - [x] 6.1 Write `tests/python/golden/conftest.py` (`pytest.importorskip("sahi")`, a backend fixture that calls `set_postprocess_backend` and restores `"auto"`) and `sahi_reference.py`: ObjectPrediction conversion, SAHI runs for groups and merged outputs, phase 1 ambiguity detection with STRtree, `drop_ambiguous`, and phase 2 replay with ambiguity flags.
    - _Requirements: 7.2, 7.5, 7.7_
  - [x] 6.2 Write `tests/python/golden/test_greedy_nmm_sahi.py` over the design's test matrix, using the Requirement 7.4 pass criteria, and recording box bit-exactness and ambiguous-pair counts with `record_property`. Add SAHI comparisons for the special cases from 5.1 as well.
    - _Requirements: 7.3, 7.4, 7.6_
  - [x] 6.3 Add `requirements-test.txt` pinning `sahi==0.14.1`, plus `pytest`, `numba`, and `shapely`.
    - _Requirements: 7.7_

- [x] 7. Verification and handoff
  - [x] 7.1 Run `pytest tests/python -q` in the spike env. All tests must pass. Report the golden matrix outcome: match counts, boxes bit-exact or within tolerance, ambiguous pairs found and dropped.
    - _Requirements: 7.4_
  - [x] 7.2 Rebuild from a clean `build/` with `-Wall -Wextra` and confirm the build has no warnings from FastPiPo sources.
    - _Requirements: 1.1, 1.4_
  - [x] 7.3 Confirm `.kiro/steering/structure.md` still matches the files created. Update it if anything differs.
    - _Requirements: 8.1_
