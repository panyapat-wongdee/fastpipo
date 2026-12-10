# Tech stack and conventions

## Stack

| Area | Choice |
| --- | --- |
| C++ | C++17. Use C++20 only when there is a concrete need, and record it in the decision log |
| Bindings | nanobind 3.x (stable ABI on Python 3.12+). Do not use pybind11 unless a decision is logged |
| Build | scikit-build-core (≥ 1.1, < 2) + nanobind (≥ 3.1, < 4) + CMake ≥ 3.26; the build tools are pinned in `requirements-build.txt` and every build sets `PIP_CONSTRAINT` to it |
| Python | 3.10+ |
| NumPy | 1.26 and 2.x from one wheel. Do not link against the NumPy C API |
| C++ tests / bench | Catch2 v3 (fetched by CMake `FetchContent`, built only with `-DFASTPIPO_BUILD_TESTS=ON`); google/benchmark later |
| Python tests / bench | pytest, hypothesis; `timeit` / pyperf |
| Quality | `lint` job in CI: clang-format (`.clang-format`), clang-tidy (`.clang-tidy`), mypy, all pinned in `requirements-lint.txt`; the core builds with `-Werror` / `/WX` in CI (`FASTPIPO_WARNINGS_AS_ERRORS`); ASan/UBSan on the C++ tests in CI. Never change arithmetic to silence a tidy finding |
| Docs | v0.19: `tools/gen_api.py` (API pages from the docstrings, committed, `--check` in CI), mkdocs-material + mkdocs-jupyter pinned in `requirements-docs.txt` (`mkdocs build --strict`, no mkdocstrings), notebooks in `docs/examples/` with the golden pins plus onnxruntime (`docs/examples/requirements.txt`), executed by the `notebooks` workflow |
| CI | GitHub Actions, jobs `test` (Linux x86_64, Python 3.10 and 3.12, NumPy 1.26 and 2.x), `test-arm` (`ubuntu-24.04-arm`, also the C++ tests), `test-platform` (Windows and macOS arm64: full suite with goldens, C++ tests, consumer test) and `wheel-platform` (cp312 abi3 wheel per platform), `lint`, `cpp-sanitizers` (ASan + UBSan, Debug and RelWithDebInfo), `golden-ml` (CPU torch, torchvision, ultralytics, transformers), `golden-legacy` (the golden and reference tests on the previous pins of `requirements-legacy.txt`) and `package` (build, `twine check`, `abi3audit`, licenses). `FASTPIPO_REQUIRE_REFERENCES` makes a missing reference library a failure. The user pushes, so CI results are seen only after a push; `docs` (v0.19, `mkdocs build --strict`) and the separate `notebooks` workflow (v0.19) |
| Wheels | cibuildwheel: Linux x86_64/aarch64, macOS arm64, Windows x86_64 |

Reference versions used for golden tests (v0.18): SAHI 0.14.2, supervision 0.33.1, torch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.231, transformers 5.27.0, ensemble-boxes 1.0.11 (test and benchmark dependency only, never a runtime one; it pulls in numba and pandas), plus the previous pins (SAHI 0.14.1, supervision 0.32.3, torch 2.11.0, Ultralytics 8.4.222, transformers 5.26.0) in `requirements-legacy.txt` for the `golden-legacy` job. Where a reference changed behavior the native API defaults to the newest rule and keeps the older one behind an option (`docs/semantics.md`, "Reference versions"); the benchmarks keep torch 2.11.0 (the measuring machine's driver). Pin them in test requirements and CI.

## C++ design

- Everything lives in `namespace fastpipo`.
- Separate geometry (HBB, OBB) from algorithm (NMS, NMM, greedy NMM) using templates or policy classes, so OBB slots in without API changes.
- No Python or nanobind types in the core library. Bindings are a thin layer on top.
- Avoid per-box heap allocation in hot loops. Prefer flat arrays and CSR (`indptr`, `indices`) for groups.

## Python API rules

- Take and return NumPy arrays. Release the GIL during computation (the stepwise oriented fusion state, driven one box per call, is the logged exception). Support `out=` for preallocated buffers where applicable.
- One function per algorithm, dispatched on box shape: `(N, 4)` is HBB xyxy, `(N, 4, 2)` is OBB corners, `(N, 2)` is a 1D line segment and `(N, 2, 3)` a 3D box (min corner, max corner), the last two for `weighted_boxes_fusion` only (every other function raises `NotImplementedError`; `(N, 6)` raises `ValueError` with a hint to reshape). OBB (v0.3) supports `nms` and `greedy_nmm` with `semantics="supervision"` only (the default for that shape); `semantics="sahi"` and `nmm` raise `ValueError`. `soft_nms` also takes OBB corners (v0.5, supervision semantics).
- Parameter names must not assume xyxy.
- dtype and layout policy:
  - boxes: float32/float64 C-contiguous is zero-copy. Other dtypes are converted to float32; non-contiguous input is copied. Each copy emits a debug-level `logging` message, not an error.
  - scores: converted to the boxes dtype.
  - class_ids: int32/int64, integer-valued floats, or None.
  - Compute metrics in the input dtype (float32 stays float32) to match SAHI phase 1.
- Validation: N=0 returns an empty result (an empty list or a `(0,)` array counts as N=0). NaN/inf in boxes or scores raises `ValueError`. Inverted boxes (x2 < x1) count as zero area. Boxes and scores must be integer, unsigned or float arrays or lists of numbers (`TypeError` for complex, bool, string and object arrays); boolean options accept `bool` and `np.bool_` only (`TypeError`). This applies to the native API (`fpp.*`, `merge_tiles`, `Preprocessor`, `ImageMeta`); the drop-ins in `fastpipo.ensemble_boxes`, `fastpipo.sahi` and `fastpipo.supervision` keep their reference library's handling of truthy options. The C++ core checks its own preconditions (`src/core/checks.hpp`) and throws `std::invalid_argument`.
- `fpp.sahi.greedy_nmm(predictions, ...)` accepts SAHI's `(N, 6)` float32 array directly.
- Names (v0.10): the overlap threshold is `threshold` in every native function (the drop-ins keep `iou_threshold` / `iou_thr`); `soft_nms(decay=)`, `greedy_nmm(weight_boxes=)`, `merge_tiles(tile_counts=, tiles=, image_shape=)`; `tile_grid` pairs need `order="hw"|"wh"`. `metric=None` and `semantics=None` resolve from the function and box shape (`docs/semantics.md`, "API conventions").
- Results: `Groups` lists the keeper first; `class_ids` is `None` when none were given; `nms` returns a `MergeResult`; result dataclasses use `eq=False`.
- Errors: a wrong Python type raises `TypeError`, a right type with a wrong value raises `ValueError` (validators in `_checks.py`). Thresholds of the native API are in `[0, 1]`; `fpp.sahi.*` and the SAHI classes accept any finite value.
- Typing: every public function is annotated (`numpy.typing.ArrayLike`, `Literal` aliases in `_types.py`); adapter annotations name reference types as strings; `py.typed` and `_core.pyi` ship in the wheel (`check_dist.py` checks both).

## Testing and benchmarks

- Golden tests against SAHI (numpy and numba backends), supervision, ensemble-boxes and torchvision (NMS: `tests/python/golden/test_nms_torchvision.py`), using the criteria in `docs/semantics.md` ("How equality is tested"). Report near-threshold pairs (|metric − thr| < 1e-6) as "ambiguous", not failures.
- Cover SAHI's dense (N < 2,000) and sparse (N ≥ 2,000) regimes.
- Property tests: NMS output is a subset of input, greedy NMM groups are disjoint, results are independent of input order after tie-break sorting.
- Benchmarks always report three levels separately: kernel, full postprocess, end-to-end. Baseline is the warmed-up SAHI numba backend from the latest PyPI release, selected explicitly with `set_postprocess_backend("numba")`. SAHI's `auto` picks torchvision on GPU machines; report "vs auto" only as a separate, labeled number. Use powerboxes as the NMS baseline. torchvision `batched_nms` on the same boxes is a reference point for "merging vs plain NMS" cost, always labeled as a different algorithm. Do not add cv2 or hand-written numpy/torchvision greedy NMM baselines; SAHI's numpy and torchvision backends already cover those runtimes.
- The suite is `benchmarks/run.py` (list, fetch, run, page, data) over `benchmarks/harness/` and `benchmarks/suites/` (`benchmarks/README.md`); a benchmark is one `@benchmark` function that compares with the reference before it times where the benchmark can (a case that cannot says `unchecked` on the page; the golden tests are the gate there); datasets and models are catalogued in `benchmarks/DATA.md` with source, license and checksum and are downloaded by `run.py fetch` after the user accepts the license, never committed; the CPU `quick` suite runs in CI as a smoke run and the generated files (`DATA.md`, `benchmarks/results/README.md`) are checked there.
- Box counts must come from a model trained for the domain (e.g., VisDrone-fine-tuned for VisDrone). COCO-pretrained models undercount and understate postprocessing cost.
- Measure the `ObjectPrediction`-free (array-native) path end-to-end, not only the postprocess call.
- Datasets: uniform, seam, clustered, mixed-scale, real (VisDrone, SKU-110K). Sizes 500, 1k, 2k, 5k, 20k.
- Report median and p95 with machine specs, library versions, and thread count. Never present synthetic or single-machine numbers as final.
- Do not add tests unless the user asks or the task's spec includes them.

## Licensing and code reuse

- Project license: MIT.
- Reading SAHI/supervision code to match semantics is fine. If code is copied, keep its MIT copyright notice.
- Never copy code from AGPL-3.0 projects (Ultralytics, boxmot). Reimplement from the algorithm description.
- AGPL-3.0 model weights (Ultralytics checkpoints, VisDrone fine-tunes) may be downloaded and run for benchmarks, but never committed to the repo.

## Repo hygiene

- The repo is public. Check for secrets (API keys, tokens, `.env`) before every commit.
- README and docs are written in English.
- Semantic versioning; 0.x means the API may still change.
