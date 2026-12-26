# FastPiPo: instructions for coding agents

This file is the project's instructions for every coding agent (Claude Code reads it through `CLAUDE.md`; Codex,
Cursor, Copilot, Gemini and Kiro read it directly). Keep it under 32 KiB (Codex's default `project_doc_max_bytes`;
`tests/python/test_agent_files.py` checks the size). Write rules here once; do not copy them into agent-specific files.

## Product

FastPiPo (Fast Pre/Post-processing) is a C++17 library with Python bindings for pre/post-processing of deployed vision
models. The first target is merging detections from tiled inference (NMS, NMM, greedy NMM), integrated with SAHI and
supervision. The full speedup needs a one-line change in user code; a drop-in SAHI backend exists for compatibility.

Everything in the repo is written in English only. The decision log is `docs/decisions.md`; treat it as binding and
append-only. When a decision changes, add a row there instead of silently diverging. The developer keeps a private
planning document outside the repository; never add it, or quote its personal sections, to the repo.

### Selling point

Every number below comes from the full run of 25 Dec 2026 on a Google Colab T4 (High-RAM) runtime
(`benchmarks/results/v0.25/`, page `docs/benchmarks.md`): FastPiPo 0.24.0 at 1 thread, SAHI 0.16.0 numba, supervision
0.34.2, ensemble-boxes 1.0.11, Ultralytics 8.4.254, torch 2.16.0. Fusion, OBB, masks and the supervision slicer were
measured again on 26 Dec with 0.25.0 (`dc1bd12`; LUNA16 on 25 Dec, `ad3f581`), SAHI 0.18.0 and Ultralytics 8.4.259.
`benchmarks/README.md` lists each claim with its benchmark. Do not quote older numbers (CHANGELOG, decision log): other machine, older references.

- Position (decided after spike step 0): array-native merging for tiled detection on GPU. Per-tile model outputs are
  shifted to full-image coordinates and merged with greedy NMM that matches SAHI exactly, returning arrays without
  creating Python objects.
- The drop-in SAHI postprocess backend is a compatibility layer, not the headline. GPU, imgsz 640, batch 8, vs
  SAHI+numba: drop-in 1.03–1.16×, array-native 1.05–1.41× (1.30× densest image, 1.41× 2×2 mosaic, 1.33× 4×4). State the
  limit: the gain is large only for dense images with fast inference; at imgsz 1280 batch 1 it is 1.06–1.10×. The greedy
  NMM postprocess call alone: drop-in 4.5–16× faster than SAHI numba from 1,000 synthetic boxes and 4.4–7.6× on the real
  sets from 611 boxes, arrays 27–67× and 20–46×.
- supervision users: `InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision` is 1.12–1.81× (NMS) and 1.09–1.24×
  (NMM) faster end to end than supervision 0.34's own filter on dense VisDrone images (1,097 to 8,279 boxes) and
  1.01–1.04× on sparse ones. supervision 0.34 made its filters much faster; the large factors of 0.33 are gone.
- Soft-NMS and weighted box fusion: `fastpipo.ensemble_boxes` is a drop-in for the six HBB functions of ensemble-boxes
  1.0.11 and returns the same bits: WBF 8.9–22×, soft-NMS 9.6–21×, NMW 21–905× (the reference is quadratic), NMS 1.9–23×
  faster at the post-processing level; supervision's soft-NMS 19–139× and WBF 15–43×. End to end the gain is small unless
  boxes are many: a three-pass TTA on dense VisDrone images is 1.16–1.31× faster, `InferenceSlicer(NONE)` +
  `with_soft_nms` 1.4–3.1× and + WBF 1.3–1.7×. Say so; there was no speed gate.
- Oriented boxes: `InferenceSlicer(NONE)` + `with_nms` / `with_nmm` 5.9–24× / 4.2–11× on dense DOTA images, 1.4–1.8× on
  images with many tiles. `weighted_boxes_fusion_rotated` and `_quadrangle` return the bits of ensemble-boxes 1.0.11 (also
  with tied scores), 16–63× and 81–220× faster at 1,000–10,000 boxes; oriented `with_soft_nms` 273–747× faster than
  supervision's. End to end, a three-pass TTA on dense DOTA images is 1.7–4.0× (rotated) and 2.8–10× (quadrangle) faster,
  1.05–1.12× where whole-image inference finds few boxes, and `InferenceSlicer(NONE)` + `with_soft_nms` 1.4–25×. Say so;
  there was no speed gate.
- 3D and 1D fusion: `weighted_boxes_fusion_3d` and `_1d` (drop-in) and the native `fpp.weighted_boxes_fusion` on
  `(N, 2, 3)` and `(N, 2)` return the bits of ensemble-boxes 1.0.11 and are 41× to 584× faster on 1,000 to 10,000
  synthetic boxes. End to end, 1D (ActionFormer on THUMOS14, 12,000 candidates per video) is 4.2× to 6.3× faster. 3D
  (MONAI lung nodule detection on a LUNA16 scan, flip TTA) is 1.00×: inference takes 158 s and the reference's fusion 37
  to 511 ms (FastPiPo's 1.2 to 3.4 ms). Claim no gain there. State both.
- Ultralytics tiling: `fpp.tile_grid(semantics="ultralytics")`, `merge_tiles(semantics="ultralytics")` and
  `merge_tile_maps` reproduce Ultralytics' tile layout and merge (xyxy bit for bit) for runtimes that do not use
  Ultralytics. There is no `model.predict` adapter: Ultralytics' merge takes 3 to 4 ms of a 0.62 to 1.56 s call and
  swapping it gave 0.98–1.00×. Do not pitch it as faster; on arrays the merge is 5.8–53× faster than `ops.merge_tiles` on
  synthetic scenes.
- Masks: no end-to-end claim (1.03–1.09×). `with_nmm` alone (0.25.0) is 1.8–2.0× faster than supervision 0.34's on
  `compact_masks=True` and 2.5× on dense masks;
  `with_fusion` 1.9–4.2× on dense and 6.4–19× on compact masks (19–39× on boxes, 76–235× on oriented boxes).
- Threads (every FastPiPo row at 1 and 4 threads): a by-product, not the pitch, and opt-in (the default is 1 thread).
  4 threads gain where work splits (20,000 boxes: greedy NMM and NMS on arrays 2.0–2.5×, WBF 1.8–2.4×, soft-NMS 1.3–1.8×;
  heatmap smoothing 2.1–2.7×; mask crop windows 1.1–2.0×); end to end 0.97–1.09×.
- Reference versions: the native API defaults to the newest rule of a reference that changed behavior and keeps the
  older one behind an option (SAHI 0.16.0 `semantics="sahi"`, `"sahi_0_15"` for 0.14.2 to 0.15.0 and `"sahi_0_14_1"` for
  0.14.1; supervision 0.33 soft-NMS, `semantics="supervision_0_32"` for 0.32.3; Ultralytics 8.4.231 `max_det=1000`, `max_det=300` for 8.4.222);
  the drop-ins follow the installed version, and CI runs the goldens on both sets of pins and on SAHI 0.15.0.
- Target users: GPU inference on dense scenes (≥ ~1,000 raw boxes per image) or large images, and batch jobs.
- Do not pitch "fast NMS". powerboxes already has R-tree NMS 1.3–35× faster than SAHI numba; FastPiPo is as fast on the
  smallest real set (210 boxes), 1.7–3.0× faster from 611 real boxes and 2.2–6.8× from 1,000 synthetic ones. NMS exists
  for completeness.
- Do not pitch CPU or edge speed. On CPU, inference takes nearly all of the time (spike step 0). aarch64 wheels are a
  support claim only; ARM numbers come from cloud ARM runners and must be labeled "ARM server, not an edge device".

### Scope

- In scope: NMS / NMM / greedy NMM on HBB and OBB, soft-NMS (HBB and OBB), weighted box fusion (supervision and
  ensemble-boxes rules) and NMW on HBB, rotated and quadrangle fusion, 3D `(N, 2, 3)` and 1D `(N, 2)` fusion (native
  and drop-in), the `fastpipo.ensemble_boxes` drop-in, IoU and IoS metrics, spatial grid index, tile utilities, Python
  bindings, SAHI and supervision adapters.
- Preprocessing (v0.7): `fpp.Preprocessor` for classifiers, detectors and segmentation models. cv2 is an optional,
  lazy, Python-only dependency for the resize; speed is a by-product, not the pitch. Do not claim to beat OpenCV at
  resizing.
- Classification and masks (v0.8): `fpp.classify`, mask decoding to the original image, `CropMasks`, and NMS / NMM /
  soft-NMS on masks with supervision semantics; SAHI masks go through SAHI's own merge. Speed is a by-product.
- Raw detector output decoding (v0.13: Ultralytics, transformers DETR family, torchvision), keypoints and pose (v0.14:
  OKS NMS with mmpose 1.3.2 as reference), top-down pose and RTMO (v0.15: rtmlib 0.0.16 and transformers rules; v0.25: flip testing, 3D SimCC) and
  Ultralytics-compatible tiling (v0.16, reimplemented, a test-only shim for `model.predict`).
- Not in scope: running inference, GPU kernels. Do not add these without being asked.

### Naming

- Prose, README title, docs: **FastPiPo**. Package, repo, import, C++ namespace, CMake target: **fastpipo**
  (`fastpipo::fastpipo`). Import alias: `fpp`.
- Never write Fastpipo, FastPipo, or FASTPIPO. Never put "sahi" or "yolo" in the project name.

## Roadmap

Specs live in `specs/<version>-<name>/` (`design.md`, and `tasks.md` or `requirements.md`); the decision log has the
detail of each version. Principle: correctness before speed.

- Spike (decision gate, passed): golden tests 100% match; full postprocess ≥ 2× faster than warmed-up SAHI numba at
  1,000+ boxes; array-native path ≥ 1.3× faster end to end on the densest step 0 image and the 2×2 mosaic.
- v0.1 core HBB merge, SAHI and supervision adapters · v0.2 tiles · v0.3 OBB ·
  v0.4 soft-NMS, WBF, NMW, `fastpipo.ensemble_boxes` · v0.5 rotated and quadrangle fusion, oriented soft-NMS · v0.6 3D
  and 1D fusion · v0.7 preprocessing · v0.8 classification and masks · v0.9 audit fixes · v0.10 consistent API and
  typing · v0.11 platforms (macOS arm64, Windows, MSVC SIMD dispatch, lint, CMake package) · v0.12 mask modes and
  pairwise IoU · v0.13 raw output decoding · v0.14 keypoints · v0.15 top-down pose and RTMO · v0.16 Ultralytics
  tiling · v0.17 benchmark suite (`benchmarks/run.py`) · v0.18 newer reference versions · v0.19 documentation (API
  reference, site, guides, notebooks) and the committed full benchmark run. All implemented, CI green.
- v0.20 (spec `specs/v0.20-speed/`, released as 0.20.0): speed as a selling point, bit for bit
  (`decode_simcc` and rtmlib-rule `decode_vitpose` 2.0–2.6× from 8 boxes, oriented fusion 2.3× and 3.8× faster on the
  TTA lists, mask `with_nmm` 3.2× faster, fixed cost per call of the merge entry points cut; the SAHI drop-in's own
  share fell to 60–74% of v0.19, short of half) and agent-neutral instructions (this file).
- v0.21 (spec `specs/v0.21-multithreading/`, released as 0.21.0): FastPiPo's own C++ thread pool, off by
  default (1 thread; `fpp.set_num_threads` / `get_num_threads`, `FASTPIPO_NUM_THREADS`), the same bits at every thread
  count; benchmarks at 1 and 8 threads.
- v0.22 (spec `specs/v0.22-open-source/`, released as 0.22.0): open-source readiness: community files, package
  metadata, README, API stability policy (`CONTRIBUTING.md`), lazy adapter imports, coverage, Python 3.11 to 3.14 in
  CI, actions pinned by SHA, the `upstream` job green. No change to any result.
- v0.23 (spec `specs/v0.23-maintenance/`, released as 0.23.0): SAHI 0.15.0 and supervision 0.34.1 as the main
  reference pins, the version-string test, mypy against the built stub. No change to any native result.
- v0.24 (spec `specs/v0.24-platforms/`, released as 0.24.0): Python 3.11 to 3.15 (3.10 dropped), NumPy 2.6 tested
  weekly in `upstream`, scikit-build-core 1.2.1 and cibuildwheel 4.4.0; SAHI 0.16.0's merge rule as the default
  (`semantics=` names the older two; `recheck_match` is gone) and the newest reference pins; fixes from the
  pre-release audits (native oriented boxes in `with_nmm`, the category of merged SAHI rows, NMW on boxes without
  area, big-endian input); faster NMS, mask, heatmap, tile-map, pairwise IoU, decoder and oriented-merge kernels with
  the same bits.
- v0.25 (spec `specs/v0.25-benchmarks/`, released as 0.25.0): the benchmarks moved to a Google Colab T4 (High-RAM) runtime and the
  current reference versions, and the new run replaced v0.19 to v0.21 everywhere; faster `with_nmm` on compact masks; SAHI
  0.18.0 and Ultralytics 8.4.259 as reference pins; goldens on random `data`, ids and names; the adapter tested without what
  supervision 0.36 removes; `fastpipo.supervision.with_fusion` on boxes, oriented boxes and masks (`src/core/sv_fusion.cpp`);
  flip testing and 3D SimCC for pose. Later versions are not planned yet. Contributions to SAHI and supervision are not part
  of FastPiPo's roadmap (decision log, 13 Dec 2026).
- Releases: 0.1.0, 0.2.0, then 0.3.0 to 0.21.0 together on 14 Dec 2026 (one tag each, on the last commit of each
  version plus a commit that dates its CHANGELOG heading), 0.22.0 on 21 Dec 2026, 0.23.0 on 22 Dec 2026, 0.24.0 on
  24 Dec 2026, 0.25.0 on 26 Dec 2026. 1.0 when the developer decides. No release until the developer says so.

## Tech stack and conventions

| Area | Choice |
| --- | --- |
| C++ | C++17. Use C++20 only when there is a concrete need, and record it in the decision log |
| Bindings | nanobind 3.x (stable ABI on Python 3.12+). Do not use pybind11 unless a decision is logged |
| Build | scikit-build-core (≥ 1.1, < 2) + nanobind (≥ 3.1, < 4) + CMake ≥ 3.26; build tools pinned in `requirements-build.txt`, and every build sets `PIP_CONSTRAINT` to it |
| Python | 3.11+ (v0.24; 3.10 dropped) |
| NumPy | 1.26 and 2.x from one wheel. Do not link against the NumPy C API |
| C++ tests | Catch2 v3 (CMake `FetchContent`, only with `-DFASTPIPO_BUILD_TESTS=ON`) |
| Python tests | pytest, hypothesis |
| Quality | `lint` job: clang-format, clang-tidy, mypy, pinned in `requirements-lint.txt`; the core builds with `-Werror` / `/WX` in CI (`FASTPIPO_WARNINGS_AS_ERRORS`); ASan/UBSan on the C++ tests. Never change arithmetic to silence a tidy finding |
| SIMD | only through the dispatch in `include/fastpipo/detail/cpu.hpp` (intrinsics, no `/arch`), with a scalar baseline tested against the SIMD path |
| Docs | `tools/gen_api.py` (API pages from docstrings, committed, `--check` in CI), mkdocs-material + mkdocs-jupyter pinned in `requirements-docs.txt` (`mkdocs build --strict`), notebooks in `docs/examples/` run by the `notebooks` workflow |
| CI | GitHub Actions: `changes` (`tools/ci_changes.py`: documentation-only changes skip the rest but `docs` and the py3.12 / NumPy 2.x leg; sanitizers and wheels need a C++ or build change), `test` (Linux, Python 3.11 × NumPy 1.26, 3.11 to 3.15 × NumPy 2.x), `test-arm`, `test-platform` (Windows, macOS arm64), `wheel-platform`, `lint`, `cpp-sanitizers` (ASan + UBSan and TSan), `golden-ml` (CPU torch, torchvision, ultralytics, transformers), `golden-legacy` (previous pins), `docs`, `package` (`twine check`, `abi3audit`, licenses). `FASTPIPO_REQUIRE_REFERENCES` makes a missing reference library a failure. Python tests run with `pytest-xdist` (`-n auto -m "not wallclock"`, then `-m wallclock` serially). Matrix jobs skip steps, never the whole job (required checks). The developer pushes, so CI results are seen only after a push |
| Wheels | cibuildwheel: Linux x86_64/aarch64, macOS arm64, Windows x86_64 |

Reference versions for golden tests (v0.25): SAHI 0.18.0, supervision 0.34.2, torch 2.16.0, torchvision 0.29.2,
Ultralytics 8.4.259, transformers 5.27.1, ensemble-boxes 1.0.11 (test and benchmark dependency only, never a runtime
one), plus the previous pins (SAHI 0.14.1, supervision 0.32.3, torch 2.11.0, Ultralytics 8.4.222, transformers 5.26.0)
in `requirements-legacy.txt` for `golden-legacy`, which also runs the SAHI goldens on SAHI 0.15.0. mmpose 1.3.2 and rtmlib 0.0.16 are downloaded wheels
(`FASTPIPO_MMPOSE_WHEEL`, `FASTPIPO_RTMLIB_WHEEL`), never installed. The benchmarks use the same reference versions
(`requirements-bench.txt`; the SAHI and Ultralytics parts of the published run have SAHI 0.16.0 and Ultralytics 8.4.254). Pin them in test requirements and CI.

### C++ design

- Everything lives in `namespace fastpipo`.
- Separate geometry (HBB, OBB) from algorithm (NMS, NMM, greedy NMM) with templates or policy classes.
- No Python or nanobind types in the core library (`include/`, `src/core/`). Bindings (`src/bindings/module.cpp`) are
  a thin layer on top.
- Avoid per-box heap allocation in hot loops. Prefer flat arrays and CSR (`indptr`, `indices`) for groups.
- Hot kernels live in their own `src/core/*.cpp` compiled with `-O3` (nanobind compiles `module.cpp` with `-Os`).

### Python API rules

- Take and return NumPy arrays. Release the GIL during computation (the stepwise oriented fusion state, driven one box
  per call, is the logged exception). Support `out=` for preallocated buffers where applicable.
- Threads (v0.21): parallel sections go through FastPiPo's pool (`detail::parallel_for` / `parallel_chunks` in
  `include/fastpipo/detail/parallel.hpp`; no OpenMP, TBB or per-call `threads=`), and results never depend on the thread
  count: disjoint outputs or per-chunk parts joined in order, every sum in its serial order, ordered sweeps serial per
  bucket. Each section has a measured minimum size; `tests/python/test_thread_equality.py` gets a case for every new
  parallel path. `fpp.set_num_threads` / `FASTPIPO_NUM_THREADS` and the default (1) are in `docs/guide/threads.md`.
- One function per algorithm, dispatched on box shape: `(N, 4)` is HBB xyxy, `(N, 4, 2)` is OBB corners, `(N, 2)` a 1D
  segment and `(N, 2, 3)` a 3D box (min corner, max corner), the last two for `weighted_boxes_fusion` only (every other
  function raises `NotImplementedError`; `(N, 6)` raises `ValueError` with a hint to reshape). OBB supports `nms`,
  `greedy_nmm` and `soft_nms` with supervision semantics; `semantics="sahi"` and `nmm` raise `ValueError`.
- Parameter names must not assume xyxy.
- dtype and layout policy: boxes in float32/float64 C-contiguous are zero-copy; other dtypes are converted to float32
  and non-contiguous input is copied, each copy with a debug-level `logging` message, not an error. Scores are
  converted to the boxes dtype. class_ids: int32/int64, integer-valued floats, or None. Metrics are computed in the
  input dtype (float32 stays float32) to match SAHI phase 1.
- Validation: N=0 returns an empty result (an empty list or a `(0,)` array counts as N=0). NaN/inf in boxes or scores
  raises `ValueError`. Inverted boxes (x2 < x1) count as zero area. Boxes and scores must be integer, unsigned or float
  arrays or lists of numbers (`TypeError` for complex, bool, string and object arrays); boolean options accept `bool`
  and `np.bool_` only (`TypeError`). This applies to the native API (`fpp.*`, `merge_tiles`, `Preprocessor`,
  `ImageMeta`); the drop-ins in `fastpipo.ensemble_boxes`, `fastpipo.sahi` and `fastpipo.supervision` keep their
  reference library's handling. The C++ core checks its own preconditions (`src/core/checks.hpp`) and throws
  `std::invalid_argument`.
- `fpp.sahi.greedy_nmm(predictions, ...)` accepts SAHI's `(N, 6)` float32 array directly.
- Names (v0.10): the overlap threshold is `threshold` in every native function (the drop-ins keep `iou_threshold` /
  `iou_thr`); `soft_nms(decay=)`, `greedy_nmm(weight_boxes=)`, `merge_tiles(tile_counts=, tiles=, image_shape=)`;
  `tile_grid` pairs need `order="hw"|"wh"`. `metric=None` and `semantics=None` resolve from the function and box shape
  (`docs/semantics.md`, "API conventions").
- Results: `Groups` lists the keeper first; `class_ids` is `None` when none were given; `nms` returns a `MergeResult`;
  result dataclasses use `eq=False`.
- Errors: a wrong Python type raises `TypeError`, a right type with a wrong value raises `ValueError` (validators in
  `_checks.py`). Thresholds of the native API are in `[0, 1]`; `fpp.sahi.*` and the SAHI classes accept any finite
  value.
- Typing: every public function is annotated (`numpy.typing.ArrayLike`, `Literal` aliases in `_types.py`); adapter
  annotations name reference types as strings; `py.typed` and `_core.pyi` ship in the wheel (`tools/check_dist.py`).
- Import SAHI, supervision, cv2 and other references lazily so they stay optional dependencies.

### Semantics

The exact rules of every reference (SAHI, supervision, ensemble-boxes, torchvision, Ultralytics, mmpose, rtmlib,
transformers) and the golden test criteria are in `docs/semantics.md`. Read it before changing any merge, NMS, NMM,
soft-NMS, fusion or decoding logic, and update it, not this file, when a reference behaves differently. Every change
must stay bit-exact with the reference it matches; a golden test is never loosened to let a change through.

### Testing and benchmarks

- Golden tests in `tests/python/golden/` compare with SAHI (numpy and numba backends), supervision, ensemble-boxes,
  torchvision and the other references using the criteria in `docs/semantics.md` ("How equality is tested"). Report
  near-threshold pairs (|metric − thr| < 1e-6) as "ambiguous", not failures. Cover SAHI's dense (N < 2,000) and
  sparse (N ≥ 2,000) regimes.
- Property tests: NMS output is a subset of input, greedy NMM groups are disjoint, results are independent of input
  order after tie-break sorting.
- Benchmarks always report three levels separately: kernel, full postprocess, end-to-end. Baseline is the warmed-up
  SAHI numba backend of the latest PyPI release, selected with `set_postprocess_backend("numba")`. SAHI's `auto` picks
  torchvision on GPU machines; report "vs auto" only as a separate, labeled number. powerboxes is the NMS baseline.
  torchvision `batched_nms` is a reference point for "merging vs plain NMS" cost, always labeled as a different
  algorithm. Do not add cv2 or hand-written numpy/torchvision greedy NMM baselines.
- The suite is `benchmarks/run.py` (list, fetch, run, page, data) over `benchmarks/harness/` and `benchmarks/suites/`
  (`benchmarks/README.md`). A benchmark is one `@benchmark` function that compares with the reference before it times
  where it can (a case that cannot says `unchecked` on the page). Datasets and models are catalogued in
  `benchmarks/DATA.md` with source, license and checksum, downloaded by `run.py fetch` after the user accepts the
  license, never committed. The CPU `quick` suite runs in CI as a smoke run. A benchmark may gain variants; existing
  variants keep what they measure.
- Datasets: uniform, seam, clustered, mixed-scale, real (VisDrone, SKU-110K). Sizes 500, 1k, 2k, 5k, 20k.
- Box counts must come from a model trained for the domain (VisDrone-fine-tuned for VisDrone). Measure the
  `ObjectPrediction`-free (array-native) path end to end, not only the postprocess call.
- Published numbers are measured on a Google Colab T4 (High-RAM) runtime with `benchmarks/colab.py`, never on a private machine.
  Do not write the hardware, host, driver or process list of a developer's machine into the repository.
- Report median and p95 with machine specs, library versions and thread count. Never present synthetic or
  single-machine numbers as final.
- Do not add tests unless the developer asks or the task's spec includes them.

### Licensing and code reuse

- Project license: MIT. Reading SAHI/supervision code to match semantics is fine; if code is copied, keep its MIT
  copyright notice (third-party texts in `LICENSES/`, shipped in the wheel and the sdist).
- Never copy code from AGPL-3.0 projects (Ultralytics, boxmot). Reimplement from the algorithm description.
- AGPL-3.0 model weights may be downloaded and run for benchmarks, but never committed.

## Layout

The per-file map is the "Source layout" section of `docs/architecture.md`; update it when files are added, moved or
removed.

```text
fastpipo/
├── AGENTS.md, CLAUDE.md        # agent instructions (this file; CLAUDE.md imports it)
├── CMakeLists.txt, cmake/      # target fastpipo / alias fastpipo::fastpipo; installed CMake package
├── pyproject.toml              # scikit-build-core config and version
├── requirements-*.txt          # build, test, ml, legacy, lint, docs, bench pins; rtmlib and mmpose wheel hashes
├── CHANGELOG.md, CITATION.cff, CODE_OF_CONDUCT.md, CONTRIBUTING.md, SECURITY.md, README.md, LICENSE, LICENSES/
├── mkdocs.yml                  # the documentation site (docs_dir docs/)
├── specs/                      # one directory per version: design and task plan
├── secret/                     # ignored: private files, never committed
├── .github/                    # ci.yml, release.yml, upstream.yml, notebooks.yml, dependabot, templates
├── include/fastpipo/           # public C++ headers: types, merge, geometry/, algorithms/, decode/, masks/, preprocess/, spatial/, detail/cpu.hpp
├── src/core/                   # C++ implementation (one file per kernel family); src/bindings/module.cpp (nanobind only)
├── python/fastpipo/            # the Python package (import fastpipo as fpp); private modules _*.py, adapters sahi.py, supervision.py, ensemble_boxes.py
├── tests/cpp/                  # Catch2 tests
├── tests/python/               # unit, validation, golden/ (vs references), property/, reference/ (probes of reference behavior)
├── tests/cmake/                # consumer test of the installed CMake package
├── benchmarks/                 # run.py, harness/, suites/ (one file per feature), results/ (v0.25/ committed), DATA.md
├── tools/                      # check_dist.py, bench_simd.py, gen_api.py, mkdocs_hooks.py, run_notebooks.py
└── docs/                       # api/ (generated), guide/, examples/ (notebooks), benchmarks.md, architecture.md, semantics.md, decisions.md
```

### Layout rules

- Private or unpublished files (the planning document) live in `secret/`, ignored by `.gitignore`. Never move files out
  of `secret/` into the repository, and never quote their personal content.
- Core C++ in `include/` and `src/core/` must not include Python or nanobind headers.
- Adapters for SAHI and supervision live in the Python package and import those libraries lazily.
- Benchmark code goes in `benchmarks/` (one registered function per benchmark in the file of its feature under
  `benchmarks/suites/`), not in the package. Dependencies point one way: tests import `benchmarks.harness`; nothing
  under `benchmarks/` imports `tests/`. Inputs live in a cache outside the repository (`FASTPIPO_BENCH_DATA`).
- All files, comments and commit messages are in English. Do not add translations.

## Working rules

- Keep changes scoped to the current spec, avoid speculative work, and leave the repo maintainable without any agent:
  tests, CI, reproducible benchmarks and a decision log.
- Never push, tag or release; the developer does. No release until the developer says so.
- The repo is public. Check for secrets (API keys, tokens, `.env`) before every commit. README and docs are in English.
- Semantic versioning; 0.x means the API may still change. CHANGELOG entries of unreleased versions are undated.
