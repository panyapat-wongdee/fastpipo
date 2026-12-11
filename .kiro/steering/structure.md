# Project structure

v0.1 to v0.19 are implemented. Follow this layout when creating files, and update this document if it changes.

```text
fastpipo/
├── CMakeLists.txt              # target fastpipo / alias fastpipo::fastpipo; options FASTPIPO_BUILD_TESTS, FASTPIPO_BUILD_PYTHON
├── pyproject.toml              # scikit-build-core config (version 0.19.0)
├── requirements-build.txt      # pinned build tools (scikit-build-core, nanobind, cmake, ninja); PIP_CONSTRAINT points here
├── requirements-test.txt       # pytest, hypothesis, sahi==0.14.2, supervision==0.33.1, ensemble-boxes==1.0.11, numba, shapely, opencv-python
├── requirements-docs.txt      # v0.19: mkdocs, mkdocs-material, mkdocs-jupyter (exact pins)
├── mkdocs.yml                  # v0.19: the site, docs_dir docs/, hooks tools/mkdocs_hooks.py
├── requirements-lint.txt       # pinned clang-format, clang-tidy, mypy (the `lint` job)
├── requirements-ml.txt         # CPU torch 2.15.0, torchvision, ultralytics, transformers for the golden tests that need a model runtime
├── requirements-legacy.txt     # v0.18: the previous pins (SAHI 0.14.1, supervision 0.32.3, torch 2.11.0, Ultralytics 8.4.222, transformers 5.26.0) for the `golden-legacy` job
├── requirements-rtmlib.txt     # v0.15: the rtmlib 0.0.16 wheel with its sha256; only downloaded (FASTPIPO_RTMLIB_WHEEL), never installed
├── requirements-mmpose.txt     # v0.14: the mmpose 1.3.2 wheel with its sha256; only downloaded (FASTPIPO_MMPOSE_WHEEL), never installed
├── requirements-bench.txt      # benchmark dependencies (ultralytics, torch, torchvision, powerboxes, ...)
├── CHANGELOG.md
├── CITATION.cff, CONTRIBUTING.md, SECURITY.md, README.md, LICENSE
├── LICENSES/                   # third-party license texts (nanobind, robin-map, supervision, ensemble-boxes); shipped in the wheel and the sdist
├── secret/                    # ignored: private files, never committed
├── .clang-format               # applied to include/, src/ and tests/cpp/; checked by the `lint` job
├── .clang-tidy                 # bugprone, performance, clang-analyzer, portability (exclusions explained in the file); src/bindings/.clang-tidy relaxes by-value ndarray parameters
├── .git-blame-ignore-revs      # the formatting commits
├── cmake/fastpipoConfig.cmake.in  # template of the installed CMake package (`find_package(fastpipo)`)
├── .github/
│   ├── workflows/ci.yml        # test (py3.10/3.12 x numpy 1.26/<2.6), test-arm (also C++ tests), test-platform (Windows py3.12 numpy 2.x, py3.10 numpy 1.26, macOS arm64; also C++ tests; Windows runs bench_simd.py), wheel-platform (cp312 abi3 wheel per new platform), lint (clang-format, clang-tidy, mypy), cpp-sanitizers (Debug, RelWithDebInfo), golden-ml (CPU model runtimes), golden-legacy (v0.18: golden and reference tests on the previous pins), docs (v0.19: mkdocs build --strict), package
│   ├── workflows/release.yml   # tag v*: version and dated CHANGELOG check, cibuildwheel x86_64/aarch64/macOS arm64/Windows AMD64, sdist, golden tests on the Linux wheel and (`golden-platform`) on the macOS and Windows wheels, PyPI, GitHub Release, `docs` (v0.19: GitHub Pages from the newest version tag); manual run: TestPyPI
│   ├── workflows/upstream.yml  # weekly: the newest reference libraries against the golden tests
│   ├── workflows/notebooks.yml # v0.19: executes docs/examples/*.ipynb on CPU (weekly and on changes)
│   ├── dependabot.yml          # GitHub Actions, and the four build-tool pins of requirements-build.txt
│   └── ISSUE_TEMPLATE/, pull_request_template.md
├── include/fastpipo/           # public C++ headers
│   ├── types.hpp               # Metric, Method, Semantics, PairSearch, MergeOptions, MergeResult
│   ├── merge.hpp               # merge<Geometry, T>() declaration
│   ├── geometry/hbb.hpp        # HbbGeometry: metric, metric_sv, metric64
│   ├── geometry/obb.hpp        # ObbGeometry: supervision's polygon overlap, corner envelopes for the grid
│   ├── geometry/eb_polygon.hpp # ensemble-boxes polygon clipping, shoelace area, rotated and quadrangle IoU (a different arithmetic from obb.hpp)
│   ├── algorithms/             # greedy_nmm.hpp (also NMS phase 1), nmm.hpp, soft_nms.hpp, fusion.hpp (WBF, NMW, neighbors), oriented_fusion.hpp (stepwise rotated/quadrangle WBF state), fusion_nd.hpp (3D and 1D WBF), tv_nms.hpp (v0.13: torchvision's NMS kernel), oks_nms.hpp (v0.14: OKS, OKS NMS and soft OKS NMS, mmpose rules), rtmlib_nms.hpp (v0.15: rtmlib's `+ 1` NMS), tile_fragments.hpp (v0.16: the fragment and lone-fragment tests of the Ultralytics tile merge)
│   ├── decode/pose.hpp         # v0.15: row_argmax (SimCC axes, flattened heatmaps), gaussian_reflect (scipy's reflect-mode Gaussian blur, bit-exact)
│   ├── decode/heatmaps.hpp     # v0.14: heatmap_argmax (torch's bicubic upsampling fused with the argmax, std::fma at the fused steps)
│   ├── decode/scores.hpp       # v0.13: scan_channel_major (YOLO score scan), scan_topk (activation + threshold + top-k) and all_finite (NaN/inf check of raw inputs)
│   ├── masks/                  # v0.8: crops.hpp (CropSet, dense <-> crops, shift_clip), bilinear.hpp (torch-formula kernel), decode.hpp (argmax / threshold / paste pipelines), overlap.hpp (supervision mask overlap, transitive merge)
│   ├── detail/cpu.hpp          # v0.11: FASTPIPO_X86_DISPATCH, FASTPIPO_TARGET, decode_cpuid (pure) and cpu_features() for GCC, clang and MSVC
│   ├── preprocess/pack.hpp     # v0.7 fused pass: channel order, (x / divisor - mean) / std, quantize, pad, NCHW/NHWC; float_to_half
│   └── spatial/                # grid.hpp (multi-level uniform grid), envelope_index.hpp (dynamic grid for moving fused boxes)
├── src/
│   ├── core/merge.cpp          # shared driver: buckets, rank, candidates, phase 2, output order
│   ├── core/soft_nms.cpp       # pair lists, decay sum, soft-NMS selection loop, ensemble-boxes NMS
│   ├── core/fusion.cpp         # supervision WBF, ensemble-boxes WBF/NMW clustering, experimental WBF neighbors
│   ├── core/oriented_fusion.cpp # EbOrientedFusion: reference prefilter, candidate search, member sums, float32 rows
│   ├── core/fusion_nd.cpp      # eb_fuse_1d, eb_fuse_3d: clustering and fused rows of ensemble-boxes 3D and 1D WBF
│   ├── core/masks.cpp          # v0.8: everything under include/fastpipo/masks/ (compiled with -O3)
│   ├── core/scores.cpp         # v0.13: the two score scans and all_finite (compiled with -O3)
│   ├── core/oks_nms.cpp        # v0.14: oks, oks_nms, soft_oks_nms for float and double (own file: the module's -Os copy would be slow)
│   ├── core/pose.cpp           # v0.15: row_argmax, gaussian_reflect
│   ├── core/tile_fragments.cpp # v0.16: tile_fragments, lone_fragments (float32, exact)
│   ├── core/rtmlib_nms.cpp     # v0.15: rtmlib_nms<float|double> (own file: the module's -Os copy would be slow)
│   ├── core/heatmaps.cpp       # v0.14: heatmap_argmax
│   ├── core/tv_nms.cpp         # v0.13: tv_nms<float> and tv_nms<double> (compiled with -O3: the module's -Os copy is scalar)
│   ├── core/pack.cpp           # the twelve instantiations of preprocess::pack (compiled with -O3; nanobind compiles module.cpp with -Os)
│   ├── core/bilinear_avx2.hpp  # v0.11: intrinsic AVX2 + FMA bilinear row kernel (what MSVC dispatches to; tested against the baseline loop on Linux)
│   ├── core/buckets.hpp        # internal: class buckets shared by the two drivers above
│   ├── core/checks.hpp         # internal: O(n) precondition checks every entry point runs (finite scores, ranges, permutations)
│   └── bindings/module.cpp     # nanobind module only (_core.run_f32 / run_f64, run_obb_*, sv_pairs_* / eb_pairs_* / soft_select_* / eb_nms_*, sv_wbf, eb_fuse, seed_neighbors, sv_obb_pairs_*, _eb_iou, EbOrientedFusion, pack_<u8|u16|f32>_<f32|f16|u8|i8>)
├── python/fastpipo/            # Python package (import fastpipo as fpp)
│   ├── __init__.py
│   ├── _api.py                 # validation, dtype policy, nms / greedy_nmm / nmm, dispatch to _core
│   ├── _obb.py                 # OBB corner merge, envelope and score of groups in NumPy (bit-exact with supervision)
│   ├── _result.py              # MergeResult, SoftNmsResult, FusionResult, DetectionResult (v0.13), Groups (keeper first), with_keeper, permute_rows
│   ├── _checks.py              # validators: check_real / check_threshold / check_int / check_option / check_bool (TypeError vs ValueError)
│   ├── _types.py               # Literal aliases of the option strings (Metric, Semantics, Decay, Order, ...)
│   ├── py.typed                # marks the package as typed; the wheel also ships _core.pyi (nanobind_add_stub)
│   ├── _tiles.py               # merge_tiles for every method (soft_nms and wbf too; accepts Tiles)
│   ├── _soft_nms.py            # fpp.soft_nms: pair weights and every exp in NumPy; both supervision rules (0.33 re-selection, 0.32 closed form)
│   ├── _sv_compat.py           # v0.18: the installed supervision's release, where its helpers and non-warning kernels live (used by supervision.py only)
│   ├── _fusion.py              # fpp.weighted_boxes_fusion, non_maximum_weighted, ensemble-boxes rescale and experimental WBF
│   ├── _fusion_nd.py           # 3D and 1D WBF: visit order, scalar rescale, warnings replay, native entry point
│   ├── _oriented_fusion.py     # rotated/quadrangle WBF engine: per-box loop, NumPy calls between the C++ steps, batched precompute
│   ├── _fusion_exact.py        # supervision's Fraction branch of WBF (pure Python)
│   ├── ensemble_boxes.py       # drop-in for ensemble-boxes 1.0.11 (6 HBB functions, rotated, quadrangle, 3D and 1D WBF)
│   ├── _preprocess.py          # Preprocessor: validation, batch padding, per-image constants, call into the pack kernel
│   ├── _resize.py              # Resize, Letterbox, ResizeShorter, ResizeCrop, NoResize, Geometry (lazy cv2.resize)
│   ├── _normalize.py           # Normalize (presets, custom, per-image), Quantize
│   ├── _meta.py                # ImageMeta, BatchMeta: boxes between model input and original image
│   ├── _tiling.py              # Tiles, tile_grid (sahi / supervision layouts), crop_tiles
│   ├── _classify.py            # fpp.classify (activation, top-k, multi-label)
│   ├── _masks.py               # CropMasks, mask input validation (_as_crops)
│   ├── _decode.py              # semantic_masks, resize_masks, masks_from_prototypes, paste_masks (v0.12: mode=, outside=, crop windows)
│   ├── _pairwise.py            # v0.12: box_iou (HBB, OBB) and mask_iou, supervision semantics
│   ├── _mask_merge.py          # nms / greedy_nmm / soft_nms decided on masks (supervision semantics)
│   ├── _decode_detect.py       # v0.13: decode_yolo (also OBB, probiou), decode_end2end, decode_detr, decode_detr_topk, _prepare_raw, _map_boxes
│   ├── _decode_torchvision.py  # v0.13: decode_faster_rcnn / retinanet / fcos / ssd, box coders, clipping, resize_boxes
│   ├── _top_down.py            # v0.15: TopDownMeta, top_down_crop (lazy cv2), decode_simcc, decode_vitpose (rtmlib and transformers rules)
│   ├── _keypoints.py           # v0.14: oks_nms, soft_oks_nms, keypoint validation (_prepare_keypoints), extent boxes and areas, keypoints= carrying (_carried)
│   ├── _anchors.py             # v0.13: grid_anchors, ssd_default_boxes (bit-exact with torchvision), _TV_ANCHORS presets
│   ├── _ultra_tiles.py         # v0.16: merge_tiles(semantics="ultralytics") (shift, extents, kernels, two NMS passes, keypoints, masks) and merge_tile_maps
│   ├── sahi.py                 # array entry points, Fast*Postprocess classes, register() / unregister()
│   └── supervision.py          # with_nms, with_nmm, with_soft_nms for sv.Detections (also oriented); array soft-NMS (HBB and oriented) and WBF
├── tests/
│   ├── cmake/                  # v0.11: run_consumer.sh installs Release and Debug and builds consumer/ (a CMake project that builds against the installed package (find_package, exported FP flag)
│   ├── cpp/                    # Catch2 tests (test_cpu, test_hbb, test_obb, test_grid, test_merge, test_soft_nms, test_fusion, test_eb_polygon, test_oriented_fusion, test_fusion_nd, test_pack, test_masks, test_checks, test_tv_nms, test_scores, test_oks_nms, test_heatmaps, test_pose, test_rtmlib_nms, test_tile_fragments)
│   └── python/
│       ├── test_*_cases.py, test_*_validation.py, test_merge_tiles.py, test_obb_cases.py, test_obb_validation.py, test_soft_nms_cases.py, test_wbf_cases.py, test_ensemble_boxes_validation.py, test_tiling_cases.py, test_tiling_validation.py, test_edge_cases.py, test_v010_api.py (v0.10 conventions), test_typing.py (`__all__`, hints, `py.typed`, stub), test_pack_kernel.py, test_normalize_cases.py, test_resize_geometry.py, test_meta_cases.py, test_preprocess_cases.py, test_preprocess_validation.py, test_v08_hardening.py, test_v09_bindings.py, test_v09_validation.py, test_decode_yolo.py, test_decode_detr.py, test_decode_torchvision.py, test_anchors.py, test_oks_nms.py, test_keypoints_carry.py, test_merge_tiles_keypoints.py, test_decode_keypoint_rcnn.py, test_top_down_crop.py, test_decode_simcc.py, test_decode_vitpose.py, test_decode_rtmo.py, test_tiling_ultralytics.py, test_tile_fragments_kernel.py, test_merge_tiles_ultralytics.py, test_merge_tile_maps.py, test_ultralytics_shim.py, test_sv_compat.py (v0.18: supervision release and module lookup), test_bilinear_index.py (v0.18: torch 2.15 source index), test_gen_api.py, test_docs_hook.py, test_example_assets.py, test_notebooks_static.py (v0.19: API pages, site hook, notebook inputs and committed notebooks), test_require_references.py   # no reference library
│       ├── test_bench_harness.py, test_bench_runner.py, test_bench_data.py, test_bench_page.py   # v0.17: the benchmark harness (timing, registry and runner, catalogue and fetch, page)
│       ├── reference/          # v0.17: the probes of reference behavior (probes_v0_4/5/6.py) and test_probes.py (the 14 probes CI ran as scripts before)
│       ├── bilinear_reference.py   # test-only NumPy reference of the bilinear kernel (correctly rounded float32 FMA)
│       ├── conftest.py         # hypothesis profiles; FASTPIPO_REQUIRE_REFERENCES hook (a skipped reference import fails)
│       ├── golden/             # versions.py, test_versions_helper.py and sv_refs.py (v0.18: which rule the installed reference has, and supervision's array functions without a deprecated name); vs SAHI (numpy and numba), SAHI + PR #1524 rule, supervision and a real InferenceSlicer,
│       │                       # ensemble-boxes (ensemble_reference.py holds the comparison helpers), torchvision, Ultralytics, torch, transformers;
│       │                       # sahi_methods.py holds the shared matrix; decode_compare.py (v0.13) is the comparison helper of the decoder goldens;
│       │                       # mmpose_reference.py (v0.14) loads mmpose 1.3.2 `nms.py` from the wheel of FASTPIPO_MMPOSE_WHEEL, oks_cases.py generates the OKS cases;
│       │                       # rtmlib_reference.py (v0.15) is a thin wrapper of benchmarks/harness/rtmlib_reference.py that turns an unavailable wheel into a skip,
│                       # the payload generator and the shim of v0.16 are in benchmarks/harness/ (ultralytics_payloads.py, ultralytics_shim.py),
│       └── property/           # grid vs brute force; hypothesis invariants
├── benchmarks/                 # v0.17: the benchmark suite (see benchmarks/README.md)
│   ├── run.py                  # the command line: list, fetch, run, page, data
│   ├── DATA.md                 # generated from harness/catalogue.py: every dataset, model, checkpoint and clone with source, license, citation, sha256
│   ├── README.md               # how to run, fetch, read and add a benchmark; the claim inventory
│   ├── requirements-quick.txt  # the CPU references of the quick suite (no torch)
│   ├── harness/                # timing.py (the interleaved protocol), report.py, registry.py (@benchmark, Case), runner.py, catalogue.py, fetch.py,
│   │                           # derived.py (inputs built on demand), builders.py, dota.py, nd_models.py, sliced.py, page.py, data_md.py, compare.py,
│   │                           # references.py (SAHI and supervision reference runs, ambiguity), models.py, synthetic.py (the synthetic box sets),
│   │                           # rtmlib_reference.py, ultralytics_shim.py (test shim of Ultralytics' payload format and register()), ultralytics_payloads.py
│   ├── suites/                 # one file per feature: merge, tiling, obb, fusion, fusion_oriented, fusion_nd, preprocess, masks, keypoints, top_down, ultralytics
│   └── results/                # run directories (git-ignored except v0.19/, the committed full run) and the generated README.md page (the old results are at git 4feadc5)
├── tools/                      # check_dist.py (wheel and sdist contents), bench_simd.py (AVX2 against baseline loops, Windows CI),
│                               # gen_api.py (v0.19: docs/api/ from the docstrings, --check), mkdocs_hooks.py (root files on the site, link rewriting),
│                               # run_notebooks.py (executes the notebooks with nbclient)
└── docs/
    ├── api/                    # v0.19: generated API reference (tools/gen_api.py), committed
    ├── guide/                  # v0.19: one guide per task (moved from the README) and index.md (with the roadmap)
    ├── examples/               # v0.19: nine notebooks committed with outputs, _assets.py (pinned inputs), requirements.txt
    ├── benchmarks.md           # v0.19: the page of the committed full run (benchmarks/run.py page)
    ├── architecture.md         # layers, algorithm structure, grid, where each semantics rule lives
    ├── semantics.md            # exact SAHI / supervision / ensemble-boxes rules and golden test criteria
    └── decisions.md            # decision log
```

## Rules

- Private or unpublished files (the planning document) live in `secret/`, which is ignored by `.gitignore`. Never move files out of `secret/` into the repository, and never quote their personal content.

- Core C++ in `include/` and `src/core/` must not include Python or nanobind headers.
- Adapters for SAHI and supervision live in the Python package. Import those libraries lazily so they stay optional dependencies.
- Benchmark code goes in `benchmarks/` (one registered function per benchmark in the file of its feature under `benchmarks/suites/`), not in the package. Dependencies point one way: tests import `benchmarks.harness` (the synthetic sets, the SAHI reference helpers through `tests/python/golden/sahi_reference.py`, the rtmlib loader, the Ultralytics shim); nothing under `benchmarks/` imports `tests/`. Inputs live in a cache outside the repository (`FASTPIPO_BENCH_DATA`).
- All files, comments, and commit messages are in English. Do not add translations.
