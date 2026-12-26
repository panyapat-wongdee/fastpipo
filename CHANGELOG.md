# Changelog

FastPiPo follows semantic versioning. While the major version is 0, the API may still change.

## 0.25.0 - 2026-12-26

### Added

- `fastpipo.supervision.with_fusion`: `Detections.with_fusion` (weighted box fusion, supervision 0.34 and later) computed by
  FastPiPo for boxes, oriented boxes and masks (dense and compact), with every argument of the method: `num_models`,
  `sources`, `source_weights`, `box_weights`, `can_seed`, `return_groups`. The result is the same, bit for bit.
- Benchmark `fusion.with_fusion.synthetic` in the `quick` suite: `with_fusion` is 19× to 39× faster than supervision 0.34's on
  boxes, 76× to 235× on oriented boxes, 1.9× to 4.2× on dense masks and 6.4× to 19× on compact ones.
- `fpp.average_flipped_heatmaps` and `fpp.average_flipped_simcc`: flip testing for ViTPose and SimCC models, with the bits of
  mmpose 1.3.2 and transformers.
- `fpp.decode_simcc_3d` and `fpp.Pose3DResult`: 3D keypoints of RTMW3D and RTMPose3d, with the bits of rtmlib 0.0.16.

### Changed

- The benchmarks use the reference versions of the golden tests (SAHI 0.16.0, supervision 0.34.2, Ultralytics 8.4.254,
  transformers 5.27.1, torch 2.16.0) and run on a Google Colab T4 (High-RAM) runtime: `benchmarks/colab.py`. A run records the CPU,
  GPU, memory and an optional label of the machine, and no longer its kernel build or the process ids of other programs.
- Every current speed number (README, `docs/`) comes from one new run on that runtime, `benchmarks/results/v0.25/`; the runs
  `v0.19` to `v0.21` are removed (git history: commit `f1cc3fe`). The machine is another one and the references are newer, so
  many numbers moved. Lower (inference takes longer on the T4, and SAHI 0.16.0 and supervision 0.34 are faster): tiled
  detection with SAHI end to end 1.05× to 1.41× (arrays), `InferenceSlicer` with NMS or NMM on dense images 1.09× to 1.81×,
  1D fusion on THUMOS14 4.2× to 6.3×. Higher (0.24.0 has faster kernels): NMS of the ensemble-boxes drop-in 1.9× to
  23×, oriented `with_nmm` 268× to 431×, the Ultralytics merge on arrays 5.8× to 53×. Fusion, masks, oriented boxes and the
  supervision slicer were measured with 0.25.0, the others, whose code 0.25.0 does not change, with 0.24.0. 3D detection
  (LUNA16) gains nothing end to end (1.00×): inference takes over two minutes per scan.
- `fastpipo.supervision.with_nmm` and `with_nms` read the run lengths of a `CompactMask` in one step instead of mask by mask,
  and greedy NMM on masks no longer copies a mask that nothing joins or counts the pixels of pairs that cannot have
  changed. The results are the same. `with_nmm` on compact masks is now 1.8× to 2.0× faster than supervision 0.34's; 0.24.0
  took 1.4 to 1.7 times as long as supervision.
- Faster, with the same results (on the Colab runtime the ensemble-boxes drop-in now gains 8.9× to 22× for WBF, was 6.2× to
  21×, and 3.9× to 30× for the experimental WBF, was 1.4× to 8.3×):
  - `with_nms`, `with_soft_nms` and `with_fusion` on dense masks write the masks of the result from their crops, and
    `fpp.mask_iou(a, a)` computes the crops of `a` once;
  - `weighted_boxes_fusion_experimental` and `clustering="seed"` fuse their clusters in C++;
  - the ensemble-boxes drop-in prepares its rows in one pass when no box needs a repair, which matters for short lists;
  - `average_flipped_heatmaps` and `average_flipped_simcc` are one pass over the inputs;
  - `decode_yolo(rotated=True)` on dense scenes, `decode_yolo` with more candidates than `max_nms`, `decode_ssd`, and
    `with_soft_nms` on compact masks.
- The kernel of weighted box fusion with supervision's rule takes 7% to 12% longer on plain boxes than in 0.24.0, from 5,000
  boxes: one C++ loop now serves boxes, oriented boxes, masks and every option of `with_fusion`. The call is 15× to 43× faster
  than supervision's.
- The 3D benchmark runs the detector as its MONAI bundle does, with the sliding window for large scans: it needs 11 GB of GPU
  memory instead of 25 GB. It measures one scan, and the ranking of all 67 scans that chose it is no longer built.
- The benchmark inputs: the ActionFormer checkpoint of THUMOS14 is a zip archive in spite of its name, and `run.py fetch`
  could not unpack it.
- Reference versions: the golden tests, the notebooks and the benchmark pins moved to SAHI 0.18.0 and Ultralytics 8.4.259. No
  result changes.
- `fastpipo.sahi`: the postprocess classes read `match_metric` as SAHI 0.18.0 does (any case, surrounding spaces) and raise
  `ValueError` for another value in the constructor instead of at the first merge.
- Tests: random goldens for the SAHI and supervision adapters that compare every field of the result (category ids and names,
  `data`, `metadata`, tracker ids, masks, shifts), and the supervision adapter without everything that supervision 0.36.0 is
  announced to remove. Random goldens for the ensemble-boxes drop-in, YOLO decoding, keypoint NMS and the tile grid.
- New benchmark `merge.supervision_filters.synthetic`: supervision's `with_nms` and `with_nmm` on boxes, in the `quick` suite
  (8.5× to 488× and 9.7× to 105× faster).
- `benchmarks/colab.py full --again NAME...` measures benchmarks of an existing run again at the present commit.

### Fixed

- `fastpipo.supervision.with_nmm` returns the compact masks that merged with nothing with the run lengths they came with, as
  supervision does. It encoded them again, which gave other run lengths (never other pixels) for an encoding with empty
  runs.
- `fastpipo.supervision.with_nms`, `with_nmm` and `with_soft_nms` on dense masks in a `np.ma.MaskedArray` count the hidden
  pixels as background, as supervision does. They were counted as part of the mask.
- `fpp.weighted_boxes_fusion(semantics="ensemble_boxes", clustering="seed")` raised `IndexError` for `conf_type="max"`, for a box
  without area and at a threshold of 1. With `"max"` a fused box now has its highest score divided by the highest model weight,
  and a box that matches nothing, itself included, is a cluster of its own. The drop-in still raises where ensemble-boxes does.
- `fpp.crop_tiles` raises `TypeError` that names the argument for an image that is not an array or tiles that are not an
  `fpp.Tiles`, instead of `AttributeError`.

## 0.24.0 - 2026-12-24

Python and NumPy versions, the merge rule of SAHI 0.16.0 and several fixes (spec `specs/v0.24-platforms/`). The default
result of `greedy_nmm`, `nmm` and `merge_tiles` changes where SAHI's did; `semantics="sahi_0_15"` keeps the result of
0.23.0.

### Added

- `semantics="sahi_0_15"` (SAHI 0.14.2 to 0.15.0) and `"sahi_0_14_1"` (SAHI 0.14.1) in `greedy_nmm`, `nmm`, `nms`,
  `merge_tiles`, `fastpipo.sahi.greedy_nmm` and `fastpipo.sahi.nmm`; `semantics=` in `FastGreedyNMMPostprocess`,
  `FastNMMPostprocess` and `fastpipo.sahi.register()`; `fastpipo.sahi.installed_semantics()`, the rule of the installed
  SAHI.
- Python 3.15: the cp312 abi3 wheel is tested on it, and CI runs the full suite, golden tests included, on Python 3.15.
- A weekly job runs the golden tests on the newest NumPy, release candidates included (NumPy 2.6.0rc1 passed
  locally), without numba and ensemble-boxes, which do not support NumPy 2.6 yet.

### Removed

- Python 3.10, which reached its end of life in October 2026: `requires-python` is now `>=3.11` and there are no cp310
  wheels. 0.23.0 stays installable on Python 3.10. NumPy 1.26 is still supported and tested (on Python 3.11).
- `recheck_match` in `nmm`, `merge_tiles`, `fastpipo.sahi.nmm` and `FastNMMPostprocess`, `nmm_recheck_match` in
  `fastpipo.sahi.register()` and `fastpipo.sahi.installed_nmm_recheck_match()`, without a deprecation period. Use
  `semantics="sahi_0_15"` for `recheck_match=False` and `"sahi_0_14_1"` for `True`. C++: `MergeOptions::recheck_members`
  is replaced by `Semantics::Sahi015` and `Semantics::Sahi0141`.

### Changed

- **`semantics="sahi"`, the default for `(N, 4)` boxes, is now the rule of SAHI 0.16.0.** `greedy_nmm` (and `merge_tiles`,
  whose default method it is) merges every box that matches the keeper; until SAHI 0.15.0 a box that no longer matched the
  grown box was dropped, so merged boxes can now be larger. `nmm` lets boxes with equal scores claim each other. NMS does
  not change.
- Reference versions: the golden tests, the notebooks and the quick benchmark suite run on SAHI 0.16.0, supervision 0.34.2,
  torch 2.16.0, Ultralytics 8.4.254 and transformers 5.27.1. Only SAHI changes results. `golden-legacy` also runs the SAHI
  tests on SAHI 0.15.0.
- Lint and documentation tools: clang-format and clang-tidy 23.1.8, mypy 2.5.0, mkdocs-material 9.8.3.
- Build tools: scikit-build-core 1.2.1 (was 1.1.2) and cibuildwheel 4.4.0 (was 4.3.5).
- The CI checks of the `test` job are named after the NumPy series (`numpy 2.x`, `numpy 1.26`) instead of the pip
  specifier, so a new NumPy cap does not rename a required check.
- README and `benchmarks/README.md`: the `InferenceSlicer` gains were measured on supervision 0.33.1 and are too high for
  box NMS and NMM on 0.34, which made its own filters much faster. They will be measured again.
- README: the SAHI gains were measured on SAHI 0.14.2 and are too high for greedy NMM on 0.16.0, whose own greedy NMM is
  about 1.4× to 1.8× faster because it no longer re-checks members.
- `classify`, `semantic_masks`, `resize_masks`, `masks_from_prototypes`, `paste_masks` and `greedy_nmm(weight_boxes=)`
  raise `TypeError` for complex, string, object and datetime arrays, as the other functions do; they converted them without
  a word. Bool raises too, except in `resize_masks(masks)` and `paste_masks(masks)`, where a binary mask is a valid map.
- `paste_masks` also takes the `BatchMeta` of one image, as its documentation said.
- Faster with the same bits (one thread, one shared server CPU, synthetic inputs, 0.24.0 before and after):
  - NMS with torchvision semantics, also behind `decode_yolo`, `decode_torchvision` and
    `merge_tiles(semantics="ultralytics")`: 2× to 4× at 2,000 boxes, 4× to 27× at 20,000.
  - `decode_rtmo` and rtmlib's NMS 6× to 14× at 2,000 boxes; `oks_nms` 5× at 100 poses, 19× at 1,000.
  - The rotated NMS of `decode_yolo(rotated=True)`: 3.7× to 13× at 2,000 boxes that are spread out, unchanged for one dense
    cluster.
  - `greedy_nmm` on oriented boxes: 5.6× to 8× from 300 to 10,000 boxes. A call with 4 boxes takes about 0.04 ms longer.
  - `fastpipo.ensemble_boxes.nms` 1.4× to 3× at 2,000 boxes and much more for many copies of one box; `soft_nms` up to
    1.8×, on dense scenes; 3D fusion about 1.1× to 1.3× from 100 boxes.
  - The heatmap step of `decode_keypoint_rcnn` 4× to 7×, the Gaussian blur of `decode_vitpose` 1.3×, and
    `top_down_crop(rule="transformers")` 6× to 8× for 32 crops.
  - `classify` 4.5× for a batch of 32 or more images with 1,000 classes; followed by `above()` it is 7% to 10% slower.
  - Masks, on 100 objects in a 1,280 x 720 image: `masks_from_prototypes` and `paste_masks` 4× to 5× with `output="dense"`
    and 17× to 24× with `"crop"`; `resize_masks` 2.4× to 2.7×, 9× for crops of small objects; `semantic_masks` 3.7× to
    4.7×.
  - `box_iou` 6× to 10× from 300 x 300 boxes; `merge_tile_maps` 2.6× to 5×; the search for cut boxes in
    `merge_tiles(semantics="ultralytics")` no longer compares every cut box with every kept box (340 ms to 2.4 ms for 4,000
    and 16,000).
  - `decode_vitpose(rule="transformers")` 1.9× for one box and 4.7× for 32; `decode_ssd` 2.7×; `decode_retinanet` and
    `decode_fcos` select their candidates 1.3× faster.
  - The heatmap step of `decode_keypoint_rcnn` another 3× to 6× on maps with a clear peak, and 5% to 13% slower on pure
    noise.
  - `soft_nms(semantics="supervision")` 1.4× to 2.1× from 2,000 boxes. The ensemble-boxes rule did not change.
  - `nms`, `greedy_nmm` and `nmm`, also behind `fastpipo.supervision`, 1.1× to 1.2× at 1,000 boxes and 1.2× to 1.5× from
    5,000. `weighted_boxes_fusion(semantics="supervision")` 1.2× from 5,000 boxes.
  - The NMS of `decode_ssd`, `decode_faster_rcnn`, `decode_retinanet` and `decode_fcos` runs in one call for all classes:
    above 1,000 candidates in 80 classes another 12× to 21× (1.6 ms to 0.13 ms for 3,000) and 3× for 30,000; on one class
    1.1× to 1.7×. `nms(semantics="torchvision")` 3× on 3,000 boxes in 80 classes.
  - Masks at 1,920 x 1,080: `nms` on dense masks 3.5× to 8×; the dense output of `resize_masks` and
    `masks_from_prototypes` another 5× to 16× for small objects and 2× to 5× for medium ones; crops of medium and large
    objects another 1.7× to 2.2×, crops of very small ones about 10% slower. `paste_masks` did not change.
    `semantic_masks` on maps with clear regions another 2× to 4× for 19 classes and 6× to 10× for 150. Dense masks that
    fill the image are 3% to 4% slower.
  - `fastpipo.ensemble_boxes.weighted_boxes_fusion` and `non_maximum_weighted` 1.3× to 1.6×;
    `conf_type="box_and_model_avg"` and `"absent_model_aware_avg"` 4× at 1,000 boxes and 6× at 5,000, with fewer than 8
    models. 3D fusion 1.7× to 2.3× and 1D fusion 1.3× to 1.5× from 1,000 boxes. NMS on oriented boxes 1.2× to 1.3×.
  - `TopDownMeta.from_boxes(rule="rtmlib")` 10× for 32 boxes. `decode_ssd` another 2.6×, `decode_detr` 1.8× and
    `decode_faster_rcnn` 1.5× when most rows are background; about 10% slower when none is.
- The preprocessing guide recommends one reused `out=` array for batches in a loop.
- `docs/semantics.md` lists two more known differences from supervision: the last bit of a merged confidence in groups of
  equal-area boxes, and NaN or inf confidences.

### Fixed

- `fastpipo.sahi.FastGreedyNMMPostprocess` and `FastNMMPostprocess`, also through `register()`, on SAHI 0.16.0: they kept
  the rule of SAHI 0.14.1 and returned other boxes than SAHI. They now follow SAHI 0.14.1, 0.14.2 to 0.15.0 and 0.16.0.
- `non_maximum_weighted` returned a NaN box for a box without area (a point, a line or an inverted box). It now returns the
  box as given. `fastpipo.ensemble_boxes.non_maximum_weighted` skips such boxes, as ensemble-boxes does, and is not
  affected.
- Big-endian float64 input was converted to float32. It now keeps its precision, as the same values in native order do.
- `fastpipo.supervision.with_nmm` on native Inference oriented boxes (`data["native_obb"]`, supervision 0.33 and later):
  it merged the corners and averaged the confidence of each group. It now returns what supervision returns: the
  highest-confidence row unchanged, or supervision's `ValueError` when a group mixes native and ordinary rows, has no
  `heading` column or gives one class two heading values. Other detections are not affected.
- `fastpipo.sahi.FastGreedyNMMPostprocess` and `FastNMMPostprocess`, also through `register()`: a merged row could carry
  another category than SAHI's. A category id above 2**24 was rounded (16777217 became 16777216, named after the number),
  and when predictions with one id had different names, the last one in the input was used. The id and the name now come
  from the prediction SAHI picks. Ids up to 2**24 with one name each are not affected, nor are `FastNMSPostprocess` and
  predictions with masks.
- Thread pool, only with more than one thread (the default is 1): a call could wait forever, crash, or return before all
  of its work was done, so a result could be incomplete. A worker that one parallel section did not need could take part
  twice in the next one. Rare in single calls, but a stress test with 4 threads hung within seconds. Versions 0.21.0 to
  0.23.0 are affected; set `FASTPIPO_NUM_THREADS=1` there.
- `Preprocessor(workers=N)` hung forever in a forked child, for example a PyTorch `DataLoader` worker, when it had been
  used before the fork.
- `semantic_masks`, `resize_masks` and `masks_from_prototypes` on an image from which `ResizeCrop` cut off one pixel (a 400 x
  402 image with `ResizeCrop(224, 224)`): they raised `ValueError` even with `outside=`, and `chain="direct"` returned masks
  stretched over the whole image instead of raising.
- Type annotations rejected values the functions take: `interpolation=` was typed `str` but is a cv2 flag (an `int`),
  `pad_value=` had no tuples, `BatchMeta.to_original` and `to_input(image_index=)` no arrays, `decode_rtmo(ratio=)` no NumPy
  array, and thresholds and other real numbers no NumPy scalars such as `np.float32`. `python -m mypy` now also checks
  calls from user code.
- `classify` on a Fortran-ordered or strided array could differ in the last bits of a softmax. The result no longer depends
  on the memory layout.
- Big-endian input: `merge_tile_maps(mode="blend")` raised `TypeError`, `mode="center"` returned a big-endian map, and
  float32 `weight_boxes` made `xyxy` float64.
- The error of `merge_tiles(semantics="ultralytics", masks=)` for masks at a lower resolution named a module that does not
  exist.
- `fastpipo.supervision.with_nmm` and `greedy_nmm` with masks or oriented boxes: when every group merged and the boxes of
  one had no area, float64 confidences were rounded to float32. That group now keeps its best confidence in the input
  dtype, as in supervision.
- C++: `eb_fuse_1d`, `eb_fuse_3d`, `oks_nms`, `soft_oks_nms`, `rtmlib_nms` and `masks::mask_nmm` throw
  `std::invalid_argument` for an `order` or `rank` that is not a permutation; most crashed. The two fusions also take null
  `class_ids` as one class, like `eb_fuse`. The Python functions always passed a valid order.
- `docs/guide/top-down-pose.md` warns about OpenCV 5.1.0, whose `warpAffine` can return wrong pixels when several threads
  call it at once.

## 0.23.0 - 2026-12-22

Reference update and maintenance (spec `specs/v0.23-maintenance/`). No change to any result of the native API.

### Changed

- Reference versions: the golden tests, the notebooks and the quick benchmark suite run on SAHI 0.15.0 and supervision
  0.34.1 (were 0.14.2 and 0.33.1). Neither release changes anything FastPiPo reproduces (`docs/semantics.md`, "SAHI
  0.15.0 and supervision 0.34.1"). `golden-legacy` keeps SAHI 0.14.1 and supervision 0.32.3, the releases whose rules
  the native API keeps behind options; the committed benchmark results keep the versions they were measured with.
- `fastpipo.supervision` with uint8 masks: unchanged (handed to supervision), and the test now expects supervision
  0.34's deprecation warning, or the same error once supervision raises.
- The CI `lint` job runs mypy against the extension's built stub (`_core.pyi`), which found 7 argument-count errors
  from tuples of unknown length; the helpers now have exact tuple types.
- A test checks every file that names the current version, including the stored output of the getting-started
  notebook, and the release steps in `CONTRIBUTING.md` point to it.
- Code scanning with CodeQL (GitHub's default setup) is on for the repository.
- The test suite runs without warnings on the main pins: the warnings that tests provoke on purpose are filtered where
  they are raised.

## 0.22.0 - 2026-12-21

Open-source readiness: community files, accurate package metadata and README, an API stability policy, and the
fixes and checks that the review found (spec `specs/v0.22-open-source/`). No change to any result.

### Added

- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1) and an API stability policy in `CONTRIBUTING.md`: what is public, and
  a `FutureWarning` for at least one minor release before a public name, argument or default changes.
- Python line coverage: the Python 3.12, NumPy 2.x `test` job runs the suite under `pytest-cov` (pinned in
  `requirements-cov.txt`) and uploads `coverage.xml` as the artifact `coverage-py3.12-numpy2`. Report only: no gate and
  no coverage service. Locally (Linux, Python 3.12, NumPy 2.5.5) the package is at 96% (6,192 statements, 267 missed).

### Changed

- Package metadata: the summary covers the whole scope (not only tiled-detection merging), the classifiers list macOS,
  Windows and `Typing :: Typed`, and the project links include the documentation site and the source.
- README: the notebook links of the task table show again (each row had one cell too many, so GitHub and PyPI dropped
  them), a link to the documentation site, and a shorter Performance section that points to the benchmark page.
- The contributing guide, the pull request template and the "Result mismatch" form name every reference library, not
  only SAHI and supervision.
- Release workflow: the documentation site is built and deployed by two jobs, with one artifact name per attempt, so a
  re-run deploys (the 0.20.0 and 0.21.0 deploys failed on re-runs).
- CI and release time: the Python tests run on every core with `pytest-xdist` (new test dependency); the wall-clock
  guards, now marked `wallclock`, run serially afterwards. A change to documentation only runs the documentation site
  and the Python 3.12 / NumPy 2.x test leg; the sanitizers and the macOS and Windows wheel jobs run when the C++ core,
  the build or the wheel contents change (`tools/ci_changes.py`). CI drops the `test` legs Python 3.10 with NumPy 2.x
  and Python 3.12 with NumPy 1.26, the Debug ASan job, the second full suite of the model-runtime job and the second
  4-thread golden run, and no longer runs on release tags. Locally with 4 workers the suite took 6 min 49 s instead of
  21 to 24 min. In CI a full run went from 21 jobs, about 234 runner minutes and 26.5 min to 19 jobs, about 124 runner
  minutes and 14 min.
- Every GitHub Action in the workflows is pinned by commit SHA, with its release in a comment
  (`actions/checkout@<sha>  # v7.0.1`); Dependabot's monthly `github-actions` update moves both.
- CI tests every Python version the wheels are published for: new Linux `test` legs for Python 3.11, 3.13 and 3.14
  with NumPy 2.x, golden tests included (every reference library has wheels for them).
- API reference: methods that a class inherits from a standard-library base are no longer listed (`BatchMeta.count`
  and `BatchMeta.index` came from `collections.abc.Sequence`); their docstrings differ between Python versions, so the
  committed pages failed `tools/gen_api.py --check` on Python 3.13 and 3.14.
- `import fastpipo` no longer imports the adapters `fastpipo.sahi`, `fastpipo.supervision` and
  `fastpipo.ensemble_boxes`: each loads on first access (`fpp.sahi`, `from fastpipo import supervision` and
  `import fastpipo.ensemble_boxes` work as before), and `importlib.metadata` loads only when the supervision adapter
  reads the installed version. FastPiPo's own import time, after NumPy, fell from 43.9 to 21.4 ms (median of 25 fresh
  processes, Linux, Python 3.12, NumPy 2.5.5); the total with NumPy, about 0.24 s there, is dominated by NumPy. The
  0.21.0 wheel took 0.64 s on a Windows machine, NumPy alone 0.34 s.
- Documentation: the tiling guide's NMM example showed the default (`recheck_match=False`, SAHI 0.14.2) as if it were
  an option; `recheck_match=True` gives SAHI 0.14.1. The Ultralytics tiling guide and the docstrings of `decode_yolo`,
  `decode_detr_topk`, `tile_grid`, `merge_tiles` and `merge_tile_maps` name both tested releases (Ultralytics 8.4.231
  and 8.4.222, transformers 5.27.0 and 5.26.0), and the guide shows the 8.4.231 default `max_det=1000`. The C++ guide
  has a working example for 0.22, the fusion guide an introduction and the native functions, the guides index a
  notebook column; on the site the examples follow the order of the guides and the design pages are grouped.
- Documentation: the README and the guides are shorter and share one layout (an introduction, the code, options
  and differences from the reference as lists, then "See also"); history and measurements that the semantics and
  benchmark pages hold are linked instead of repeated. The fusion guide no longer says that the rotated, quadrangle,
  NMW, experimental WBF and NMS drop-ins match ensemble-boxes only with distinct scores: since 0.6 they follow its own
  tie order.

### Notes

- The newest reference releases pass the golden tests: the scheduled `upstream` run of 21 Dec 2026 installed SAHI
  0.15.0, supervision 0.34.1, Ultralytics 8.4.251, transformers 5.27.1 and torch 2.16.0 (all newer than the pins) and
  passed 7,328 tests, none failed. The pins and the semantics stay those of 0.21.0 (SAHI 0.14.2, supervision 0.33.1).

## 0.21.0 - 2026-12-14

The C++ kernels can run on FastPiPo's own thread pool, with the same bits at every thread count (equal to 0.20.0).
Threads are opt-in: the default is 1 thread, so 0.21.0 runs as 0.20.0 until `fpp.set_num_threads` or
`FASTPIPO_NUM_THREADS` asks for more. Numbers: `benchmarks/results/v0.21/` (13 Dec 2026), every FastPiPo row at 1 and
at 8 threads; `docs/benchmarks.md` renders it with the v0.20 and v0.19 runs.

### Added

- `fpp.set_num_threads(n)` and `fpp.get_num_threads()` (default 1). `FASTPIPO_NUM_THREADS` sets the count for the
  process (an invalid value raises `ValueError` naming the variable when FastPiPo is imported). A call that finds the
  pool busy, a nested call and a small input run on the calling thread. Guide: `docs/guide/threads.md`.
- C++: `detail::parallel_for`, `parallel_chunks`, `planned_threads`, `set_num_threads`, `get_num_threads`,
  `reset_num_threads`, `set_default_provider`, `available_physical_cores` (`fastpipo/detail/parallel.hpp`),
  `tv_nms_many`, `box_iou_matrix` (`fastpipo/algorithms/pairwise.hpp`), `UniformGrid::for_each_candidate_shared`. The
  CMake package now depends on `Threads::Threads` (`find_dependency(Threads)`).
- Tests: every public function at 1, 2, 7 and 64 threads and the default (`tests/python/test_thread_equality.py`); the
  goldens run again at `FASTPIPO_NUM_THREADS=4` in CI; a ThreadSanitizer job runs the C++ tests.
- Benchmarks: every FastPiPo variant is timed at 1 thread (the rows earlier runs have) and at a second count (the count
  in force when it is above 1, otherwise the physical cores available at most 8); the page labels each row.

### Changed

- Speed, 8 threads against 1 on the measuring machine (each benchmark's two thread counts run back to back after the
  same calls): mask crop windows at 1080×1920 1.47–1.84×, the mask `with_nmm` postprocess of
  `InferenceSlicer` 1.59×, `gaussian_reflect` 2.07–2.6×, transformers-rule `decode_vitpose` 1.59–2.07× from 8 boxes,
  ensemble-boxes NMS at 20,000 boxes 1.61–1.64×, soft-NMS 1.16–1.57×, NMW 1.13–1.43×. End to end (SAHI, supervision,
  TTA, Ultralytics, DOTA, THUMOS14 pipelines) 0.90–1.07× (the 0.90× of one DOTA image's quadrangle TTA is noise: 276
  boxes never reach the pool). Slower: a section of 5 to 20 ms that follows more than 200 ms of single-threaded work
  runs on clocked-down cores and measured 0.84–0.93× (merging and supervision-rule WBF of 20,000 boxes; merging reached
  2× in calls back to back) and 0.63–0.69× (20 crop windows at 2160×3840); for this reason the default is 1 thread.
  Below the size thresholds (merging, fusion and soft-NMS under 12,000 boxes) nothing changes (0.93–1.07×).
- `soft_select` (C++) rejects a pair that joins boxes of two classes (`std::invalid_argument`); the pair searches never
  produce one.

## 0.20.0 - 2026-12-14

Speed where FastPiPo was about as fast as the library it replaces, and in its own share of the end-to-end pipelines, with
every result bit for bit as before; and project instructions any coding agent reads. No API changes. Numbers: the rerun
`benchmarks/results/v0.20/` (11 Dec 2026, the benchmarks this version changed; `docs/benchmarks.md` renders it with the
v0.19 run).

### Changed

- `fpp.decode_simcc` reads each SimCC row once: the first maximum and the NaN/inf check in one AVX2 pass (a portable loop
  elsewhere, tested against it). 2.0× to 2.6× faster than rtmlib from 8 boxes (was 0.91× to 1.11×); 1.07× for one box.
  A non-finite value is now reported after the dtype, shape and meta checks of both inputs.
- `fpp.decode_vitpose` refines all boxes in one pass and reads only the seven pixels per joint the DARK step needs. With
  rtmlib's rule 2.1× to 2.3× faster than rtmlib from 8 boxes (was 0.93× to 1.12×), 1.2× for one box (OpenCV's blur,
  which rtmlib calls too, is most of the time); transformers' rule 2.5× to 4.4×.
- `weighted_boxes_fusion_rotated` and `_quadrangle` (`fastpipo.ensemble_boxes`) compute the fused corners in batches,
  only when a later box could match the cluster, and decide clear alignments and vertex orders in C++ (NumPy decides the
  near ties). Fusion alone on the densest DOTA TTA lists: 51 → 22 ms (rotated), 55 → 15 ms (quadrangle); 15× to 64× and
  71× to 208× faster than ensemble-boxes at 1,000 to 10,000 boxes (was 9.3× to 36× and 20× to 63×).
- `fastpipo.supervision.with_nmm` and `CropMasks.to_dense` on dense masks write only the crop rows into a zeroed buffer:
  the merge on 100 slicer masks of 2160 × 1620 takes 62 ms instead of 199 ms (supervision 594 ms).
- `fpp.sahi.nms`, `greedy_nmm` and `nmm` on float SAHI arrays make one core call that reads the columns and applies the
  input rules; `nms`, `greedy_nmm` and `nmm` check NaN/inf in C++ and get their groups keeper-first from the core;
  `tile_grid` skips re-validating its own result. Class-agnostic NMS on the 210-box real set: 0.38 → 0.18 ms (SAHI numba
  0.25 ms).
- The SAHI drop-in classes read predictions into one flat list and build merged predictions field by field (checked
  once against the installed SAHI's constructor). Their time above the array path is 60% to 74% of v0.19's (3.9 ms of
  a 5.1 ms call on the 2×2 mosaic); the rest is reading every input `ObjectPrediction` and building the merged ones.
- Project instructions for coding agents: one `AGENTS.md` (Claude Code reads it through `CLAUDE.md`; Codex, Cursor,
  Copilot, Gemini and Kiro read it directly), specs in `specs/`, the per-file map in `docs/architecture.md`
  ("Source layout"); `.kiro/` is removed. Neither the wheel nor the sdist ships them.

### Added

- Benchmark `overhead.call.synthetic`: the fixed cost of one call at N = 10 for every public function that takes boxes,
  maps or images.
- C++: `row_argmax_finite`, `all_finite` for doubles, `EbOrientedFusion::step_deferred` with `pending_rows` and
  `finish_geometry`, `eb_order_quadrangle`, and `crops_to_dense(..., out_is_zero)`.

## 0.19.0 - 2026-12-14

Documentation and one full measurement. No library API changes.

### Added

- API reference generated from the docstrings: `tools/gen_api.py` writes `docs/api/*.md` (one page per topic, every
  public name of `fastpipo`, `fastpipo.sahi`, `fastpipo.supervision` and `fastpipo.ensemble_boxes`); `--check` runs in CI.
- A documentation site (mkdocs-material, `mkdocs.yml`, `requirements-docs.txt`) rendered from the repository's own
  Markdown; CI builds it with `--strict`, the release workflow publishes it to GitHub Pages from the newest version tag.
- Guides by task in `docs/guide/` (tiled detection, oriented boxes, fusion, preprocessing, decoding, masks, keypoints,
  top-down pose, Ultralytics tiling, C++, input rules), moved from the README.
- Nine example notebooks by task in `docs/examples/`, committed with their outputs. Each runs on a laptop CPU with small
  public models and freely licensed photos (CC BY 2.0 or CC0, credited in the notebook) and checks its result against
  the reference library. The `notebooks` workflow runs them weekly and on changes; `tools/run_notebooks.py` runs them
  locally.
- Benchmark harness: every benchmark records the load average and the use of its GPU by other processes at its start and
  end; the page marks busy benchmarks; `run --update` reruns benchmarks into an existing run directory.

### Changed

- The README is a front page: install, a table of tasks with their guide and notebook, performance and correctness.
- `Preprocessor.__call__` has a docstring (the API page showed `object.__call__`'s).
- Every current speed number (README, `docs/`, the product description) comes from one full run of the benchmark suite on
  the final reference versions, committed as `benchmarks/results/v0.19/` and rendered as `docs/benchmarks.md` (one shared
  GPU server). Headlines: the array path of tiled detection is 1.72× (densest VisDrone image) and
  1.53× (2×2 mosaic) faster end to end than SAHI 0.14.2 with numba on a GPU (1.12× to 1.43× on the other images, 1.17× to
  1.22× at imgsz 1280 batch 1); the SAHI drop-in 1.06× to 1.35×; `InferenceSlicer(NONE)` + `fastpipo.supervision` 1.45× to
  6× on dense images. Numbers that moved: supervision 0.33's WBF (13× to 57×, was 34× to 86×), the slicer with WBF (1.7×
  to 2.9×, was 2.7× to 5.3×) and the Ultralytics merge on arrays (2.4× to 3.9×, was 30× to 65×: Ultralytics 8.4.231's own
  merge is faster). `benchmarks/README.md` lists every claim with its old and new number.

### Fixed

- `ultralytics.postprocess.synthetic` compared `merge_tiles` at its default `max_det` (1000 since 0.18) with the
  reference at 300; it passes 300 to both now.
- The benchmark page links `DATA.md` relative to where it is written.

## 0.18.0 - 2026-12-14

The golden references move to the newest releases: SAHI 0.14.2, supervision 0.33.1, torch 2.15.0, torchvision 0.29.2,
Ultralytics 8.4.231 and transformers 5.27.0. Where a release changed behavior, FastPiPo supports both rules: the native
API defaults to the newest, the older one is an explicit option, and the SAHI and supervision drop-ins follow the installed
version (`docs/semantics.md`, "Reference versions"). A run of the 0.17.0 suite against the new releases failed 464 tests,
and every failure was such a change.

### Added

- `soft_nms(semantics="supervision_0_32")` and `merge_tiles(method="soft_nms", semantics="supervision_0_32")`: the soft-NMS
  rule of supervision 0.32.3 (boxes, oriented boxes and masks).
- `fastpipo.supervision.with_nms`, `with_nmm` and `with_soft_nms` take `overlap_on=` (`"box"` or `"mask"`), and
  `with_soft_nms` takes `overlap_metric=`, as supervision 0.33 does; on supervision 0.32.3 they raise supervision's own
  `TypeError`.
- CI job `golden-legacy` (`requirements-legacy.txt`): the golden and reference tests on SAHI 0.14.1, supervision 0.32.3,
  torch 2.11.0, Ultralytics 8.4.222 and transformers 5.26.0. `tests/python/golden/versions.py` tells a golden which rule
  the installed reference has.

### Changed

- **`recheck_match` defaults to `False`** in `fpp.nmm`, `fpp.sahi.nmm` and `merge_tiles(method="nmm")` (SAHI 0.14.2,
  PR #1524: every listed member merges). Pass `recheck_match=True` for SAHI 0.14.1.
- **Soft-NMS follows supervision 0.33** by default: the highest current score is selected again after every decay
  (`fpp.soft_nms`, `merge_tiles(method="soft_nms")`, `fastpipo.supervision` on supervision 0.33). Pass
  `semantics="supervision_0_32"` for the single pass of 0.32.3.
- **`max_det` defaults to 1000** in `decode_yolo`, `decode_end2end` and `merge_tiles(semantics="ultralytics")` (Ultralytics
  8.4.231). Pass `max_det=300` for 8.4.222. The test shim accepts both Ultralytics versions.
- **Mask IoU counts the union exactly** (`a + (b - inter)`, supervision 0.33): `fpp.mask_iou` and the mask NMS, NMM and
  soft-NMS. Supervision 0.32.3 rounded `a + b` in float32 above `2**24` pixels, so a mask IoU differs from 0.32.3 by up to
  1 float32 ulp on masks of about 8 million pixels or more. No option.
- **The bilinear source index follows torch 2.15** (`scale * (j + 0.5) - 0.5` with two roundings, not fused): the mask,
  window and prototype decoders differ from torch 2.12 to 2.14 by a few ulp in about 5% of the pixels, and equal 2.15 bit
  for bit. No option.
- Requirements: `requirements-test.txt` (SAHI 0.14.2, supervision 0.33.1), `requirements-ml.txt` (torch 2.15.0,
  torchvision 0.29.2, Ultralytics 8.4.231, transformers 5.27.0), `requirements-bench.txt` and
  `benchmarks/requirements-quick.txt` (SAHI, supervision, Ultralytics, transformers; torch stays 2.11.0 for the benchmark
  machine's driver). The benchmarks import supervision 0.33's module layout.

- The C++ option `MergeOptions::recheck_members` keeps its default `true` (SAHI 0.14.1): the C++ API has no stated
  reference version, and CMake-package users who want the 0.14.2 rule set it to `false`. The Python API follows the table above.
- With tied scores the supervision 0.33 soft-NMS of `fpp.soft_nms` and `fastpipo.supervision` can differ from
  supervision, whose `argsort` is unstable (35% of random inputs with quantized scores differed in a 3,000-input trial;
  distinct scores match bit for bit). The tie rule is FastPiPo's (`docs/semantics.md`).

### Fixed

- `fastpipo.supervision` imports no deprecated supervision name and emits no `SupervisionWarnings` of its own: the
  array functions use the private kernels of 0.33 when they hand a call to supervision, and `to_compact_mask` writes the
  run-length encoding itself (`_mask_to_rle_counts` was removed in 0.33).
- The golden tests and the benchmarks call no supervision name that 0.33 deprecates (top-level `OverlapMetric`, `CompactMask`,
  `InferenceSlicer`, `crop_image`, the IoU matrices, and the private kernels through `tests/python/golden/sv_refs.py` and
  `benchmarks/harness/references.py`), so they keep working when supervision 0.36 removes the old modules.
- A `recheck_match=False` error no longer hides the "supervision has no transitive NMM" error.

## 0.17.0 - 2026-12-14

The benchmark suite, rebuilt by feature so that other people can run, check and extend it. The library does not change: no
bit, no API and no dependency (`numpy>=1.26`) changed.

### Added

- **One command line:** `python benchmarks/run.py` with `list`, `fetch`, `run` (`--suite quick|full`, benchmark names or
  globs, `--smoke`, `--device`, `--param KEY=VALUE`), `page` and `data`. A benchmark is one `@benchmark` function in the file
  of its feature under `benchmarks/suites/` (merge, tiling, obb, fusion, fusion_oriented, fusion_nd, preprocess, masks,
  keypoints, top_down, ultralytics); 40 benchmarks, each with its level (kernel, postprocess, end to end), what it needs and
  the notes that state where its number stops holding. FastPiPo is compared with the reference before it is timed where the benchmark can compare
  (a case that cannot says `unchecked`; the golden tests are its gate); a mismatch exits non-zero. The timing protocol (interleaved variants, median and p95, garbage collector off in the timed call,
  warmed-up SAHI numba baseline) is the one of the original scripts.
- **A catalogue of every input:** `benchmarks/DATA.md` (generated) lists each dataset, model, checkpoint and clone with
  source, version, license, citation and sha256; academic-use and AGPL-3.0 terms are stated. `run.py fetch` shows them,
  downloads only after the user accepts, verifies the checksum, leaves no partial file and unpacks safely. Inputs built from
  others (captured raw detections, mosaics, the LUNA16 fold-0 scans) are built on demand and keyed by their sources, library
  versions, device and the code of their builder; a finished build is never replaced by a concurrent one, and a killed
  build's leftovers are cleaned after a day. Inputs live in `FASTPIPO_BENCH_DATA` (default `~/.cache/fastpipo-bench`), never in the repository.
- **A CPU `quick` suite** (`benchmarks/requirements-quick.txt`, no torch) and a CI step that smoke-runs it and checks that
  `benchmarks/DATA.md` and `benchmarks/results/README.md` are up to date.
- `run.py page` renders run directories to Markdown: machine, versions, inputs, the equality check, median and p95 per variant
  and the ratio against the reference; a smoke run shows no ratios.

### Changed

- The old scripts (`benchmarks/python/`), their summarizers and `benchmarks/results/<version>/` are removed; they are in git at
  `4feadc5`. No timed results are committed in this version. The numbers in the README and the steering files were measured
  with the old scripts and are measured again on the final reference versions in v0.19 (`benchmarks/README.md` lists each
  claim and the benchmark that reproduces it).
- Roadmap: v0.18 newer reference versions, v0.19 documentation with the full measurement; 0.3.0 and later are released after
  v0.19.
- `tests/python/golden/ultralytics_shim.py` and `ultralytics_tiles_reference.py` moved to `benchmarks/harness/`, the
  synthetic box sets to `benchmarks/harness/synthetic.py` and the SAHI and supervision reference helpers to
  `benchmarks/harness/references.py`; the tests import them from there and nothing under `benchmarks/` imports `tests/`. The
  rtmlib loader is `benchmarks/harness/rtmlib_reference.py` (the golden helper turns an unavailable wheel into a skip) and can
  read the wheel from the benchmark cache (`run.py fetch rtmlib-wheel`).
- The reference probes of v0.4, v0.5 and v0.6 (`v0_*_step0.py`) are tests in `tests/python/reference/`; the one-off probes and
  the spike scripts are deleted. `check_dist.py` and `bench_simd.py` moved to `tools/`.
- `requirements-bench.txt` pins torch 2.11.0 and torchvision 0.26.0 (plain versions; 2.13.0 does not run on the measuring
  machine's driver).

## 0.16.0 - 2026-12-14

Ultralytics-compatible tiling (Ultralytics 8.4.222, reimplemented from its behavior; no AGPL code). No golden or bit-exact value changed: every new parameter is keyword-only and `merge_tiles(method=None)` resolves to today's `"greedy_nmm"` for SAHI and supervision.

### Added

- **Layout:** `fpp.tile_grid(semantics="ultralytics")` equals `ultralytics.data.utils.tile_windows` (one `overlap_ratio`, default 0.2, Python's half-to-even `round`).
- **Merge:** `fpp.merge_tiles(semantics="ultralytics")` (also the default for a `Tiles` from that layout) reproduces the tile merge of `ultralytics.utils.ops.merge_tiles`: xyxy boxes (bit-exact), xywhr boxes (probiou; NumPy's `cos`, `sin` and `exp` make pairs within 1e-5 of the threshold ambiguous), keypoints and masks (`CropMasks` moved and clipped), with `threshold` (default 0.7) and `max_det` (default 300). `method=None` is the new default.
- **Maps:** `fpp.merge_tile_maps(maps, tiles, mode="center" | "blend")` for semantic class maps and depth maps, bit-exact.
- C++: `include/fastpipo/algorithms/tile_fragments.hpp` (`tile_fragments`, `lone_fragments`, float32 and exact).
- `benchmarks/python/probe_ultralytics_tiles.py`, `bench_ultralytics_tiles.py`, `summarize_v0_16.py` and `benchmarks/results/v0.16/`.

### Notes

- `fpp.merge_tiles` decides on the CPU. torchvision's CUDA NMS decides a few pairs within float32 rounding of the threshold differently from its CPU kernel (165 of 6,000 constructed near-threshold pairs).
- **No `model.predict` adapter is shipped.** One existed during development (`register()` replacing `ultralytics.utils.ops.merge_tiles`); the mosaic benchmarks showed no end-to-end gain (0.97x to 1.02x, the merge is 0.1 to 1.3 % of a predict call), so it was removed before release and lives on as a test shim that proves equality through `predict`, `val` and the tracking `_loose` pass.
- `Tiles.semantics` and `tile_grid(semantics=)` accept `"ultralytics"`; the merge functions `fpp.nms` and `fpp.greedy_nmm` do not (it is a tiling rule).

## 0.15.0 - 2026-12-14

Top-down pose and RTMO. No golden or bit-exact value changed: every new parameter is keyword-only and its default keeps today's result.

### Added

- **Top-down crops:** `fpp.TopDownMeta.from_boxes` (centers, scales and affine matrices per person box) and `fpp.top_down_crop` (one
  crop per box, `cv2.warpAffine` imported lazily; cv2 is not a dependency), with `rule="rtmlib"` (bit-exact with rtmlib 0.0.16 for
  the same OpenCV build) or `rule="transformers"` (geometry bit-exact with `VitPoseImageProcessor` 5.26; the crop within 1 level per
  pixel of scipy's). `TopDownMeta.points_to_original`, `to_dict`, `from_dict`.
- **Model input:** `Normalize(arithmetic="float64")` (rtmlib's float64 constants, rounded once to float32; uint8 input) and
  `Normalize.transformers(image_mean, image_std)` (the fused rescale and normalize constants), both bit-exact with their reference.
- **Decoders:** `fpp.decode_simcc` (RTMPose, RTMW, DWPose; bit-exact with rtmlib 0.0.16), `fpp.decode_vitpose` (`rule` from the meta:
  transformers 5.26 with scipy's Gaussian, or rtmlib with `cv2.GaussianBlur`; bit-exact with each), `fpp.decode_rtmo` (rtmlib's
  `RTMO.postprocess`), and `fpp.PoseResult`. `Letterbox(rounding="floor")` reproduces rtmlib's `int()` resized size.
- C++: `row_argmax`, `gaussian_reflect` (`include/fastpipo/decode/pose.hpp`; bit-exact with scipy 1.18.1) and `rtmlib_nms`
  (`include/fastpipo/algorithms/rtmlib_nms.hpp`).
- Tests load rtmlib 0.0.16 from the pinned wheel (`requirements-rtmlib.txt`, `FASTPIPO_RTMLIB_WHEEL`); CI downloads it with a hash and requires
  it. `scipy==1.18.1` joins `requirements-ml.txt`. `benchmarks/python/probe_top_down.py`, `bench_top_down.py` and `benchmarks/results/v0.15/`.

### Notes

- `row_argmax` and `gaussian_reflect` have an AVX2 clone chosen at run time (comparisons and non-fused float64 arithmetic: the bits equal the baseline build's); the Gaussian kernel is 4 times faster than scipy's. `pack` throws `std::invalid_argument` for `f64_arith` with input or output types it does not cover.
- Joints at location -1 (score <= 0) are decoded per box: transformers called with several boxes lets them read the previous box's maps, which
  `decode_vitpose` never does. `decode_rtmo` returns no rows where rtmlib returns one all-zero row, and visits tied scores in descending row order where rtmlib's unstable `argsort` is machine-dependent. `decode_simcc` is on par with rtmlib's per-box loop.
- The transformers-rule goldens (crop bound, `decode_vitpose`) run only where scipy and transformers are installed (the `golden-ml` job, NumPy 2.x).
- Flip test-time augmentation and 3D SimCC are not implemented (on request); rotation, `target_sizes` and a supervision adapter are not planned.

## 0.14.0 - 2026-12-14

Keypoints and pose post-processing. No golden or bit-exact value changed: every new parameter is keyword-only and its default keeps
today's result.

### Added

- **`fpp.oks_nms` and `fpp.soft_oks_nms`:** OKS NMS and soft OKS NMS equal to mmpose 1.3.2 `oks_nms` / `soft_oks_nms` (`keypoints`
  `(N, K, 2 or 3)`, `areas`, `sigmas`, `visibility_threshold`; defaults 0.9 and `max_det=20`). Keypoints, scores and areas keep float32
  or float64 as given, the OKS threshold compares as float32, and tied scores are processed in descending index order.
- **`keypoints=` on `fpp.nms`, `fpp.greedy_nmm` and `fpp.soft_nms`:** `result.keypoints` holds the keypoints of the result rows (a
  greedy NMM group keeps its keeper's, never merged). `merge_tiles(keypoints=)` shifts them by the tile offset for every method but
  `"wbf"` (which raises), and `merge_tiles(metric="oks")` decides `"nms"` and `"soft_nms"` by OKS with the box area as the scale
  (`sigmas=`, `visibility_threshold=`). `MergeResult.keypoints`, `SoftNmsResult.keypoints`.
- **Pose decoding:** `fpp.decode_yolo(keypoint_shape=(K, D))` and `fpp.decode_end2end(keypoint_shape=)` return `DetectionResult.keypoints`
  mapped with `meta=` like `ops.scale_coords` (bit-exact, clipped to the image); `fpp.decode_keypoint_rcnn` decodes Keypoint R-CNN heatmaps
  (`DetectionResult.keypoints` and `keypoint_scores`, `original_sizes=` or `meta=`), bit-exact with torchvision 0.26.0 on the torch build the
  goldens ran on. `ImageMeta` and `BatchMeta` get `points_to_original(clip=)` and `points_to_input` for any `(..., D >= 2)` points.
- **supervision:** `fastpipo.supervision.key_points_with_nms` (bit-exact with `KeyPoints.with_nms`) and `key_points_with_oks_nms`.
- C++: `oks`, `oks_nms`, `soft_oks_nms` (`include/fastpipo/algorithms/oks_nms.hpp`) and `heatmap_argmax` (`include/fastpipo/decode/heatmaps.hpp`).
- Tests load mmpose 1.3.2's `nms.py` from the pinned wheel (`requirements-mmpose.txt`, `FASTPIPO_MMPOSE_WHEEL`); CI downloads it with a hash and
  requires it. `benchmarks/python/probe_keypoints.py`, `bench_keypoints.py` and `benchmarks/results/v0.14/`.

### Notes

- The OKS is mmpose's, not COCOeval's. With tied scores mmpose's own order depends on the NumPy build; FastPiPo's is fixed.
- Soft OKS kept scores agreed with mmpose within 6.25 float32 ulp in the goldens (bound 8): NumPy's float32 `exp` is SIMD and differs from libm by up to 2 ulp per rescore, and the errors add along the rescoring chain. `fpp.soft_oks_nms` returns the `SoftNmsResult` layout of `soft_nms` (`keep` and `scores` in input order) plus `order`, the kept rows in the order mmpose returns them.
- The Keypoint R-CNN kernel reproduces the fused multiply-adds of torch 2.11's x86-64 CPU bicubic; another torch build may round differently
  (the golden `test_bicubic_kernel_is_bit_exact_here` isolates that).
- A person cut by a tile border can survive twice under OKS (partial skeleton); the seam measurement in `benchmarks/results/v0.14/README.md`
  counts it on synthetic skeletons.
- Top-down pose (affine crop, SimCC, ViTPose) is v0.15; the roadmap after it is renumbered (decision log, 8 Dec 2026).

## 0.13.0 - 2026-12-14

Decoders for raw detector outputs and torchvision's NMS rule. No golden or bit-exact value changed: every new parameter is
keyword-only and its default keeps today's result.

### Added

- **Decoders returning `list[fpp.DetectionResult]`** (`boxes`, `scores`, `class_ids`, `index`, `extra`), one per image, equal to the
  reference post-processing on the same raw arrays and independent of torch, transformers and Ultralytics at run time:
  `fpp.decode_yolo` (Ultralytics 8.4.222 `non_max_suppression`, also `-seg` and `-pose` extra channels and `rotated=True` for YOLO-OBB
  with probiou), `fpp.decode_end2end` (YOLO26, YOLOv10), `fpp.decode_detr` and `fpp.decode_detr_topk` (transformers 5.26.0:
  DETR, RT-DETR, D-FINE, Deformable and Conditional DETR), `fpp.decode_faster_rcnn`, `fpp.decode_retinanet`, `fpp.decode_fcos`
  and `fpp.decode_ssd` (torchvision 0.26.0 `postprocess_detections`). `meta=` maps boxes to the original image; the torchvision
  decoders also take `original_sizes=` (`resize_boxes`).
- **`fpp.grid_anchors` and `fpp.ssd_default_boxes`:** torchvision's `AnchorGenerator` and `DefaultBoxGenerator`, bit for bit, for exports
  that contain no anchors.
- **`fpp.nms(semantics="torchvision", max_det=)`:** `torchvision.ops.nms` / `batched_nms` (IoU strictly above the threshold, stable
  score order, torchvision's CPU rule for `batched_nms`: class offsets up to 1,000 boxes, one NMS per class above), in
  torchvision's row order with `groups`. Exact with distinct scores; above 1,000 boxes with tied scores the keep set is equal and
  the order of tied rows is not (torchvision re-sorts the keepers with an unstable sort). `max_det` keeps the first rows of any
  semantics. HBB and IoU only.
- C++: `tv_nms` (`include/fastpipo/algorithms/tv_nms.hpp`), `scan_channel_major`, `scan_topk` and `all_finite` (the NaN/inf check of every raw input, `include/fastpipo/decode/scores.hpp`).
- `benchmarks/python/probe_decode.py` (tie orders and activation ulp distances of the references), `bench_decode.py` and
  `benchmarks/results/v0.13/`.

### Notes

- Scores that pass through an activation agree with torch within 4 ulp (sigmoid) or 8 ulp (softmax), not bit for bit: torch's
  vectorized `exp` depends on the CPU. Selection-only results, anchors, DETR and FCOS boxes are bit-exact; the `BoxCoder` boxes agree
  within 2 ulp of their largest coordinate. torch's `topk`, `argsort` and the sort inside `batched_nms` (above 1,000 boxes) order
  tied scores in an undefined way; FastPiPo uses ascending index. With heavily tied scores (INT8 or fp16 heads) the decoders return
  the same number of rows and the same score sequence as the reference but can pick other tied rows (78% to 100% of the rows
  identical in the goldens with logits rounded to 1/4 and 1/16); the cut after NMS (`max_det`) is affected when more than 1,000
  boxes reach `batched_nms`. `docs/semantics.md` ("v0.13 decoding rules") has every rule and the probes behind it. The rotated NMS of `decode_yolo(rotated=True)` compares every candidate with every higher-scored one, as the reference does, so its worst case is quadratic in the candidates (it stops at the first `max_det` survivors).
- Keypoints and OKS NMS moved to v0.14; the roadmap after it is renumbered (decision log, 7 and 8 Dec 2026).

## 0.12.0 - 2026-12-14

Nearest-neighbour mask resizing, cheaper crop output, an `outside=` fill for `ResizeCrop` metadata and public pairwise
IoU/IoS. No golden or bit-exact value changed: every new parameter is keyword-only and its default keeps today's result.

### Added

- **`mode=` for `resize_masks` and `semantic_masks`:** `"bilinear"` (default, unchanged), `"nearest"` (torch
  `interpolate(mode="nearest")`) and `"nearest_cv2"` (`cv2.resize` with `INTER_NEAREST`). The two nearest rules pick a
  different source pixel for 7.26% of size pairs (26,135 of 360,000 for source 1-300 and target 1-1,200 px; probe `benchmarks/python/probe_nearest.py`), so both exist. Both equal their
  references exactly with no ambiguous pixels (goldens against cv2 and torch), and a Mask2Former instance chain (two
  `resize_masks` calls) is checked against transformers.
- **`outside=` for `resize_masks`, `masks_from_prototypes` and `semantic_masks`:** accepts a `ResizeCrop` meta and fills the
  part of the image the crop cut off with a bool (a class label for multi-class `semantic_masks`). `None` still raises.
  The rule is FastPiPo's own (`docs/semantics.md`).
- **`fpp.box_iou(a, b)`:** the full `(N, M)` IoU or IoS matrix of HBB `(N, 4)` or OBB `(N, 4, 2)` boxes, bit for bit with
  supervision 0.32.3 (`box_iou_batch`: float32; `oriented_box_iou_batch`: float64, including the symmetric result for the same
  array object). **`fpp.mask_iou(a, b)`:** the same for dense bool masks and `CropMasks` (`mask_iou_batch`, float64).

### Changed

- `resize_masks(output="crop")` decodes one conservative window per mask and returns exactly the crops of the dense
  result. On small masks (1.6% of the pixels set) it is 25 to 46 times faster than dense decoding plus `CropMasks.from_dense`
  (`benchmarks/results/v0.12/README.md`). The window margin accounts for the rounding of the bilinear kernel.
- The `ResizeCrop` error message of the mask decoders names `outside=`.

### Internal

- Nearest sampling is a degenerate bilinear axis, so the decoders, the AVX2 loop and the window search serve all three modes.
  `DecodeGeometry` gained a mode and a placement inside a larger canvas.

## 0.11.0 - 2026-12-14

macOS arm64 and Windows x86_64 become tested platforms, MSVC gets the AVX2 loops, and the C++ core can be installed
as a CMake package. No golden or bit-exact value changed and the public Python API is the same.

### Added

- **macOS arm64 and Windows x86_64 in CI.** `ci.yml` builds and runs the full `tests/python` suite (goldens against SAHI
  0.14.1, supervision 0.32.3 and ensemble-boxes 1.0.11 included) and the C++ tests on `windows-2025` (Python 3.12 with
  NumPy 2.x, Python 3.10 with NumPy 1.26) and `macos-15` (Python 3.12). Each platform also builds a cp312 abi3 wheel on
  every push and checks it with `abi3audit`, `twine check` and `check_dist.py`. The model-runtime goldens stay on Linux.
- **Wheels for macOS arm64 (11.0 or newer) and Windows x86_64** in the release workflow, with the golden tests run on the
  built wheels (`golden-platform`) before anything is published.
- **AVX2 loops under MSVC.** One CPU check (`include/fastpipo/detail/cpu.hpp`: CPUID leaves 1 and 7 and XGETBV; the OS
  must save YMM state) serves the preprocessing pack loops and the mask resize on GCC, clang and MSVC. MSVC uses
  hand-written intrinsics without `/arch:AVX2` (`src/core/bilinear_avx2.hpp` for the resize); the bits equal the baseline
  loop. `benchmarks/python/bench_simd.py` times both loops: on a GitHub Windows runner (one run, not a final result;
  `benchmarks/results/v0.11/README.md`) the AVX2 loops are 3.7x (mask resize), 2.0x (pack float32 to float16) and 1.6x
  (pack float32 to int8) faster than the baseline loops.
- **CMake package.** `cmake --install` installs `libfastpipo`, the headers and `fastpipo::fastpipo` (`find_package(fastpipo
  0.11 CONFIG)`, same minor version only). The floating-point flag travels with the target. `tests/cmake/consumer/`
  checks this in CI.
- **Lint job.** clang-format, clang-tidy (`.clang-tidy`) and mypy at pinned versions (`requirements-lint.txt`);
  `FASTPIPO_WARNINGS_AS_ERRORS` builds the core with `-Werror` / `/W4 /WX` in CI.

### Fixed

- Every index, group and class id array of the native entry points is int64 on every platform (NumPy 1.26 on Windows has a
  32-bit default integer); a test pins it.
- The test suite no longer imports the Unix-only `resource` module on Windows and reads text files as UTF-8.

### Internal

- The C++ sources are formatted with clang-format (`.git-blame-ignore-revs` lists the commits).
- `check_dist.py` rejects headers, static libraries and `lib/cmake/` in a wheel and checks that `CMakeLists.txt` and
  `pyproject.toml` carry the same version.

## 0.10.0 - 2026-12-14

A consistent API before the freeze: names, result layout, defaults, validation and typing. These are breaking changes
without deprecation aliases (decision log, 6 Dec 2026). No golden or bit-exact value changed for explicit arguments: the
rows, boxes, scores and class ids of every result are the same; only their layout and, in the cases below, order and
dtype differ. The one exception is the default of `metric` (below): a call that leaves `metric` out can merge different
groups than in 0.9.

### Changed

- **`Groups` lists the keeper first.** Row `k` of `groups` starts with `keep[k]`, flagged `merged`; NMS marks the boxes
  it suppressed with `merged == False`. `class_ids` is `None` when the call had no class ids.
- **`fpp.nms` returns a `MergeResult`** (`nms_result` is removed; `.keep` is the index array). `fastpipo.sahi.nms` still
  returns indices.
- **Row order is one rule per result class.** `nms` lists rows in SAHI's `batched_nms` order for both semantics
  (supervision's NMS used input order; `fastpipo.supervision.with_nms` still returns input order). `soft_nms.keep`
  is in ascending input order (the ensemble_boxes rule used the reference's bucket layout). `FusionResult` is sorted
  by score.
- **Results compare by identity** (`eq=False`) and `ClassifyResult` hides its ranking. `GreedyNmmResult` is removed;
  use `MergeResult`.
- **`merge_tiles`**: `tile_counts=` and `tiles=` are keyword-only, `class_ids` is optional, `full_shape` is
  `image_shape`, and a parameter the method does not use raises `TypeError` (`recheck_match` is for `nmm`, `sigma` for
  `soft_nms`, `num_models` for `wbf`, `threshold` for the others). An unknown method lists all five.
- **`tile_grid`**: a pair for `tile_size`, `overlap_ratio` or `overlap_px` needs `order="hw"` or `order="wh"`.
- **Thresholds** of the native API are in `[0, 1]` (`fpp.sahi.*` and the SAHI classes accept any finite value). A wrong
  Python type raises `TypeError` (`threshold="0.5"`, `metric=3`, `top_k=None`); a wrong value raises `ValueError`.
- **Defaults follow the semantics.** `metric=None` is IoS for `greedy_nmm` and `nmm` with SAHI semantics and IoU
  otherwise (it was IoS also with supervision semantics and for `merge_tiles(masks=)`). `soft_nms(semantics=None)` is
  `"supervision"`.
- **supervision-semantics `weighted_boxes_fusion`** converts integer and float16 boxes to float32 first (int boxes
  with float32 scores gave float64; with float64 scores the result is float64 as before).
- `paste_masks(image_shape=)` also takes a NumPy array or an `ImageMeta`. The mask decoders document one batch rule.
- Helpers that leaked into public modules are private (`_sv_decayed`, `_sv_decayed_obb`, `_eb_soft_arrays`,
  `_fuse_rows`); `fastpipo.sahi` and `fastpipo.supervision` have an `__all__`.

### Added

- `py.typed`, annotations on every public function and class, and the stub `_core.pyi` for the extension (generated at
  build time). `check_dist.py` fails when a wheel lacks `py.typed` or the stub.
- The package type-checks with mypy (`[tool.mypy]` in `pyproject.toml`; `tests/python/test_typing.py` runs it when mypy is
  installed). `typing.get_type_hints` resolves for every public function of `fastpipo.supervision` without importing
  supervision. `with_nms` and `with_nmm` accept boolean thresholds as supervision does.
- Docstrings on the result classes (the fields were comments); the note that float32 coordinates above 2**24 lose
  precision.

### Migration from 0.9

| 0.9 | 0.10 |
| --- | --- |
| `keep = fpp.nms(b, s, c)` | `keep = fpp.nms(b, s, c).keep` |
| `fpp.nms_result(...)` | `fpp.nms(...)` |
| `fpp.GreedyNmmResult` | `fpp.MergeResult` |
| `r.groups.indices[r.groups.indptr[k]:r.groups.indptr[k + 1]]` (members without the keeper) | the same slice now starts with `r.keep[k]`; use `[indptr[k] + 1 : indptr[k + 1]]` for the others |
| `r.class_ids` of zeros when none were given | `None`; pass `class_ids` to get an array |
| `fpp.soft_nms(..., method="linear", iou_threshold=0.3)` | `fpp.soft_nms(..., decay="linear", threshold=0.3)` (`semantics="ensemble_boxes"`) |
| `fpp.weighted_boxes_fusion(..., iou_threshold=0.5)`, `fpp.non_maximum_weighted(..., iou_threshold=0.5)` | `threshold=0.5` |
| `fpp.greedy_nmm(corners, s, xyxy=env)` | `fpp.greedy_nmm(corners, s, weight_boxes=env)` |
| `fpp.merge_tiles(b, s, c, counts, offsets, full_shape=(h, w))` | `fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=offsets, image_shape=(h, w))` |
| `fpp.merge_tiles(..., method="nms", sigma=0.5)` | remove `sigma` (`TypeError`) |
| `fpp.tile_grid((h, w), (th, tw), overlap_px=(oh, ow))` | add `order="hw"` (or pass `(tw, th)`, `(ow, oh)` with `order="wh"`) |
| `fpp.nms(b, s, threshold=1.5)` (SAHI semantics) | `fpp.sahi.nms(arr, threshold=1.5)`, or a threshold in `[0, 1]` |
| `fpp.greedy_nmm(b, s, semantics="supervision")` with the old IoS default | pass `metric="ios"` to keep IoS |
| `fpp.merge_tiles(..., semantics="supervision")` or `masks=` with `method="greedy_nmm"` and no `metric` (also a `Tiles` from `tile_grid(..., semantics="supervision")`) | pass `metric="ios"` to keep IoS; the default is now IoU |
| `fpp.soft_nms(...)` with `semantics` left out | unchanged (`"supervision"`); pass `semantics="ensemble_boxes"` for the other rule |
| `fpp.weighted_boxes_fusion(int_boxes, float32_scores, ...)` returned float64 boxes | float32 boxes |
| `r1 == r2` on results | compare the arrays (the comparison raised `ValueError` before) |

## 0.9.0 - 2026-12-14

Hardening before the API freeze: correctness fixes, CI that cannot pass with a reference library missing, and a safer
release workflow. No golden or bit-exact result changed.

### Fixed

- `weighted_boxes_fusion(semantics="ensemble_boxes")` on a class with zero-area or inverted boxes gave a different
  result from 64 boxes on (63 boxes gave 1 cluster, 64 gave 64). The result no longer depends on the number of boxes.
- `_core.decode_threshold` with out-of-range `bounds` and `EbOrientedFusion` with a wrong `result(width)` or a row that is
  already in a cluster crashed or looped forever; they raise `ValueError`. Python integers above `2**31 - 1` passed to the
  C++ kernels raise `ValueError` instead of wrapping.
- The C++ core checks its own preconditions (finite scores and boxes, thresholds in range, permutations and indices), so
  a caller that skips the Python layer gets `ValueError` instead of undefined behavior. A negative threshold with
  supervision semantics used to give different results with and without the grid; it now raises `ValueError`.
- `pack` clamps out-of-range and NaN values to the range of the target integer type on every path (it wrapped on x86,
  saturated on ARM and disagreed between the scalar and AVX2 loops). The SIMD on/off switches are atomic.
- `fpp.nms([], [])`, `np.array([])` and `ImageMeta.to_original([])` mean N = 0 instead of raising "got (0,)".
- The native API (`fpp.*`, `merge_tiles`, `ImageMeta`, `Letterbox`, `Preprocessor`) raises `TypeError` for complex, bool,
  string and object boxes or scores, and for boolean options that are not `bool` (`class_agnostic="no"` counted as True).
  The drop-ins keep their reference library's handling.

### Changed

- CMake 3.26 or newer is required. The build backend is bounded (`scikit-build-core>=1.1,<2`, `nanobind>=3.1,<4`) and the
  build tools are pinned in `requirements-build.txt`.
- The wheel and the sdist carry the license texts of nanobind, robin-map, supervision and ensemble-boxes (`LICENSES/`).
  The license is declared as the SPDX expression `MIT`.
- Documentation: SAHI PR #1524 is released in SAHI 0.14.2; `docs/architecture.md`, the README and the contributor guide
  match the code; the benchmark pages for 0.7 and 0.8 name the commit that holds the measured code.

### CI and release

- Every golden test runs in CI: a job with CPU torch, torchvision, ultralytics and transformers, and
  `FASTPIPO_REQUIRE_REFERENCES` turns a skipped import of a reference library into a failure.
- New CI jobs: ARM C++ tests, ASan/UBSan also on optimized code, a `package` job (build, `twine check`, `abi3audit`,
  licenses). Timeouts, pip caching and cancel-in-progress for branches.
- The release workflow requires a dated CHANGELOG heading, runs the golden tests on the built wheel before publishing,
  pins the publish action to a commit, skips files that already exist on TestPyPI, and marks only the newest version as
  "latest". `CONTRIBUTING.md` describes the release steps.
- New tests: torchvision NMS golden test, mask overlap at `H * W = 2**24`, C++ and Python tests for each fix above.

## 0.8.0 - 2026-12-14

Classification and mask post-processing. Existing behavior is unchanged; `masks=` is a new keyword and a result field that is
`None` without it. The roadmap to 1.0 is in the README.

### Added

- `fpp.classify(logits, activation=..., top_k=5)`: softmax, sigmoid or none, top-k with ties by ascending class index, and
  `above(threshold)` for multi-label output in CSR form (`MultiLabel`). `activation` has no default.
- `fpp.CropMasks`: N masks as per-instance crops (CSR), with `from_dense`, `to_dense`, `crop`, `select`, `area`,
  `tight_boxes`; `fastpipo.supervision.from_compact_mask` / `to_compact_mask` convert to and from `sv.CompactMask`.
- Decoders to the original image: `fpp.semantic_masks` (class labels or one-channel threshold, `chain="two_step"` or
  `"direct"`), `fpp.resize_masks`, `fpp.masks_from_prototypes` (Ultralytics `process_mask_native` rule) and `fpp.paste_masks`
  (torchvision `paste_masks_in_image`), dense or `output="crop"`. They use an own float32 bilinear kernel that follows
  torch's formula, and never build a full-size float intermediate.
- `masks=` on `fpp.nms`, `nms_result`, `greedy_nmm`, `soft_nms` and `merge_tiles` (with `image_shape=`): pixel overlap with
  supervision 0.32.3 semantics, bit for bit, dense or `CropMasks`; `MergeResult.masks` and `SoftNmsResult.masks`.
- `fastpipo.supervision.with_nms`, `with_nmm` and `with_soft_nms` decide masked `Detections` (dense bool or `CompactMask`)
  themselves, including the union crops of `CompactMask`.
- `FastGreedyNMMPostprocess`, `FastNMMPostprocess` and `FastNMSPostprocess` accept predictions with masks: FastPiPo finds the
  groups and SAHI's own `merge_object_prediction_pair` merges them, so the output equals SAHI's.
- Mask NMS evaluates overlaps lazily (only for pairs whose earlier mask is kept) and counts pixels eight bytes at a time; the
  adapter copies dense masks once instead of twice.
- C++: `fastpipo/masks/` (crops, bilinear kernel, decode pipelines, mask overlap and transitive merge) in `src/core/masks.cpp`
  (`-O3`), with Catch2 tests under ASan/UBSan. The resize loop has an AVX2 + FMA build chosen at run time (2.2× over the
  baseline loop, same bits; `_core._masks_set_simd(False)` forces the baseline).

### Differences from the references (documented in `docs/semantics.md`)

- `semantics="sahi"` with `masks=` raises: SAHI merges masks as polygons. Use the drop-in classes.
- `paste_masks` gives an empty mask for a box fully outside the image (torchvision raises).
- `masks_from_prototypes` follows `process_mask_native`; Ultralytics' `predict()` can use `process_mask_local`, which differs
  by a few pixels.
- The bilinear kernel is bit-identical to torch on upscales and the common letterbox shrinks, and within 2 ulp on tiny inputs,
  height-only and strong shrinks.
- `ResizeCrop` metadata is rejected by the mask decoders.

## 0.7.0 - 2026-12-14

Preprocessing for every model family. Existing behavior is unchanged. The roadmap is renumbered: 0.8 is classification and
mask post-processing.

### Added

- `fpp.Preprocessor`: one configured, reusable object that turns an image or a list of images into a model-ready batch
  (resize, pad, channel order, normalize, dtype, layout) and returns a `BatchMeta`. `input_order` (`rgb`, `bgr`, `rgba`,
  `bgra`, `gray`) and `output_order` (`rgb`, `bgr`, `gray`) are required and have no default; gray to 3 channels needs
  `gray_to_3ch=True`; `out=` fills a preallocated array; `to_dict()` / `from_dict()`.
- Resize modes `fpp.Resize`, `Letterbox` (square or not, centered or not, custom pad value, one value per channel),
  `ResizeShorter` (Detectron2 rule, with `max_size`), `ResizeCrop` (torchvision `Resize` + `CenterCrop`) and `NoResize`.
  Letterbox geometry equals Ultralytics `LetterBox` in tests.
- `fpp.Normalize`: presets `none`, `unit`, `signed`, `imagenet`, `imagenet_255`, `caffe`, `clip`, custom divisor, mean and
  std (scalar or per channel), and per-image statistics; `fpp.Quantize` for `int8` and `uint8` output. The formula
  `(x / divisor - mean) / std` in float32 equals torchvision, Ultralytics and Detectron2 bit for bit.
- Output dtypes float32, float16, uint8 and int8; layouts `nchw` and `nhwc`; input `uint8`, `uint16` and `float32` arrays
  with any strides, and PIL images.
- `fpp.ImageMeta` and `fpp.BatchMeta`: `to_original` and `to_input` map HBB `(N, 4)` and OBB `(N, 4, 2)` boxes between the
  model input and the original image (per box with `image_index`, optional `clip` for HBB), with `to_dict()` / `from_dict()`.
- C++: `fastpipo/preprocess/pack.hpp`, a header-only kernel for the fused pass (12 bindings `_core.pack_<in>_<out>`, GIL
  released), with Catch2 tests under ASan/UBSan.
- Speed of the pack kernel (same bits as the formula): uint8 input goes through a 256-entry table per channel; uint16 and float32
  input run vectorized loops with an AVX2 + F16C build chosen at run time on x86-64 (baseline loops elsewhere); pad cells are written
  once. The kernel moved to `src/core/pack.cpp` so that it is compiled with `-O3` (nanobind builds the module with `-Os`).
- `Preprocessor(workers=N)`: the images of a batch are resized and packed on N threads (cv2 and the kernel release the GIL). Default 1.
- Benchmarks in `benchmarks/results/v0.7/` (record only, no speed gate): the kernel is 10× to 23× and the full call 2.6× to 7.9× faster
  than the usual NumPy chain, and 1.3× to 2.1× faster than `cv2.dnn.blobFromImages` on a plain resize (uint8 input).

### Changed

- Validation: constants, `pad_value`, `Quantize.scale` and `eps` must stay finite and non-zero in float32, `zero_point` must fit the
  output dtype, and `ResizeShorter` / `ResizeCrop` raise when a resized side would exceed 32767.

### Notes

- cv2 is an optional dependency, imported only when a mode resizes (`pip install opencv-python` or
  `opencv-python-headless`, not both). The runtime dependency stays `numpy>=1.26`. Tests pin `opencv-python==5.1.0.95`.

## 0.6.0 - 2026-12-14

3D and 1D weighted box fusion (ensemble-boxes 1.0.11), as a drop-in and as a native entry point. Existing behavior is
unchanged, except that `fpp.nms`, `nms_result`, `greedy_nmm`, `nmm`, `soft_nms`, `non_maximum_weighted` and
`merge_tiles` raise `NotImplementedError` (not `ValueError`) on `(N, 2)` and `(N, 2, 3)` input.

### Added

- `fastpipo.ensemble_boxes.weighted_boxes_fusion_3d` (boxes `x1, y1, z1, x2, y2, z2`) and `weighted_boxes_fusion_1d`
  (line segments `x1, x2`), with the signatures, warnings and results of ensemble-boxes 1.0.11, bit for bit whenever
  the weighted scores are distinct (same exceptions as v0.4 and v0.5: `exit()` becomes `ValueError`, NaN raises, equal
  scores follow FastPiPo's tie rule). The forwarders to the installed package are gone: the drop-in module now computes
  every function of ensemble-boxes 1.0.11 except the CuPy one.
- `fpp.weighted_boxes_fusion` on `(N, 2, 3)` boxes (a min corner and a max corner) and `(N, 2)` line segments with the
  ensemble-boxes rule. Input is used as given (no clamp, swap or zero-size skip); the result has float64 boxes of the
  same shape, float64 scores and exact int64 class ids; boxes are grouped by the exact label (the drop-in keeps the
  reference's float32 label of a joined cluster, which stops labels above 2**24 from matching).
- C++: `eb_fuse_1d` and `eb_fuse_3d` (`algorithms/fusion_nd.hpp`): the numba IoU of the 3D reference with its float32
  cluster volume and NaN rule, the 1D `argmax` rule, float32 labels of joined clusters, interval and x-y envelope
  indexes. One C++ call per function.
- Benchmarks against ensemble-boxes (`benchmarks/results/v0.6/`: synthetic lists, MONAI `lung_nodule_ct_detection` on
  LUNA16 fold 0, ActionFormer on THUMOS14) and the reference probe (`benchmarks/results/v0.6_step0/`, also run in CI).

### Changed

- The drop-in functions that sort (`weighted_boxes_fusion`, `_1d`, `_3d`, `_rotated`, `_quadrangle`,
  `weighted_boxes_fusion_experimental`, `non_maximum_weighted`, `nms` and `nms_method(method=3)`) order equal scores
  with the reference's own `argsort` calls (same array layout; for `nms` numba's argsort, used when numba is
  installed, else FastPiPo's rule with a `UserWarning` when scores tie), so they now match ensemble-boxes exactly
  with tied scores (0.5.0 used FastPiPo's tie rule for all of them). Soft-NMS needed no change (its loop selects
  with `argmax`). The native call keeps FastPiPo's tie rule on purpose (its result does not depend on the input
  order); with tied scores it can differ from the drop-in. This is documented in its docstring, the README and
  `docs/semantics.md`.
- The HBB `weighted_boxes_fusion` drop-in reproduces the float32 label of a joined cluster (labels above 2**24 stop
  matching, as in ensemble-boxes); the native call groups by the exact label.
- 1D and 3D replay the reference's `get_weighted_box` for joins with a zero or non-finite total, so overflow warnings
  match too; an overflow of `score * weights[t]` warns in the prefilter's order.
- `model_ids` above 2**20 without `model_weights` raise `ValueError` (`weighted_boxes_fusion`, `non_maximum_weighted`).
- `fpp.weighted_boxes_fusion(semantics=...)` defaults to `None`: `"supervision"` for `(N, 4)` (as before),
  `"ensemble_boxes"` for `(N, 2)` and `(N, 2, 3)`.
- The `(N, 6)` shape error of `weighted_boxes_fusion` hints to reshape 3D boxes to `(N, 2, 3)`.

## 0.5.0 - 2026-12-14

Rotated and quadrangle weighted box fusion (ensemble-boxes 1.0.11) and oriented soft-NMS (supervision 0.32.3).
Existing behavior is unchanged, except that `fpp.soft_nms` and `merge_tiles(method="soft_nms")` accept `(N, 4, 2)`
corners where they raised `NotImplementedError`.

### Added

- `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` (boxes `cx, cy, w, h, angle` in degrees) and
  `weighted_boxes_fusion_quadrangle` (8 coordinates), with the signatures, warnings and results of ensemble-boxes
  1.0.11, bit for bit whenever the weighted scores are distinct (equal scores are ordered by FastPiPo's rule, where the
  reference sorts unstably; `exit()` becomes `ValueError`, and NaN in the boxes raises). Python drives the per-box loop; C++ does the candidate search, the polygon clipping (the
  ensemble-boxes rule, which is not the supervision rule of `ObbGeometry`), the member sums and the float32 rounding;
  the NumPy calls that use transcendental functions or BLAS stay in NumPy between the C++ steps.
- Oriented soft-NMS with supervision semantics: `fpp.soft_nms` and `merge_tiles(method="soft_nms")` on `(N, 4, 2)`
  corners, `fastpipo.supervision.with_soft_nms` on oriented `Detections`, and the array function
  `fastpipo.supervision.oriented_box_soft_non_max_suppression`. Scores are float64, as supervision's are.
- C++: `eb::` polygon rule (`geometry/eb_polygon.hpp`), `EbOrientedFusion` (`algorithms/oriented_fusion.hpp`),
  `sv_obb_overlap_pairs` and a float64 `sv_decay_sum`.
- Benchmarks against ensemble-boxes and supervision (`benchmarks/results/v0.5/`) and the reference probe
  (`benchmarks/results/v0.5_step0/`, also run in CI).

### Fixed (found by the final review, before release)

- Labels above 2**24 and above 2**53, the order of NaN fused scores, the `RuntimeWarning`s of zero-total-score
  clusters and NumPy 1.x float32 division beyond the float32 range now follow ensemble-boxes (the last two also for the
  HBB fusion of 0.4.0 and the NaN order for its final sort).
- Many labels no longer cost one pass over all rows each (100,000 boxes in 50,000 labels: 20 s to 1 s).
- The supervision array functions hand the call to supervision when one of its private helpers is missing.

### Changed

- `fastpipo.ensemble_boxes` forwards only `weighted_boxes_fusion_3d` and `weighted_boxes_fusion_1d` now (until 0.6).
- The `NotImplementedError` for `(N, 4, 2)` input to `fpp.weighted_boxes_fusion`, `fpp.non_maximum_weighted` and
  `merge_tiles(method="wbf")` no longer names a version: neither reference defines WBF on corners.

## 0.4.0 - 2026-12-14

Soft-NMS and weighted box fusion on horizontal boxes, with the rules of supervision 0.32.3 and
ensemble-boxes 1.0.11. Existing behavior is unchanged, except that `merge_tiles(method="wbf")` is now a
valid method instead of an error.

### Added

- `fpp.soft_nms` (Gaussian for supervision; Gaussian and linear for ensemble-boxes), `fpp.weighted_boxes_fusion`
  (with `clustering="seed"` for the experimental WBF) and `fpp.non_maximum_weighted`, selected by
  `semantics="supervision"` (default) or `"ensemble_boxes"`. Results equal the references bit for bit, with the
  documented differences (`docs/semantics.md`). New result classes `SoftNmsResult` and `FusionResult`.
- `fastpipo.ensemble_boxes`: drop-in for the six HBB functions of ensemble-boxes 1.0.11 (`weighted_boxes_fusion`,
  `non_maximum_weighted`, `weighted_boxes_fusion_experimental`, `soft_nms`, `nms`, `nms_method`). The rotated,
  quadrangle, 3D and 1D functions forward to the installed `ensemble_boxes` until 0.5 and 0.6.
- `fastpipo.supervision.with_soft_nms`, `box_soft_non_max_suppression` and `box_weighted_box_fusion`.
- `fpp.merge_tiles(method="soft_nms" | "wbf", sigma=, num_models=)` (supervision semantics).
- C++: `EnvelopeIndex` (candidate search for fused boxes that move), soft-NMS selection, WBF and NMW clustering.
- Supervision's exact `Fraction` branch of WBF, reimplemented in Python without a supervision dependency.
- Benchmarks against ensemble-boxes and supervision (`benchmarks/results/v0.4/`) and the reference probe
  (`benchmarks/results/v0.4_step0/`, also run in CI).
- Test requirement `ensemble-boxes==1.0.11` (pulls in numba and pandas; not a dependency of FastPiPo).

### Changed

- `merge_tiles` accepts the methods `"soft_nms"` and `"wbf"`; `"wbf"` is no longer an unknown method.
- Linear-time cluster updates in the ensemble-boxes WBF, a quantile-based extent in the envelope index (one box
  spanning the image no longer makes fusion quadratic), and a single scratch array in the soft-NMS selection.

## 0.3.0 - 2026-12-14

Oriented boxes. HBB behavior is unchanged.

### Added

- `fpp.nms`, `fpp.nms_result` and `fpp.greedy_nmm` accept `(N, 4, 2)` corner arrays. They reproduce
  supervision 0.32.3 (`oriented_box_non_max_suppression`, `oriented_box_non_max_merge` and the OBB branch
  of `_merge_detection_group`) bit for bit: keep sets, groups, merged corners, envelopes, scores and
  classes, for IoU and IoS, class-aware and class-agnostic, float32 and float64. The polygon overlap runs
  in C++ (`ObbGeometry`) on the grid index; the merge of corners and scores runs in NumPy to stay
  bit-exact.
- `fpp.merge_tiles` accepts `(N, 4, 2)` corners (supervision semantics, `"greedy_nmm"` and `"nms"`).
- `fastpipo.supervision.with_nms` and `with_nmm` handle `Detections` that carry `data["xyxyxyxy"]`
  instead of delegating, so `InferenceSlicer(overlap_filter=NONE)` plus the adapter is fast for OBB models.
- `MergeResult.xyxy`: `(K, 4)` envelopes of the output rows for oriented boxes, `None` for HBB.
  `greedy_nmm(..., xyxy=)` sets the boxes whose areas weight the merged score (OBB only).
- Benchmarks against supervision on DOTA-domain boxes (`benchmarks/results/v0.3/`).

### Changed

- The `semantics` default of `nms`, `nms_result`, `greedy_nmm`, `nmm` and `merge_tiles` is now `None`:
  `"sahi"` for `(N, 4)` and `"supervision"` for `(N, 4, 2)`. Existing HBB calls behave as before.
- Boxes of any other shape raise `ValueError` that lists `(N, 4)` and `(N, 4, 2)`.
- `(N, 4, 2)` no longer raises `NotImplementedError`.

### Errors

- Oriented boxes with `semantics="sahi"` raise `ValueError` (SAHI has no oriented-box geometry); `nmm` on
  oriented boxes raises as well (supervision has no transitive NMM).

### Differences from supervision

- Tie order on equal scores (FastPiPo's deterministic rule) and integer corners (converted to float32).

## 0.2.0 - 2026-12-02

Tile cutting utilities. No change to the merge algorithms.

### Added

- `fpp.tile_grid(image_shape, tile_size, overlap_ratio=..., overlap_px=..., semantics=...)` returns the
  tile layout of SAHI 0.14.1 (`get_slice_bboxes`, including `auto_slice_resolution`) or supervision
  0.32.3 (`InferenceSlicer`) as an immutable `fpp.Tiles` (`xyxy`, `offsets`, `image_shape`,
  `semantics`). Golden tests compare every tile with the references.
- `fpp.crop_tiles(image, tiles, layout="hwc"|"chw")` returns views of the image (works with torch
  and CuPy tensors). It does not convert channels as SAHI's `read_image_as_pil` does.
- `Tiles.with_full_image()` appends the whole-image tile that `merge_tiles` expects last.
- musllinux wheels (x86_64 and aarch64).

### Changed

- `merge_tiles` accepts a `Tiles` in place of `tile_offsets`. The `semantics` default is now `None`:
  the semantics of the `Tiles`, otherwise `"sahi"`, so existing calls behave as before. For SAHI
  semantics `full_shape` is taken from the `Tiles`; passing both raises `ValueError`.

## 0.1.0 - 2026-12-01

First release. Horizontal boxes only. Wheels for Linux (glibc 2.28 or newer) on x86_64 and aarch64,
Python 3.10 to 3.14; other platforms install from the source distribution.

### Added

- Merging functions that return NumPy arrays: `fpp.nms` (kept indices), `fpp.greedy_nmm`, `fpp.nmm`
  (transitive NMM as in SAHI 0.14.1), each with IoU or IoS and class-aware or class-agnostic
  buckets. Results carry the phase 1 groups as CSR arrays.
- `semantics="sahi"` (default) matches SAHI 0.14.1 exactly; `semantics="supervision"` matches
  supervision 0.32.3 for NMS and greedy NMM.
- `fpp.merge_tiles`: shifts per-tile detections to full-image coordinates (SAHI's clamp, filter and
  offset) and merges them for every method.
- SAHI adapters: `fpp.sahi.FastGreedyNMMPostprocess`, `FastNMMPostprocess`, `FastNMSPostprocess`,
  array entry points `fpp.sahi.nms/nmm/greedy_nmm`, and `fpp.sahi.register()` / `unregister()` to
  plug the classes into `get_sliced_prediction`.
- supervision adapter: `fpp.supervision.with_nms` and `with_nmm` for `sv.Detections`.
- `recheck_match=False` for `fpp.nmm`, `fpp.sahi.nmm` and `merge_tiles(method="nmm")`: the NMM
  behavior proposed in SAHI PR #1524 (every member merges). `FastNMMPostprocess` follows the
  installed SAHI by default; `fpp.sahi.register(nmm_recheck_match=...)` can force either behavior.
- Bit-exact phase 2 for the SAHI classes and `merge_tiles`: phase 1 runs on float32 copies, phase 2
  on SAHI's float64 `ObjectPrediction` values (core `Phase2Input`). `merge_tiles(semantics="sahi")`
  returns float64 boxes and scores. Measured cost on real VisDrone captures: 0.07 to 0.5 ms more per
  `merge_tiles` call, 2% to 4% for the drop-in class.
- `merge_tiles(semantics="supervision")` reproduces `sv.InferenceSlicer`'s shift (no clamp or filter,
  NumPy type promotion).
- Multi-level grid for candidate search; brute force below 64 boxes per bucket.
- Test suite: hand-checked cases, golden tests against SAHI (numpy and numba backends) and
  supervision, a test that every SAHI code path is exercised, hypothesis property tests, Catch2 C++
  tests (also run under AddressSanitizer and UndefinedBehaviorSanitizer), and a GitHub Actions
  workflow.

### Changed

- The internal `_core.greedy_nmm_f32/f64` entry points were removed; `_core.run_f32/run_f64`
  replace them.
- The spike result class `GreedyNmmResult` is now `MergeResult`; the old name is kept as an alias.
- The grid no longer has an overflow list. On a mixed-scale set with IoU at 20,000 boxes the greedy
  NMM kernel takes 18.5 ms instead of 54.6 ms (2.94×, just under the 3× target); other sets are within 9%.

### Fixed (from the v0.1 review)

- NMM with threshold ≤ 0 now follows SAHI's match-all shortcut when boxes tied with the top score
  duplicate each other.
- A float32 threshold so small that it rounds to 0 gave different results on buckets of 64 or more
  boxes (grid) than on smaller ones.
- Boxes whose extent overflows float64 made the grid loop forever.
- Float class ids outside the int64 range were wrapped into one class; they now raise `ValueError`.
- `fastpipo.supervision.with_nmm` returned float64 confidences where supervision returns float32
  (float64 input, every group merged).

### Known limits

- No oriented boxes (planned for 0.3), masks, tile cutting, or fused preprocessing.
- SAHI's `NMMPostprocess` is reproduced as released in 0.14.1 by default: members that joined a
  group only through another member can be dropped in phase 2. The PR #1524 behavior is optional and
  is tested against SAHI's code with the PR's one-line change applied, not against a SAHI release.
- supervision orders equal scores with an unstable sort; FastPiPo uses the SAHI tie rule, so
  results agree with supervision when scores are distinct.
- Benchmark numbers come from one machine and are labeled as such.
