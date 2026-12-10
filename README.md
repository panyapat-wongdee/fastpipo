# FastPiPo

[![CI](https://github.com/panyapat-wongdee/fastpipo/actions/workflows/ci.yml/badge.svg)](https://github.com/panyapat-wongdee/fastpipo/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fastpipo)](https://pypi.org/project/fastpipo/)
[![Python](https://img.shields.io/pypi/pyversions/fastpipo)](https://pypi.org/project/fastpipo/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/panyapat-wongdee/fastpipo/blob/main/LICENSE)

FastPiPo (Fast Pre/Post-processing) is a C++17 library with Python bindings for the steps around a deployed vision
model: preparing its input, and turning its raw output into the result the training library would have given. It merges
detections from tiled inference (NMS, NMM, greedy NMM on horizontal and oriented boxes), fuses ensemble and test-time
augmentation outputs (soft-NMS, weighted box fusion), decodes raw YOLO, DETR and torchvision heads, and post-processes
masks, keypoints and pose, on NumPy arrays and bit for bit with the reference libraries ([SAHI](https://github.com/obss/sahi),
[supervision](https://github.com/roboflow/supervision), [ensemble-boxes](https://github.com/ZFTurbo/Weighted-Boxes-Fusion),
Ultralytics, transformers, torchvision, mmpose, rtmlib). It is fastest where post-processing is a visible part of the time:
dense scenes (about 1,000 or more raw boxes per image) with fast GPU inference. It does not run models, it is not an edge
or CPU accelerator (on a CPU, post-processing is a small share of the time), and its NMS is there for completeness, not as
a faster NMS.

Status: **0.19.0 (unreleased), early.** The API may change before 1.0.

## Install

```bash
pip install fastpipo
```

Wheels are published for Linux (glibc 2.28 or newer, and musl, x86_64 and aarch64), macOS arm64 (11.0 or newer)
and Windows x86_64, for Python 3.10 to 3.14. On other platforms pip builds from the source distribution, which
needs a C++17 compiler. NumPy 1.26 and 2.x are supported with the same build. SAHI, supervision, ensemble-boxes and
OpenCV are optional and imported only by the functions that need them. Building from a clone:
[CONTRIBUTING.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CONTRIBUTING.md).

## What it does

```python
import numpy as np
import fastpipo as fpp

boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=np.float32)
scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)

r = fpp.greedy_nmm(boxes, scores, threshold=0.5)   # SAHI's GreedyNMMPostprocess, bit for bit
r.boxes, r.scores, r.keep, r.groups                 # merged boxes, scores, kept rows, members (keeper first)
fpp.nms(boxes, scores, threshold=0.5).keep          # array([0, 2])
```

| Task | Example | Guide | Notebook |
| --- | --- | --- | --- |
| Merge detections of tiles on your own runtime, or speed up SAHI and supervision | `fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=fpp.tile_grid(shape, 512))` | [Tiled detection](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/tiling.md) || [tiled-detection](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/tiled-detection.ipynb) |
| NMS, merging and soft-NMS on oriented boxes | `fpp.greedy_nmm(corners, scores)` with `(N, 4, 2)` corners | [Oriented boxes](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/oriented.md) || [oriented-boxes](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/oriented-boxes.ipynb) |
| Fuse ensemble or TTA outputs (WBF, soft-NMS, NMW; 1D, 2D, 3D) | `from fastpipo import ensemble_boxes` | [Fusion](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/fusion.md) || [fusion-and-tta](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/fusion-and-tta.ipynb) |
| Prepare model input and map boxes back | `x, meta = fpp.Preprocessor(resize=fpp.Letterbox(640), normalize="unit", input_order="bgr", output_order="rgb")(img)` | [Preprocessing](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/preprocessing.md) || [preprocessing](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/preprocessing.ipynb) |
| Decode raw YOLO, DETR and torchvision outputs | `fpp.decode_yolo(pred, meta=meta)` | [Decoding](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/decoding.md) || [decoding](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/decoding.ipynb) |
| Classifier output, semantic and instance masks, mask NMS | `fpp.masks_from_prototypes(protos, coefficients, boxes, meta)` | [Classification and masks](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/masks.md) || [classification-and-masks](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/classification-and-masks.ipynb) |
| OKS NMS, keypoints through the merges, pose decoders | `fpp.oks_nms(keypoints, scores)` | [Keypoints and pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/keypoints.md) || [keypoints-and-pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/keypoints-and-pose.ipynb) |
| Top-down pose (RTMPose, ViTPose, RTMO) | `crops, meta = fpp.top_down_crop(image, boxes, input_size=(256, 192), rule="rtmlib")` | [Top-down pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/top-down-pose.md) || [keypoints-and-pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/keypoints-and-pose.ipynb) |
| Ultralytics' tile layout and merge without Ultralytics | `fpp.tile_grid(shape, 640, semantics="ultralytics")` | [Ultralytics tiling](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/ultralytics-tiling.md) || [ultralytics-tiling](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/ultralytics-tiling.ipynb) |
| Use the core from C++ | `find_package(fastpipo)` | [C++ library](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/cpp.md) | |

Input rules shared by every function (dtypes, empty input, NaN, errors, result conventions):
[input rules](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/input-rules.md). New to FastPiPo: the [getting-started notebook](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/getting-started.ipynb). Every public function: the [API reference](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/api/index.md).

## Performance

> **These numbers were measured before v0.17** with the benchmark scripts of that time. The result pages they cite
> (`benchmarks/results/<version>/README.md`) were removed when the suite was rebuilt (v0.17); read them with
> `git show 4feadc5:benchmarks/results/<version>/README.md`. The suite is now `python benchmarks/run.py` (see
> [benchmarks/README.md](benchmarks/README.md): run the CPU `quick` suite on your own machine in about ten minutes, and see
> which benchmark reproduces each number below). Every number is measured again on the final reference versions in v0.19.

Measured on one shared machine (Xeon Gold 5218, single-threaded, GPU0 for the model), against
SAHI 0.14.1 with its numba backend and supervision 0.32.3. Details, setup and caveats: [`benchmarks/results/spike_day2/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/spike_day2/README.md)
and [`benchmarks/results/v0.1/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.1/README.md).

| Measurement | Result |
| --- | --- |
| Greedy NMM postprocess call, drop-in class vs SAHI numba, N ≥ 1,000 | 5.5× to 16.5× |
| End to end, `get_sliced_prediction` replaced by the array path, densest VisDrone image, GPU, imgsz 640, batch 8 | 1.66× |
| Same, 2×2 mosaic (3,161 raw boxes) | 1.51× |
| Same, median-density and 1920×1080 images | 1.11× to 1.18× |
| Same, imgsz 1280, batch 1 | 1.16× to 1.22× |
| SAHI drop-in classes only (no array path), end to end | 1.06× to 1.31× |
| supervision `InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision`, vs its own filter, dense images (1,097 to 8,279 boxes), imgsz 640, batch 1 and 8 | 1.5× to 4.2× (8.3× for NMS on a 4×4 mosaic) |
| Same, sparse images (148 and 457 boxes) | 1.01× to 1.47× |

Oriented boxes (v0.3), against supervision 0.32.3's oriented-box filters, `yolo26n-obb` on DOTA
images, imgsz 640, batch 8, threshold 0.5, IoU ([`benchmarks/results/v0.3/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.3/README.md)):

| Measurement | Result |
| --- | --- |
| Core grouping vs supervision's, 6 to 2,989 raw boxes | 27× to 1,720× |
| `with_nms` / `with_nmm` call, 249 to 2,989 raw boxes | NMS 247× to 1,261×, NMM 16× to 41× (the corner merge runs in NumPy) |
| End to end, `InferenceSlicer(overlap_filter=NONE)` + adapter vs its own filter, 4 dense DOTA-v1.0 val images (1,385 to 2,989 boxes, 9 to 78 tiles) | NMS 7.7× to 37.8×, NMM 4.7× to 11.2× (one of the four, `val_P0262`, contains tied confidences, so its NMM output differs from supervision's by tie order) |
| Same, 2 dense val images with 189 and 363 tiles (about 1,400 boxes) | 1.5× to 2.0× |
| Same, sparse DOTA8 images (1 to 37 boxes) | 1.0× to 1.3× |

DOTA images are for academic use only (https://captain-whu.github.io/DOTA/dataset.html); they are used
for benchmarks and not redistributed. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object
Detection in Aerial Images", CVPR 2018. One dense image contains tied confidences, where supervision's
unstable sort and FastPiPo's deterministic rule give different NMM output; with the tie broken the
output is bit-identical. These numbers were measured on torch 2.11.0, the newest that runs on the
benchmark machine's driver (see [`benchmarks/results/v0.3/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.3/README.md)).

Soft-NMS and weighted box fusion (v0.4), against ensemble-boxes 1.0.11 and supervision 0.32.3
([`benchmarks/results/v0.4/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.4/README.md); synthetic boxes for the first two rows, 3 models, 500 to
20,000 boxes; the last three rows use `visdrone-yolo26n` on the 8 densest VisDrone val images):

| Measurement | Result |
| --- | --- |
| `fastpipo.ensemble_boxes` vs `ensemble_boxes`: WBF / soft-NMS / NMS | 5× to 20× / 8.5× to 19× / 1.6× to 4× |
| Same: NMW, experimental WBF (up to 5,000 boxes) | 11× to 680× (the reference is quadratic), 1.6× to 10× |
| `fastpipo.supervision` vs supervision: soft-NMS / WBF array functions | 10× to 131× / 34× to 86× (supervision's soft-NMS builds an N×N matrix: several minutes at 20,000 boxes) |
| TTA end to end (original, flip, 1.25× resize), 786 to 1,521 boxes, fusion step 13 to 25 ms vs 1.6 to 2.3 ms | 1.2× to 1.45× |
| `InferenceSlicer(overlap_filter=NONE)` + `with_soft_nms` vs `Detections.with_soft_nms`, 630 to 1,683 raw boxes | 1.4× to 4.8× |
| Same with WBF vs `box_weighted_box_fusion` | 2.7× to 5.3× |

These are single-machine numbers with one small model and 765×1360 images; the end-to-end gain
depends on the box count and on how slow inference is. The speedup is in the post-processing step; it
does not make the model faster.

Rotated and quadrangle fusion and oriented soft-NMS (v0.5), against ensemble-boxes 1.0.11 and
supervision 0.32.3 ([`benchmarks/results/v0.5/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.5/README.md); synthetic boxes for the first three rows,
3 models; the last three rows use `yolo26n-obb` on the 6 densest DOTA-v1.0 val images):

| Measurement | Result |
| --- | --- |
| `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` / `_quadrangle` vs `ensemble_boxes`, 1,000 to 10,000 boxes | 9× to 36× / 20× to 64× |
| `fastpipo.supervision.with_soft_nms` on oriented boxes vs `Detections.with_soft_nms`, 500 to 3,000 boxes | 310× to 690× (supervision builds an N×N matrix and loops over pairs in Python) |
| TTA end to end (original, flip, 1.25× resize), five dense images with 1,880 to 4,181 boxes | rotated 1.9× to 4.2×, quadrangle 3.0× to 10.5× (the fusion alone is 6× to 38× faster; inference is the floor) |
| Same, one large image where whole-image inference finds 276 boxes | 1.0× (rotated), 1.1× (quadrangle) |
| `InferenceSlicer(overlap_filter=NONE)` + `with_soft_nms` vs `Detections.with_soft_nms`, 1,374 to 2,989 raw boxes | 1.5× to 36× (1.5× to 2× where the slicer's own inference takes 0.9 to 1.6 s) |

About half of FastPiPo's fusion time is NumPy (`np.cos`, `np.arctan2` and a BLAS call per join), kept in
NumPy so that the results match the reference bit for bit.

3D and 1D fusion (v0.6), against ensemble-boxes 1.0.11 ([`benchmarks/results/v0.6/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.6/README.md); synthetic boxes for the
first two rows, 3 models; the last rows use public models):

| Measurement | Result |
| --- | --- |
| `weighted_boxes_fusion_3d` / `_1d` (drop-in) vs `ensemble_boxes`, 1,000 to 10,000 boxes | 20× to 246× / 31× to 193×; the native `fpp.weighted_boxes_fusion` 25× to 212× / 41× to 185× |
| 1D end to end: ActionFormer on THUMOS14, 12,000 candidates per video, fused instead of its NMS | 7.9× to 9.4× faster than the ensemble-boxes route (fusion alone 44× to 52×; the model takes 48 to 63 ms) |
| 3D end to end: MONAI lung nodule detection on LUNA16, flip TTA, bundle setting (112 to 292 boxes) | no measurable gain (fusion 5 to 21 ms of 8 to 34 s of inference) |
| Same with a dense setting (1,200 boxes per scan) | the reference's fusion is 358 to 442 ms, 1.0% to 5.4% of the end-to-end time, and FastPiPo's 4.5 to 5 ms; a gain of at most a few percent |

Model scores tie (the 3D detector's fp16 scores do). The drop-in orders equal scores with the reference's own `argsort`
calls and matches it exactly anyway; the native call uses FastPiPo's tie rule and can fuse tied boxes differently, so
the benchmark checks it on a copy with the ties broken where needed (`docs/semantics.md`).

Limits, stated plainly:

- The end-to-end gain is large only for dense images (about 1,000 or more raw boxes per image) with
  fast inference. With slow inference or sparse images it is a few percent.
- On CPU, post-processing is at most 1.5% of the total time, so there is little to gain. FastPiPo is
  not an edge-device accelerator.
- NMS is included for completeness. powerboxes is faster below about 500 boxes; FastPiPo is
  1.3× to 6× faster than powerboxes' `rtree_nms` from 1,000 boxes on these test sets.
- All numbers are single-machine measurements; synthetic sets are not evidence about real data.

## Correctness

Equality with the reference is the gate for every feature; speed comes second. The golden tests compare FastPiPo with
SAHI 0.14.2 (both of its backends), supervision 0.33.1, ensemble-boxes 1.0.11, torch 2.15.0, torchvision 0.29.2,
Ultralytics 8.4.231, transformers 5.27.0, mmpose 1.3.2 and rtmlib 0.0.16, and a second CI job runs them against the
previous releases (SAHI 0.14.1, supervision 0.32.3, torch 2.11.0, Ultralytics 8.4.222, transformers 5.26.0). Where a
reference changed behavior, the native functions default to the newest rule and keep the older one behind an option; the
SAHI and supervision drop-ins follow the installed version. The rules, and every known difference (tie order where a
reference sorts unstably, scores after an activation, which agree within a few ulp), are in
[docs/semantics.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/semantics.md); the reasons are in the [decision log](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/decisions.md).

## Contributing and citing

Bug reports, result mismatches and pull requests are welcome; see [CONTRIBUTING.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CONTRIBUTING.md).
Security issues: [SECURITY.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/SECURITY.md). To cite FastPiPo, use the "Cite this repository"
button on GitHub ([CITATION.cff](https://github.com/panyapat-wongdee/fastpipo/blob/main/CITATION.cff)). Design: [architecture](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/architecture.md),
[semantics](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/semantics.md), [decisions](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/decisions.md); changes: [CHANGELOG.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CHANGELOG.md).

## License

MIT. Tests and benchmarks run SAHI (MIT), supervision (MIT) and, for end-to-end benchmarks,
Ultralytics (AGPL-3.0) models and code; none of those are part of FastPiPo or committed here.
