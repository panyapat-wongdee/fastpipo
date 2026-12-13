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

Status: **0.20.0 (unreleased), early.** The API may change before 1.0.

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
| Set the thread count | `fpp.set_num_threads`, `FASTPIPO_NUM_THREADS` | [Threads](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/threads.md) | |
| Use the core from C++ | `find_package(fastpipo)` | [C++ library](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/cpp.md) | |

Input rules shared by every function (dtypes, empty input, NaN, errors, result conventions):
[input rules](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/input-rules.md). New to FastPiPo: the [getting-started notebook](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/getting-started.ipynb). Every public function: the [API reference](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/api/index.md).

## Performance

Every number below comes from one full run of the benchmark suite on the final reference versions (10 and 11 Dec 2026,
`benchmarks/results/v0.19/`) or, for the benchmarks v0.20 changed, from their rerun on 11 Dec 2026
(`benchmarks/results/v0.20/`); both are rendered on the [benchmark page](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/benchmarks.md) with every case,
median and p95. One shared machine: Xeon Gold 5218 (64 logical CPUs), Quadro RTX 8000, torch 2.11.0, SAHI 0.14.2 with its
numba backend as the baseline, supervision 0.33.1, ensemble-boxes 1.0.11, Ultralytics 8.4.231; FastPiPo single-threaded. Since
0.21 FastPiPo can use threads (`fpp.set_num_threads`, default 1); what they change is in [threads](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/threads.md)
(`benchmarks/results/v0.21/`, every FastPiPo row at 1 and 8 threads).
These are single-machine numbers, not final ones; synthetic sets are not evidence about real data.

| Task | Measurement | Result |
| --- | --- | --- |
| Tiled detection, SAHI | `get_sliced_prediction` replaced by the array path, VisDrone (fine-tuned YOLO26n), GPU, imgsz 640, batch 8: densest image / 2×2 mosaic / other images | 1.68× / 1.54× / 1.11× to 1.41× |
| | Same, imgsz 1280, batch 1 | 1.16× to 1.21× |
| | SAHI drop-in classes only (`fastpipo.sahi.register()`), end to end | 1.06× to 1.32× |
| | Greedy NMM postprocess call, drop-in class vs SAHI numba, 1,000 to 20,000 synthetic boxes / real VisDrone sets (210 to 8,457 boxes) | 5.3× to 18× / 5.9× to 13× |
| Tiled detection, supervision | `InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision` vs the slicer's own filter, 1,097 to 8,279 boxes, batch 1 and 8 | 1.45× to 6× (NMS on the 4×4 mosaic 7.9× to 18×) |
| | Same, sparse images (148 and 457 boxes) | 1.02× to 1.52× |
| Oriented boxes | `InferenceSlicer(NONE)` + adapter vs supervision's oriented filter, `yolo26n-obb`, four dense DOTA val images (1,385 to 2,989 boxes) | NMS 8.3× to 43×, NMM 5.1× to 12× |
| | Same, two images with 189 and 363 tiles / sparse tiles (1 to 37 boxes) | 1.5× to 2.2× / 1.0× to 1.35× |
| Fusion and TTA | `fastpipo.ensemble_boxes` vs ensemble-boxes, 500 to 20,000 boxes: WBF / soft-NMS / NMS / NMW | 4.7× to 20× / 8.4× to 19× / 1.4× to 3.8× / 11× to 790× |
| | Three-pass TTA end to end on dense VisDrone images (WBF) | 1.21× to 1.39× |
| | Rotated / quadrangle WBF, 1,000 to 10,000 boxes; TTA end to end on dense DOTA images | 15× to 64× / 71× to 208×; 1.9× to 4.8× / 3.2× to 12× |
| | 1D fusion end to end, ActionFormer on THUMOS14 (12,000 candidates per video) / 3D, MONAI lung nodules with flip TTA | 7.7× to 10× / no measurable gain (1.0× to 1.06×) |
| Ultralytics tiling | `model.predict(tile=...)` with FastPiPo's merge swapped in, VisDrone mosaics | 0.98× to 0.99× (no gain: use it for the layout and merge on your own runtime) |

Limits, stated plainly:

- The end-to-end gain is large only for dense images (about 1,000 or more raw boxes per image) with fast inference. With
  slow inference or sparse images it is a few percent; with the 3D detector (8 to 34 s of inference) it is nothing.
- On CPU, post-processing is at most 1.5% of the total time (measured on 30 Nov 2026 in the spike, step 0; there is no
  benchmark of it in the current suite), so there is little to gain. FastPiPo is not an edge-device accelerator.
- NMS is included for completeness. powerboxes' `rtree_nms` is faster on the smallest real set (210 boxes: 0.17 against
  0.18 ms); from 611 boxes FastPiPo is 1.6× to 2.8× faster than it on the real sets and 1.2× to 6.3× from 1,000 synthetic
  boxes.
- Preprocessing, masks, decoding and pose are measured too (see the page); there speed is a by-product. One reference is
  not beaten: the SAHI drop-in with masks is 1.03× to 1.04× (SAHI's polygon merge dominates). Pose decoding is 2.0× to
  2.6× faster than rtmlib from 8 boxes (`decode_simcc`, and `decode_vitpose` with rtmlib's rule) but only 1.07× to 1.2×
  for one box, where the fixed cost of a call and, for ViTPose, OpenCV's blur dominate.
- The SAHI drop-in classes spend more than the array path in reading every input `ObjectPrediction` and building the
  merged ones; on the 2×2 mosaic that is 3.9 ms of a 5.1 ms call.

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
