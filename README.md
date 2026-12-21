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

Status: **0.22.0, early.** The API may change before 1.0.

Documentation: **https://panyapat-wongdee.github.io/fastpipo/** (guides, example notebooks, API reference,
benchmarks). The API stability policy before 1.0 is in [CONTRIBUTING.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CONTRIBUTING.md#api-stability).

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
| Merge detections of tiles on your own runtime, or speed up SAHI and supervision | `fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=fpp.tile_grid(shape, 512))` | [Tiled detection](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/tiling.md) | [tiled-detection](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/tiled-detection.ipynb) |
| NMS, merging and soft-NMS on oriented boxes | `fpp.greedy_nmm(corners, scores)` with `(N, 4, 2)` corners | [Oriented boxes](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/oriented.md) | [oriented-boxes](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/oriented-boxes.ipynb) |
| Fuse ensemble or TTA outputs (WBF, soft-NMS, NMW; 1D, 2D, 3D) | `from fastpipo import ensemble_boxes` | [Fusion](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/fusion.md) | [fusion-and-tta](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/fusion-and-tta.ipynb) |
| Prepare model input and map boxes back | `x, meta = fpp.Preprocessor(resize=fpp.Letterbox(640), normalize="unit", input_order="bgr", output_order="rgb")(img)` | [Preprocessing](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/preprocessing.md) | [preprocessing](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/preprocessing.ipynb) |
| Decode raw YOLO, DETR and torchvision outputs | `fpp.decode_yolo(pred, meta=meta)` | [Decoding](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/decoding.md) | [decoding](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/decoding.ipynb) |
| Classifier output, semantic and instance masks, mask NMS | `fpp.masks_from_prototypes(protos, coefficients, boxes, meta)` | [Classification and masks](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/masks.md) | [classification-and-masks](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/classification-and-masks.ipynb) |
| OKS NMS, keypoints through the merges, pose decoders | `fpp.oks_nms(keypoints, scores)` | [Keypoints and pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/keypoints.md) | [keypoints-and-pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/keypoints-and-pose.ipynb) |
| Top-down pose (RTMPose, ViTPose, RTMO) | `crops, meta = fpp.top_down_crop(image, boxes, input_size=(256, 192), rule="rtmlib")` | [Top-down pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/top-down-pose.md) | [keypoints-and-pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/keypoints-and-pose.ipynb) |
| Ultralytics' tile layout and merge without Ultralytics | `fpp.tile_grid(shape, 640, semantics="ultralytics")` | [Ultralytics tiling](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/ultralytics-tiling.md) | [ultralytics-tiling](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/ultralytics-tiling.ipynb) |
| Set the thread count | `fpp.set_num_threads`, `FASTPIPO_NUM_THREADS` | [Threads](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/threads.md) | |
| Use the core from C++ | `find_package(fastpipo)` | [C++ library](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/cpp.md) | |

Input rules shared by every function (dtypes, empty input, NaN, errors, result conventions):
[input rules](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/input-rules.md). New to FastPiPo: the [getting-started notebook](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/getting-started.ipynb). Every public function: the [API reference](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/api/index.md).

## Performance

Measured on one shared machine (Xeon Gold 5218, Quadro RTX 8000, torch 2.11.0), FastPiPo single-threaded, against the
warmed-up numba backend of SAHI 0.14.2, supervision 0.33.1, ensemble-boxes 1.0.11 and Ultralytics 8.4.231 (full runs of
10 to 13 Dec 2026). Every case, with median and p95, is on the [benchmark page](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/benchmarks.md), and
[benchmarks/README.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/benchmarks/README.md) maps each claim to its benchmark. These are single-machine numbers, not
final ones.

| Task | End to end | The post-processing call alone |
| --- | --- | --- |
| Tiled detection with SAHI (VisDrone, GPU, imgsz 640, batch 8) | 1.11× to 1.68× with the array path, 1.06× to 1.32× with the drop-in classes | greedy NMM 5.3× to 18× |
| Tiled detection with supervision's `InferenceSlicer` | 1.45× to 6× on dense images, 1.02× to 1.52× on sparse ones | |
| Oriented boxes (DOTA, `InferenceSlicer` + adapter) | NMS 8.3× to 43×, NMM 5.1× to 12× on dense images | |
| Fusion and TTA (`fastpipo.ensemble_boxes`) | three-pass TTA 1.21× to 1.39× (VisDrone); rotated / quadrangle 1.9× to 4.8× / 3.2× to 12× (DOTA) | WBF 4.7× to 20×, soft-NMS 8.4× to 19×, NMW up to 790× |
| 1D / 3D fusion | 7.7× to 10× (ActionFormer, THUMOS14) / no measurable gain (MONAI, 8 to 34 s of inference) | 21× to 263× |

Limits, stated plainly:

- The end-to-end gain is large only for dense images (about 1,000 or more raw boxes per image) with fast inference; at
  imgsz 1280 and batch 1 it is 1.16× to 1.21×, and with slow inference it is nothing.
- It is not a CPU or edge-device accelerator: on CPU, post-processing is at most 1.5% of the total time.
- NMS is there for completeness: powerboxes' `rtree_nms` is faster on the smallest real set (210 boxes).
- Swapping FastPiPo's merge into Ultralytics' `model.predict(tile=...)` gains nothing (0.98× to 0.99×); use the
  Ultralytics tiling functions for the layout and merge on your own runtime.
- Threads are opt-in (`fpp.set_num_threads`, default 1); what they change is in the
  [threads guide](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/threads.md).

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

Bug reports, result mismatches and pull requests are welcome; see [CONTRIBUTING.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CONTRIBUTING.md) and the
[code of conduct](https://github.com/panyapat-wongdee/fastpipo/blob/main/CODE_OF_CONDUCT.md); questions go to [Discussions](https://github.com/panyapat-wongdee/fastpipo/discussions).
Security issues: [SECURITY.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/SECURITY.md). To cite FastPiPo, use the "Cite this repository"
button on GitHub ([CITATION.cff](https://github.com/panyapat-wongdee/fastpipo/blob/main/CITATION.cff)). Design: [architecture](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/architecture.md),
[semantics](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/semantics.md), [decisions](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/decisions.md); changes: [CHANGELOG.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CHANGELOG.md).

## License

MIT. The tests and benchmarks run the reference libraries (SAHI, supervision and ensemble-boxes under MIT, torchvision
under BSD-3-Clause, transformers, mmpose and rtmlib under Apache-2.0, Ultralytics under AGPL-3.0) and, for end-to-end
benchmarks, their models; none of them is a dependency of FastPiPo or committed here, and no Ultralytics code is
copied. Third-party code that FastPiPo does include keeps its license text in
[LICENSES/](https://github.com/panyapat-wongdee/fastpipo/tree/main/LICENSES).
