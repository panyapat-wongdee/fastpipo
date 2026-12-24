# FastPiPo

[![CI](https://github.com/panyapat-wongdee/fastpipo/actions/workflows/ci.yml/badge.svg)](https://github.com/panyapat-wongdee/fastpipo/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fastpipo)](https://pypi.org/project/fastpipo/)
[![Python](https://img.shields.io/pypi/pyversions/fastpipo)](https://pypi.org/project/fastpipo/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/panyapat-wongdee/fastpipo/blob/main/LICENSE)

FastPiPo (Fast Pre/Post-processing) is a C++17 library with Python bindings for the steps around a deployed vision
model: preparing its input, and turning its raw output into the result the training library would have given. It
works on NumPy arrays and matches the reference libraries bit for bit: [SAHI](https://github.com/obss/sahi),
[supervision](https://github.com/roboflow/supervision),
[ensemble-boxes](https://github.com/ZFTurbo/Weighted-Boxes-Fusion), Ultralytics, transformers, torchvision, mmpose
and rtmlib.

It is fastest where post-processing is a visible part of the time: dense scenes (about 1,000 or more raw boxes per
image) with fast GPU inference. It does not run models and is not a CPU or edge-device accelerator.

**Status:** 0.24.0, early. The API may change before 1.0
([stability policy](https://github.com/panyapat-wongdee/fastpipo/blob/main/CONTRIBUTING.md#api-stability)).

**Documentation:** https://panyapat-wongdee.github.io/fastpipo/

## Install

```bash
pip install fastpipo
```

Wheels: Linux x86_64 and aarch64 (glibc 2.28+ and musl), macOS arm64 (11.0+) and Windows x86_64, for Python 3.11 to
3.15 and NumPy 1.26 or 2.x. Other platforms build from the source distribution (needs a C++17 compiler). SAHI,
supervision, ensemble-boxes and OpenCV are optional; only the functions that use them import them.

## Quick start

```python
import numpy as np
import fastpipo as fpp

boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=np.float32)
scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)

r = fpp.greedy_nmm(boxes, scores, threshold=0.5)   # SAHI's GreedyNMMPostprocess, bit for bit
r.boxes, r.scores, r.keep, r.groups                 # merged boxes, scores, kept rows, members (keeper first)
fpp.nms(boxes, scores, threshold=0.5).keep          # array([0, 2])
```

## What it does

| Task | Guide | Notebook |
| --- | --- | --- |
| Merge detections of tiles; speed up SAHI and supervision | [Tiled detection](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/tiling.md) | [tiled-detection](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/tiled-detection.ipynb) |
| NMS, merging and soft-NMS on oriented boxes | [Oriented boxes](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/oriented.md) | [oriented-boxes](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/oriented-boxes.ipynb) |
| Fuse ensemble or TTA outputs (WBF, soft-NMS, NMW; 1D, 2D, 3D) | [Fusion](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/fusion.md) | [fusion-and-tta](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/fusion-and-tta.ipynb) |
| Prepare model input and map boxes back | [Preprocessing](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/preprocessing.md) | [preprocessing](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/preprocessing.ipynb) |
| Decode raw YOLO, DETR and torchvision outputs | [Decoding](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/decoding.md) | [decoding](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/decoding.ipynb) |
| Classifier output, semantic and instance masks, mask NMS | [Classification and masks](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/masks.md) | [classification-and-masks](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/classification-and-masks.ipynb) |
| OKS NMS, keypoints, pose decoders | [Keypoints and pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/keypoints.md) | [keypoints-and-pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/keypoints-and-pose.ipynb) |
| Top-down pose (RTMPose, ViTPose, RTMO) | [Top-down pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/top-down-pose.md) | [keypoints-and-pose](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/keypoints-and-pose.ipynb) |
| Ultralytics' tile layout and merge without Ultralytics | [Ultralytics tiling](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/ultralytics-tiling.md) | [ultralytics-tiling](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/ultralytics-tiling.ipynb) |
| Thread count | [Threads](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/threads.md) | |
| The core from C++ | [C++ library](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/cpp.md) | |

New to FastPiPo: the [getting-started notebook](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/examples/getting-started.ipynb).
Rules every function shares: [input rules](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/input-rules.md).
Every public function: the [API reference](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/api/index.md).

## Performance

One shared machine (Xeon Gold 5218, Quadro RTX 8000), FastPiPo on one thread against the warmed-up references (SAHI
0.14.2 with numba, supervision 0.33.1, ensemble-boxes 1.0.11, Ultralytics 8.4.231), 10 to 13 Dec 2026.
Single-machine numbers, not final ones; every case with median and p95 is on the
[benchmark page](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/benchmarks.md).

| Task | End to end | Post-processing call alone |
| --- | --- | --- |
| Tiled detection with SAHI (VisDrone, GPU, imgsz 640, batch 8) | 1.11× to 1.68× (arrays), 1.06× to 1.32× (drop-in classes) | greedy NMM 5.3× to 18× |
| supervision's `InferenceSlicer` | 1.45× to 6× dense, 1.02× to 1.52× sparse | |
| Oriented boxes (DOTA, `InferenceSlicer`) | NMS 8.3× to 43×, NMM 5.1× to 12× on dense images | |
| Fusion and TTA (`fastpipo.ensemble_boxes`) | 1.21× to 1.39× (VisDrone); rotated 1.9× to 4.8×, quadrangle 3.2× to 12× (DOTA) | WBF 4.7× to 20×, soft-NMS 8.4× to 19× |
| 1D / 3D fusion | 7.7× to 10× (THUMOS14) / no measurable gain (MONAI) | 21× to 263× |

Limits:

- supervision 0.34 made its own axis-aligned box NMS and NMM much faster, so the `InferenceSlicer` gains above, measured
  on 0.33.1, are too high for those two filters on 0.34. SAHI 0.16.0 made its own greedy NMM about 1.4× to 1.8× faster,
  so the SAHI gains, measured on 0.14.2, are too high for it. Both will be measured again.
- The end-to-end gain is large only for dense images with fast inference: at imgsz 1280 and batch 1 it is 1.16× to
  1.21×, and with slow inference there is none.
- On a CPU, post-processing is at most 1.5% of the total time.
- NMS is there for completeness: powerboxes is faster on the smallest real set (210 boxes).
- Swapping FastPiPo's merge into Ultralytics' `model.predict(tile=...)` gains nothing (0.98× to 0.99×).
- Threads are opt-in (default 1); see the
  [threads guide](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/guide/threads.md).

## Correctness

Equality with the reference comes before speed. The golden tests compare every function with the current reference
releases and, in a second CI job, with the previous ones. Where a reference changed behavior, the native functions
default to the newest rule and keep the older one behind an option; the SAHI and supervision drop-ins follow the
installed version. The rules and every known difference are in
[semantics](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/semantics.md).

## Contributing

Bug reports, result mismatches and pull requests are welcome: see
[CONTRIBUTING.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CONTRIBUTING.md) and the
[code of conduct](https://github.com/panyapat-wongdee/fastpipo/blob/main/CODE_OF_CONDUCT.md). Questions go to
[Discussions](https://github.com/panyapat-wongdee/fastpipo/discussions), security issues to
[SECURITY.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/SECURITY.md). Changes are in the
[changelog](https://github.com/panyapat-wongdee/fastpipo/blob/main/CHANGELOG.md); the design is in
[architecture](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/architecture.md) and the
[decision log](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/decisions.md). To cite FastPiPo, use
GitHub's "Cite this repository" ([CITATION.cff](https://github.com/panyapat-wongdee/fastpipo/blob/main/CITATION.cff)).

## License

MIT. The reference libraries and models that the tests and benchmarks run are not dependencies of FastPiPo and are
not committed here; third-party code that FastPiPo adapts keeps its license in
[LICENSES/](https://github.com/panyapat-wongdee/fastpipo/tree/main/LICENSES).
