# Guides

One page per task. Each shows the shortest working code, what is reproduced and where it differs from the reference;
the [API reference](../api/index.md) lists every argument. New to FastPiPo: start with the
[getting-started notebook](../examples/getting-started.ipynb).

| Task | Guide | Notebook |
| --- | --- | --- |
| Merge detections of tiles on your own runtime, or speed up SAHI and supervision | [Tiled detection](tiling.md) | [tiled-detection](../examples/tiled-detection.ipynb) |
| NMS, merging and soft-NMS on oriented boxes | [Oriented boxes](oriented.md) | [oriented-boxes](../examples/oriented-boxes.ipynb) |
| Fuse ensemble or TTA outputs (WBF, soft-NMS, NMW; 1D, 2D, 3D) | [Fusion](fusion.md) | [fusion-and-tta](../examples/fusion-and-tta.ipynb) |
| Prepare model input and map boxes back | [Preprocessing](preprocessing.md) | [preprocessing](../examples/preprocessing.ipynb) |
| Decode raw YOLO, DETR and torchvision outputs | [Decoding](decoding.md) | [decoding](../examples/decoding.ipynb) |
| Classifier output, semantic and instance masks, mask NMS | [Classification and masks](masks.md) | [classification-and-masks](../examples/classification-and-masks.ipynb) |
| OKS NMS, keypoints through the merges, pose decoders | [Keypoints and pose](keypoints.md) | [keypoints-and-pose](../examples/keypoints-and-pose.ipynb) |
| Top-down pose (RTMPose, ViTPose, RTMO) | [Top-down pose](top-down-pose.md) | [keypoints-and-pose](../examples/keypoints-and-pose.ipynb) |
| Ultralytics' tile layout and merge without Ultralytics | [Ultralytics tiling](ultralytics-tiling.md) | [ultralytics-tiling](../examples/ultralytics-tiling.ipynb) |
| Use every core (thread count, environment variables) | [Threads](threads.md) | |
| Use the core from C++ | [C++ library](cpp.md) | |
| Rules every function shares | [Input rules and API conventions](input-rules.md) | |

## Roadmap

Every version below but 0.25 is released; the [changelog](../../CHANGELOG.md) has the details of each.

- 0.1 and 0.2: greedy NMM, NMM and NMS on horizontal boxes, the SAHI and supervision adapters, tiles.
- 0.3 to 0.6: oriented boxes; soft-NMS, weighted box fusion and the ensemble-boxes drop-in; rotated and quadrangle
  fusion and oriented soft-NMS; 3D and 1D fusion.
- 0.7 and 0.8: preprocessing for every model family; classification and mask post-processing.
- 0.9 to 0.11: correctness fixes and CI that runs every golden test; a consistent, typed API; tested macOS and Windows
  builds, MSVC, lint in CI and an installable CMake package.
- 0.12 to 0.16: nearest mask resizing, crop windows and pairwise IoU/IoS; decoding raw detector outputs (YOLO,
  YOLO-OBB, end-to-end, DETR, RT-DETR, torchvision heads); keypoints and OKS NMS; top-down pose (affine crop, SimCC
  and ViTPose decoding, RTMO); tiling that matches Ultralytics.
- 0.17 to 0.19: a benchmark suite anyone can run; newer reference versions (SAHI 0.14.2 and others); the
  documentation site and one full measurement.
- 0.20 and 0.21: faster where FastPiPo was about as fast as the library it replaces; multithreading, off by default.
- 0.22: open-source readiness: community files, package metadata, an API stability policy and broader CI.
- 0.23: SAHI 0.15.0 and supervision 0.34.1 as the reference versions, and maintenance.
- 0.24: Python 3.11 to 3.15 (3.10 dropped), NumPy 2.6 tested before its release, the merge rule of SAHI 0.16.0,
  and fixes in the SAHI and supervision drop-ins.
- 0.25 (in progress): the benchmarks run on a Google Colab T4 runtime anyone can rent; faster `with_nmm` on compact masks;
  tested with SAHI 0.18.0 and for the removals of supervision 0.36; `with_fusion` of supervision on boxes, oriented boxes and
  masks; flip testing and 3D keypoints for pose models.

Later versions are FastPiPo work that is not planned yet; 1.0 has no date yet. Design and decisions:
[architecture](../architecture.md), [semantics](../semantics.md), [decision log](../decisions.md).
