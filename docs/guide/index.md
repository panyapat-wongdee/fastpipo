# Guides

One page per task. Each shows the shortest working code, what is reproduced and where it differs from the reference;
the [API reference](../api/index.md) lists every argument. New to FastPiPo: start with the
[getting-started notebook](../examples/getting-started.ipynb).

| Task | Guide |
| --- | --- |
| Merge detections of tiles on your own runtime, or speed up SAHI and supervision | [Tiled detection](tiling.md) |
| NMS, merging and soft-NMS on oriented boxes | [Oriented boxes](oriented.md) |
| Fuse ensemble or TTA outputs (WBF, soft-NMS, NMW; 1D, 2D, 3D) | [Fusion](fusion.md) |
| Prepare model input and map boxes back | [Preprocessing](preprocessing.md) |
| Decode raw YOLO, DETR and torchvision outputs | [Decoding](decoding.md) |
| Classifier output, semantic and instance masks, mask NMS | [Classification and masks](masks.md) |
| OKS NMS, keypoints through the merges, pose decoders | [Keypoints and pose](keypoints.md) |
| Top-down pose (RTMPose, ViTPose, RTMO) | [Top-down pose](top-down-pose.md) |
| Ultralytics' tile layout and merge without Ultralytics | [Ultralytics tiling](ultralytics-tiling.md) |
| Use every core (thread count, environment variables) | [Threads](threads.md) |
| Use the core from C++ | [C++ library](cpp.md) |
| Rules every function shares | [Input rules and API conventions](input-rules.md) |

## Roadmap

0.3 oriented boxes (done), 0.4 soft-NMS, weighted box fusion and the ensemble-boxes drop-in on horizontal
boxes (done), 0.5 rotated and quadrangle fusion and oriented soft-NMS (done), 0.6 3D and 1D fusion (done), 0.7 preprocessing for every model family (done, unreleased),
0.8 classification and mask post-processing (done, unreleased), 0.9 correctness fixes, CI that runs every golden test, license files in the wheel and documentation fixes (done, unreleased), 0.10 a consistent API before it is frozen, typing included (done, unreleased), 0.11 tested macOS and Windows builds, MSVC, clang-format and clang-tidy in CI, and an installable CMake package (0.3 onward stay unreleased until the maintainer decides to release), 0.12 nearest mask resizing, crop windows, `outside=` for `ResizeCrop` and public pairwise IoU/IoS (done, unreleased), 0.13 decoding raw detector outputs (YOLO, YOLO-OBB, end-to-end, DETR, RT-DETR, torchvision heads) and `semantics="torchvision"` for `fpp.nms` (done, unreleased), 0.14 keypoints and pose: OKS NMS, keypoints through the merge functions, YOLO-pose and Keypoint R-CNN decoding (done, unreleased), 0.15 top-down pose (affine crop, SimCC and ViTPose heatmap decoding; done, unreleased), 0.16 tiling that matches Ultralytics (done, unreleased), 0.17 a benchmark suite anyone can run (one command, every dataset and model catalogued with its source and license; done, unreleased), 0.18 newer reference versions (SAHI 0.14.2 and others, done, unreleased), 0.19 documentation (API reference, example notebook, benchmark page) and one full measurement (done, unreleased), 0.20 faster where FastPiPo was about as fast as the library it replaces (done, unreleased), 0.21 multithreading, off by default (done, unreleased); later versions are FastPiPo work that is not planned yet; 1.0 has no date yet. Design and decisions:
`docs/architecture.md`, `docs/semantics.md`, `docs/decisions.md`.
