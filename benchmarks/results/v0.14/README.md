# v0.14 keypoint benchmarks

Record only: v0.14 has no speed gate (equality with the reference is the gate, see `tests/python/golden/`). Speed is a by-product.
Single-machine numbers on synthetic skeletons and heatmaps, not final.

- Script: `benchmarks/python/bench_keypoints.py` (`--part kernel`, `--part full`, `--part seam`); tables from
  `benchmarks/python/summarize_v0_14.py`. Data: `keypoints.json`.
- Code measured: commit `04266cb` (`git_dirty: false` in the JSON; the version string of that build is still 0.13.0, the bump to 0.14.0
  comes in a later commit that changes no code path). Measured on 8 Dec 2026.
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (AVX2 and AVX-512; 64 logical CPUs, shared host, load average 2 to 3.4), Linux 5.4,
  Python 3.12.16, NumPy 2.5.5, torch 2.11.0 (CPU), torchvision 0.26.0, supervision 0.32.3, mmpose 1.3.2 (`nms.py` from the wheel).
  FastPiPo is single-threaded; torch runs with 1 thread (`--threads 1`, `OMP_NUM_THREADS=1`).
- Protocol: median (p95) in ms, 10 repeats after 2 warm-ups, variants interleaved; the mmpose cases with N = 5,000 take about a minute
  per call and use 2 repeats and no warm-up (`--slow-repeat 2`). The mmpose `kpts_db` dict list and the torch tensors are built outside
  the timed region; FastPiPo gets the NumPy arrays and includes its own input checks.
- Data: the skeleton clusters of the OKS goldens (jittered copies of one skeleton, about 6 per cluster, K = 17, float32 keypoints,
  float64 scores and areas); random normal heatmaps `(17, 56, 56)` upsampled to the ROI size. Not what a trained pose model gives.
- **Level 3 (a real pose model end to end) was not measured:** it needs weights (a YOLO-pose or Keypoint R-CNN checkpoint) that are not
  in the repository and not on this machine. Run a real model through the functions and the reference before quoting an end-to-end number.
- The large OKS ratios compare C++ with mmpose's Python loop (one `oks_iou` call per kept instance, a Python loop over the keypoints
  of every other instance); they say how much a compiled loop gains over that loop, not that OKS NMS is a bottleneck. The heatmap
  kernel against torch is the like-for-like kernel comparison (the same upsampling and argmax; torch builds the full upsampled
  map first).


## Kernels

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| oks_nms: fastpipo_core_oks_nms vs mmpose_oks_nms | N=100, K=17, thr 0.7 | 0.58 (0.70) | 30.76 (43.04) | 52.69x |
| soft_oks_nms: fastpipo_core_soft_oks_nms vs mmpose_soft_oks_nms | N=100, K=17, max_dets 20 | 0.63 (0.72) | 30.62 (41.58) | 48.28x |
| oks_nms: fastpipo_core_oks_nms vs mmpose_oks_nms | N=1000, K=17, thr 0.7 | 52.11 (54.50) | 2672.08 (2779.98) | 51.27x |
| soft_oks_nms: fastpipo_core_soft_oks_nms vs mmpose_soft_oks_nms | N=1000, K=17, max_dets 20 | 6.89 (7.09) | 302.85 (322.17) | 43.95x |
| oks_nms: fastpipo_core_oks_nms vs mmpose_oks_nms | N=5000, K=17, thr 0.7 | 1283.02 (1285.90) | 64054.69 (64241.01) | 49.93x |
| soft_oks_nms: fastpipo_core_soft_oks_nms vs mmpose_soft_oks_nms | N=5000, K=17, max_dets 20 | 35.61 (35.83) | 1506.27 (1513.04) | 42.30x |
| heatmap_argmax: fastpipo_core_heatmap_argmax vs torch_interpolate_argmax | 17 maps 56x56 -> 50x50 | 0.51 (1.17) | 0.83 (0.87) | 1.64x |
| heatmap_argmax: fastpipo_core_heatmap_argmax vs torch_interpolate_argmax | 17 maps 56x56 -> 200x200 | 4.50 (4.64) | 9.97 (10.44) | 2.22x |
| heatmap_argmax: fastpipo_core_heatmap_argmax vs torch_interpolate_argmax | 17 maps 56x56 -> 600x600 | 34.72 (35.46) | 87.68 (91.17) | 2.53x |

## Full calls

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| oks_nms: fastpipo_oks_nms vs mmpose_oks_nms | N=100, K=17, thr 0.7 | 1.05 (1.06) | 28.37 (29.29) | 27.01x |
| soft_oks_nms: fastpipo_soft_oks_nms vs mmpose_soft_oks_nms | N=100, K=17, max_dets 20 | 0.91 (0.95) | 27.75 (28.34) | 30.61x |
| oks_nms: fastpipo_oks_nms vs mmpose_oks_nms | N=1000, K=17, thr 0.7 | 51.73 (53.86) | 2585.22 (2611.20) | 49.98x |
| soft_oks_nms: fastpipo_soft_oks_nms vs mmpose_soft_oks_nms | N=1000, K=17, max_dets 20 | 7.27 (7.76) | 302.56 (316.55) | 41.64x |
| oks_nms: fastpipo_oks_nms vs mmpose_oks_nms | N=5000, K=17, thr 0.7 | 1284.05 (1295.23) | 64073.75 (64572.36) | 49.90x |
| soft_oks_nms: fastpipo_soft_oks_nms vs mmpose_soft_oks_nms | N=5000, K=17, max_dets 20 | 36.30 (36.56) | 1516.15 (1525.08) | 41.77x |
| decode_keypoint_rcnn: fastpipo_decode_keypoint_rcnn vs torchvision_keypointrcnn_inference | 10 ROIs, 17 keypoints, torch 1 thread(s) | 38.73 (39.61) | 74.90 (76.57) | 1.93x |
| decode_keypoint_rcnn: fastpipo_decode_keypoint_rcnn vs torchvision_keypointrcnn_inference | 100 ROIs, 17 keypoints, torch 1 thread(s) | 328.61 (330.79) | 621.53 (624.05) | 1.89x |
| key_points_with_nms: fastpipo_key_points_with_nms vs supervision_with_nms | N=100, K=17 | 0.66 (0.68) | 1.12 (1.19) | 1.71x |
| key_points_with_nms: fastpipo_key_points_with_nms vs supervision_with_nms | N=1000, K=17 | 2.41 (2.65) | 40.97 (42.14) | 16.98x |


## Tile seam (people kept twice or lost)

| scene | detections | people in 2+ tiles | method | rows kept | people kept 2+ times | people lost |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | 118 | 18 | box_nms_iou0.5 | 91 | 0 | 9 |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | 118 | 18 | box_nms_iou0.3 | 74 | 0 | 26 |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | 118 | 18 | oks_nms_0.9 | 104 | 4 | 0 |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | 118 | 18 | oks_nms_0.5 | 100 | 0 | 0 |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | 118 | 18 | oks_nms_0.3 | 100 | 0 | 0 |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | 468 | 61 | box_nms_iou0.5 | 309 | 0 | 91 |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | 468 | 61 | box_nms_iou0.3 | 175 | 0 | 225 |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | 468 | 61 | oks_nms_0.9 | 420 | 19 | 0 |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | 468 | 61 | oks_nms_0.5 | 400 | 0 | 0 |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | 468 | 61 | oks_nms_0.3 | 400 | 0 | 0 |

## Reading the seam table

- Synthetic scene: people are random skeletons (17 joints, 40 to 90 px spread) on a 1280 px image, which two 712 px tiles per axis
  cover with a 144 px (20 %) overlap. A tile "detects" a person when at least 60 % of its joints lie inside it; joints outside are
  clamped to the tile border (a truncated skeleton) and the score falls with the share cut. There is no model: the table shows how the
  merge rules treat truncated duplicates, not how often a real detector produces them.
- `oks_nms_0.9` (the default threshold) keeps some people twice: the truncated skeleton's OKS against the full one stays under 0.9.
  This is the known limit documented in `docs/semantics.md`. Thresholds of 0.5 and 0.3 resolved every duplicate in this scene and lost
  nobody.
- Box NMS never kept a person twice here, but it lost people (9 of 100, 91 of 400 at IoU 0.5): the generated people overlap each other
  often, and a box NMS suppresses a neighbor whose box overlaps. OKS compares joints, so overlapping neighbors survive. How common
  that is in a real scene depends on the crowd density, which is a free parameter of this generator.
- The comparison is one scene per size and one seed, a sanity check of the rules, not a benchmark of a detector.
