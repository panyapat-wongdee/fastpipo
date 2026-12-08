# Benchmark results

| Directory | What |
| --- | --- |
| `step0/` | Spike step 0: where `get_sliced_prediction` spends its time (CPU and GPU) |
| `spike_day2/` | Spike day 2: array-native merge path, SAHI adapter, three-level benchmarks, decision gate |
| `v0.1/` | v0.1: NMS, NMM, supervision adapter (function level and end to end), multi-level grid |
| `v0.8/` | v0.8: mask NMS / NMM / soft-NMS, mask decoders, supervision adapter and SAHI drop-in with masks, end to end with a segmentation model |
| `v0.12/` | v0.12: pairwise `box_iou` / `mask_iou` against supervision, nearest resize modes against torch and cv2, crop windows of `resize_masks(output="crop")` |
| `v0.13/` | v0.13: the score scans, torchvision's NMS rule and every decoder against Ultralytics, transformers and torchvision on generated raw tensors (no level 3) |
| `v0.14/` | v0.14: OKS NMS and soft OKS NMS against mmpose, the heatmap kernel and `decode_keypoint_rcnn` against torch and torchvision, `key_points_with_nms` against supervision, a synthetic tile-seam count (no level 3) |

Each directory has a README with setup, protocol, results and their limits, plus the raw JSON.
All numbers come from one shared machine and are labeled as such.

The `git_commit` fields name the code that was measured: "pre-0.1.0 spike code" for step 0 and
spike day 2 (spike scripts and an earlier core, before v0.1.0) and "v0.1.0 (code identical)" for
`v0.1/` (only documentation changed after the measurement). The development history before
v0.1.0 is not published.
