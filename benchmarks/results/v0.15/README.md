# v0.15 top-down pose and RTMO benchmarks

Record only: v0.15 has no speed gate (equality with the reference is the gate, see `tests/python/golden/`). Speed is a by-product.
Single-machine numbers on synthetic crops, SimCC outputs, heatmaps and detections, not final.

- Script: `benchmarks/python/bench_top_down.py` (`--part kernel`, `--part full`); tables from `benchmarks/python/summarize_v0_15.py`. Data: `top_down.json`.
- Code measured: commit `3fc5c4f` (`git_dirty: false`; the version string of that build is still 0.14.0, the bump comes in a later commit that changes no code path). Measured on 9 Dec 2026.
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (64 logical CPUs, shared host), Linux 5.4, Python 3.12, NumPy 2.5.4, opencv-python 5.1.0.95, scipy 1.18.1,
  transformers 5.26.0, rtmlib 0.0.16 (modules loaded from the wheel). FastPiPo and the references run single-threaded (`OMP_NUM_THREADS=1`; cv2 may use its own threads).
- Protocol: median (p95) in ms, 10 repeats after 2 warm-ups (5 repeats for the N = 8,400 NMS), variants interleaved. rtmlib and transformers run their
  own per-box loops as their tools do (`RTMPose.__call__` loops over boxes; transformers loops per box in `_preprocess`).
- **Level 3 (a real pose model end to end) was not measured:** it needs ONNX or checkpoint files that are not in the repository and not on this machine.
- Where the gain comes from: the crop is the same `cv2.warpAffine` call in both, so the input path gains from batching, from the float64 normalization table
  (rtmlib normalizes every pixel in float64) and, against transformers, from replacing scipy's per-channel `affine_transform`. The SimCC decode is **not** faster: for
  K = 133 it is 1.2 to 1.5 times slower than rtmlib's per-box loop (the NumPy steps dominate and are the same; FastPiPo adds validation and array copies).
  ViTPose with the rtmlib rule is equal to rtmlib; with the transformers rule it is 1.2 to 1.3 times faster. The RTMO NMS and decode are 3 to 7 times faster
  than rtmlib's Python loop; the kernels that replace NumPy calls (row argmax) are about equal to NumPy.
- Crop and normalize of N boxes: 1.8 to 2.8 times faster than rtmlib's per-box preprocess (the N = 128 p95 of 297 ms is one slow repeat) and 5 to 7 times faster than the transformers processor.
- Level 3 matters: in a real pipeline model inference takes tens of milliseconds per crop batch, which these post-processing gains do not change much.

## kernel

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| row_argmax: fastpipo_core_row_argmax vs numpy_argmax_amax | 136 rows x 384 | 0.11 (0.12) | 0.13 (0.15) | 1.13x |
| row_argmax: fastpipo_core_row_argmax vs numpy_argmax_amax | 4256 rows x 384 | 2.03 (2.40) | 2.11 (2.18) | 1.04x |
| gaussian_reflect: fastpipo_core_gaussian_reflect vs scipy_gaussian_filter | 136 maps 64x48, radius 5 | 9.72 (12.89) | 13.40 (13.55) | 1.38x |
| gaussian_reflect: fastpipo_core_gaussian_reflect vs scipy_gaussian_filter | 1064 maps 64x48, radius 5 | 76.52 (84.07) | 103.20 (113.06) | 1.35x |
| rtmlib_nms: fastpipo_core_rtmlib_nms vs rtmlib_nms | N=2000 | 6.12 (6.64) | 42.40 (49.82) | 6.92x |
| rtmlib_nms: fastpipo_core_rtmlib_nms vs rtmlib_nms | N=8400 | 58.47 (67.98) | 174.10 (184.15) | 2.98x |

## full

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=1, 256x192 | 1.03 (1.04) | 1.85 (1.87) | 1.80x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=1, 256x192 | 1.62 (1.86) | 8.07 (8.55) | 4.97x |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=8, 256x192 | 4.61 (4.92) | 11.71 (12.37) | 2.54x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=8, 256x192 | 8.59 (9.05) | 51.20 (53.57) | 5.96x |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=32, 256x192 | 15.46 (15.90) | 43.11 (43.68) | 2.79x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=32, 256x192 | 28.46 (28.77) | 206.87 (216.64) | 7.27x |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=128, 256x192 | 79.56 (297.46) | 191.12 (192.76) | 2.40x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=128, 256x192 | 127.17 (180.43) | 866.10 (894.89) | 6.81x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=1, K=133 | 0.48 (0.50) | 0.31 (0.35) | 0.65x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=8, K=133 | 2.03 (2.09) | 1.52 (1.58) | 0.75x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=32, K=133 | 6.65 (6.84) | 5.21 (5.36) | 0.78x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=128, K=133 | 26.88 (27.44) | 22.91 (23.09) | 0.85x |
| decode_vitpose rtmlib rule: fastpipo_decode_vitpose vs rtmlib_postprocess_loop | N=1, K=17, 64x48 | 1.24 (1.33) | 1.10 (1.29) | 0.89x |
| decode_vitpose transformers rule: fastpipo_decode_vitpose vs transformers_keypoints_from_heatmaps_loop | N=1, K=17, 64x48 | 2.21 (2.27) | 2.54 (2.64) | 1.15x |
| decode_vitpose rtmlib rule: fastpipo_decode_vitpose vs rtmlib_postprocess_loop | N=8, K=17, 64x48 | 6.37 (6.57) | 6.33 (6.50) | 0.99x |
| decode_vitpose transformers rule: fastpipo_decode_vitpose vs transformers_keypoints_from_heatmaps_loop | N=8, K=17, 64x48 | 13.91 (14.32) | 17.99 (18.84) | 1.29x |
| decode_vitpose rtmlib rule: fastpipo_decode_vitpose vs rtmlib_postprocess_loop | N=32, K=17, 64x48 | 23.34 (23.90) | 23.42 (24.40) | 1.00x |
| decode_vitpose transformers rule: fastpipo_decode_vitpose vs transformers_keypoints_from_heatmaps_loop | N=32, K=17, 64x48 | 53.37 (56.17) | 71.16 (73.25) | 1.33x |
| decode_rtmo: fastpipo_decode_rtmo vs rtmlib_postprocess | N=2000, K=17, score_thr 0.7 | 1.15 (1.21) | 8.60 (8.86) | 7.48x |
| decode_rtmo: fastpipo_decode_rtmo vs rtmlib_postprocess | N=8400, K=17, score_thr 0.7 | 6.49 (6.98) | 26.83 (27.88) | 4.13x |
