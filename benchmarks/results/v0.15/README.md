# v0.15 top-down pose and RTMO benchmarks

Record only: v0.15 has no speed gate (equality with the reference is the gate, see `tests/python/golden/`). Speed is a by-product.
Single-machine numbers on synthetic crops, SimCC outputs, heatmaps and detections, not final.

- Script: `benchmarks/python/bench_top_down.py` (`--part kernel`, `--part full`); tables from `benchmarks/python/summarize_v0_15.py`. Data: `top_down.json`.
- Code measured: commit `5cec34c` (`git_dirty: false`). Measured on 9 Dec 2026.
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (64 logical CPUs, shared host), Linux 5.4, Python 3.12, NumPy 2.5.4, opencv-python 5.1.0.95, scipy 1.18.1,
  transformers 5.26.0, rtmlib 0.0.16 (modules loaded from the wheel). FastPiPo and the references run single-threaded (`OMP_NUM_THREADS=1`; cv2 may use its own threads).
- Protocol: median (p95) in ms, 10 repeats after 2 warm-ups (5 repeats for the N = 8,400 NMS), variants interleaved. rtmlib and transformers run their
  own per-box loops as their tools do (`RTMPose.__call__` loops over boxes; transformers loops per box in `_preprocess`).
- **Level 3 (a real pose model end to end) was not measured:** it needs ONNX or checkpoint files that are not in the repository and not on this machine.
- Where the gain comes from: the crop is the same `cv2.warpAffine` call in both, so the input path gains from batching, from the float64 normalization table
  (rtmlib normalizes every pixel in float64) and, against transformers, from replacing scipy's per-channel `affine_transform`. The SimCC decode is on par with
  rtmlib's per-box loop (0.9 to 1.1 times; the first measurement, with a scalar argmax, was 1.2 to 1.5 times slower): it is bound by reading the outputs, and the
  NumPy steps are the same. ViTPose with the rtmlib rule is on par with rtmlib (the blur is the same cv2 call per map); with the transformers rule it is 2.0 to 2.7 times
  faster (the blur kernel is 4 times faster than scipy's). The RTMO NMS and decode are 3 to 7 times faster than rtmlib's Python loop.
- Crop and normalize of N boxes: 1.8 to 2.8 times faster than rtmlib's per-box preprocess (the N = 128 p95 of 297 ms is one slow repeat) and 5 to 7 times faster than the transformers processor.
- Level 3 matters: in a real pipeline model inference takes tens of milliseconds per crop batch, which these post-processing gains do not change much.

## kernel

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| row_argmax: fastpipo_core_row_argmax vs numpy_argmax_amax | 136 rows x 384 | 0.10 (0.14) | 0.14 (0.16) | 1.39x |
| row_argmax: fastpipo_core_row_argmax vs numpy_argmax_amax | 4256 rows x 384 | 1.53 (1.59) | 2.10 (2.46) | 1.38x |
| gaussian_reflect: fastpipo_core_gaussian_reflect vs scipy_gaussian_filter | 136 maps 64x48, radius 5 | 3.34 (3.50) | 13.43 (13.80) | 4.02x |
| gaussian_reflect: fastpipo_core_gaussian_reflect vs scipy_gaussian_filter | 1064 maps 64x48, radius 5 | 26.52 (27.97) | 103.43 (116.40) | 3.90x |
| rtmlib_nms: fastpipo_core_rtmlib_nms vs rtmlib_nms | N=2000 | 5.92 (6.29) | 43.13 (44.55) | 7.29x |
| rtmlib_nms: fastpipo_core_rtmlib_nms vs rtmlib_nms | N=8400 | 58.34 (58.55) | 169.72 (170.18) | 2.91x |

## full

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=1, 256x192 | 1.06 (1.11) | 1.88 (1.94) | 1.78x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=1, 256x192 | 1.59 (1.68) | 7.68 (9.06) | 4.82x |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=8, 256x192 | 4.37 (4.62) | 11.60 (11.81) | 2.65x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=8, 256x192 | 8.34 (8.45) | 51.12 (52.29) | 6.13x |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=32, 256x192 | 14.59 (14.90) | 43.00 (43.64) | 2.95x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=32, 256x192 | 28.18 (28.61) | 200.68 (205.10) | 7.12x |
| rtmlib input: fastpipo_crop_normalize vs rtmlib_preprocess_loop | N=128, 256x192 | 66.22 (67.86) | 185.56 (189.51) | 2.80x |
| transformers input: fastpipo_crop_normalize vs transformers_processor | N=128, 256x192 | 112.33 (117.01) | 869.24 (879.35) | 7.74x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=1, K=133 | 0.39 (0.45) | 0.36 (0.38) | 0.91x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=8, K=133 | 1.47 (1.55) | 1.56 (1.65) | 1.06x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=32, K=133 | 5.20 (5.25) | 5.44 (5.78) | 1.05x |
| decode_simcc: fastpipo_decode_simcc vs rtmlib_postprocess_loop | N=128, K=133 | 19.95 (20.35) | 21.38 (21.89) | 1.07x |
| decode_vitpose rtmlib rule: fastpipo_decode_vitpose vs rtmlib_postprocess_loop | N=1, K=17, 64x48 | 1.23 (1.26) | 1.10 (1.12) | 0.89x |
| decode_vitpose transformers rule: fastpipo_decode_vitpose vs transformers_keypoints_from_heatmaps_loop | N=1, K=17, 64x48 | 1.28 (1.34) | 2.57 (2.73) | 2.01x |
| decode_vitpose rtmlib rule: fastpipo_decode_vitpose vs rtmlib_postprocess_loop | N=8, K=17, 64x48 | 6.17 (6.48) | 6.42 (6.61) | 1.04x |
| decode_vitpose transformers rule: fastpipo_decode_vitpose vs transformers_keypoints_from_heatmaps_loop | N=8, K=17, 64x48 | 7.22 (7.46) | 18.23 (18.81) | 2.52x |
| decode_vitpose rtmlib rule: fastpipo_decode_vitpose vs rtmlib_postprocess_loop | N=32, K=17, 64x48 | 23.05 (23.88) | 23.98 (24.57) | 1.04x |
| decode_vitpose transformers rule: fastpipo_decode_vitpose vs transformers_keypoints_from_heatmaps_loop | N=32, K=17, 64x48 | 26.34 (27.34) | 71.60 (74.13) | 2.72x |
| decode_rtmo: fastpipo_decode_rtmo vs rtmlib_postprocess | N=2000, K=17, score_thr 0.7 | 1.01 (1.16) | 8.89 (9.13) | 8.85x |
| decode_rtmo: fastpipo_decode_rtmo vs rtmlib_postprocess | N=8400, K=17, score_thr 0.7 | 6.14 (6.41) | 27.52 (28.39) | 4.48x |
