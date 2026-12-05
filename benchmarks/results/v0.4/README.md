# v0.4 benchmarks: soft-NMS, weighted box fusion and the ensemble-boxes drop-in

Question: how much faster is FastPiPo than the two reference libraries it reproduces bit for bit, ensemble-boxes 1.0.11 and supervision 0.32.3? Three levels, as always: kernel, full postprocess, end to end. `benchmarks/python/bench_v0_4.py` produces `v0_4.json`; `benchmarks/python/summarize_v0_4.py` renders the tables below.

**There is no speed gate for v0.4: correctness is the gate.** Before a result is timed, the script checks that the FastPiPo output equals the reference output (bit for bit; the benchmark inputs have distinct scores, and the script would also accept the same rows in another order. Since v0.6 the drop-in matches the reference's own order of tied scores, see `tests/python/golden/test_eb_ties_golden.py`). Every comparison here passed.

What was timed:

- Level 1, kernel: the cores. Where the reference has a separable kernel (`cpu_soft_nms_float`, `nms_float_fast`, supervision's IoU matrix plus decay) the table shows both; the WBF and NMW cores cannot be separated from the references' Python, so only FastPiPo's core is shown (the level 2 number is the comparison). The supervision soft-NMS kernel pair is not exactly like for like: supervision's number includes the dense IoU matrix and the `exp`, FastPiPo's is the sparse pair search and the sum (the `exp` runs in NumPy in the full call).
- Level 2, full postprocess: each `fastpipo.ensemble_boxes` function against `ensemble_boxes` (numba warmed up by one untimed call), and `fastpipo.supervision.box_soft_non_max_suppression`, `with_soft_nms` and `box_weighted_box_fusion` against supervision. Inputs: `ensemble_lists` (synthetic, 3 models, 3 classes) and `clustered` (synthetic dense clusters, split across 3 models for ensemble-boxes). Box counts are the total over models. A reference call that takes more than 60 s is not repeated: supervision's soft-NMS builds a dense N×N matrix and needed 116 to 208 s at 20,000 boxes (the kernel table still times its IoU-matrix kernel).
- Level 3, end to end, on the 8 VisDrone val images with the most boxes (ranked by one pass of `visdrone-yolo26n`, imgsz 1280, conf 0.1, Ultralytics `max_det` 3000; the default of 300 would cap every dense image). The weights and images are not in the repository (the weights are AGPL-3.0). 3a: test-time augmentation with three passes (original, horizontal flip, 1.25× resize), boxes normalized, fused with `weighted_boxes_fusion`; `inference only` is the three passes. 3b: `InferenceSlicer(overlap_filter=NONE)` (640 px tiles, 20% overlap, imgsz 640, batch 8) followed by soft-NMS or WBF; `slicer alone` is the slicer with no filter, and the last column is the array-native path (tile loop with `fpp.tile_grid` / `crop_tiles`, then `merge_tiles(method="wbf")`, no `Detections` objects).

Median (p95) in ms, variants of one case timed interleaved (7 repeats end to end, 11 at levels 1 and 2, fewer where one call takes seconds). Ratios are of medians.

### Level 2, ensemble_lists: ensemble-boxes functions (reference / FastPiPo, ms, median (p95))

| Boxes | WBF | NMW | soft-NMS | NMS | experimental WBF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 498 | 6.79 (7.39) / 1.33 (1.45) = **5.11×** | 14.6 (19.8) / 1.37 (1.57) = **10.7×** | 11.4 (11.8) / 0.80 (0.87) = **14.2×** | 1.15 (1.29) / 0.73 (0.81) = **1.59×** | 6.95 (7.21) / 4.31 (4.37) = **1.61×** |
| 999 | 13.8 (14.8) / 1.74 (1.82) = **7.95×** | 47.5 (48.2) / 1.64 (1.74) = **29.1×** | 23.6 (23.9) / 1.40 (1.48) = **16.8×** | 2.28 (2.37) / 1.09 (1.25) = **2.09×** | 16.9 (17.4) / 7.97 (8.20) = **2.12×** |
| 1998 | 27.8 (28.6) / 2.46 (2.53) = **11.3×** | 173.7 (175.1) / 2.43 (2.52) = **71.6×** | 52.0 (53.6) / 2.71 (2.93) = **19.2×** | 5.83 (5.96) / 2.05 (2.11) = **2.84×** | 49.1 (50.8) / 14.3 (14.7) = **3.44×** |
| 4998 | 75.0 (77.9) / 4.80 (4.96) = **15.6×** | 1041.0 (1064.8) / 4.67 (4.76) = **223.0×** | 168.8 (182.2) / 10.2 (11.0) = **16.6×** | 26.9 (27.3) / 6.93 (7.22) = **3.88×** | 384.7 (387.7) / 34.9 (37.9) = **11.0×** |
| 19998 | 429.8 (438.4) / 22.7 (23.9) = **19.0×** | 15155.2 (15293.9) / 22.5 (24.3) = **672.7×** | 1383.6 (1399.3) / 162.4 (164.5) = **8.52×** | 313.4 (317.5) / 96.8 (101.8) = **3.24×** | skipped |

### Level 2, ensemble_lists: supervision functions (supervision / FastPiPo, ms)

| Boxes | soft-NMS array | `with_soft_nms` | WBF array |
| --- | ---: | ---: | ---: |
| 498 | 10.9 (11.4) / 0.64 (0.76) = **17.2×** | 10.9 (16.6) / 0.70 (0.75) = **15.6×** | 27.9 (28.9) / 0.82 (1.01) = **34.0×** |
| 999 | 44.5 (45.5) / 1.19 (1.23) = **37.4×** | 44.5 (44.7) / 1.22 (1.50) = **36.6×** | 56.3 (56.9) / 1.09 (1.29) = **51.6×** |
| 1998 | 170.4 (170.8) / 2.53 (2.67) = **67.4×** | 170.1 (172.3) / 2.58 (3.04) = **65.8×** | 116.0 (117.5) / 1.70 (1.73) = **68.4×** |
| 4998 | 1188.7 (1211.7) / 10.6 (10.9) = **112.2×** | 1188.1 (1192.4) / 11.3 (12.1) = **105.4×** | 310.3 (322.6) / 3.60 (3.84) = **86.1×** |
| 19998 | skipped | skipped | 1580.3 (1593.6) / 19.1 (19.7) = **82.9×** |

### Level 1, ensemble_lists: kernels (reference / FastPiPo, ms)

| Boxes | eb soft-NMS | eb NMS | sv soft-NMS (IoU matrix + decay / pairs + sum) | eb WBF core | NMW core | sv WBF core |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 498 | 11.1 (11.2) / 0.48 (0.53) = **23.0×** | 0.65 (0.85) / 0.26 (0.32) = **2.50×** | 11.6 (13.4) / 0.27 (0.30) = **43.2×** | 0.32 (0.52) | 0.30 (0.32) | 0.32 (0.34) |
| 999 | 23.3 (24.7) / 0.96 (1.09) = **24.2×** | 1.68 (2.04) / 0.55 (0.67) = **3.06×** | 42.5 (44.7) / 0.61 (0.63) = **69.6×** | 0.51 (0.66) | 0.46 (0.48) | 0.51 (0.56) |
| 1998 | 51.6 (52.9) / 2.33 (2.48) = **22.1×** | 5.01 (5.16) / 1.40 (1.50) = **3.57×** | 169.7 (173.8) / 1.65 (1.69) = **103.1×** | 0.95 (0.98) | 0.85 (0.97) | 0.97 (1.00) |
| 4998 | 167.8 (182.7) / 10.1 (11.2) = **16.6×** | 25.5 (25.9) / 6.29 (6.60) = **4.06×** | 1196.1 (1199.0) / 8.68 (9.03) = **137.7×** | 2.79 (3.22) | 2.50 (2.89) | 2.69 (3.02) |
| 19998 | 1384.7 (1468.4) / 142.5 (142.9) = **9.71×** | 308.2 (309.2) / 105.8 (108.9) = **2.91×** | 182838.9 (187500.2) / 140.3 (151.0) = **1303.4×** | 18.4 (18.6) | 16.7 (16.9) | 17.8 (25.7) |

Skipped: 19998 boxes post_ref_sv_soft_array: reference took 216 s (> 60 s); 19998 boxes post_ref_sv_with_soft_nms: reference took 283 s (> 60 s)

### Level 2, clustered: ensemble-boxes functions (reference / FastPiPo, ms, median (p95))

| Boxes | WBF | NMW | soft-NMS | NMS | experimental WBF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 | 6.91 (7.11) / 1.20 (1.26) = **5.75×** | 14.5 (16.1) / 1.20 (1.29) = **12.0×** | 11.1 (11.3) / 0.78 (0.82) = **14.2×** | 1.10 (1.12) / 0.71 (0.73) = **1.56×** | 7.12 (7.45) / 4.25 (4.66) = **1.68×** |
| 1000 | 13.9 (15.2) / 1.58 (1.87) = **8.80×** | 46.2 (47.1) / 1.56 (1.65) = **29.7×** | 23.2 (23.7) / 1.36 (1.40) = **17.1×** | 2.21 (2.34) / 1.04 (1.28) = **2.14×** | 16.7 (18.6) / 7.53 (7.72) = **2.21×** |
| 2000 | 27.6 (28.2) / 2.34 (2.43) = **11.8×** | 171.4 (186.0) / 2.30 (2.40) = **74.5×** | 51.1 (53.3) / 2.75 (2.93) = **18.6×** | 5.88 (6.00) / 2.13 (2.25) = **2.76×** | 49.2 (51.5) / 14.4 (15.7) = **3.42×** |
| 5000 | 76.2 (78.4) / 4.70 (4.80) = **16.2×** | 999.9 (1054.1) / 4.63 (5.11) = **216.1×** | 165.6 (173.7) / 10.2 (10.8) = **16.3×** | 26.1 (26.9) / 6.61 (6.84) = **3.96×** | 350.8 (361.8) / 34.9 (35.5) = **10.1×** |
| 20000 | 431.8 (442.3) / 22.0 (22.5) = **19.6×** | 15372.0 (15374.6) / 22.6 (27.2) = **680.0×** | 1435.8 (1535.5) / 160.9 (161.7) = **8.92×** | 325.9 (353.4) / 91.0 (98.8) = **3.58×** | skipped |

### Level 2, clustered: supervision functions (supervision / FastPiPo, ms)

| Boxes | soft-NMS array | `with_soft_nms` | WBF array |
| --- | ---: | ---: | ---: |
| 500 | 7.12 (9.78) / 0.73 (0.84) = **9.77×** | 7.09 (8.82) / 0.72 (0.81) = **9.85×** | 27.3 (28.7) / 0.74 (0.85) = **37.1×** |
| 1000 | 27.2 (31.9) / 1.19 (1.24) = **22.8×** | 27.1 (27.7) / 1.19 (1.24) = **22.7×** | 55.2 (57.1) / 1.04 (1.11) = **52.9×** |
| 2000 | 165.8 (169.3) / 2.46 (2.78) = **67.4×** | 169.0 (184.5) / 2.60 (2.82) = **64.9×** | 114.4 (129.3) / 1.57 (1.69) = **72.7×** |
| 5000 | 1188.1 (1194.0) / 9.05 (10.07) = **131.3×** | 1181.5 (1191.1) / 9.16 (9.26) = **128.9×** | 305.9 (314.7) / 3.61 (3.92) = **84.8×** |
| 20000 | skipped | skipped | 1611.4 (1626.7) / 19.2 (19.9) = **83.9×** |

### Level 1, clustered: kernels (reference / FastPiPo, ms)

| Boxes | eb soft-NMS | eb NMS | sv soft-NMS (IoU matrix + decay / pairs + sum) | eb WBF core | NMW core | sv WBF core |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 10.9 (11.4) / 0.45 (0.46) = **24.3×** | 0.63 (0.77) / 0.26 (0.33) = **2.47×** | 6.87 (8.56) / 0.28 (0.30) = **25.0×** | 0.25 (0.27) | 0.24 (0.26) | 0.26 (0.34) |
| 1000 | 22.9 (24.2) / 0.86 (0.90) = **26.6×** | 1.65 (1.73) / 0.50 (0.62) = **3.29×** | 27.0 (35.4) / 0.59 (0.62) = **45.9×** | 0.43 (0.50) | 0.41 (0.43) | 0.45 (0.59) |
| 2000 | 50.4 (52.6) / 2.25 (2.38) = **22.4×** | 5.01 (5.35) / 1.56 (1.68) = **3.21×** | 167.4 (170.2) / 1.73 (1.79) = **97.0×** | 0.84 (0.98) | 0.76 (0.83) | 0.88 (0.91) |
| 5000 | 163.8 (167.9) / 9.45 (9.55) = **17.3×** | 24.8 (25.5) / 5.98 (6.44) = **4.15×** | 1176.9 (1194.0) / 7.72 (8.15) = **152.5×** | 2.63 (2.74) | 2.32 (2.44) | 2.63 (2.86) |
| 20000 | 1399.3 (1435.1) / 147.9 (151.9) = **9.46×** | 319.1 (331.5) / 94.6 (101.2) = **3.37×** | 244255.4 (260580.1) / 125.5 (127.3) = **1947.0×** | 17.9 (17.9) | 16.1 (16.1) | 17.0 (17.0) |

Skipped: 20000 boxes post_ref_sv_soft_array: reference took 295 s (> 60 s); 20000 boxes post_ref_sv_with_soft_nms: reference took 336 s (> 60 s)

### Level 3a: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes WBF | + FastPiPo WBF | WBF alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0000295_02200_d_0000032 | 1521 | 49.9 (51.1) | 74.7 (76.1) | 52.2 (54.4) | 25.0 (25.6) / 2.28 (2.40) = **11.0×** |
| 0000295_02400_d_0000033 | 1475 | 50.5 (51.7) | 74.4 (76.4) | 52.1 (54.2) | 24.2 (26.8) / 2.21 (2.47) = **11.0×** |
| 0000295_02000_d_0000031 | 1115 | 49.6 (51.2) | 67.4 (70.3) | 51.6 (53.1) | 18.1 (18.4) / 1.94 (2.01) = **9.31×** |
| 0000295_01800_d_0000030 | 1009 | 49.4 (51.3) | 66.0 (69.4) | 51.2 (52.0) | 16.5 (16.9) / 1.89 (1.98) = **8.73×** |
| 0000291_05201_d_0000893 | 915 | 49.6 (50.7) | 64.8 (68.0) | 52.0 (52.4) | 14.9 (15.9) / 1.76 (1.85) = **8.48×** |
| 0000295_01600_d_0000029 | 858 | 49.6 (50.8) | 63.3 (69.0) | 51.4 (58.3) | 14.1 (14.5) / 1.83 (1.91) = **7.69×** |
| 0000291_01201_d_0000874 | 803 | 49.2 (51.9) | 63.0 (64.7) | 50.8 (54.4) | 13.1 (14.0) / 1.74 (2.04) = **7.53×** |
| 0000295_01400_d_0000028 | 786 | 49.2 (50.6) | 62.4 (62.9) | 50.7 (52.1) | 13.0 (13.3) / 1.60 (1.74) = **8.11×** |

### Level 3b: `InferenceSlicer(overlap_filter=NONE)` plus post-processing, end to end (ms, median (p95))

| Image | Raw boxes | slicer alone | soft-NMS sv / FastPiPo | WBF sv / FastPiPo | array-native tiles + `merge_tiles` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0000295_02200_d_0000032 | 1683 | 26.3 (26.4) | 136.5 (138.7) / 28.4 (29.0) = **4.80×** | 146.1 (148.9) / 27.6 (28.1) = **5.29×** | 25.5 (25.6) |
| 0000295_02400_d_0000033 | 1565 | 26.1 (27.6) | 118.5 (124.3) / 27.8 (28.5) = **4.26×** | 136.3 (141.8) / 27.6 (27.7) = **4.94×** | 25.4 (26.1) |
| 0000295_02000_d_0000031 | 1399 | 26.0 (26.4) | 100.4 (104.9) / 27.6 (27.9) = **3.64×** | 124.6 (126.1) / 27.3 (27.8) = **4.56×** | 25.1 (25.3) |
| 0000295_01800_d_0000030 | 1188 | 25.7 (26.2) | 80.8 (82.8) / 27.1 (27.3) = **2.98×** | 108.9 (111.9) / 27.0 (30.0) = **4.04×** | 24.9 (25.2) |
| 0000291_05201_d_0000893 | 891 | 25.7 (26.4) | 46.7 (47.2) / 26.7 (26.9) = **1.75×** | 87.4 (89.2) / 26.5 (26.7) = **3.30×** | 24.6 (24.7) |
| 0000295_01600_d_0000029 | 943 | 25.4 (25.4) | 49.6 (51.1) / 26.6 (27.5) = **1.86×** | 91.4 (92.1) / 26.5 (26.7) = **3.44×** | 24.5 (24.7) |
| 0000291_01201_d_0000874 | 630 | 25.3 (25.7) | 35.4 (36.1) / 26.1 (26.3) = **1.36×** | 69.2 (69.5) / 26.1 (26.7) = **2.65×** | 24.3 (24.8) |
| 0000295_01400_d_0000028 | 847 | 25.3 (25.4) | 44.8 (45.1) / 26.4 (26.8) = **1.70×** | 84.3 (86.2) / 26.3 (26.7) = **3.21×** | 24.4 (24.5) |

Agreement: every timed result equal to the reference

## Findings

- **ensemble-boxes functions** (level 2): WBF is 5× faster at 500 boxes and 16 to 20× at 5,000 to 20,000; NMW is 11× to 680× faster, because the reference's per-cluster Python loop is quadratic (15.2 s against 23 ms at 20,000 boxes); soft-NMS is 8.5 to 19×; NMS is 1.6 to 4×. The experimental WBF is 1.6× at 500 boxes and 10× at 5,000 (the reference builds an N×N matrix; skipped above 5,000 boxes).
- **supervision functions**: `box_weighted_box_fusion` is 34 to 37× at 500 boxes and 83 to 86× from 5,000 boxes; soft-NMS (array function and `with_soft_nms`) is 10 to 17× at 500 boxes and 105 to 131× at 5,000 boxes. At 20,000 boxes supervision's soft-NMS takes several minutes and a dense IoU matrix of several GB. The kernel table shows 183 to 244 s for its IoU-matrix kernel against 0.13 to 0.14 s for FastPiPo's pair search and sum (the full FastPiPo call was not timed at this size, because the reference call was skipped).
- **Level 3a, TTA**: the fusion step goes from 13 to 25 ms to 1.6 to 2.3 ms (7.5× to 11×). Against three passes of a small model (about 50 ms) that is 12 to 23 ms off an end-to-end time of 62 to 75 ms: 1.2× to 1.45× faster per image, the most on the densest images.
- **Level 3b, slicer**: soft-NMS with the adapter is 1.4× to 4.8× faster end to end than the same slicer followed by `Detections.with_soft_nms`, and WBF 2.7× to 5.3×. The post-processing of FastPiPo adds 0.8 to 2 ms to the slicer; the gain depends on the box count (1.4× at 630 boxes, 4.8× at 1,683). The array-native path is as fast as the slicer alone (slightly faster, because it creates no `Detections`).
- Where the gain is small: on images with a few hundred boxes the references finish within tens of milliseconds, and inference dominates. NMS (the ensemble-boxes one) is the least improved function, as with the other NMS implementations (`powerboxes` and numba are already fast there); FastPiPo does not claim to be a fast NMS.

## Limits

- One machine (Intel Xeon Gold 5218, 64 logical CPUs, Quadro RTX 8000 shared with other jobs, load average about 2), one small VisDrone-trained model (`visdrone-yolo26n`), 8 images of 765×1360 pixels, synthetic data for levels 1 and 2. Not final numbers; the plan is to repeat on other machines and on the CI runners.
- The soft-NMS and WBF references are Python and NumPy; the ratios say how much faster FastPiPo's C++ is than that Python, not than a hypothetical optimized implementation.
- The TTA recipe is one of many (three passes, conf 0.1, `skip_box_thr` 0.1, IoU 0.55). Larger models make inference more expensive and the fusion share smaller.
- GPU numbers use torch 2.11.0 (the newest that runs on this driver; the 2.13.0 pin of `requirements-bench.txt` does not).

## Environment

Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz (64 logical CPUs), Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12.16, Quadro RTX 8000. numba threads 64, torch threads 32, FastPiPo single-threaded. Libraries: ensemble-boxes 1.0.11, supervision 0.32.3, numba 0.68.1, numpy 2.5.4, torch 2.11.0+cu126, ultralytics 8.4.222, FastPiPo 0.6.0 at commit `fc4d6e0` (re-run on 5 Dec 2026 after the tie-order change of the drop-in; the first run of 2 Dec 2026 was at `c54ea46`). The machine is shared: in the first run of this re-run supervision's soft-NMS took 3.4 s at 5,000 boxes on one dataset where the repeat took 1.2 s, so that row was repeated (see `config.note`); expect differences of tens of percent between runs. Dataset: VisDrone2019-DET val (Du et al., "VisDrone-DET2019: The Vision Meets Drone Object Detection in Image Challenge Results", ICCVW 2019), used for benchmarking and not redistributed.

Reproduce:

```bash
python benchmarks/python/bench_v0_4.py --repeats 11 --e2e-repeats 7 --out benchmarks/results/v0.4/v0_4.json
python benchmarks/python/summarize_v0_4.py benchmarks/results/v0.4/v0_4.json
```

The committed JSON is one invocation, except one repeated row (`config.note`).
