# v0.4 benchmarks: soft-NMS, weighted box fusion and the ensemble-boxes drop-in

Question: how much faster is FastPiPo than the two reference libraries it reproduces bit for bit, ensemble-boxes 1.0.11 and supervision 0.32.3? Three levels, as always: kernel, full postprocess, end to end. `benchmarks/python/bench_v0_4.py` produces `v0_4.json`; `benchmarks/python/summarize_v0_4.py` renders the tables below.

**There is no speed gate for v0.4: correctness is the gate.** Before a result is timed, the script checks that the FastPiPo output equals the reference output (bit for bit, or as a set of rows when the scores tie, because both references order ties with an unstable sort). Every comparison here passed.

What was timed:

- Level 1, kernel: the cores. Where the reference has a separable kernel (`cpu_soft_nms_float`, `nms_float_fast`, supervision's IoU matrix plus decay) the table shows both; the WBF and NMW cores cannot be separated from the references' Python, so only FastPiPo's core is shown (the level 2 number is the comparison). The supervision soft-NMS kernel pair is not exactly like for like: supervision's number includes the dense IoU matrix and the `exp`, FastPiPo's is the sparse pair search and the sum (the `exp` runs in NumPy in the full call).
- Level 2, full postprocess: each `fastpipo.ensemble_boxes` function against `ensemble_boxes` (numba warmed up by one untimed call), and `fastpipo.supervision.box_soft_non_max_suppression`, `with_soft_nms` and `box_weighted_box_fusion` against supervision. Inputs: `ensemble_lists` (synthetic, 3 models, 3 classes) and `clustered` (synthetic dense clusters, split across 3 models for ensemble-boxes). Box counts are the total over models. A reference call that takes more than 60 s is not repeated: supervision's soft-NMS builds a dense N×N matrix and needed 116 to 208 s at 20,000 boxes (the kernel table still times its IoU-matrix kernel).
- Level 3, end to end, on the 8 VisDrone val images with the most boxes (ranked by one pass of `visdrone-yolo26n`, imgsz 1280, conf 0.1, Ultralytics `max_det` 3000; the default of 300 would cap every dense image). The weights and images are not in the repository (the weights are AGPL-3.0). 3a: test-time augmentation with three passes (original, horizontal flip, 1.25× resize), boxes normalized, fused with `weighted_boxes_fusion`; `inference only` is the three passes. 3b: `InferenceSlicer(overlap_filter=NONE)` (640 px tiles, 20% overlap, imgsz 640, batch 8) followed by soft-NMS or WBF; `slicer alone` is the slicer with no filter, and the last column is the array-native path (tile loop with `fpp.tile_grid` / `crop_tiles`, then `merge_tiles(method="wbf")`, no `Detections` objects).

Median (p95) in ms, variants of one case timed interleaved (7 repeats end to end, 11 at levels 1 and 2, fewer where one call takes seconds). Ratios are of medians.

### Level 2, ensemble_lists: ensemble-boxes functions (reference / FastPiPo, ms, median (p95))

| Boxes | WBF | NMW | soft-NMS | NMS | experimental WBF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 498 | 6.64 (9.48) / 1.27 (1.42) = **5.22×** | 14.1 (15.7) / 1.24 (1.44) = **11.4×** | 11.2 (11.8) / 0.77 (0.82) = **14.7×** | 1.11 (1.26) / 0.63 (0.69) = **1.77×** | 6.70 (7.01) / 4.26 (4.42) = **1.57×** |
| 999 | 13.1 (13.3) / 1.76 (2.43) = **7.48×** | 47.8 (48.9) / 1.75 (1.90) = **27.3×** | 23.3 (24.1) / 1.35 (1.44) = **17.2×** | 2.23 (2.36) / 0.99 (1.11) = **2.24×** | 16.6 (17.6) / 7.67 (7.89) = **2.16×** |
| 1998 | 26.7 (27.3) / 2.74 (2.91) = **9.72×** | 176.1 (185.2) / 2.64 (2.75) = **66.8×** | 51.8 (54.9) / 2.67 (2.80) = **19.4×** | 5.73 (5.84) / 2.00 (2.08) = **2.87×** | 49.1 (49.8) / 14.7 (15.0) = **3.35×** |
| 4998 | 73.7 (78.9) / 5.93 (6.19) = **12.4×** | 1038.9 (1062.5) / 5.54 (5.70) = **187.6×** | 169.3 (186.6) / 9.84 (11.10) = **17.2×** | 26.4 (27.0) / 6.87 (7.13) = **3.84×** | 356.8 (376.6) / 35.9 (41.4) = **9.93×** |
| 19998 | 418.6 (426.5) / 30.1 (36.9) = **13.9×** | 15529.4 (15583.3) / 26.3 (26.6) = **591.2×** | 1373.6 (1378.3) / 158.7 (159.4) = **8.66×** | 307.3 (315.6) / 100.5 (103.0) = **3.06×** | skipped |

### Level 2, ensemble_lists: supervision functions (supervision / FastPiPo, ms)

| Boxes | soft-NMS array | `with_soft_nms` | WBF array |
| --- | ---: | ---: | ---: |
| 498 | 11.5 (11.7) / 0.63 (0.66) = **18.0×** | 11.5 (12.3) / 0.69 (0.72) = **16.8×** | 27.8 (41.9) / 0.74 (0.88) = **37.6×** |
| 999 | 43.6 (44.9) / 1.15 (1.21) = **37.8×** | 42.5 (43.5) / 1.20 (1.28) = **35.3×** | 55.3 (57.4) / 1.01 (1.05) = **54.8×** |
| 1998 | 169.2 (175.1) / 2.41 (2.57) = **70.3×** | 171.6 (184.9) / 2.49 (2.61) = **68.8×** | 115.1 (117.5) / 1.56 (1.69) = **74.0×** |
| 4998 | 1174.2 (1179.9) / 10.4 (10.8) = **113.2×** | 1166.2 (1173.0) / 9.63 (9.83) = **121.1×** | 310.2 (314.7) / 3.36 (3.48) = **92.2×** |
| 19998 | skipped | skipped | 1596.5 (1603.3) / 18.6 (19.6) = **86.1×** |

### Level 1, ensemble_lists: kernels (reference / FastPiPo, ms)

| Boxes | eb soft-NMS | eb NMS | sv soft-NMS (IoU matrix + decay / pairs + sum) | eb WBF core | NMW core | sv WBF core |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 498 | 11.1 (11.9) / 0.48 (5.18) = **23.2×** | 0.66 (0.86) / 0.26 (0.31) = **2.53×** | 11.4 (13.5) / 0.27 (0.30) = **42.6×** | 0.29 (0.37) | 0.27 (0.31) | 0.29 (0.35) |
| 999 | 23.1 (27.6) / 0.91 (1.14) = **25.4×** | 1.60 (2.13) / 0.53 (0.63) = **3.01×** | 43.1 (45.9) / 0.60 (0.65) = **72.0×** | 0.46 (0.49) | 0.43 (0.51) | 0.46 (0.47) |
| 1998 | 52.0 (53.6) / 2.22 (2.36) = **23.5×** | 4.94 (5.01) / 1.44 (1.51) = **3.42×** | 167.4 (170.7) / 1.52 (1.78) = **109.7×** | 0.85 (1.04) | 0.77 (0.86) | 0.85 (0.88) |
| 4998 | 165.5 (175.9) / 10.0 (10.9) = **16.5×** | 25.3 (26.4) / 6.25 (6.37) = **4.04×** | 1165.7 (1173.9) / 8.72 (8.94) = **133.6×** | 2.40 (2.49) | 2.07 (2.15) | 2.45 (2.65) |
| 19998 | 1383.9 (1395.9) / 142.5 (150.8) = **9.71×** | 305.7 (307.0) / 109.0 (116.3) = **2.80×** | 104014.4 (110456.8) / 133.8 (158.1) = **777.6×** | 19.1 (19.3) | 14.5 (14.7) | 16.1 (17.5) |

Skipped: 19998 boxes post_ref_sv_soft_array: reference took 122 s (> 60 s); 19998 boxes post_ref_sv_with_soft_nms: reference took 116 s (> 60 s)

### Level 2, clustered: ensemble-boxes functions (reference / FastPiPo, ms, median (p95))

| Boxes | WBF | NMW | soft-NMS | NMS | experimental WBF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 | 6.77 (6.84) / 1.21 (1.28) = **5.61×** | 14.3 (14.8) / 1.18 (1.27) = **12.1×** | 11.3 (11.8) / 0.77 (0.80) = **14.6×** | 1.10 (1.33) / 0.64 (0.68) = **1.71×** | 6.80 (7.07) / 4.34 (4.39) = **1.57×** |
| 1000 | 13.2 (13.5) / 1.76 (1.89) = **7.49×** | 47.2 (51.7) / 1.66 (1.83) = **28.3×** | 23.4 (25.1) / 1.27 (1.33) = **18.4×** | 2.19 (2.37) / 0.97 (1.01) = **2.25×** | 16.2 (17.0) / 7.62 (8.04) = **2.12×** |
| 2000 | 27.0 (27.6) / 2.64 (4.25) = **10.2×** | 177.5 (189.5) / 2.55 (2.63) = **69.7×** | 51.4 (53.1) / 2.81 (3.30) = **18.3×** | 5.78 (6.10) / 2.21 (2.68) = **2.61×** | 48.8 (52.9) / 15.2 (20.6) = **3.21×** |
| 5000 | 75.2 (93.1) / 5.66 (5.91) = **13.3×** | 1025.7 (1038.8) / 5.49 (6.49) = **186.8×** | 164.2 (179.9) / 10.0 (10.1) = **16.4×** | 26.1 (26.9) / 6.61 (7.53) = **3.94×** | 351.0 (368.9) / 35.9 (37.6) = **9.77×** |
| 20000 | 426.0 (446.4) / 28.6 (30.8) = **14.9×** | 15463.1 (15568.5) / 25.8 (26.3) = **598.5×** | 1368.5 (1390.0) / 151.4 (154.2) = **9.04×** | 319.7 (322.1) / 90.6 (92.0) = **3.53×** | skipped |

### Level 2, clustered: supervision functions (supervision / FastPiPo, ms)

| Boxes | soft-NMS array | `with_soft_nms` | WBF array |
| --- | ---: | ---: | ---: |
| 500 | 6.85 (7.14) / 0.69 (0.77) = **9.93×** | 6.90 (7.01) / 0.73 (0.78) = **9.50×** | 28.0 (28.7) / 0.71 (0.75) = **39.4×** |
| 1000 | 26.6 (27.3) / 1.13 (1.21) = **23.5×** | 26.8 (27.1) / 1.17 (1.23) = **22.9×** | 55.5 (56.8) / 0.97 (1.04) = **57.1×** |
| 2000 | 165.7 (167.4) / 2.51 (2.60) = **66.1×** | 166.9 (173.2) / 2.52 (2.68) = **66.1×** | 115.5 (125.8) / 1.51 (1.82) = **76.6×** |
| 5000 | 1180.9 (1188.4) / 8.90 (9.00) = **132.7×** | 1187.0 (1190.4) / 9.29 (9.79) = **127.8×** | 312.9 (332.7) / 3.55 (3.72) = **88.0×** |
| 20000 | skipped | skipped | 1599.4 (1614.6) / 18.7 (18.9) = **85.6×** |

### Level 1, clustered: kernels (reference / FastPiPo, ms)

| Boxes | eb soft-NMS | eb NMS | sv soft-NMS (IoU matrix + decay / pairs + sum) | eb WBF core | NMW core | sv WBF core |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 11.0 (11.7) / 0.46 (0.49) = **23.8×** | 0.60 (0.62) / 0.28 (0.31) = **2.14×** | 6.70 (6.95) / 0.27 (0.29) = **24.6×** | 0.22 (0.24) | 0.22 (0.25) | 0.24 (0.26) |
| 1000 | 23.4 (23.7) / 0.87 (0.93) = **26.8×** | 1.60 (1.65) / 0.55 (0.64) = **2.90×** | 26.7 (27.4) / 0.58 (0.62) = **46.2×** | 0.39 (0.42) | 0.36 (0.37) | 0.40 (0.48) |
| 2000 | 51.1 (68.4) / 2.40 (2.62) = **21.3×** | 5.19 (5.67) / 1.69 (1.82) = **3.08×** | 165.8 (175.6) / 1.72 (1.86) = **96.6×** | 0.89 (1.23) | 0.70 (0.79) | 0.85 (1.83) |
| 5000 | 167.6 (181.3) / 9.48 (9.77) = **17.7×** | 24.6 (27.2) / 6.08 (6.17) = **4.05×** | 1177.5 (1188.9) / 7.48 (10.30) = **157.5×** | 2.50 (2.69) | 2.13 (2.39) | 2.51 (3.51) |
| 20000 | 1378.3 (1378.4) / 144.2 (145.1) = **9.56×** | 317.7 (321.5) / 102.0 (122.8) = **3.11×** | 179462.6 (186264.9) / 121.7 (129.8) = **1474.4×** | 18.1 (18.3) | 14.4 (16.6) | 16.4 (18.9) |

Skipped: 20000 boxes post_ref_sv_soft_array: reference took 186 s (> 60 s); 20000 boxes post_ref_sv_with_soft_nms: reference took 208 s (> 60 s)

### Level 3a: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes WBF | + FastPiPo WBF | WBF alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0000295_02200_d_0000032 | 1521 | 46.5 (49.0) | 68.4 (74.6) | 47.3 (50.9) | 21.0 (21.5) / 2.39 (2.53) = **8.76×** |
| 0000295_02400_d_0000033 | 1475 | 42.9 (43.5) | 62.7 (63.7) | 44.7 (46.2) | 19.9 (21.0) / 2.24 (2.45) = **8.86×** |
| 0000295_02000_d_0000031 | 1115 | 42.4 (42.9) | 57.2 (58.1) | 44.2 (45.7) | 15.1 (15.7) / 1.90 (2.03) = **7.96×** |
| 0000295_01800_d_0000030 | 1009 | 42.8 (43.4) | 56.1 (56.9) | 44.7 (46.4) | 13.7 (14.5) / 1.85 (1.95) = **7.39×** |
| 0000291_05201_d_0000893 | 915 | 42.4 (43.0) | 54.4 (56.6) | 43.8 (47.5) | 12.8 (14.8) / 1.82 (1.92) = **7.04×** |
| 0000295_01600_d_0000029 | 858 | 42.8 (43.8) | 54.0 (54.1) | 44.3 (47.1) | 11.7 (11.9) / 1.72 (1.82) = **6.78×** |
| 0000291_01201_d_0000874 | 803 | 42.0 (43.5) | 53.1 (57.2) | 44.1 (44.8) | 10.8 (12.9) / 1.65 (1.71) = **6.52×** |
| 0000295_01400_d_0000028 | 786 | 42.7 (43.1) | 53.2 (54.1) | 44.7 (45.5) | 10.8 (11.0) / 1.60 (1.66) = **6.73×** |

### Level 3b: `InferenceSlicer(overlap_filter=NONE)` plus post-processing, end to end (ms, median (p95))

| Image | Raw boxes | slicer alone | soft-NMS sv / FastPiPo | WBF sv / FastPiPo | array-native tiles + `merge_tiles` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0000295_02200_d_0000032 | 1683 | 24.3 (24.5) | 132.2 (136.9) / 26.3 (26.8) = **5.02×** | 125.0 (128.8) / 25.6 (25.8) = **4.88×** | 23.6 (24.2) |
| 0000295_02400_d_0000033 | 1565 | 24.2 (24.7) | 117.2 (118.1) / 26.0 (26.1) = **4.52×** | 118.6 (124.0) / 25.6 (27.3) = **4.64×** | 23.6 (23.7) |
| 0000295_02000_d_0000031 | 1399 | 24.0 (30.4) | 95.8 (97.1) / 25.7 (25.9) = **3.72×** | 106.9 (108.0) / 25.1 (26.4) = **4.26×** | 23.2 (25.1) |
| 0000295_01800_d_0000030 | 1188 | 23.7 (25.5) | 75.9 (76.8) / 25.1 (25.3) = **3.02×** | 93.9 (102.4) / 24.9 (25.0) = **3.77×** | 22.9 (23.4) |
| 0000291_05201_d_0000893 | 891 | 23.7 (24.2) | 45.2 (45.5) / 24.7 (24.8) = **1.83×** | 76.7 (79.0) / 24.6 (24.8) = **3.12×** | 22.7 (22.9) |
| 0000295_01600_d_0000029 | 943 | 23.6 (23.7) | 59.1 (59.8) / 25.0 (25.1) = **2.36×** | 78.8 (83.3) / 24.5 (25.1) = **3.21×** | 22.8 (23.5) |
| 0000291_01201_d_0000874 | 630 | 23.4 (23.5) | 33.6 (33.8) / 24.0 (24.2) = **1.40×** | 60.3 (62.4) / 24.0 (24.2) = **2.51×** | 22.5 (23.0) |
| 0000295_01400_d_0000028 | 847 | 23.5 (23.7) | 42.9 (43.8) / 24.5 (25.0) = **1.75×** | 74.1 (75.0) / 24.5 (24.6) = **3.03×** | 22.6 (22.9) |

Agreement: every timed result equal to the reference

## Findings

- **ensemble-boxes functions** (level 2): WBF is 5× faster at 500 boxes and 12 to 15× at 5,000 to 20,000; NMW is 11× to nearly 600× faster, because the reference's per-cluster Python loop is quadratic (15.5 s against 26 ms at 20,000 boxes); soft-NMS is 9 to 19×; NMS is 1.7 to 4×. The experimental WBF is 1.6× at 500 boxes and 10× at 5,000 (the reference builds an N×N matrix; skipped above 5,000 boxes).
- **supervision functions**: `box_weighted_box_fusion` is 38× at 500 boxes and 86 to 92× from 5,000 boxes; soft-NMS (array function and `with_soft_nms`) is 10 to 18× at 500 boxes and 113 to 133× at 5,000 boxes. At 20,000 boxes supervision's soft-NMS takes two to three minutes and a dense IoU matrix of several GB. The kernel table shows 104 to 179 s for its IoU-matrix kernel against 0.12 to 0.13 s for FastPiPo's pair search and sum (the full FastPiPo call was not timed at this size, because the reference call was skipped).
- **Level 3a, TTA**: the fusion step goes from 11 to 21 ms to 1.6 to 2.4 ms (6.5× to 8.9×). Against three passes of a small model (about 43 ms) that is 9 to 21 ms off an end-to-end time of 53 to 68 ms: 1.2× to 1.45× faster per image, the most on the densest images.
- **Level 3b, slicer**: soft-NMS with the adapter is 1.4× to 5× faster end to end than the same slicer followed by `Detections.with_soft_nms`, and WBF 2.5× to 4.9×. The post-processing of FastPiPo adds 0.5 to 2 ms to the slicer; the gain depends on the box count (1.4× at 630 boxes, 5× at 1,683). The array-native path is as fast as the slicer alone (slightly faster, because it creates no `Detections`).
- Where the gain is small: on images with a few hundred boxes the references finish within tens of milliseconds, and inference dominates. NMS (the ensemble-boxes one) is the least improved function, as with the other NMS implementations (`powerboxes` and numba are already fast there); FastPiPo does not claim to be a fast NMS.

## Limits

- One machine (Intel Xeon Gold 5218, 64 logical CPUs, Quadro RTX 8000 shared with other jobs, load average about 2), one small VisDrone-trained model (`visdrone-yolo26n`), 8 images of 765×1360 pixels, synthetic data for levels 1 and 2. Not final numbers; the plan is to repeat on other machines and on the CI runners.
- The soft-NMS and WBF references are Python and NumPy; the ratios say how much faster FastPiPo's C++ is than that Python, not than a hypothetical optimized implementation.
- The TTA recipe is one of many (three passes, conf 0.1, `skip_box_thr` 0.1, IoU 0.55). Larger models make inference more expensive and the fusion share smaller.
- GPU numbers use torch 2.11.0 (the newest that runs on this driver; the 2.13.0 pin of `requirements-bench.txt` does not).

## Environment

Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz (64 logical CPUs), Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12.16, Quadro RTX 8000. numba threads 64, torch threads 32, FastPiPo single-threaded. Libraries: ensemble-boxes 1.0.11, supervision 0.32.3, numba 0.68.1, numpy 2.5.4, torch 2.11.0+cu126, ultralytics 8.4.222, FastPiPo at commit `c54ea46` (version string 0.3.0 before the 0.4.0 bump). Dataset: VisDrone2019-DET val (Du et al., "VisDrone-DET2019: The Vision Meets Drone Object Detection in Image Challenge Results", ICCVW 2019), used for benchmarking and not redistributed.

Reproduce:

```bash
python benchmarks/python/bench_v0_4.py --repeats 11 --e2e-repeats 7 --out benchmarks/results/v0.4/v0_4.json
python benchmarks/python/summarize_v0_4.py benchmarks/results/v0.4/v0_4.json
```

The committed JSON merges two invocations (the synthetic levels, and the end-to-end levels with `--skip-synthetic`); see `config.note`.
