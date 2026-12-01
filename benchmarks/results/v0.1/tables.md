### Levels 1 and 2: SAHI numba vs FastPiPo (median ms, IoS 0.5, class-aware)

L1 = SAHI numba kernel (phase 1 only) / `fpp_array` (phase 1 and 2). L2 adapter = SAHI numba full / `FastGreedyNMMPostprocess`. L2 array = SAHI numba full / `fpp_array`. "vs auto" = SAHI auto full (torchvision on GPU) / adapter.

| Case | N | SAHI kernel | fpp_array | L1 | SAHI full | adapter | L2 adapter | L2 array | SAHI auto full | vs auto | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 0.97 | 0.42 | 2.3× | 10.2 | 1.77 | 5.8× | 24× | 13.8 | 7.8× |  |
| uniform_1000 | 1,000 | 1.86 | 0.57 | 3.3× | 21.1 | 2.96 | 7.1× | 37× | 25.3 | 8.6× |  |
| uniform_2000 | 2,000 | 4.09 | 0.93 | 4.4× | 41.8 | 5.10 | 8.2× | 45× | 50.1 | 9.8× |  |
| uniform_5000 | 5,000 | 14.98 | 1.82 | 8.3× | 109.9 | 11.47 | 9.6× | 61× | 144.7 | 12.6× |  |
| uniform_20000 | 19,995 | 145.61 | 6.85 | 21.3× | 568.0 | 43.59 | 13.0× | 83× | 562.4 | 12.9× |  |
| seam_500 | 500 | 1.00 | 0.44 | 2.3× | 8.3 | 1.76 | 4.8× | 19× | 12.5 | 7.1× |  |
| seam_1000 | 1,000 | 2.13 | 0.59 | 3.6× | 16.6 | 3.01 | 5.5× | 28× | 22.4 | 7.5× | pass (≥2.0×) |
| seam_2000 | 2,000 | 4.97 | 0.97 | 5.1× | 33.1 | 5.21 | 6.4× | 34× | 44.3 | 8.5× | pass (≥2.0×) |
| seam_5000 | 5,000 | 20.21 | 1.95 | 10.4× | 94.2 | 11.93 | 7.9× | 48× | 138.2 | 11.6× | pass (≥2.0×) |
| seam_20000 | 19,996 | 145.88 | 7.60 | 19.2× | 484.5 | 45.39 | 10.7× | 64× | 472.2 | 10.4× | pass (≥2.0×) |
| clustered_500 | 499 | 0.91 | 0.43 | 2.1× | 10.7 | 1.74 | 6.1× | 25× | 13.9 | 8.0× | pass (≥1.0×) |
| clustered_1000 | 1,000 | 1.77 | 0.63 | 2.8× | 21.2 | 2.89 | 7.3× | 34× | 26.3 | 9.1× | pass (≥1.0×) |
| clustered_2000 | 2,000 | 3.70 | 1.02 | 3.6× | 44.5 | 4.81 | 9.3× | 44× | 52.7 | 10.9× | pass (≥1.0×) |
| clustered_5000 | 4,997 | 11.02 | 2.09 | 5.3× | 114.8 | 9.60 | 12.0× | 55× | 146.7 | 15.3× | pass (≥1.0×) |
| clustered_20000 | 19,936 | 97.61 | 8.19 | 11.9× | 548.5 | 33.28 | 16.5× | 67× | 705.3 | 21.2× | pass (≥1.0×) |
| mixed_scale_500 | 500 | 0.93 | 0.47 | 2.0× | 10.8 | 1.72 | 6.2× | 23× | 13.7 | 8.0× |  |
| mixed_scale_1000 | 1,000 | 1.64 | 0.73 | 2.2× | 22.0 | 2.78 | 7.9× | 30× | 26.5 | 9.6× |  |
| mixed_scale_2000 | 2,000 | 3.28 | 1.12 | 2.9× | 45.6 | 4.29 | 10.6× | 41× | 52.8 | 12.3× |  |
| mixed_scale_5000 | 4,997 | 9.77 | 2.26 | 4.3× | 115.3 | 9.30 | 12.4× | 51× | 148.0 | 15.9× |  |
| mixed_scale_20000 | 19,953 | 83.60 | 8.85 | 9.4× | 573.2 | 31.51 | 18.2× | 65× | 766.7 | 24.3× |  |
| real_0000129_02411_d_0000138 | 611 | 1.32 | 0.46 | 2.9× | 11.5 | 1.98 | 5.8× | 25× | 18.3 | 9.3× |  |
| real_0000295_02000_d_0000031 | 1,309 | 2.64 | 0.76 | 3.5× | 27.0 | 3.50 | 7.7× | 35× | 35.9 | 10.3× | pass (≥2.0×) |
| real_0000333_02157_d_0000012 | 210 | 0.65 | 0.33 | 2.0× | 4.2 | 0.93 | 4.6× | 13× | 8.3 | 8.9× |  |
| real_visdrone_mosaic_2x2 | 3,161 | 8.53 | 1.39 | 6.1× | 59.1 | 7.65 | 7.7× | 42× | 82.2 | 10.7× | pass (≥2.0×) |
| real_visdrone_mosaic_4x4 | 8,457 | 51.73 | 3.01 | 17.2× | 175.1 | 19.55 | 9.0× | 58× | 193.4 | 9.9× | pass (≥2.0×) |

### Reference: torchvision `batched_nms` (different algorithm: IoU NMS, not merging)

Median ms, IoU 0.5, class-aware. `fpp IoU` is `fpp.sahi.greedy_nmm` with IoU 0.5 (full merge). GPU rows: `resident` = boxes already on the GPU; `+transfer` = includes host-to-device and device-to-host copies.

| Case | N | tv CPU | tv GPU resident | tv GPU +transfer | fpp IoU (merge, CPU) |
| --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 0.64 | 0.75 | 0.80 | 0.43 |
| uniform_1000 | 1,000 | 1.22 | 0.80 | 0.87 | 0.58 |
| uniform_2000 | 2,000 | 2.21 | 0.97 | 1.04 | 0.94 |
| uniform_5000 | 5,000 | 12.28 | 1.99 | 1.84 | 1.85 |
| uniform_20000 | 19,995 | 152.96 | 11.99 | 12.23 | 7.40 |
| seam_5000 | 5,000 | 18.84 | 2.71 | 2.34 | 2.07 |
| clustered_20000 | 19,936 | 151.14 | 11.32 | 11.49 | 15.10 |
| mixed_scale_20000 | 19,953 | 156.17 | 11.66 | 11.87 | 18.57 |
| real_0000129_02411_d_0000138 | 611 | 0.87 | 0.75 | 0.82 | 0.49 |
| real_0000295_02000_d_0000031 | 1,309 | 2.17 | 0.93 | 0.99 | 0.83 |
| real_0000333_02157_d_0000012 | 210 | 0.44 | 0.69 | 0.75 | 0.33 |
| real_visdrone_mosaic_2x2 | 3,161 | 8.73 | 1.58 | 1.45 | 1.49 |
| real_visdrone_mosaic_4x4 | 8,457 | 48.75 | 5.47 | 5.00 | 3.40 |

Machine load average at start / end: 1.21 / 2.01. Variants flagged noisy (p95 > 3× median): 0. Boxes dropped by the ambiguity filter on synthetic sets: uniform_20000 5, seam_20000 4, clustered_500 1, clustered_5000 3, clustered_20000 64, mixed_scale_5000 3, mixed_scale_20000 47.

### NMS (IoU 0.5, class-aware): SAHI numba vs FastPiPo (median ms)

L1 = SAHI numba `batched_nms` / `fpp_array`. L2 adapter = SAHI numba `NMSPostprocess` / `FastNMSPostprocess`. L2 array = SAHI numba full / `fpp_array`.

| Case | N | SAHI kernel | fpp_array | L1 | SAHI full | adapter | L2 adapter | L2 array | check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 0.68 | 0.46 | 1.5× | 1.9 | 0.81 | 2.3× | 4× | equal |
| uniform_1000 | 1,000 | 1.34 | 0.60 | 2.2× | 3.5 | 1.27 | 2.8× | 6× | equal |
| uniform_2000 | 2,000 | 3.29 | 0.96 | 3.4× | 7.7 | 2.09 | 3.7× | 8× | equal |
| uniform_5000 | 5,000 | 13.98 | 1.87 | 7.5× | 24.6 | 4.73 | 5.2× | 13× | equal |
| uniform_20000 | 19,999 | 81.92 | 7.44 | 11.0× | 124.9 | 18.91 | 6.6× | 17× | equal |
| seam_500 | 500 | 0.80 | 0.46 | 1.8× | 1.9 | 0.83 | 2.3× | 4× | equal |
| seam_1000 | 1,000 | 1.81 | 0.63 | 2.9× | 4.1 | 1.36 | 3.0× | 6× | equal |
| seam_2000 | 2,000 | 4.76 | 1.06 | 4.5× | 9.2 | 2.32 | 4.0× | 9× | equal |
| seam_5000 | 5,000 | 22.40 | 2.19 | 10.2× | 33.1 | 5.03 | 6.6× | 15× | equal |
| seam_20000 | 20,000 | 84.13 | 9.21 | 9.1× | 129.6 | 21.02 | 6.2× | 14× | equal |
| clustered_500 | 500 | 0.66 | 0.45 | 1.4× | 1.8 | 0.83 | 2.2× | 4× | equal |
| clustered_1000 | 1,000 | 1.31 | 0.65 | 2.0× | 3.6 | 1.39 | 2.6× | 6× | equal |
| clustered_2000 | 2,000 | 3.29 | 1.12 | 2.9× | 7.8 | 2.34 | 3.3× | 7× | equal |
| clustered_5000 | 5,000 | 13.34 | 2.64 | 5.1× | 24.3 | 5.59 | 4.3× | 9× | equal |
| clustered_20000 | 20,000 | 187.95 | 15.17 | 12.4× | 230.2 | 26.85 | 8.6× | 15× | equal |
| mixed_scale_500 | 500 | 0.69 | 0.49 | 1.4× | 1.9 | 0.87 | 2.2× | 4× | equal |
| mixed_scale_1000 | 1,000 | 1.34 | 0.81 | 1.7× | 3.7 | 1.60 | 2.3× | 5× | equal |
| mixed_scale_2000 | 2,000 | 3.36 | 1.33 | 2.5× | 7.8 | 2.65 | 3.0× | 6× | equal |
| mixed_scale_5000 | 5,000 | 13.81 | 3.04 | 4.5× | 24.9 | 6.15 | 4.0× | 8× | equal |
| mixed_scale_20000 | 20,000 | 205.44 | 18.77 | 10.9× | 248.4 | 30.50 | 8.1× | 13× | equal |
| real_0000129_02411_d_0000138 | 611 | 1.04 | 0.52 | 2.0× | 2.5 | 1.00 | 2.5× | 5× | equal |
| real_0000295_02000_d_0000031 | 1,309 | 2.21 | 0.86 | 2.6× | 5.3 | 1.87 | 2.8× | 6× | equal |
| real_0000333_02157_d_0000012 | 210 | 0.50 | 0.34 | 1.4× | 1.0 | 0.52 | 1.9× | 3× | equal |
| real_visdrone_mosaic_2x2 | 3,161 | 8.75 | 1.59 | 5.5× | 15.7 | 3.67 | 4.3× | 10× | equal |
| real_visdrone_mosaic_4x4 | 8,457 | 30.98 | 3.64 | 8.5× | 51.2 | 9.15 | 5.6× | 14× | equal |

### NMS, class-agnostic IoU 0.5: FastPiPo vs SAHI numba `nms` and powerboxes `rtree_nms` (median ms)

powerboxes is class-agnostic and uses a strict `>` comparison; its kept set is compared with SAHI's before timing (column `pb kept set`: `equal`, or the number of boxes in the symmetric difference). Ratios are other / FastPiPo (above 1 means FastPiPo is faster). Single-threaded.

| Case | N | SAHI nms | powerboxes | fpp | vs SAHI | vs powerboxes | pb kept set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 0.71 | 0.36 | 0.42 | 1.7× | 0.8× | equal |
| uniform_1000 | 1,000 | 1.88 | 0.80 | 0.59 | 3.2× | 1.3× | equal |
| uniform_2000 | 2,000 | 8.61 | 1.62 | 0.99 | 8.7× | 1.6× | equal |
| uniform_5000 | 5,000 | 19.98 | 4.73 | 1.99 | 10.0× | 2.4× | equal |
| uniform_20000 | 19,999 | 769.28 | 28.37 | 9.14 | 84.2× | 3.1× | equal |
| seam_500 | 500 | 0.95 | 0.40 | 0.45 | 2.1× | 0.9× | equal |
| seam_1000 | 1,000 | 2.81 | 0.87 | 0.62 | 4.6× | 1.4× | equal |
| seam_2000 | 2,000 | 8.77 | 1.96 | 1.10 | 8.0× | 1.8× | equal |
| seam_5000 | 5,000 | 20.42 | 5.71 | 2.35 | 8.7× | 2.4× | equal |
| seam_20000 | 20,000 | 1253.12 | 35.81 | 12.01 | 104.3× | 3.0× | equal |
| clustered_500 | 500 | 0.69 | 0.43 | 0.45 | 1.5× | 1.0× | equal |
| clustered_1000 | 1,000 | 1.81 | 0.95 | 0.71 | 2.5× | 1.3× | equal |
| clustered_2000 | 2,000 | 8.31 | 2.33 | 1.29 | 6.4× | 1.8× | equal |
| clustered_5000 | 5,000 | 37.33 | 8.65 | 3.61 | 10.3× | 2.4× | equal |
| clustered_20000 | 20,000 | 584.86 | 73.54 | 29.15 | 20.1× | 2.5× | equal |
| mixed_scale_500 | 500 | 0.72 | 0.46 | 0.51 | 1.4× | 0.9× | equal |
| mixed_scale_1000 | 1,000 | 1.90 | 1.41 | 0.88 | 2.2× | 1.6× | equal |
| mixed_scale_2000 | 2,000 | 8.83 | 3.81 | 1.57 | 5.6× | 2.4× | equal |
| mixed_scale_5000 | 5,000 | 40.06 | 17.24 | 4.08 | 9.8× | 4.2× | equal |
| mixed_scale_20000 | 20,000 | 688.07 | 219.60 | 36.03 | 19.1× | 6.1× | equal |
| real_0000129_02411_d_0000138 | 611 | 0.99 | 0.54 | 0.51 | 1.9× | 1.1× | equal |
| real_0000295_02000_d_0000031 | 1,309 | 3.03 | 1.26 | 0.87 | 3.5× | 1.4× | equal |
| real_0000333_02157_d_0000012 | 210 | 0.27 | 0.17 | 0.33 | 0.8× | 0.5× | equal |
| real_visdrone_mosaic_2x2 | 3,161 | 13.61 | 3.39 | 1.62 | 8.4× | 2.1× | equal |
| real_visdrone_mosaic_4x4 | 8,457 | 31.60 | 10.15 | 3.87 | 8.2× | 2.6× | equal |

### NMS reference: torchvision `batched_nms` (IoU 0.5, class-aware; same algorithm, different tool)

| Case | N | tv CPU | tv GPU resident | fpp_array (CPU) |
| --- | --- | --- | --- | --- |
| uniform_500 | 500 | 0.66 | 0.78 | 0.46 |
| uniform_1000 | 1,000 | 1.24 | 0.83 | 0.60 |
| uniform_2000 | 2,000 | 2.21 | 0.95 | 0.96 |
| uniform_5000 | 5,000 | 12.27 | 1.76 | 1.87 |
| uniform_20000 | 19,999 | 150.04 | 11.91 | 7.44 |
| seam_5000 | 5,000 | 18.85 | 2.21 | 2.19 |
| clustered_20000 | 20,000 | 155.96 | 11.32 | 15.17 |
| mixed_scale_20000 | 20,000 | 146.73 | 11.71 | 18.77 |
| real_0000129_02411_d_0000138 | 611 | 0.89 | 0.76 | 0.52 |
| real_0000295_02000_d_0000031 | 1,309 | 2.13 | 0.88 | 0.86 |
| real_0000333_02157_d_0000012 | 210 | 0.44 | 0.68 | 0.34 |
| real_visdrone_mosaic_2x2 | 3,161 | 8.71 | 1.36 | 1.59 |
| real_visdrone_mosaic_4x4 | 8,457 | 58.45 | 4.89 | 3.64 |

### Transitive NMM (IoS 0.5, class-aware): SAHI numba vs FastPiPo (median ms)

L1 = SAHI numba `batched_nmm` (phase 1 only) / `fpp_array` (phase 1 and 2). L2 adapter = SAHI numba `NMMPostprocess` / `FastNMMPostprocess`. L2 array = SAHI numba full / `fpp_array`.

| Case | N | SAHI kernel | fpp_array | L1 | SAHI full | adapter | L2 adapter | L2 array | check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 3.96 | 0.47 | 8.4× | 14.2 | 1.80 | 7.9× | 30× | equal |
| uniform_1000 | 1,000 | 9.43 | 0.65 | 14.6× | 31.2 | 3.03 | 10.3× | 48× | equal |
| uniform_2000 | 2,000 | 31.59 | 1.08 | 29.1× | 74.9 | 5.29 | 14.2× | 69× | equal |
| uniform_5000 | 5,000 | 193.93 | 2.36 | 82.1× | 314.1 | 12.04 | 26.1× | 133× | equal |
| uniform_20000 | 19,995 | 131.34 | 10.95 | 12.0× | 595.1 | 45.98 | 12.9× | 54× | equal |
| seam_500 | 500 | 3.88 | 0.47 | 8.3× | 12.4 | 1.79 | 6.9× | 27× | equal |
| seam_1000 | 1,000 | 9.49 | 0.67 | 14.1× | 26.0 | 3.08 | 8.4× | 39× | equal |
| seam_2000 | 2,000 | 31.46 | 1.11 | 28.3× | 67.5 | 5.28 | 12.8× | 61× | equal |
| seam_5000 | 5,000 | 183.76 | 2.44 | 75.4× | 275.6 | 12.19 | 22.6× | 113× | equal |
| seam_20000 | 19,996 | 128.52 | 11.08 | 11.6× | 583.6 | 46.20 | 12.6× | 53× | equal |
| clustered_500 | 499 | 3.97 | 0.53 | 7.5× | 15.5 | 1.79 | 8.7× | 29× | equal |
| clustered_1000 | 1,000 | 9.48 | 0.84 | 11.2× | 33.0 | 3.01 | 11.0× | 39× | equal |
| clustered_2000 | 2,000 | 31.52 | 1.46 | 21.6× | 81.0 | 4.96 | 16.3× | 56× | equal |
| clustered_5000 | 4,997 | 182.51 | 3.97 | 45.9× | 310.8 | 10.63 | 29.2× | 78× | equal |
| clustered_20000 | 19,936 | 772.77 | 23.84 | 32.4× | 1350.2 | 45.66 | 29.6× | 57× | equal |
| mixed_scale_500 | 500 | 4.06 | 0.61 | 6.7× | 16.0 | 1.82 | 8.8× | 26× | equal |
| mixed_scale_1000 | 1,000 | 9.75 | 1.18 | 8.2× | 34.5 | 2.99 | 11.5× | 29× | equal |
| mixed_scale_2000 | 2,000 | 32.96 | 2.15 | 15.3× | 88.7 | 4.79 | 18.5× | 41× | equal |
| mixed_scale_5000 | 4,997 | 191.01 | 5.87 | 32.5× | 322.4 | 10.85 | 29.7× | 55× | equal |
| mixed_scale_20000 | 19,953 | 304.78 | 41.32 | 7.4× | 940.7 | 58.98 | 16.0× | 23× | equal |
| real_0000129_02411_d_0000138 | 611 | 5.48 | 0.58 | 9.5× | 17.5 | 2.09 | 8.4× | 30× | equal |
| real_0000295_02000_d_0000031 | 1,309 | 15.34 | 1.02 | 15.0× | 45.3 | 3.71 | 12.2× | 44× | equal |
| real_0000333_02157_d_0000012 | 210 | 2.07 | 0.36 | 5.7× | 6.1 | 0.97 | 6.3× | 17× | equal |
| real_visdrone_mosaic_2x2 | 3,161 | 70.03 | 1.76 | 39.7× | 133.9 | 7.97 | 16.8× | 76× | equal |
| real_visdrone_mosaic_4x4 | 8,457 | 68.50 | 3.90 | 17.5× | 221.2 | 19.84 | 11.2× | 57× | equal |

### supervision: `Detections.with_nms` (IoU) and `with_nmm` (IoS) vs `fpp.supervision` (median ms)

Threshold 0.5, class-aware, distinct scores. Outputs are compared before timing. `reps` is the number of timed repeats (reduced when one reference call takes longer than 0.2 s).

| Case | N | with_nms | fpp | ratio | with_nmm | fpp | ratio | reps | check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 7.8 | 0.47 | 16× | 28.3 | 0.56 | 51× | 30 | equal |
| uniform_1000 | 1,000 | 37.0 | 0.62 | 60× | 49.1 | 0.73 | 67× | 30 | equal |
| uniform_2000 | 2,000 | 163.4 | 0.98 | 166× | 100.5 | 1.07 | 94× | 30 | equal |
| uniform_5000 | 5,000 | 1187.5 | 1.96 | 606× | 281.8 | 2.01 | 140× | 7 | equal |
| uniform_20000 | 19,999 | n/a | 7.98 | n/a | 1589.5 | 7.35 | 216× | 3 | equal |
| seam_500 | 500 | 7.8 | 0.46 | 17× | 29.3 | 0.56 | 52× | 30 | equal |
| seam_1000 | 1,000 | 30.1 | 0.66 | 46× | 61.7 | 0.77 | 81× | 30 | equal |
| seam_2000 | 2,000 | 166.2 | 1.09 | 153× | 129.7 | 1.20 | 108× | 30 | equal |
| seam_5000 | 5,000 | 1201.7 | 2.31 | 520× | 363.4 | 2.11 | 172× | 7 | equal |
| seam_20000 | 20,000 | n/a | 10.14 | n/a | 2042.3 | 8.09 | 252× | 3 | equal |
| clustered_500 | 500 | 7.1 | 0.47 | 15× | 23.3 | 0.54 | 43× | 30 | equal |
| clustered_1000 | 1,000 | 28.1 | 0.69 | 41× | 45.2 | 0.80 | 57× | 30 | equal |
| clustered_2000 | 2,000 | 161.4 | 1.15 | 140× | 86.2 | 1.23 | 70× | 30 | equal |
| clustered_5000 | 5,000 | 1171.0 | 2.76 | 424× | 205.5 | 2.42 | 85× | 7 | equal |
| clustered_20000 | 20,000 | n/a | 16.17 | n/a | 805.5 | 8.75 | 92× | 3 | equal |
| mixed_scale_500 | 500 | 7.1 | 0.49 | 15× | 22.6 | 0.56 | 40× | 30 | equal |
| mixed_scale_1000 | 1,000 | 28.3 | 0.83 | 34× | 39.4 | 0.88 | 45× | 30 | equal |
| mixed_scale_2000 | 2,000 | 162.5 | 1.34 | 122× | 74.1 | 1.32 | 56× | 30 | equal |
| mixed_scale_5000 | 5,000 | 1168.5 | 3.06 | 382× | 184.0 | 2.54 | 73× | 7 | equal |
| mixed_scale_20000 | 20,000 | n/a | 19.79 | n/a | 666.2 | 10.13 | 66× | 3 | equal |
| real_0000129_02411_d_0000138 | 611 | 11.7 | 0.56 | 21× | 34.4 | 0.66 | 52× | 30 | equal |
| real_0000295_02000_d_0000031 | 1,309 | 65.5 | 0.91 | 72× | 62.9 | 0.99 | 64× | 30 | equal |
| real_0000333_02157_d_0000012 | 210 | 1.9 | 0.37 | 5× | 11.7 | 0.44 | 27× | 30 | equal |
| real_visdrone_mosaic_2x2 | 3,161 | 482.8 | 1.62 | 298× | 197.9 | 1.69 | 117× | 7 | equal |
| real_visdrone_mosaic_4x4 | 8,457 | 3412.9 | 3.92 | 872× | 702.5 | 3.60 | 195× | 3 | equal |

### Level 3, supervision `InferenceSlicer`: own filter vs `overlap_filter=NONE` + `fastpipo.supervision` (median ms per image)

imgsz 640, conf 0.1, slice 512, overlap 102 px, threshold 0.5, thread_workers 1. `filter` is the slicer's own filter step; `merge` is the FastPiPo call. `ceiling` is the speedup if the filter cost nothing. `check`: outputs compared before timing (`equal`, or `ties` when the model reported equal confidences in a class and supervision's unstable tie order differs).

| Image | Config | boxes in | supervision | filter | InferenceSlicer(NONE) + fpp | merge | speedup | ceiling | check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0000295_02000_d_0000031 | nms_iou_b1 | 1,097 | 112.3 | 35.4 | 77.3 | 0.68 | **1.45×** | 1.46× | equal |
| 0000295_02000_d_0000031 | nms_iou_b8 | 1,097 | 68.8 | 34.6 | 34.8 | 0.69 | **1.98×** | 2.01× | equal |
| 0000295_02000_d_0000031 | nmm_ios_b1 | 1,097 | 137.1 | 60.1 | 78.5 | 0.66 | **1.75×** | 1.78× | equal |
| 0000295_02000_d_0000031 | nmm_ios_b8 | 1,097 | 94.3 | 59.4 | 34.7 | 0.62 | **2.72×** | 2.70× | equal |
| visdrone_mosaic_2x2 | nms_iou_b1 | 2,861 | 645.1 | 382.4 | 262.1 | 1.52 | **2.46×** | 2.46× | equal |
| visdrone_mosaic_2x2 | nms_iou_b8 | 2,861 | 498.0 | 381.3 | 118.0 | 1.55 | **4.22×** | 4.27× | equal |
| visdrone_mosaic_2x2 | nmm_ios_b1 | 2,861 | 450.0 | 189.5 | 264.2 | 1.35 | **1.70×** | 1.73× | equal |
| visdrone_mosaic_2x2 | nmm_ios_b8 | 2,861 | 307.8 | 190.9 | 117.7 | 1.35 | **2.61×** | 2.63× | equal |
| 0000333_02157_d_0000012 | nms_iou_b1 | 148 | 76.9 | 1.1 | 76.1 | 0.23 | **1.01×** | 1.02× | equal |
| 0000333_02157_d_0000012 | nms_iou_b8 | 148 | 34.4 | 1.2 | 33.4 | 0.23 | **1.03×** | 1.04× | equal |
| 0000333_02157_d_0000012 | nmm_ios_b1 | 148 | 85.5 | 9.5 | 76.2 | 0.24 | **1.12×** | 1.12× | equal |
| 0000333_02157_d_0000012 | nmm_ios_b8 | 148 | 42.7 | 9.5 | 33.4 | 0.26 | **1.28×** | 1.29× | equal |
| 0000129_02411_d_0000138 | nms_iou_b1 | 457 | 143.7 | 6.2 | 138.5 | 0.39 | **1.04×** | 1.05× | equal |
| 0000129_02411_d_0000138 | nms_iou_b8 | 457 | 65.9 | 5.6 | 60.7 | 0.39 | **1.09×** | 1.09× | equal |
| 0000129_02411_d_0000138 | nmm_ios_b1 | 457 | 167.7 | 29.8 | 138.4 | 0.39 | **1.21×** | 1.22× | equal |
| 0000129_02411_d_0000138 | nmm_ios_b8 | 457 | 89.4 | 29.2 | 60.9 | 0.39 | **1.47×** | 1.48× | equal |
| visdrone_mosaic_4x4 | nms_iou_b1 | 8,279 | 4275.2 | 3241.1 | 1040.8 | 3.96 | **4.11×** | 4.13× | equal |
| visdrone_mosaic_4x4 | nms_iou_b8 | 8,279 | 3674.0 | 3233.3 | 444.5 | 3.99 | **8.27×** | 8.34× | equal |
| visdrone_mosaic_4x4 | nmm_ios_b1 | 8,279 | 1749.2 | 702.3 | 1040.4 | 3.43 | **1.68×** | 1.67× | ties (4 tied pairs) |
| visdrone_mosaic_4x4 | nmm_ios_b8 | 8,279 | 1142.1 | 698.0 | 426.6 | 3.46 | **2.68×** | 2.57× | equal |

Load average at start / end: 1.87 / 1.56. Noisy variants: 0.

### Grid: day 2 grid (one level plus overflow list) vs multi-level grid (greedy NMM kernel, median ms)

| case | metric | before | after | before / after |
| --- | --- | ---: | ---: | ---: |
| uniform_1000 | iou | 0.37 | 0.38 | 0.97 |
| uniform_1000 | ios | 0.36 | 0.38 | 0.97 |
| uniform_5000 | iou | 1.58 | 1.55 | 1.02 |
| uniform_5000 | ios | 1.53 | 1.56 | 0.99 |
| uniform_20000 | iou | 6.61 | 6.71 | 0.99 |
| uniform_20000 | ios | 6.13 | 6.20 | 0.99 |
| seam_1000 | iou | 0.38 | 0.42 | 0.91 |
| seam_1000 | ios | 0.38 | 0.40 | 0.94 |
| seam_5000 | iou | 1.76 | 1.76 | 1.00 |
| seam_5000 | ios | 1.64 | 1.68 | 0.98 |
| seam_20000 | iou | 8.49 | 8.27 | 1.03 |
| seam_20000 | ios | 6.92 | 6.90 | 1.00 |
| clustered_1000 | iou | 0.43 | 0.45 | 0.96 |
| clustered_1000 | ios | 0.40 | 0.42 | 0.94 |
| clustered_5000 | iou | 2.17 | 2.26 | 0.96 |
| clustered_5000 | ios | 1.78 | 1.83 | 0.97 |
| clustered_20000 | iou | 13.63 | 14.76 | 0.92 |
| clustered_20000 | ios | 7.47 | 7.60 | 0.98 |
| mixed_scale_1000 | iou | 0.63 | 0.61 | 1.04 |
| mixed_scale_1000 | ios | 0.53 | 0.56 | 0.93 |
| mixed_scale_5000 | iou | 4.69 | 2.78 | 1.69 |
| mixed_scale_5000 | ios | 2.44 | 1.98 | 1.23 |
| mixed_scale_20000 | iou | 54.58 | 18.54 | 2.94 |
| mixed_scale_20000 | ios | 11.13 | 8.48 | 1.31 |
| real_visdrone_mosaic_2x2 | iou | 1.52 | 1.66 | 0.92 |
| real_visdrone_mosaic_2x2 | ios | 1.27 | 1.31 | 0.97 |
| real_visdrone_mosaic_4x4 | iou | 5.87 | 6.16 | 0.95 |
| real_visdrone_mosaic_4x4 | ios | 3.11 | 3.26 | 0.95 |

Machine load average at start / end: 1.21 / 2.01. Infeasible reference variants (call over 60 s, skipped): [('supervision', 'uniform_20000', ['sv_with_nms']), ('supervision', 'seam_20000', ['sv_with_nms']), ('supervision', 'clustered_20000', ['sv_with_nms']), ('supervision', 'mixed_scale_20000', ['sv_with_nms'])].
