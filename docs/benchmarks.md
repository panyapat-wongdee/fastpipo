# Benchmark results

All numbers on this page come from **a single machine** per run (named in each run's header, shared with other users'
processes unless stated) and are **not final**: one machine, one small set of models and inputs, medians of a few to a few
dozen runs. Synthetic sets are not evidence about real data. Every number carries its level: *kernel* is the algorithm core,
*postprocess* is the whole post-processing call, *end to end* includes model inference. Runs from v0.21 time every FastPiPo
variant at 1 thread and at a second thread count, 8 on the benchmark machine (each row says which; earlier runs are
single-threaded; FastPiPo's default is 1 thread); thread counts of the references are in each run header. Inputs and their licenses: [`DATA.md`](../benchmarks/DATA.md). A `†` marks a case
whose p95 is more than three times its median (a noisy measurement). The sentence under a benchmark's heading is its
current description from the registry; the table is what this run measured.

Make a run with `python benchmarks/run.py run --suite quick` (CPU, about ten minutes, no downloads) or `--suite full`
(needs a GPU and the inputs of `python benchmarks/run.py fetch --all`), then `python benchmarks/run.py page <run directory>`.


## Run `v0.21`

- machine: Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz, 64 logical CPUs, GPU Quadro RTX 8000, Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12.16
- FastPiPo 0.21.0 (commit e026860); mode `full`, device `cuda:0`
- libraries: fastpipo 0.21.0, numba 0.68.1, numpy 2.5.4, powerboxes 0.3.1, sahi 0.14.2, shapely 2.2.0, supervision 0.33.1, torch 2.11.0+cu126, torchvision 0.26.0+cu126, ultralytics 8.4.231
- threads: FastPiPo 1 and 8 (32 physical cores available), numba 64, torch 1; load average 2.3 at the start, 2.3 at the end
- inputs: `visdrone-det-val` (abeea063037e), `visdrone-yolo26n` (22bce564cd5e), `visdrone-val-ranking` (?), `actionformer` (61ea7eb9308a), `thumos14-i3d-features` (97fd1147641c), `thumos14-actionformer-checkpoint` (e028f7e48771), `dota-captures` (?), `dota-v1` (59e84c52a8e7), `yolo26n-obb` (6f51c78197aa), `yolov8m-seg` (51fa7e5ef385), `visdrone-captures` (?), `dota8` (6f901955660f), `visdrone-mosaic-2x2` (?), `visdrone-mosaic-4x4` (?), `rtmlib-wheel` (ba932b25f7d2)
- rerun: `masks.postprocess.sahi_dropin`, `masks.window.synthetic` at 2026-12-13 04:57 UTC (commit e026860)

### fusion.hbb.e2e.slicer (end to end)

Load average 1.2 → 2.0; GPU 0: idle processes of other programs (4, 4642 MiB).

InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's soft-NMS / WBF on the densest val images; slicer_none is the slicer alone and fpp_tiles_wbf is the array-native path (tile loop plus merge_tiles(method='wbf'), no Detections).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02200_d_0000032 | equal | `slicer_none` | 23.8 (26.6) |  |
|  |  | `slicer_sv_soft` | 168 (169) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 26.4 (26.7) | 6.4× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 26.3 (26.4) | 6.4× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 72.3 (73.2) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 25.1 (25.3) | 2.9× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 25.2 (25.5) | 2.9× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 23.1 (23.9) | 3.1× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 23.2 (23.3) | 3.1× vs `slicer_sv_wbf` |
| 0000295_02400_d_0000033 | equal | `slicer_none` | 23.7 (24.2) |  |
|  |  | `slicer_sv_soft` | 146 (148) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 25.9 (30.1) | 5.6× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 25.9 (26.2) | 5.6× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 68.5 (70.6) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 25.1 (25.4) | 2.7× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 25.1 (25.4) | 2.7× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 23.1 (23.2) | 3.0× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 23.2 (25.4) | 3.0× vs `slicer_sv_wbf` |
| 0000295_02000_d_0000031 | equal | `slicer_none` | 22.5 (22.7) |  |
|  |  | `slicer_sv_soft` | 124 (127) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 24.7 (24.9) | 5.0× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 24.7 (25) | 5.0× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 61.3 (63.5) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 23.9 (24.1) | 2.6× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 23.8 (24.8) | 2.6× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 22 (22) | 2.8× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 22.1 (22.8) | 2.8× vs `slicer_sv_wbf` |
| 0000295_01800_d_0000030 | equal | `slicer_none` | 21.9 (22.4) |  |
|  |  | `slicer_sv_soft` | 99.8 (103) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 23.9 (24.7) | 4.2× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 24.2 (24.5) | 4.1× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 53.9 (55.2) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 22.9 (23) | 2.4× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 22.9 (23) | 2.4× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 21.1 (21.2) | 2.6× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 21.1 (21.2) | 2.6× vs `slicer_sv_wbf` |
| 0000291_05201_d_0000893 | equal | `slicer_none` | 21.8 (22.8) |  |
|  |  | `slicer_sv_soft` | 59.5 (62.2) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 23.1 (23.3) | 2.6× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 23.2 (23.4) | 2.6× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 43.4 (44.7) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 22.7 (23.1) | 1.9× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 22.7 (23) | 1.9× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 21 (21.3) | 2.1× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 21 (22.4) | 2.1× vs `slicer_sv_wbf` |
| 0000295_01600_d_0000029 | equal | `slicer_none` | 21 (21.2) |  |
|  |  | `slicer_sv_soft` | 72.2 (77) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 23 (23.8) | 3.1× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 22.7 (23.5) | 3.2× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 45.6 (46.9) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 21.9 (22.1) | 2.1× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 22 (22.5) | 2.1× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 20.3 (20.4) | 2.2× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 20.3 (20.4) | 2.2× vs `slicer_sv_wbf` |
| 0000291_01201_d_0000874 | equal | `slicer_none` | 20.1 (20.2) |  |
|  |  | `slicer_sv_soft` | 43.2 (45.3) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 21 (21.3) | 2.1× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 21.1 (21.2) | 2.0× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 35.1 (35.8) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 20.9 (21.2) | 1.7× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 20.9 (21.2) | 1.7× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 19.4 (19.7) | 1.8× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 19.3 (19.4) | 1.8× vs `slicer_sv_wbf` |
| 0000295_01400_d_0000028 | equal | `slicer_none` | 20.4 (20.5) |  |
|  |  | `slicer_sv_soft` | 55.9 (57.9) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 21.8 (21.9) | 2.6× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 21.9 (22.6) | 2.5× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 43.6 (45.2) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 21.3 (21.6) | 2.0× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (8 threads) | 21.3 (23) | 2.0× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 19.8 (19.9) | 2.2× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (8 threads) | 19.6 (19.8) | 2.2× vs `slicer_sv_wbf` |

### fusion.hbb.e2e.tta (end to end)

Load average 2.0 → 2.7; GPU 0: idle processes of other programs (4, 4642 MiB).

Three-pass test-time augmentation (original, horizontal flip, resize by 1.25) with a VisDrone-trained model on the densest val images, fused with the drop-in against ensemble-boxes; tta_infer is the inference alone and the tta_post_* rows are the fusion alone. End to end the gain is small unless boxes are many.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02200_d_0000032 | equal | `tta_infer` | 42.3 (44) |  |
|  |  | `tta_ref_wbf` | 62.9 (65.7) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44.8 (45.5) | 1.4× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 44.5 (50) | 1.4× vs `tta_ref_wbf` |
| 0000295_02200_d_0000032:fusion_only | unchecked | `tta_post_ref_wbf` | 20.1 (20.6) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 2.28 (2.31) | 8.8× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 2.25 (2.33) | 8.9× vs `tta_post_ref_wbf` |
| 0000295_02400_d_0000033 | equal | `tta_infer` | 42.5 (43.3) |  |
|  |  | `tta_ref_wbf` | 62.5 (64.5) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44.9 (45.6) | 1.4× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 45 (45.7) | 1.4× vs `tta_ref_wbf` |
| 0000295_02400_d_0000033:fusion_only | unchecked | `tta_post_ref_wbf` | 19.6 (21.2) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 2.17 (2.25) | 9.0× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 2.19 (2.35) | 9.0× vs `tta_post_ref_wbf` |
| 0000295_02000_d_0000031 | equal | `tta_infer` | 42.6 (44.6) |  |
|  |  | `tta_ref_wbf` | 57.3 (59.7) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44.3 (46.6) | 1.3× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 44 (46) | 1.3× vs `tta_ref_wbf` |
| 0000295_02000_d_0000031:fusion_only | unchecked | `tta_post_ref_wbf` | 14.6 (14.9) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.96 (2.07) | 7.5× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 1.93 (1.98) | 7.6× vs `tta_post_ref_wbf` |
| 0000295_01800_d_0000030 | equal | `tta_infer` | 42.4 (44.5) |  |
|  |  | `tta_ref_wbf` | 55.7 (59.2) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44.5 (50.1) | 1.3× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 44.5 (46.1) | 1.3× vs `tta_ref_wbf` |
| 0000295_01800_d_0000030:fusion_only | unchecked | `tta_post_ref_wbf` | 13.6 (14.4) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.92 (1.99) | 7.1× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 1.91 (2.27) | 7.1× vs `tta_post_ref_wbf` |
| 0000291_05201_d_0000893 | equal | `tta_infer` | 42.4 (45.1) |  |
|  |  | `tta_ref_wbf` | 54.3 (54.9) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44.6 (45.6) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 44.4 (46.2) | 1.2× vs `tta_ref_wbf` |
| 0000291_05201_d_0000893:fusion_only | unchecked | `tta_post_ref_wbf` | 12.5 (13) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.74 (1.83) | 7.2× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 1.79 (1.91) | 7.0× vs `tta_post_ref_wbf` |
| 0000295_01600_d_0000029 | equal | `tta_infer` | 41.9 (45.7) |  |
|  |  | `tta_ref_wbf` | 53.7 (58.2) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44 (45.9) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 44.8 (61.3) | 1.2× vs `tta_ref_wbf` |
| 0000295_01600_d_0000029:fusion_only | unchecked | `tta_post_ref_wbf` | 11.3 (15) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.8 (1.9) | 6.3× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 1.77 (1.96) | 6.4× vs `tta_post_ref_wbf` |
| 0000291_01201_d_0000874 | equal | `tta_infer` | 42.2 (45) |  |
|  |  | `tta_ref_wbf` | 53.2 (55.1) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44.1 (47.3) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 45.1 (47.2) | 1.2× vs `tta_ref_wbf` |
| 0000291_01201_d_0000874:fusion_only | unchecked | `tta_post_ref_wbf` | 10.6 (11) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.71 (1.76) | 6.2× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 1.64 (1.83) | 6.5× vs `tta_post_ref_wbf` |
| 0000295_01400_d_0000028 | equal | `tta_infer` | 42.3 (42.8) |  |
|  |  | `tta_ref_wbf` | 52.8 (53.2) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 44.5 (45.8) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (8 threads) | 44.3 (48.7) | 1.2× vs `tta_ref_wbf` |
| 0000295_01400_d_0000028:fusion_only | unchecked | `tta_post_ref_wbf` | 10.4 (10.7) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.57 (1.7) | 6.6× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (8 threads) | 1.62 (1.71) | 6.4× vs `tta_post_ref_wbf` |

### fusion.hbb.kernel.synthetic (kernel)

Load average 2.7 → 2.8; GPU 0: idle processes of other programs (4, 4642 MiB).

The cores of soft-NMS and NMS against the reference kernels (numba cpu_soft_nms_float, nms_float_fast, supervision's IoU matrix plus decay) on synthetic 3-model lists and clustered boxes. The WBF and NMW kernels have no separable reference kernel. Synthetic sets are not evidence about real data. An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| ensemble_lists_500 | unchecked | `kernel_ref_eb_soft` | 11.6 (12.2) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 0.503 (0.57) | 23.1× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 0.506 (0.555) | 22.9× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 0.649 (0.77) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.292 (0.719) | 2.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 0.294 (0.355) | 2.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 15.8 (17.5) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 0.464 (0.49) | 34.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 0.468 (0.484) | 33.8× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.357 (0.508) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 0.377 (0.483) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.352 (0.475) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 0.345 (0.405) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.343 (0.388) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 0.356 (0.371) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_1000 | unchecked | `kernel_ref_eb_soft` | 24.1 (33.1) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 1.03 (1.13) | 23.4× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 1.05 (1.13) | 22.9× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 1.73 (1.78) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.66 (0.731) | 2.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 0.638 (0.736) | 2.7× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 57.5 (65.6) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 1.07 (1.12) | 53.9× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 1.06 (1.11) | 54.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.549 (0.664) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 0.553 (0.661) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.522 (0.635) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 0.511 (0.655) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.541 (0.599) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 0.531 (0.598) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_2000 | unchecked | `kernel_ref_eb_soft` | 53.3 (55.9) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 2.33 (2.52) | 22.9× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 2.35 (2.45) | 22.7× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 5.14 (5.31) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 1.54 (1.7) | 3.3× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 1.65 (1.77) | 3.1× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 189 (193) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 2.89 (3.09) | 65.5× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 2.86 (2.95) | 66.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.989 (1.13) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 1.02 (1.1) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.94 (0.973) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 0.906 (1.68) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.993 (1.07) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 0.966 (1.11) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_5000 | unchecked | `kernel_ref_eb_soft` | 169 (176) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 10.1 (12.1) | 16.7× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 10.1 (10.7) | 16.7× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 25.4 (28.1) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 7.13 (7.28) | 3.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 7.25 (7.49) | 3.5× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.22e+03 (1.24e+03) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 15.4 (16.4) | 79.0× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 15.4 (16.6) | 79.3× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 2.81 (3.11) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 2.79 (2.92) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 2.47 (2.7) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 2.51 (2.78) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 2.76 (4.68) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 2.7 (2.79) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_20000 | unchecked | `kernel_ref_eb_soft` | 1.39e+03 (1.44e+03) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 193 (220) | 7.2× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 145 (160) | 9.6× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 306 (322) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 118 (126) | 2.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 71.9 (73) | 4.3× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.95e+05 (2.19e+05) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 290 (323) | 671.6× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 184 (198) | 1057.5× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 18.8 (18.9) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 18.5 (18.8) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 17 (17.7) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 15.1 (18.3) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 18.2 (18.2) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 18.1 (19) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_500 | unchecked | `kernel_ref_eb_soft` | 11.4 (11.6) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 0.51 (0.552) | 22.4× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 0.512 (0.562) | 22.3× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 0.665 (0.714) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.329 (0.368) | 2.0× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 0.342 (0.387) | 1.9× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 15.6 (17.3) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 0.488 (0.519) | 31.8× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 0.498 (0.525) | 31.3× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.328 (0.343) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 0.327 (0.406) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.305 (0.316) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 0.303 (0.327) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.311 (0.332) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 0.307 (0.325) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_1000 | unchecked | `kernel_ref_eb_soft` | 24.4 (25.8) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 0.989 (1.09) | 24.6× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 0.975 (1.02) | 25.0× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 1.69 (1.93) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.682 (0.751) | 2.5× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 0.664 (0.797) | 2.5× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 46.6 (50.2) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 1.05 (1.11) | 44.4× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 1.01 (1.13) | 46.4× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.508 (0.547) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 0.507 (0.545) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.488 (0.525) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 0.492 (0.511) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.497 (0.553) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 0.504 (0.64) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_2000 | unchecked | `kernel_ref_eb_soft` | 52.6 (54.9) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 2.41 (2.5) | 21.8× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 2.45 (2.57) | 21.5× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 5.16 (5.51) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 1.99 (2.1) | 2.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 1.86 (2.08) | 2.8× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 188 (193) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 3.1 (3.26) | 60.7× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 3.11 (3.51) | 60.6× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.933 (1.09) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 0.91 (0.959) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.849 (0.889) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 0.843 (0.924) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.947 (0.98) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 0.932 (0.975) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_5000 | unchecked | `kernel_ref_eb_soft` | 172 (194) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 10.4 (11.2) | 16.6× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 10.2 (11.3) | 16.8× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 24.9 (27) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 6.92 (7.3) | 3.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 6.95 (7.4) | 3.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.21e+03 (1.26e+03) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 14.8 (15.6) | 81.7× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 14.8 (15.3) | 81.5× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 2.75 (2.94) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 2.76 (2.89) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 2.46 (2.72) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 2.42 (5.52) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 2.73 (3.1) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 2.72 (2.89) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_20000 | unchecked | `kernel_ref_eb_soft` | 1.4e+03 (1.53e+03) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 167 (203) | 8.4× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (8 threads) | 139 (164) | 10.1× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 320 (336) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 103 (123) | 3.1× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (8 threads) | 64 (65.2) | 5.0× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 2.99e+05 (3.02e+05) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 262 (274) | 1140.8× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (8 threads) | 211 (211) | 1416.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 20.3 (59.3) |  |
|  |  | `kernel_fpp_wbf_eb` (8 threads) | 18.9 (19) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 17 (17.2) |  |
|  |  | `kernel_fpp_nmw` (8 threads) | 11.8 (17.1) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 17.7 (36.7) |  |
|  |  | `kernel_fpp_wbf_sv` (8 threads) | 18.1 (27.4) |  |
| | | extra | `{"skipped": {}}` | |

### fusion.hbb.postprocess.ensemble_boxes (postprocess)

Load average 2.8 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.ensemble_boxes (the drop-in, bit for bit) against ensemble-boxes 1.0.11 on synthetic 3-model lists and clustered boxes split across 3 models. NMW gains most because the reference is quadratic. NMS is included for completeness (powerboxes is the NMS baseline in the merge suite).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| wbf/ensemble_lists_500 | equal | `post_ref` | 6.96 (7.1) |  |
|  |  | `post_fpp` (1 thread) | 1.42 (1.67) | 4.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.46 (1.53) | 4.8× vs `post_ref` |
| nmw/ensemble_lists_500 | equal | `post_ref` | 14.5 (14.9) |  |
|  |  | `post_fpp` (1 thread) | 1.3 (1.51) | 11.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.29 (1.39) | 11.2× vs `post_ref` |
| soft_nms/ensemble_lists_500 | equal | `post_ref` | 11.8 (12.2) |  |
|  |  | `post_fpp` (1 thread) | 0.809 (0.869) | 14.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.812 (0.85) | 14.6× vs `post_ref` |
| nms/ensemble_lists_500 | equal | `post_ref` | 1.1 (1.17) |  |
|  |  | `post_fpp` (1 thread) | 0.763 (0.852) | 1.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.765 (0.884) | 1.4× vs `post_ref` |
| wbf_experimental/ensemble_lists_500 | equal | `post_ref` | 6.91 (7.21) |  |
|  |  | `post_fpp` (1 thread) | 4.25 (4.43) | 1.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 4.28 (4.44) | 1.6× vs `post_ref` |
| wbf/ensemble_lists_1000 | equal | `post_ref` | 13.9 (14.9) |  |
|  |  | `post_fpp` (1 thread) | 1.72 (1.86) | 8.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.71 (1.86) | 8.1× vs `post_ref` |
| nmw/ensemble_lists_1000 | equal | `post_ref` | 47.2 (49.6) |  |
|  |  | `post_fpp` (1 thread) | 1.7 (1.85) | 27.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.69 (1.73) | 28.0× vs `post_ref` |
| soft_nms/ensemble_lists_1000 | equal | `post_ref` | 23.9 (26.2) |  |
|  |  | `post_fpp` (1 thread) | 1.47 (1.52) | 16.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.46 (1.56) | 16.3× vs `post_ref` |
| nms/ensemble_lists_1000 | equal | `post_ref` | 2.21 (2.39) |  |
|  |  | `post_fpp` (1 thread) | 1.15 (1.22) | 1.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.16 (1.21) | 1.9× vs `post_ref` |
| wbf_experimental/ensemble_lists_1000 | equal | `post_ref` | 16.8 (17) |  |
|  |  | `post_fpp` (1 thread) | 7.65 (8.43) | 2.2× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 7.58 (9.07) | 2.2× vs `post_ref` |
| wbf/ensemble_lists_2000 | equal | `post_ref` | 28.2 (30.7) |  |
|  |  | `post_fpp` (1 thread) | 2.48 (2.94) | 11.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.5 (2.74) | 11.3× vs `post_ref` |
| nmw/ensemble_lists_2000 | equal | `post_ref` | 172 (179) |  |
|  |  | `post_fpp` (1 thread) | 2.34 (2.65) | 73.5× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.43 (2.56) | 70.7× vs `post_ref` |
| soft_nms/ensemble_lists_2000 | equal | `post_ref` | 52.3 (54.8) |  |
|  |  | `post_fpp` (1 thread) | 2.81 (2.91) | 18.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.8 (2.92) | 18.6× vs `post_ref` |
| nms/ensemble_lists_2000 | equal | `post_ref` | 5.68 (5.99) |  |
|  |  | `post_fpp` (1 thread) | 2.33 (2.42) | 2.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.28 (2.43) | 2.5× vs `post_ref` |
| wbf_experimental/ensemble_lists_2000 | equal | `post_ref` | 48.4 (49.1) |  |
|  |  | `post_fpp` (1 thread) | 14.4 (15) | 3.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 14.3 (14.8) | 3.4× vs `post_ref` |
| wbf/ensemble_lists_5000 | equal | `post_ref` | 75.8 (76.8) |  |
|  |  | `post_fpp` (1 thread) | 4.81 (6.25) | 15.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 4.76 (5.08) | 15.9× vs `post_ref` |
| nmw/ensemble_lists_5000 | equal | `post_ref` | 1.01e+03 (1.01e+03) |  |
|  |  | `post_fpp` (1 thread) | 4.59 (4.66) | 220.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 4.64 (4.65) | 218.3× vs `post_ref` |
| soft_nms/ensemble_lists_5000 | equal | `post_ref` | 170 (174) |  |
|  |  | `post_fpp` (1 thread) | 10.9 (11.5) | 15.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 10.8 (11) | 15.7× vs `post_ref` |
| nms/ensemble_lists_5000 | equal | `post_ref` | 26.6 (36.8) |  |
|  |  | `post_fpp` (1 thread) | 7.8 (8.2) | 3.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 7.99 (8.43) | 3.3× vs `post_ref` |
| wbf_experimental/ensemble_lists_5000 | equal | `post_ref` | 360 (366) |  |
|  |  | `post_fpp` (1 thread) | 34.4 (35) | 10.5× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 34.4 (35) | 10.5× vs `post_ref` |
| wbf/ensemble_lists_20000 | equal | `post_ref` | 434 (454) |  |
|  |  | `post_fpp` (1 thread) | 23.8 (25) | 18.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 24.3 (25.5) | 17.9× vs `post_ref` |
| nmw/ensemble_lists_20000 | equal | `post_ref` | 1.51e+04 (1.51e+04) |  |
|  |  | `post_fpp` (1 thread) | 22.3 (23.8) | 678.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 22.3 (24.3) | 678.4× vs `post_ref` |
| soft_nms/ensemble_lists_20000 | equal | `post_ref` | 1.38e+03 (1.38e+03) |  |
|  |  | `post_fpp` (1 thread) | 187 (189) | 7.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 161 (166) | 8.6× vs `post_ref` |
| nms/ensemble_lists_20000 | equal | `post_ref` | 307 (323) |  |
|  |  | `post_fpp` (1 thread) | 112 (120) | 2.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 69.3 (98.7) | 4.4× vs `post_ref` |
| wbf/clustered_500 | equal | `post_ref` | 6.98 (7.22) |  |
|  |  | `post_fpp` (1 thread) | 1.29 (1.37) | 5.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.28 (1.32) | 5.5× vs `post_ref` |
| nmw/clustered_500 | equal | `post_ref` | 14.3 (14.6) |  |
|  |  | `post_fpp` (1 thread) | 1.21 (1.29) | 11.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.24 (1.36) | 11.6× vs `post_ref` |
| soft_nms/clustered_500 | equal | `post_ref` | 11.7 (12.4) |  |
|  |  | `post_fpp` (1 thread) | 0.848 (0.88) | 13.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.859 (0.974) | 13.6× vs `post_ref` |
| nms/clustered_500 | equal | `post_ref` | 1.13 (1.15) |  |
|  |  | `post_fpp` (1 thread) | 0.808 (0.847) | 1.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.816 (0.844) | 1.4× vs `post_ref` |
| wbf_experimental/clustered_500 | equal | `post_ref` | 6.88 (7.24) |  |
|  |  | `post_fpp` (1 thread) | 4.24 (4.4) | 1.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 4.26 (4.35) | 1.6× vs `post_ref` |
| wbf/clustered_1000 | equal | `post_ref` | 13.9 (14.7) |  |
|  |  | `post_fpp` (1 thread) | 1.65 (1.69) | 8.5× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.62 (1.79) | 8.6× vs `post_ref` |
| nmw/clustered_1000 | equal | `post_ref` | 46.9 (55.9) |  |
|  |  | `post_fpp` (1 thread) | 1.57 (1.76) | 29.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.62 (1.76) | 28.9× vs `post_ref` |
| soft_nms/clustered_1000 | equal | `post_ref` | 24 (26.2) |  |
|  |  | `post_fpp` (1 thread) | 1.46 (1.49) | 16.5× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.45 (1.5) | 16.6× vs `post_ref` |
| nms/clustered_1000 | equal | `post_ref` | 2.22 (2.37) |  |
|  |  | `post_fpp` (1 thread) | 1.19 (1.23) | 1.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.24 (1.28) | 1.8× vs `post_ref` |
| wbf_experimental/clustered_1000 | equal | `post_ref` | 16.6 (17.5) |  |
|  |  | `post_fpp` (1 thread) | 7.6 (7.65) | 2.2× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 7.54 (7.95) | 2.2× vs `post_ref` |
| wbf/clustered_2000 | equal | `post_ref` | 28.1 (29) |  |
|  |  | `post_fpp` (1 thread) | 2.4 (2.46) | 11.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.37 (2.5) | 11.9× vs `post_ref` |
| nmw/clustered_2000 | equal | `post_ref` | 171 (174) |  |
|  |  | `post_fpp` (1 thread) | 2.25 (2.51) | 75.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.28 (2.43) | 75.1× vs `post_ref` |
| soft_nms/clustered_2000 | equal | `post_ref` | 53.3 (55.2) |  |
|  |  | `post_fpp` (1 thread) | 2.97 (3.05) | 18.0× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.99 (3.12) | 17.8× vs `post_ref` |
| nms/clustered_2000 | equal | `post_ref` | 5.81 (5.98) |  |
|  |  | `post_fpp` (1 thread) | 2.57 (2.64) | 2.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.58 (2.6) | 2.3× vs `post_ref` |
| wbf_experimental/clustered_2000 | equal | `post_ref` | 48.6 (49.9) |  |
|  |  | `post_fpp` (1 thread) | 14.5 (15.4) | 3.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 14.7 (16.2) | 3.3× vs `post_ref` |
| wbf/clustered_5000 | equal | `post_ref` | 76.7 (77.6) |  |
|  |  | `post_fpp` (1 thread) | 4.77 (4.94) | 16.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 4.8 (4.98) | 16.0× vs `post_ref` |
| nmw/clustered_5000 | equal | `post_ref` | 990 (1e+03) |  |
|  |  | `post_fpp` (1 thread) | 4.5 (4.75) | 220.0× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 4.54 (4.93) | 217.9× vs `post_ref` |
| soft_nms/clustered_5000 | equal | `post_ref` | 174 (210) |  |
|  |  | `post_fpp` (1 thread) | 11.1 (12) | 15.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 10.9 (11.3) | 15.9× vs `post_ref` |
| nms/clustered_5000 | equal | `post_ref` | 26.3 (26.9) |  |
|  |  | `post_fpp` (1 thread) | 7.75 (7.97) | 3.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 7.92 (8.24) | 3.3× vs `post_ref` |
| wbf_experimental/clustered_5000 | equal | `post_ref` | 364 (368) |  |
|  |  | `post_fpp` (1 thread) | 34.9 (35.5) | 10.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 34.8 (35.2) | 10.4× vs `post_ref` |
| wbf/clustered_20000 | equal | `post_ref` | 431 (452) |  |
|  |  | `post_fpp` (1 thread) | 22.9 (25.6) | 18.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 23.4 (24.6) | 18.4× vs `post_ref` |
| nmw/clustered_20000 | equal | `post_ref` | 1.5e+04 (1.54e+04) |  |
|  |  | `post_fpp` (1 thread) | 22.3 (23.9) | 669.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 22.6 (23.2) | 662.8× vs `post_ref` |
| soft_nms/clustered_20000 | equal | `post_ref` | 1.38e+03 (1.39e+03) |  |
|  |  | `post_fpp` (1 thread) | 171 (172) | 8.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 136 (141) | 10.1× vs `post_ref` |
| nms/clustered_20000 | equal | `post_ref` | 317 (320) |  |
|  |  | `post_fpp` (1 thread) | 101 (107) | 3.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 62.1 (72.2) | 5.1× vs `post_ref` |

### fusion.hbb.postprocess.supervision (postprocess)

Load average 1.6 → 2.5; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.supervision's soft-NMS and weighted-box-fusion array functions and with_soft_nms against supervision 0.33, bit for bit. supervision's soft-NMS builds an N x N matrix: several minutes at 20,000 boxes, so the reference is skipped where it would need more memory than is free or take more than 60 s. An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| sv_soft_array/ensemble_lists_500 | equal | `post_ref` | 18.5 (18.9) |  |
|  |  | `post_fpp` (1 thread) | 0.8 (0.854) | 23.2× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.814 (0.923) | 22.8× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_500 | equal | `post_ref` | 19.1 (20.2) |  |
|  |  | `post_fpp` (1 thread) | 0.904 (0.968) | 21.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.919 (0.957) | 20.8× vs `post_ref` |
| sv_wbf_array/ensemble_lists_500 | equal | `post_ref` | 13.3 (15.2) |  |
|  |  | `post_fpp` (1 thread) | 0.853 (0.899) | 15.5× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.838 (0.928) | 15.8× vs `post_ref` |
| sv_soft_array/ensemble_lists_1000 | equal | `post_ref` | 53.9 (56.7) |  |
|  |  | `post_fpp` (1 thread) | 1.62 (1.7) | 33.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.61 (1.7) | 33.5× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_1000 | equal | `post_ref` | 55 (56.4) |  |
|  |  | `post_fpp` (1 thread) | 1.7 (1.73) | 32.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.66 (1.74) | 33.2× vs `post_ref` |
| sv_wbf_array/ensemble_lists_1000 | equal | `post_ref` | 32.2 (33.6) |  |
|  |  | `post_fpp` (1 thread) | 1.19 (1.22) | 27.0× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.15 (1.24) | 27.9× vs `post_ref` |
| sv_soft_array/ensemble_lists_2000 | equal | `post_ref` | 206 (207) |  |
|  |  | `post_fpp` (1 thread) | 3.67 (3.78) | 56.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 3.71 (4.07) | 55.6× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_2000 | equal | `post_ref` | 209 (213) |  |
|  |  | `post_fpp` (1 thread) | 3.7 (3.78) | 56.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 3.65 (3.99) | 57.3× vs `post_ref` |
| sv_wbf_array/ensemble_lists_2000 | equal | `post_ref` | 73.8 (77.2) |  |
|  |  | `post_fpp` (1 thread) | 1.73 (1.81) | 42.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.71 (1.88) | 43.3× vs `post_ref` |
| sv_soft_array/ensemble_lists_5000 | equal | `post_ref` | 1.25e+03 (1.26e+03) |  |
|  |  | `post_fpp` (1 thread) | 17.2 (17.4) | 72.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 17.2 (17.3) | 73.0× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_5000 | equal | `post_ref` | 1.27e+03 (1.28e+03) |  |
|  |  | `post_fpp` (1 thread) | 17.6 (19.5) | 72.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 17.3 (17.7) | 73.4× vs `post_ref` |
| sv_wbf_array/ensemble_lists_5000 | equal | `post_ref` | 219 (240) |  |
|  |  | `post_fpp` (1 thread) | 3.65 (3.97) | 60.0× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 3.6 (4) | 60.8× vs `post_ref` |
| sv_soft_array/ensemble_lists_20000 | skipped:reference took 256 s (> 60 s) | | | |
| sv_with_soft_nms/ensemble_lists_20000 | skipped:reference took 226 s (> 60 s) | | | |
| sv_wbf_array/ensemble_lists_20000 | equal | `post_ref` | 1.06e+03 (1.06e+03) |  |
|  |  | `post_fpp` (1 thread) | 19.7 (21.5) | 53.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 21.3 (22.4) | 49.6× vs `post_ref` |
| sv_soft_array/clustered_500 | equal | `post_ref` | 15.5 (19.1) |  |
|  |  | `post_fpp` (1 thread) | 0.853 (0.903) | 18.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.834 (1.11) | 18.5× vs `post_ref` |
| sv_with_soft_nms/clustered_500 | equal | `post_ref` | 16.2 (17.2) |  |
|  |  | `post_fpp` (1 thread) | 0.881 (0.976) | 18.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.906 (0.957) | 17.9× vs `post_ref` |
| sv_wbf_array/clustered_500 | equal | `post_ref` | 11.4 (12.2) |  |
|  |  | `post_fpp` (1 thread) | 0.78 (0.85) | 14.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 0.807 (0.855) | 14.1× vs `post_ref` |
| sv_soft_array/clustered_1000 | equal | `post_ref` | 47 (47.9) |  |
|  |  | `post_fpp` (1 thread) | 1.52 (1.62) | 30.8× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.54 (1.62) | 30.5× vs `post_ref` |
| sv_with_soft_nms/clustered_1000 | equal | `post_ref` | 48.4 (49.4) |  |
|  |  | `post_fpp` (1 thread) | 1.61 (1.7) | 30.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.58 (1.68) | 30.7× vs `post_ref` |
| sv_wbf_array/clustered_1000 | equal | `post_ref` | 27.1 (27.7) |  |
|  |  | `post_fpp` (1 thread) | 1.11 (1.22) | 24.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.11 (1.15) | 24.5× vs `post_ref` |
| sv_soft_array/clustered_2000 | equal | `post_ref` | 192 (198) |  |
|  |  | `post_fpp` (1 thread) | 3.82 (3.94) | 50.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 3.74 (3.84) | 51.5× vs `post_ref` |
| sv_with_soft_nms/clustered_2000 | equal | `post_ref` | 196 (203) |  |
|  |  | `post_fpp` (1 thread) | 3.81 (3.99) | 51.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 3.85 (4.21) | 51.0× vs `post_ref` |
| sv_wbf_array/clustered_2000 | equal | `post_ref` | 61.5 (63.5) |  |
|  |  | `post_fpp` (1 thread) | 1.63 (1.75) | 37.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.63 (1.69) | 37.7× vs `post_ref` |
| sv_soft_array/clustered_5000 | equal | `post_ref` | 1.21e+03 (1.21e+03) |  |
|  |  | `post_fpp` (1 thread) | 16.1 (16.5) | 74.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 16 (16.3) | 75.2× vs `post_ref` |
| sv_with_soft_nms/clustered_5000 | equal | `post_ref` | 1.23e+03 (1.23e+03) |  |
|  |  | `post_fpp` (1 thread) | 15.7 (16.5) | 78.0× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 15.8 (17.1) | 77.7× vs `post_ref` |
| sv_wbf_array/clustered_5000 | equal | `post_ref` | 177 (179) |  |
|  |  | `post_fpp` (1 thread) | 3.78 (4.1) | 46.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 3.71 (4.06) | 47.8× vs `post_ref` |
| sv_soft_array/clustered_20000 | skipped:reference took 293 s (> 60 s) | | | |
| sv_with_soft_nms/clustered_20000 | skipped:reference took 320 s (> 60 s) | | | |
| sv_wbf_array/clustered_20000 | equal | `post_ref` | 1.07e+03 (1.11e+03) |  |
|  |  | `post_fpp` (1 thread) | 18.7 (21.2) | 56.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 20 (20.6) | 53.3× vs `post_ref` |

### fusion.nd.e2e.thumos14 (end to end)

Load average 2.5 → 2.3; GPU 0: idle processes of other programs (4, 4642 MiB).

ActionFormer on THUMOS14 (I3D features), the pre-NMS candidates (about 12,000 per video) fused with weighted_boxes_fusion_1d instead of its NMS; the end-to-end gain is large because inference takes tens of milliseconds while the reference fusion takes hundreds. post_actionformer_soft_nms is a different algorithm, for scale only.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| video_test_0000007 | equal | `infer` | 48.4 (49) |  |
|  |  | `e2e_ref` | 547 (571) |  |
|  |  | `e2e_dropin` (1 thread) | 58.1 (60.2) | 9.4× vs `e2e_ref` |
|  |  | `e2e_dropin` (8 threads) | 57.3 (58.1) | 9.5× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 58.9 (63.7) | 9.3× vs `e2e_ref` |
|  |  | `e2e_native` (8 threads) | 58 (60.5) | 9.4× vs `e2e_ref` |
| video_test_0000007:fusion_only | unchecked | `post_ref` | 504 (567) |  |
|  |  | `post_dropin` (1 thread) | 10.1 (11.2) | 50.0× vs `post_ref` |
|  |  | `post_dropin` (8 threads) | 8.96 (13.3) | 56.2× vs `post_ref` |
|  |  | `post_native` (1 thread) | 11.3 (11.9) | 44.7× vs `post_ref` |
|  |  | `post_native` (8 threads) | 10 (10.4) | 50.3× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 175 (184) |  |
| video_test_0000188 | equal | `infer` | 51.5 (52.3) |  |
|  |  | `e2e_ref` | 550 (569) |  |
|  |  | `e2e_dropin` (1 thread) | 61.7 (62.7) | 8.9× vs `e2e_ref` |
|  |  | `e2e_dropin` (8 threads) | 61 (63.3) | 9.0× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 62.4 (63.1) | 8.8× vs `e2e_ref` |
|  |  | `e2e_native` (8 threads) | 62 (62.2) | 8.9× vs `e2e_ref` |
| video_test_0000188:fusion_only | unchecked | `post_ref` | 500 (521) |  |
|  |  | `post_dropin` (1 thread) | 11.4 (16.1) | 43.8× vs `post_ref` |
|  |  | `post_dropin` (8 threads) | 10.2 (11) | 49.1× vs `post_ref` |
|  |  | `post_native` (1 thread) | 12.1 (13) | 41.1× vs `post_ref` |
|  |  | `post_native` (8 threads) | 10.8 (13.2) | 46.5× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 154 (172) |  |
| video_test_0000355 | equal | `infer` | 60.4 (63.1) |  |
|  |  | `e2e_ref` | 541 (568) |  |
|  |  | `e2e_dropin` (1 thread) | 70.7 (74.9) | 7.6× vs `e2e_ref` |
|  |  | `e2e_dropin` (8 threads) | 69.3 (69.9) | 7.8× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 74.6 (87.6) | 7.2× vs `e2e_ref` |
|  |  | `e2e_native` (8 threads) | 70.3 (73.8) | 7.7× vs `e2e_ref` |
| video_test_0000355:fusion_only | unchecked | `post_ref` | 480 (493) |  |
|  |  | `post_dropin` (1 thread) | 11.1 (11.5) | 43.3× vs `post_ref` |
|  |  | `post_dropin` (8 threads) | 9.51 (10) | 50.4× vs `post_ref` |
|  |  | `post_native` (1 thread) | 12.3 (12.9) | 39.1× vs `post_ref` |
|  |  | `post_native` (8 threads) | 9.95 (10.8) | 48.2× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 125 (167) |  |
| video_test_0000379 | equal | `infer` | 70.8 (71.7) |  |
|  |  | `e2e_ref` | 589 (596) |  |
|  |  | `e2e_dropin` (1 thread) | 81.1 (83.1) | 7.3× vs `e2e_ref` |
|  |  | `e2e_dropin` (8 threads) | 82 (84.6) | 7.2× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 82 (87.4) | 7.2× vs `e2e_ref` |
|  |  | `e2e_native` (8 threads) | 82.5 (87.5) | 7.1× vs `e2e_ref` |
| video_test_0000379:fusion_only | unchecked | `post_ref` | 525 (567) |  |
|  |  | `post_dropin` (1 thread) | 11.5 (12.1) | 45.7× vs `post_ref` |
|  |  | `post_dropin` (8 threads) | 11.3 (11.7) | 46.6× vs `post_ref` |
|  |  | `post_native` (1 thread) | 11.8 (13) | 44.6× vs `post_ref` |
|  |  | `post_native` (8 threads) | 12.1 (12.8) | 43.5× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 138 (170) |  |
| video_test_0000464 | equal | `infer` | 63.4 (68.5) |  |
|  |  | `e2e_ref` | 587 (604) |  |
|  |  | `e2e_dropin` (1 thread) | 73.3 (73.6) | 8.0× vs `e2e_ref` |
|  |  | `e2e_dropin` (8 threads) | 73.9 (76.6) | 7.9× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 74.1 (75.4) | 7.9× vs `e2e_ref` |
|  |  | `e2e_native` (8 threads) | 73.6 (75.8) | 8.0× vs `e2e_ref` |
| video_test_0000464:fusion_only | unchecked | `post_ref` | 517 (532) |  |
|  |  | `post_dropin` (1 thread) | 10.6 (11.5) | 48.9× vs `post_ref` |
|  |  | `post_dropin` (8 threads) | 10.1 (10.7) | 51.3× vs `post_ref` |
|  |  | `post_native` (1 thread) | 12.2 (12.6) | 42.5× vs `post_ref` |
|  |  | `post_native` (8 threads) | 11 (11.5) | 46.9× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 134 (165) |  |
| video_test_0000601 | equal | `infer` | 48.6 (52.1) |  |
|  |  | `e2e_ref` | 582 (603) |  |
|  |  | `e2e_dropin` (1 thread) | 58.4 (59.2) | 10.0× vs `e2e_ref` |
|  |  | `e2e_dropin` (8 threads) | 55.2 (56.5) | 10.5× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 60 (62) | 9.7× vs `e2e_ref` |
|  |  | `e2e_native` (8 threads) | 56.2 (59) | 10.4× vs `e2e_ref` |
| video_test_0000601:fusion_only | unchecked | `post_ref` | 550 (589) |  |
|  |  | `post_dropin` (1 thread) | 10.9 (15.5) | 50.6× vs `post_ref` |
|  |  | `post_dropin` (8 threads) | 7.48 (7.75) | 73.5× vs `post_ref` |
|  |  | `post_native` (1 thread) | 12.4 (13.1) | 44.3× vs `post_ref` |
|  |  | `post_native` (8 threads) | 8.65 (12.3) | 63.6× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 110 (129) |  |

### fusion.nd.kernel.wbf (kernel)

Load average 2.4 → 2.4; GPU 0: idle processes of other programs (4, 4642 MiB).

The clustering of the largest label: the reference's find_matching_box / find_matching_line_segment_quickly loop with get_weighted_box, on the reference's own prefiltered rows, against one C++ call. Cluster counts must agree.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 3d/999 | equal | `kernel_ref` | 21.4 (22.4) |  |
|  |  | `kernel_fpp` (1 thread) | 0.372 (0.506) | 57.6× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 0.363 (0.38) | 59.0× vs `kernel_ref` |
| 3d/3000 | equal | `kernel_ref` | 167 (185) |  |
|  |  | `kernel_fpp` (1 thread) | 0.745 (0.848) | 224.1× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 0.734 (3)† | 227.5× vs `kernel_ref` |
| 3d/9999 | equal | `kernel_ref` | 1.72e+03 (1.78e+03) |  |
|  |  | `kernel_fpp` (1 thread) | 3.01 (3.67) | 572.3× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 2.86 (3.44) | 602.0× vs `kernel_ref` |
| 1d/999 | equal | `kernel_ref` | 19 (20.3) |  |
|  |  | `kernel_fpp` (1 thread) | 0.29 (0.34) | 65.7× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 0.294 (0.323) | 64.8× vs `kernel_ref` |
| 1d/3000 | equal | `kernel_ref` | 72.6 (73.4) |  |
|  |  | `kernel_fpp` (1 thread) | 0.599 (0.677) | 121.2× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 0.615 (0.697) | 118.0× vs `kernel_ref` |
| 1d/9999 | equal | `kernel_ref` | 537 (544) |  |
|  |  | `kernel_fpp` (1 thread) | 1.69 (1.98) | 317.0× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 1.7 (2.24) | 316.3× vs `kernel_ref` |

### fusion.nd.postprocess.wbf (postprocess)

Load average 2.4 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

weighted_boxes_fusion_3d / _1d of the drop-in and the native fpp.weighted_boxes_fusion against ensemble-boxes 1.0.11 on synthetic 3-model lists. The native call uses FastPiPo's tie rule and can fuse tied boxes differently.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 3d/999 | equal | `post_ref` | 61.2 (62.1) |  |
|  |  | `post_fpp` (1 thread) | 3.13 (3.36) | 19.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 3.22 (4.85) | 19.0× vs `post_ref` |
|  |  | `post_native` (1 thread) | 2.58 (2.66) | 23.7× vs `post_ref` |
|  |  | `post_native` (8 threads) | 2.58 (2.75) | 23.7× vs `post_ref` |
| 3d/3000 | equal | `post_ref` | 486 (490) |  |
|  |  | `post_fpp` (1 thread) | 6.53 (6.82) | 74.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 6.51 (6.74) | 74.6× vs `post_ref` |
|  |  | `post_native` (1 thread) | 6.55 (6.97) | 74.1× vs `post_ref` |
|  |  | `post_native` (8 threads) | 6.55 (6.87) | 74.1× vs `post_ref` |
| 3d/9999 | equal | `post_ref` | 5.06e+03 (5.07e+03) |  |
|  |  | `post_fpp` (1 thread) | 21 (30.6) | 240.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 21.6 (21.8) | 233.9× vs `post_ref` |
|  |  | `post_native` (1 thread) | 24.9 (27.7) | 202.8× vs `post_ref` |
|  |  | `post_native` (8 threads) | 25.3 (25.4) | 200.0× vs `post_ref` |
| 1d/999 | equal | `post_ref` | 51 (54.2) |  |
|  |  | `post_fpp` (1 thread) | 1.69 (1.79) | 30.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.73 (1.88) | 29.6× vs `post_ref` |
|  |  | `post_native` (1 thread) | 1.31 (1.56) | 38.9× vs `post_ref` |
|  |  | `post_native` (8 threads) | 1.33 (1.58) | 38.2× vs `post_ref` |
| 1d/3000 | equal | `post_ref` | 219 (240) |  |
|  |  | `post_fpp` (1 thread) | 3.06 (3.63) | 71.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 2.93 (3.04) | 74.8× vs `post_ref` |
|  |  | `post_native` (1 thread) | 2.61 (2.8) | 84.1× vs `post_ref` |
|  |  | `post_native` (8 threads) | 2.68 (2.72) | 81.6× vs `post_ref` |
| 1d/9999 | equal | `post_ref` | 1.52e+03 (1.53e+03) |  |
|  |  | `post_fpp` (1 thread) | 7.42 (7.59) | 205.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 7.46 (7.64) | 204.2× vs `post_ref` |
|  |  | `post_native` (1 thread) | 7.83 (7.93) | 194.5× vs `post_ref` |
|  |  | `post_native` (8 threads) | 7.64 (8.1) | 199.5× vs `post_ref` |

### fusion.oriented.e2e.slicer (end to end)

Load average 1.5 → 2.0; GPU 0: idle processes of other programs (4, 4642 MiB).

InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's oriented soft-NMS on the densest DOTA validation images; slicer_none is the slicer alone and fpp_tiles_soft is the array-native path (merge_tiles(method='soft_nms'), no Detections). The gain is smallest where the slicer's own inference takes 0.9 to 1.6 s.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0897 | equal | `slicer_none` | 328 (338) |  |
|  |  | `slicer_sv_soft` | 4.15e+03 (4.2e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 332 (351) | 12.5× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 335 (351) | 12.4× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 309 (324) | 13.4× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (8 threads) | 308 (311) | 13.5× vs `slicer_sv_soft` |
| P1478 | equal | `slicer_none` | 149 (156) |  |
|  |  | `slicer_sv_soft` | 1.32e+03 (1.33e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 151 (154) | 8.7× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 153 (157) | 8.6× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 142 (151) | 9.3× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (8 threads) | 142 (142) | 9.3× vs `slicer_sv_soft` |
| P0706 | equal | `slicer_none` | 63.8 (68.8) |  |
|  |  | `slicer_sv_soft` | 2.87e+03 (2.91e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 68 (69.9) | 42.2× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 67.8 (71.1) | 42.3× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 63.8 (74.9) | 45.0× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (8 threads) | 63.4 (67.6) | 45.2× vs `slicer_sv_soft` |
| P1397 | equal | `slicer_none` | 797 (804) |  |
|  |  | `slicer_sv_soft` | 1.75e+03 (1.79e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 799 (808) | 2.2× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 797 (817) | 2.2× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 750 (755) | 2.3× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (8 threads) | 751 (757) | 2.3× vs `slicer_sv_soft` |
| P0262 | equal | `slicer_none` | 163 (167) |  |
|  |  | `slicer_sv_soft` | 1.64e+03 (1.71e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 166 (169) | 9.9× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 165 (169) | 10.0× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 153 (156) | 10.7× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (8 threads) | 153 (154) | 10.7× vs `slicer_sv_soft` |
| P1854 | equal | `slicer_none` | 1.49e+03 (1.51e+03) |  |
|  |  | `slicer_sv_soft` | 2.38e+03 (2.39e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 1.49e+03 (1.51e+03) | 1.6× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (8 threads) | 1.48e+03 (1.5e+03) | 1.6× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 1.42e+03 (1.43e+03) | 1.7× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (8 threads) | 1.41e+03 (1.41e+03) | 1.7× vs `slicer_sv_soft` |

### fusion.oriented.e2e.tta (end to end)

Load average 2.0 → 2.3; GPU 0: idle processes of other programs (4, 4642 MiB).

Three-pass test-time augmentation with yolo26n-obb on the densest DOTA-v1.0 validation images, fused as rotated boxes and as quadrangles with the drop-in against ensemble-boxes. The gain is large where the image has thousands of boxes and close to none where whole-image inference finds few (276 boxes on one large image). Inference is the floor; tta_post_* rows are the fusion alone.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0897 | equal | `tta_infer` | 155 (163) |  |
|  |  | `tta_ref_rotated` | 915 (938) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 178 (181) | 5.2× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (8 threads) | 178 (179) | 5.1× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 2.33e+03 (2.4e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 170 (171) | 13.7× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (8 threads) | 170 (172) | 13.7× vs `tta_ref_quadrangle` |
| P0897:fusion_only | unchecked | `tta_post_ref_rotated` | 756 (762) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 22.7 (23.8) | 33.3× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (8 threads) | 22.2 (23) | 34.1× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 2.17e+03 (2.17e+03) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 14.7 (15.2) | 147.0× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (8 threads) | 14.8 (15.3) | 146.6× vs `tta_post_ref_quadrangle` |
| P1478 | equal | `tta_infer` | 169 (170) |  |
|  |  | `tta_ref_rotated` | 885 (889) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 192 (195) | 4.6× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (8 threads) | 193 (198) | 4.6× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 2.02e+03 (2.04e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 184 (186) | 11.0× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (8 threads) | 186 (201) | 10.9× vs `tta_ref_quadrangle` |
| P1478:fusion_only | unchecked | `tta_post_ref_rotated` | 718 (724) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 23.5 (23.5) | 30.6× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (8 threads) | 23.1 (23.4) | 31.1× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.86e+03 (1.86e+03) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 14.9 (14.9) | 125.1× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (8 threads) | 14.9 (14.9) | 124.7× vs `tta_post_ref_quadrangle` |
| P0706 | equal | `tta_infer` | 126 (131) |  |
|  |  | `tta_ref_rotated` | 574 (582) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 142 (151) | 4.1× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (8 threads) | 145 (153) | 4.0× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.41e+03 (1.51e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 139 (144) | 10.2× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (8 threads) | 136 (150) | 10.4× vs `tta_ref_quadrangle` |
| P0706:fusion_only | unchecked | `tta_post_ref_rotated` | 442 (451) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 17.1 (17.1) | 25.9× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (8 threads) | 16.6 (16.8) | 26.5× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.26e+03 (1.27e+03) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 10.1 (10.2) | 124.2× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (8 threads) | 10 (10.2) | 125.9× vs `tta_post_ref_quadrangle` |
| P1397 | equal | `tta_infer` | 341 (348) |  |
|  |  | `tta_ref_rotated` | 692 (714) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 357 (360) | 1.9× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (8 threads) | 357 (368) | 1.9× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.14e+03 (1.14e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 348 (355) | 3.3× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (8 threads) | 347 (360) | 3.3× vs `tta_ref_quadrangle` |
| P1397:fusion_only | unchecked | `tta_post_ref_rotated` | 368 (382) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 16.5 (17.1) | 22.3× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (8 threads) | 16.8 (17.1) | 21.9× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 811 (820) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 8.01 (8.02) | 101.2× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (8 threads) | 7.66 (7.7) | 105.8× vs `tta_post_ref_quadrangle` |
| P0262 | equal | `tta_infer` | 109 (115) |  |
|  |  | `tta_ref_rotated` | 449 (466) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 123 (124) | 3.7× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (8 threads) | 123 (124) | 3.6× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.05e+03 (1.06e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 116 (122) | 9.1× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (8 threads) | 116 (129) | 9.1× vs `tta_ref_quadrangle` |
| P0262:fusion_only | unchecked | `tta_post_ref_rotated` | 339 (341) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 15.1 (15.5) | 22.5× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (8 threads) | 15.7 (15.7) | 21.6× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 944 (946) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 8.64 (8.73) | 109.3× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (8 threads) | 8.82 (8.89) | 107.1× vs `tta_post_ref_quadrangle` |
| P1854 | equal | `tta_infer` | 740 (845) |  |
|  |  | `tta_ref_rotated` | 788 (930) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 762 (885) | 1.0× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (8 threads) | 756 (921) | 1.0× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 735 (861) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 695 (780) | 1.1× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (8 threads) | 769 (868) | 1.0× vs `tta_ref_quadrangle` |
| P1854:fusion_only | unchecked | `tta_post_ref_rotated` | 32.3 (32.6) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 3.96 (4.2) | 8.1× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (8 threads) | 3.97 (4.05) | 8.1× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 84.2 (86) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 2.46 (2.55) | 34.2× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (8 threads) | 2.39 (2.41) | 35.2× vs `tta_post_ref_quadrangle` |

### fusion.oriented.kernel.soft_nms (kernel)

Load average 2.2 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

The oriented soft-NMS core (pair search plus decay sum) against supervision's oriented IoU matrix plus decay.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 500 | equal | `kernel_ref` | 291 (297) |  |
|  |  | `kernel_fpp` (1 thread) | 0.548 (0.598) | 530.6× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 0.54 (0.577) | 538.7× vs `kernel_ref` |
| 1000 | equal | `kernel_ref` | 719 (756) |  |
|  |  | `kernel_fpp` (1 thread) | 1.05 (1.12) | 687.1× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 1.04 (1.08) | 693.8× vs `kernel_ref` |
| 3000 | equal | `kernel_ref` | 3.32e+03 (3.35e+03) |  |
|  |  | `kernel_fpp` (1 thread) | 3.67 (3.7) | 905.9× vs `kernel_ref` |
|  |  | `kernel_fpp` (8 threads) | 3.57 (3.71) | 931.1× vs `kernel_ref` |

### fusion.oriented.postprocess.soft_nms (postprocess)

Load average 1.6 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.supervision.with_soft_nms on oriented detections against Detections.with_soft_nms at 500 to 3,000 boxes (supervision builds an N x N matrix and loops over pairs in Python).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 500 | equal | `post_ref` | 290 (301) |  |
|  |  | `post_fpp` (1 thread) | 1.15 (1.2) | 251.9× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.09 (1.17) | 265.1× vs `post_ref` |
| 1000 | equal | `post_ref` | 730 (832) |  |
|  |  | `post_fpp` (1 thread) | 1.86 (10.1)† | 393.4× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 1.85 (1.94) | 394.8× vs `post_ref` |
| 3000 | equal | `post_ref` | 3.32e+03 (3.33e+03) |  |
|  |  | `post_fpp` (1 thread) | 5.59 (5.69) | 594.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 5.54 (5.79) | 599.7× vs `post_ref` |

### fusion.oriented.postprocess.wbf (postprocess)

Load average 1.6 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated / _quadrangle against ensemble-boxes 1.0.11 on synthetic 3-model lists, bit for bit, at 1,000 to 10,000 boxes. `breakdown` splits the FastPiPo time into the NumPy calls that must stay in NumPy for exactness and the rest.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rotated/999 | equal | `post_ref` | 149 (160) |  |
|  |  | `post_fpp` (1 thread) | 9.77 (9.91) | 15.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 9.67 (9.89) | 15.4× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 8.538030087947845, "numpy_batch_ms": 0.4060119390487671, "numpy_join_ms": 0.0, "total_ms": 8.944042026996613}}` | |
| rotated/3000 | equal | `post_ref` | 762 (783) |  |
|  |  | `post_fpp` (1 thread) | 25.8 (27.8) | 29.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 25.4 (26.3) | 30.0× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 24.309441447257996, "numpy_batch_ms": 1.0271668434143066, "numpy_join_ms": 0.0, "total_ms": 25.336608290672302}}` | |
| rotated/9999 | equal | `post_ref` | 6.13e+03 (6.42e+03) |  |
|  |  | `post_fpp` (1 thread) | 94.2 (95.2) | 65.1× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 93.6 (95.3) | 65.5× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 88.06773275136948, "numpy_batch_ms": 3.3101141452789307, "numpy_join_ms": 0.0, "total_ms": 91.3778468966484}}` | |
| quadrangle/999 | equal | `post_ref` | 392 (402) |  |
|  |  | `post_fpp` (1 thread) | 5.39 (5.5) | 72.7× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 5.44 (5.55) | 72.1× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 2.792060375213623, "numpy_batch_ms": 1.819603145122528, "numpy_join_ms": 0.0, "total_ms": 4.611663520336151}}` | |
| quadrangle/3000 | equal | `post_ref` | 1.79e+03 (1.8e+03) |  |
|  |  | `post_fpp` (1 thread) | 13.8 (15.7) | 129.3× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 14 (14.2) | 127.4× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 8.318893611431122, "numpy_batch_ms": 4.655294120311737, "numpy_join_ms": 0.0, "total_ms": 12.974187731742859}}` | |
| quadrangle/9999 | equal | `post_ref` | 1.27e+04 (1.31e+04) |  |
|  |  | `post_fpp` (1 thread) | 56.9 (58.1) | 223.6× vs `post_ref` |
|  |  | `post_fpp` (8 threads) | 57.3 (57.8) | 222.2× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 41.55116528272629, "numpy_batch_ms": 13.467274606227875, "numpy_join_ms": 0.0, "total_ms": 55.01843988895416}}` | |

### keypoints.seam.synthetic (postprocess)

Load average 1.8 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

Counts, not times: rows kept, people kept twice or more, people lost, for a box NMS and for OKS NMS at several thresholds, on synthetic skeletons cut by a tile seam.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | unchecked | | | |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | unchecked | | | |

### masks.e2e.inference_slicer (end to end)

Load average 1.6 → 7.3; GPU 0: idle processes of other programs (4, 4642 MiB).

**Busy machine: load average 7.30 > 4.0 at the end.**

sv.InferenceSlicer(overlap_filter=NONE) + fastpipo.supervision.with_nmm against the slicer's own NON_MAX_MERGE filter, YOLOv8m-seg (COCO weights) at imgsz 320, conf 0.1, retina_masks, tiles 320 px with 64 px overlap, on the bus.jpg image shipped with Ultralytics. With dense masks the whole call is several times faster because supervision's dense overlap dominates its own filter; with compact_masks=True the end-to-end time is EQUAL (no gain). A COCO model on a street scene gives only about 100 boxes before merging, so this undercounts the post-processing cost; none with masks trained for a dense domain was available.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 5.32e+03 (5.54e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (1 thread) | 4.06e+03 (4.08e+03) | 1.3× vs `supervision_slicer_own_filter` |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (8 threads) | 4.04e+03 (4.19e+03) | 1.3× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 659 (804) |  |
|  |  | `postprocess_fastpipo_with_nmm` (1 thread) | 63.1 (65.7) | 10.4× vs `postprocess_supervision_with_nmm` |
|  |  | `postprocess_fastpipo_with_nmm` (8 threads) | 39.8 (41.3) | 16.6× vs `postprocess_supervision_with_nmm` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 3.3e+03 (3.34e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (1 thread) | 3.24e+03 (3.38e+03) | 1.0× vs `supervision_slicer_own_filter` |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (8 threads) | 3.31e+03 (3.4e+03) | 1.0× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 44 (47.9) |  |
|  |  | `postprocess_fastpipo_with_nmm` (1 thread) | 17.3 (17.8) | 2.5× vs `postprocess_supervision_with_nmm` |
|  |  | `postprocess_fastpipo_with_nmm` (8 threads) | 17.4 (17.9) | 2.5× vs `postprocess_supervision_with_nmm` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136 | equal | `supervision_slicer_own_filter` | 6.74e+03 (6.91e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (1 thread) | 6.69e+03 (6.71e+03) | 1.0× vs `supervision_slicer_own_filter` |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (8 threads) | 6.7e+03 (6.81e+03) | 1.0× vs `supervision_slicer_own_filter` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136:merge_only | unchecked | `postprocess_supervision_with_nmm` | 53.3 (54.3) |  |
|  |  | `postprocess_fastpipo_with_nmm` (1 thread) | 27.4 (30.6) | 1.9× vs `postprocess_supervision_with_nmm` |
|  |  | `postprocess_fastpipo_with_nmm` (8 threads) | 27.9 (28.1) | 1.9× vs `postprocess_supervision_with_nmm` |

### masks.postprocess.sahi_dropin (postprocess)

Load average 1.4 → 1.4; GPU 0: idle processes of other programs (4, 4642 MiB).

FastGreedyNMMPostprocess against SAHI's GreedyNMMPostprocess on predictions with masks (640x640, IoS 0.3): little gain, because SAHI's polygon merge dominates. FastPiPo is not faster here, and this is stated.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 640x640 39 predictions | equal | `fastpipo_FastGreedyNMMPostprocess` (1 thread) | 14.3 (16.1) | 1.1× vs `sahi_GreedyNMMPostprocess` |
|  |  | `fastpipo_FastGreedyNMMPostprocess` (8 threads) | 14.6 (16.7) | 1.1× vs `sahi_GreedyNMMPostprocess` |
|  |  | `sahi_GreedyNMMPostprocess` | 15.5 (18.4) |  |
| 640x640 119 predictions | equal | `fastpipo_FastGreedyNMMPostprocess` (1 thread) | 44.5 (51.4) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `fastpipo_FastGreedyNMMPostprocess` (8 threads) | 48.1 (51.5) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `sahi_GreedyNMMPostprocess` | 46.3 (47.5) |  |

### masks.window.synthetic (kernel)

Load average 1.4 → 2.2; GPU 0: idle processes of other programs (4, 4642 MiB).

resize_masks(output='crop') decodes one window per mask against the dense decode followed by CropMasks.from_dense (the v0.8 crop path) on small masks (1.6% of the pixels set). The ratio shrinks as the masks grow, because the dense decode touches the whole image either way. An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 100 maps 160x160 -> 1080x1920 bilinear | unchecked | `crop_window` (1 thread) | 19 (20.5) | 28.5× vs `dense_then_from_dense` |
|  |  | `crop_window` (8 threads) | 12.9 (13.4) | 41.9× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 542 (570) |  |
|  |  | `dense_only` | 515 (535) |  |
| 100 maps 160x160 -> 1080x1920 nearest | unchecked | `crop_window` (1 thread) | 17 (18.2) | 32.1× vs `dense_then_from_dense` |
|  |  | `crop_window` (8 threads) | 10.8 (12) | 50.4× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 545 (583) |  |
|  |  | `dense_only` | 506 (541) |  |
| 20 maps 160x160 -> 2160x3840 bilinear | unchecked | `crop_window` (1 thread) | 12.7 (17.3) | 33.6× vs `dense_then_from_dense` |
|  |  | `crop_window` (8 threads) | 18.5 (20.7) | 23.0× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 425 (478) |  |
|  |  | `dense_only` | 398 (439) |  |
| 20 maps 160x160 -> 2160x3840 nearest | unchecked | `crop_window` (1 thread) | 10.9 (12.1) | 38.7× vs `dense_then_from_dense` |
|  |  | `crop_window` (8 threads) | 17.2 (20.8) | 24.5× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 423 (466) |  |
|  |  | `dense_only` | 400 (410) |  |
| 300 maps 80x80 -> 1080x1920 bilinear | unchecked | `crop_window` (1 thread) | 62.1 (66.9) | 25.1× vs `dense_then_from_dense` |
|  |  | `crop_window` (8 threads) | 33.8 (49.9) | 46.2× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 1.56e+03 (1.74e+03) |  |
|  |  | `dense_only` | 1.46e+03 (1.55e+03) |  |
| 300 maps 80x80 -> 1080x1920 nearest | unchecked | `crop_window` (1 thread) | 48.6 (59.5) | 32.4× vs `dense_then_from_dense` |
|  |  | `crop_window` (8 threads) | 31.4 (39.8) | 50.3× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 1.58e+03 (1.64e+03) |  |
|  |  | `dense_only` | 1.46e+03 (1.52e+03) |  |

### merge.greedy_nmm_kernel.real (kernel)

Load average 3.5 → 2.4; GPU 0: idle processes of other programs (4, 4642 MiB).

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_kernel` | 1.37 (1.48) |  |
|  |  | `fpp_array` (1 thread) | 0.34 (0.385) | 4.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.344 (0.389) | 4.0× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_kernel` | 2.69 (2.84) |  |
|  |  | `fpp_array` (1 thread) | 0.571 (0.623) | 4.7× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.578 (0.626) | 4.6× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_kernel` | 0.678 (0.714) |  |
|  |  | `fpp_array` (1 thread) | 0.2 (0.221) | 3.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.203 (0.218) | 3.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_kernel` | 8.96 (9.31) |  |
|  |  | `fpp_array` (1 thread) | 1.21 (1.27) | 7.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.2 (1.27) | 7.5× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_kernel` | 56 (59.2) |  |
|  |  | `fpp_array` (1 thread) | 2.89 (3.23) | 19.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 2.92 (3.11) | 19.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_kernel.synthetic (kernel)

Load average 2.4 → 2.5; GPU 0: idle processes of other programs (4, 4642 MiB).

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_kernel` | 0.987 (1.05) |  |
|  |  | `fpp_array` (1 thread) | 0.272 (0.3) | 3.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.271 (0.307) | 3.6× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_1000 | equal | `sahi_numba_kernel` | 1.95 (2.06) |  |
|  |  | `fpp_array` (1 thread) | 0.4 (0.459) | 4.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.397 (0.434) | 4.9× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_2000 | equal | `sahi_numba_kernel` | 4.19 (4.28) |  |
|  |  | `fpp_array` (1 thread) | 0.667 (0.71) | 6.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.664 (0.698) | 6.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_5000 | equal | `sahi_numba_kernel` | 15.4 (16.1) |  |
|  |  | `fpp_array` (1 thread) | 1.58 (1.81) | 9.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.58 (1.78) | 9.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_20000 | equal | `sahi_numba_kernel` | 140 (144) |  |
|  |  | `fpp_array` (1 thread) | 7.29 (8.08) | 19.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 8.01 (8.95) | 17.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_500 | equal | `sahi_numba_kernel` | 1.05 (1.1) |  |
|  |  | `fpp_array` (1 thread) | 0.276 (0.297) | 3.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.276 (0.297) | 3.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_1000 | equal | `sahi_numba_kernel` | 2.22 (2.36) |  |
|  |  | `fpp_array` (1 thread) | 0.416 (0.441) | 5.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.411 (0.447) | 5.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_2000 | equal | `sahi_numba_kernel` | 5.13 (5.26) |  |
|  |  | `fpp_array` (1 thread) | 0.721 (0.736) | 7.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.711 (0.758) | 7.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_5000 | equal | `sahi_numba_kernel` | 20.6 (21) |  |
|  |  | `fpp_array` (1 thread) | 1.7 (1.84) | 12.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.73 (1.96) | 11.9× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_20000 | equal | `sahi_numba_kernel` | 158 (164) |  |
|  |  | `fpp_array` (1 thread) | 8.07 (8.88) | 19.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 9.12 (9.87) | 17.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_500 | equal | `sahi_numba_kernel` | 0.966 (1.01) |  |
|  |  | `fpp_array` (1 thread) | 0.29 (0.306) | 3.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.29 (0.331) | 3.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_1000 | equal | `sahi_numba_kernel` | 1.88 (2) |  |
|  |  | `fpp_array` (1 thread) | 0.448 (0.486) | 4.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.441 (0.481) | 4.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_2000 | equal | `sahi_numba_kernel` | 3.79 (3.93) |  |
|  |  | `fpp_array` (1 thread) | 0.757 (0.786) | 5.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.751 (0.795) | 5.0× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_5000 | equal | `sahi_numba_kernel` | 11.4 (11.7) |  |
|  |  | `fpp_array` (1 thread) | 1.83 (1.92) | 6.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.83 (1.98) | 6.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_20000 | equal | `sahi_numba_kernel` | 103 (105) |  |
|  |  | `fpp_array` (1 thread) | 8.76 (11.1) | 11.7× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 9.58 (10.3) | 10.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_500 | equal | `sahi_numba_kernel` | 0.991 (1.07) |  |
|  |  | `fpp_array` (1 thread) | 0.309 (0.337) | 3.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.312 (0.348) | 3.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_1000 | equal | `sahi_numba_kernel` | 1.81 (1.9) |  |
|  |  | `fpp_array` (1 thread) | 0.52 (0.563) | 3.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.532 (0.589) | 3.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_2000 | equal | `sahi_numba_kernel` | 3.45 (3.56) |  |
|  |  | `fpp_array` (1 thread) | 0.887 (0.937) | 3.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.882 (0.934) | 3.9× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_5000 | equal | `sahi_numba_kernel` | 10.1 (10.4) |  |
|  |  | `fpp_array` (1 thread) | 2.05 (2.17) | 4.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 2.09 (2.19) | 4.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_20000 | equal | `sahi_numba_kernel` | 88.6 (91.1) |  |
|  |  | `fpp_array` (1 thread) | 9.32 (9.95) | 9.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 10.7 (11) | 8.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_postprocess.real (postprocess)

Load average 2.3 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_full` | 12.8 (13.3) |  |
|  |  | `sahi_numpy_full` | 16.7 (17.4) |  |
|  |  | `fpp_adapter` (1 thread) | 1.65 (1.72) | 7.8× vs `sahi_numba_full`; 10.1× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 1.66 (1.74) | 7.8× vs `sahi_numba_full`; 10.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.357 (0.391) | 36.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.353 (0.399) | 36.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 20.3 (21.1) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_full` | 31.5 (32.8) |  |
|  |  | `sahi_numpy_full` | 41.7 (42.5) |  |
|  |  | `fpp_adapter` (1 thread) | 2.66 (2.76) | 11.8× vs `sahi_numba_full`; 15.7× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 2.68 (2.77) | 11.7× vs `sahi_numba_full`; 15.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.585 (0.639) | 53.8× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.59 (0.64) | 53.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 40.5 (42) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_full` | 4.76 (5.11) |  |
|  |  | `sahi_numpy_full` | 5.85 (6.1) |  |
|  |  | `fpp_adapter` (1 thread) | 0.851 (0.881) | 5.6× vs `sahi_numba_full`; 6.9× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 0.863 (0.885) | 5.5× vs `sahi_numba_full`; 6.8× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.214 (0.244) | 22.3× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.211 (0.233) | 22.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 8.82 (9.3) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_full` | 67.4 (69) |  |
|  |  | `sahi_numpy_full` | 122 (126) |  |
|  |  | `fpp_adapter` (1 thread) | 5.78 (5.96) | 11.6× vs `sahi_numba_full`; 21.2× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 5.73 (5.93) | 11.7× vs `sahi_numba_full`; 21.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.21 (1.31) | 55.7× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 1.2 (1.29) | 56.1× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 90.9 (93.6) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_full` | 196 (202) |  |
|  |  | `sahi_numpy_full` | 219 (225) |  |
|  |  | `fpp_adapter` (1 thread) | 14.6 (16.5) | 13.4× vs `sahi_numba_full`; 15.0× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 14.6 (15) | 13.4× vs `sahi_numba_full`; 15.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 2.93 (3.05) | 66.8× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 2.9 (3.03) | 67.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 207 (213) |  |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_postprocess.synthetic (postprocess)

Load average 1.8 → 2.2; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_full` | 12.4 (13.1) |  |
|  |  | `sahi_numpy_full` | 14.7 (15.2) |  |
|  |  | `fpp_adapter` (1 thread) | 1.39 (1.46) | 8.9× vs `sahi_numba_full`; 10.6× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 1.4 (1.49) | 8.9× vs `sahi_numba_full`; 10.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.273 (0.318) | 45.6× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.274 (0.294) | 45.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 16 (16.6) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_1000 | equal | `sahi_numba_full` | 24.4 (25.5) |  |
|  |  | `sahi_numpy_full` | 30.8 (32.5) |  |
|  |  | `fpp_adapter` (1 thread) | 2.27 (2.37) | 10.8× vs `sahi_numba_full`; 13.6× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 2.26 (2.32) | 10.8× vs `sahi_numba_full`; 13.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.409 (0.454) | 59.8× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.404 (0.432) | 60.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 29.9 (31.1) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_2000 | equal | `sahi_numba_full` | 49.2 (51.4) |  |
|  |  | `sahi_numpy_full` | 69.7 (71.9) |  |
|  |  | `fpp_adapter` (1 thread) | 3.75 (3.94) | 13.1× vs `sahi_numba_full`; 18.6× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 3.78 (3.94) | 13.0× vs `sahi_numba_full`; 18.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.677 (0.703) | 72.7× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.667 (0.802) | 73.8× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 58.9 (60.5) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_5000 | equal | `sahi_numba_full` | 129 (133) |  |
|  |  | `sahi_numpy_full` | 260 (270) |  |
|  |  | `fpp_adapter` (1 thread) | 8.21 (8.65) | 15.8× vs `sahi_numba_full`; 31.6× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 8.21 (8.59) | 15.8× vs `sahi_numba_full`; 31.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.58 (1.64) | 81.7× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 1.59 (1.8) | 81.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 159 (163) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_20000 | equal | `sahi_numba_full` | 625 (652) |  |
|  |  | `sahi_numpy_full` | 611 (631) |  |
|  |  | `fpp_adapter` (1 thread) | 31.3 (33) | 19.9× vs `sahi_numba_full`; 19.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 35 (38.2) | 17.9× vs `sahi_numba_full`; 17.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 6.88 (7.65) | 90.8× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 8.06 (8.97) | 77.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 607 (644) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_500 | equal | `sahi_numba_full` | 10.2 (10.7) |  |
|  |  | `sahi_numpy_full` | 12.9 (13.5) |  |
|  |  | `fpp_adapter` (1 thread) | 1.43 (1.53) | 7.2× vs `sahi_numba_full`; 9.0× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 1.43 (1.56) | 7.1× vs `sahi_numba_full`; 9.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.284 (0.318) | 35.9× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.287 (0.319) | 35.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 14.1 (15.3) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_1000 | equal | `sahi_numba_full` | 19.6 (21) |  |
|  |  | `sahi_numpy_full` | 26.8 (27.7) |  |
|  |  | `fpp_adapter` (1 thread) | 2.34 (2.42) | 8.4× vs `sahi_numba_full`; 11.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 2.33 (2.42) | 8.4× vs `sahi_numba_full`; 11.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.412 (0.462) | 47.6× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.419 (0.444) | 46.7× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 25.8 (26.9) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_2000 | equal | `sahi_numba_full` | 38.7 (39.5) |  |
|  |  | `sahi_numpy_full` | 61.3 (63.2) |  |
|  |  | `fpp_adapter` (1 thread) | 3.79 (3.91) | 10.2× vs `sahi_numba_full`; 16.2× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 3.85 (3.98) | 10.1× vs `sahi_numba_full`; 15.9× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.717 (0.779) | 54.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.717 (0.769) | 54.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 51 (52.9) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_5000 | equal | `sahi_numba_full` | 108 (109) |  |
|  |  | `sahi_numpy_full` | 259 (262) |  |
|  |  | `fpp_adapter` (1 thread) | 8.52 (8.79) | 12.6× vs `sahi_numba_full`; 30.4× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 8.54 (9.04) | 12.6× vs `sahi_numba_full`; 30.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.68 (1.8) | 64.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 1.69 (1.82) | 63.7× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 146 (150) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_20000 | equal | `sahi_numba_full` | 562 (587) |  |
|  |  | `sahi_numpy_full` | 544 (562) |  |
|  |  | `fpp_adapter` (1 thread) | 33.5 (34.7) | 16.8× vs `sahi_numba_full`; 16.3× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 36.7 (39.2) | 15.3× vs `sahi_numba_full`; 14.8× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 7.75 (8.46) | 72.5× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 8.92 (9.6) | 63.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 545 (569) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_500 | equal | `sahi_numba_full` | 12.6 (13.4) |  |
|  |  | `sahi_numpy_full` | 14.8 (16.4) |  |
|  |  | `fpp_adapter` (1 thread) | 1.36 (1.47) | 9.3× vs `sahi_numba_full`; 10.9× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 1.39 (1.45) | 9.1× vs `sahi_numba_full`; 10.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.29 (0.312) | 43.7× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.293 (0.323) | 43.1× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 15.9 (16.4) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_1000 | equal | `sahi_numba_full` | 25.7 (26.7) |  |
|  |  | `sahi_numpy_full` | 31.7 (32.9) |  |
|  |  | `fpp_adapter` (1 thread) | 2.22 (2.31) | 11.6× vs `sahi_numba_full`; 14.3× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 2.23 (2.33) | 11.5× vs `sahi_numba_full`; 14.2× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.451 (0.529) | 56.9× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.44 (0.505) | 58.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 30.1 (31.5) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_2000 | equal | `sahi_numba_full` | 51.5 (53.4) |  |
|  |  | `sahi_numpy_full` | 69.9 (73.1) |  |
|  |  | `fpp_adapter` (1 thread) | 3.45 (3.69) | 14.9× vs `sahi_numba_full`; 20.3× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 3.43 (3.58) | 15.0× vs `sahi_numba_full`; 20.3× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.747 (0.804) | 68.9× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.744 (0.797) | 69.1× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 59.8 (61.4) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_5000 | equal | `sahi_numba_full` | 136 (140) |  |
|  |  | `sahi_numpy_full` | 276 (283) |  |
|  |  | `fpp_adapter` (1 thread) | 7.19 (7.49) | 18.8× vs `sahi_numba_full`; 38.4× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 7.13 (7.39) | 19.0× vs `sahi_numba_full`; 38.7× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.83 (1.94) | 74.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 1.84 (1.96) | 73.6× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 163 (168) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_20000 | equal | `sahi_numba_full` | 652 (667) |  |
|  |  | `sahi_numpy_full` | 812 (837) |  |
|  |  | `fpp_adapter` (1 thread) | 24.6 (27.7) | 26.5× vs `sahi_numba_full`; 33.0× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 27.7 (30) | 23.5× vs `sahi_numba_full`; 29.3× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 8.23 (11.1) | 79.3× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 9.54 (9.86) | 68.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 813 (838) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_500 | equal | `sahi_numba_full` | 13 (13.3) |  |
|  |  | `sahi_numpy_full` | 14.8 (16.2) |  |
|  |  | `fpp_adapter` (1 thread) | 1.43 (1.57) | 9.1× vs `sahi_numba_full`; 10.4× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 1.44 (1.51) | 9.0× vs `sahi_numba_full`; 10.3× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.309 (0.323) | 42.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.313 (0.338) | 41.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 16.2 (16.8) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_1000 | equal | `sahi_numba_full` | 26.4 (27.4) |  |
|  |  | `sahi_numpy_full` | 31.7 (32.9) |  |
|  |  | `fpp_adapter` (1 thread) | 2.23 (2.38) | 11.8× vs `sahi_numba_full`; 14.2× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 2.21 (2.35) | 12.0× vs `sahi_numba_full`; 14.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.523 (0.57) | 50.4× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.528 (0.598) | 50.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 30.9 (31.9) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_2000 | equal | `sahi_numba_full` | 54.5 (55.5) |  |
|  |  | `sahi_numpy_full` | 72.7 (74.1) |  |
|  |  | `fpp_adapter` (1 thread) | 3.33 (3.45) | 16.4× vs `sahi_numba_full`; 21.8× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 3.34 (3.47) | 16.3× vs `sahi_numba_full`; 21.8× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.873 (0.939) | 62.4× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 0.888 (0.915) | 61.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 62.2 (65.5) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_5000 | equal | `sahi_numba_full` | 137 (142) |  |
|  |  | `sahi_numpy_full` | 262 (267) |  |
|  |  | `fpp_adapter` (1 thread) | 7.04 (7.34) | 19.4× vs `sahi_numba_full`; 37.2× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 7.06 (7.53) | 19.3× vs `sahi_numba_full`; 37.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 2.03 (2.15) | 67.3× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 2.06 (2.19) | 66.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 163 (168) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_20000 | equal | `sahi_numba_full` | 637 (652) |  |
|  |  | `sahi_numpy_full` | 845 (866) |  |
|  |  | `fpp_adapter` (1 thread) | 23.6 (24.8) | 27.0× vs `sahi_numba_full`; 35.8× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (8 threads) | 26.9 (31) | 23.7× vs `sahi_numba_full`; 31.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 9.1 (9.96) | 70.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (8 threads) | 10.6 (12) | 60.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 840 (851) |  |
| | | extra | `{"infeasible": {}}` | |

### merge.nms_kernel.real (kernel)

Load average 2.7 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_kernel` | 1.06 (1.19) |  |
|  |  | `fpp_array` (1 thread) | 0.364 (0.429) | 2.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.37 (0.406) | 2.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.02 (1.07) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.328 (0.361) | 3.1× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.331 (0.36) | 3.1× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.568 (0.614) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.999 (1.05) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.889 (0.93) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.014177471399307251}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_kernel` | 2.29 (2.47) |  |
|  |  | `fpp_array` (1 thread) | 0.656 (0.692) | 3.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.634 (0.685) | 3.6× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 3.01 (3.17) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.626 (0.699) | 4.8× vs `sahi_numba_agnostic_kernel`; 2.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.626 (0.666) | 4.8× vs `sahi_numba_agnostic_kernel`; 2.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.32 (1.44) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.41 (2.53) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.997 (1.05) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0028481855988502502}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_kernel` | 0.534 (0.584) |  |
|  |  | `fpp_array` (1 thread) | 0.216 (0.261) | 2.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.222 (0.252) | 2.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.288 (0.315) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.195 (0.214) | 1.5× vs `sahi_numba_agnostic_kernel`; 1.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.197 (0.218) | 1.5× vs `sahi_numba_agnostic_kernel`; 1.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.187 (0.226) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.512 (0.607) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.799 (0.86) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.00046566128730773926}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_kernel` | 9.18 (10.1) |  |
|  |  | `fpp_array` (1 thread) | 1.38 (1.47) | 6.7× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.39 (1.5) | 6.6× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 14.9 (15.4) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.4 (1.67) | 10.6× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 1.39 (1.49) | 10.7× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 3.5 (3.68) |  |
|  |  | `ref_tv_batched_nms_cpu` | 9.49 (9.59) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.49 (1.57) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.025021471083164215}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_kernel` | 32.3 (33.2) |  |
|  |  | `fpp_array` (1 thread) | 3.36 (3.54) | 9.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 3.41 (3.65) | 9.5× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 33.4 (34.2) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 3.67 (3.87) | 9.1× vs `sahi_numba_agnostic_kernel`; 2.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 3.66 (4.02) | 9.1× vs `sahi_numba_agnostic_kernel`; 2.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 10.6 (11.2) |  |
|  |  | `ref_tv_batched_nms_cpu` | 71.9 (116) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 5 (5.07) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.03362017124891281}` | |

### merge.nms_kernel.synthetic (kernel)

Load average 1.6 → 3.0; GPU 0: idle processes of other programs (4, 4642 MiB).

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_kernel` | 0.713 (0.785) |  |
|  |  | `fpp_array` (1 thread) | 0.29 (0.313) | 2.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.287 (0.322) | 2.5× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.694 (0.744) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.267 (0.286) | 2.6× vs `sahi_numba_agnostic_kernel`; 1.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.259 (0.287) | 2.7× vs `sahi_numba_agnostic_kernel`; 1.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.39 (0.461) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.677 (0.73) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.839 (0.936) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0015068277716636658}` | |
| uniform_1000 | equal | `sahi_numba_kernel` | 1.43 (1.5) |  |
|  |  | `fpp_array` (1 thread) | 0.431 (0.469) | 3.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.432 (0.463) | 3.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.89 (1.95) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.4 (0.454) | 4.7× vs `sahi_numba_agnostic_kernel`; 2.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.406 (0.431) | 4.7× vs `sahi_numba_agnostic_kernel`; 2.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.855 (0.968) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.27 (1.32) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.912 (0.951) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0017802491784095764}` | |
| uniform_2000 | equal | `sahi_numba_kernel` | 3.38 (3.54) |  |
|  |  | `fpp_array` (1 thread) | 0.705 (0.747) | 4.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.706 (0.756) | 4.8× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 9.6 (9.87) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.723 (0.759) | 13.3× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.709 (0.745) | 13.5× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.72 (1.86) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.33 (2.55) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.07 (1.12) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.009108982980251312}` | |
| uniform_5000 | equal | `sahi_numba_kernel` | 14 (14.4) |  |
|  |  | `fpp_array` (1 thread) | 1.66 (1.78) | 8.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.69 (1.83) | 8.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 21.7 (22.7) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.79 (1.86) | 12.1× vs `sahi_numba_agnostic_kernel`; 2.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 1.78 (1.92) | 12.2× vs `sahi_numba_agnostic_kernel`; 2.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 5.06 (5.33) |  |
|  |  | `ref_tv_batched_nms_cpu` | 11.4 (12.6) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.86 (1.97) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.021126247942447662}` | |
| uniform_20000 | equal | `sahi_numba_kernel` | 86.2 (90.5) |  |
|  |  | `fpp_array` (1 thread) | 7.49 (8.53) | 11.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 8.97 (9.51) | 9.6× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 671 (688) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 9.78 (10.1) | 68.7× vs `sahi_numba_agnostic_kernel`; 2.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 8.86 (9.81) | 75.7× vs `sahi_numba_agnostic_kernel`; 3.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 28.6 (33.5) |  |
|  |  | `ref_tv_batched_nms_cpu` | 162 (184) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 12 (12.2) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.6740674003958702}` | |
| seam_500 | equal | `sahi_numba_kernel` | 0.819 (0.911) |  |
|  |  | `fpp_array` (1 thread) | 0.306 (0.331) | 2.7× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.304 (0.334) | 2.7× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.957 (1.04) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.285 (0.308) | 3.4× vs `sahi_numba_agnostic_kernel`; 1.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.28 (0.3) | 3.4× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.436 (0.494) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.792 (0.869) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.868 (0.925) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0009109899401664734}` | |
| seam_1000 | equal | `sahi_numba_kernel` | 1.86 (2.01) |  |
|  |  | `fpp_array` (1 thread) | 0.466 (0.54) | 4.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.466 (0.51) | 4.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 2.87 (3.04) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.443 (0.486) | 6.5× vs `sahi_numba_agnostic_kernel`; 2.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.456 (0.527) | 6.3× vs `sahi_numba_agnostic_kernel`; 2.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.962 (1.04) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.63 (1.82) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.968 (1.01) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0028338953852653503}` | |
| seam_2000 | equal | `sahi_numba_kernel` | 4.82 (5.17) |  |
|  |  | `fpp_array` (1 thread) | 0.795 (0.847) | 6.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.801 (0.892) | 6.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 9.71 (9.96) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.852 (0.937) | 11.4× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.856 (0.986) | 11.3× vs `sahi_numba_agnostic_kernel`; 2.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 2.01 (2.27) |  |
|  |  | `ref_tv_batched_nms_cpu` | 3.09 (3.27) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.21 (1.26) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.009313605725765228}` | |
| seam_5000 | equal | `sahi_numba_kernel` | 22.7 (25.8) |  |
|  |  | `fpp_array` (1 thread) | 1.96 (2.25) | 11.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.99 (2.1) | 11.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 22 (22.8) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 2.09 (2.18) | 10.5× vs `sahi_numba_agnostic_kernel`; 2.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 2.08 (2.18) | 10.6× vs `sahi_numba_agnostic_kernel`; 2.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 5.96 (6.82) |  |
|  |  | `ref_tv_batched_nms_cpu` | 14.9 (19.4) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 2.35 (2.41) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.022450216114521027}` | |
| seam_20000 | equal | `sahi_numba_kernel` | 91.2 (93.7) |  |
|  |  | `fpp_array` (1 thread) | 9.51 (10.2) | 9.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 11.3 (12.3) | 8.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.17e+03 (1.18e+03) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 12.8 (13.4) | 91.4× vs `sahi_numba_agnostic_kernel`; 3.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 12.7 (13) | 92.0× vs `sahi_numba_agnostic_kernel`; 3.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 38.1 (39.3) |  |
|  |  | `ref_tv_batched_nms_cpu` | 208 (256) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 18.6 (18.7) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 1.1441263109445572}` | |
| clustered_500 | equal | `sahi_numba_kernel` | 0.718 (0.848) |  |
|  |  | `fpp_array` (1 thread) | 0.309 (0.364) | 2.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.317 (0.363) | 2.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.731 (0.793) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.293 (0.324) | 2.5× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.291 (0.328) | 2.5× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.46 (0.498) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.699 (0.823) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.86 (0.91) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0005852803587913513}` | |
| clustered_1000 | equal | `sahi_numba_kernel` | 1.36 (1.49) |  |
|  |  | `fpp_array` (1 thread) | 0.481 (0.506) | 2.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.476 (0.53) | 2.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.83 (1.9) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.484 (0.534) | 3.8× vs `sahi_numba_agnostic_kernel`; 2.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.5 (0.529) | 3.7× vs `sahi_numba_agnostic_kernel`; 2.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.992 (1.12) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.28 (1.41) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.923 (0.944) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.001723743975162506}` | |
| clustered_2000 | equal | `sahi_numba_kernel` | 3.43 (3.52) |  |
|  |  | `fpp_array` (1 thread) | 0.881 (1.03) | 3.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.869 (0.913) | 3.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 8.94 (9.33) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.04 (1.08) | 8.6× vs `sahi_numba_agnostic_kernel`; 2.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 1.03 (1.12) | 8.7× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 2.42 (2.49) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.48 (2.66) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.09 (1.14) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.00849994271993637}` | |
| clustered_5000 | equal | `sahi_numba_kernel` | 13.4 (13.7) |  |
|  |  | `fpp_array` (1 thread) | 2.33 (2.48) | 5.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 2.35 (2.47) | 5.7× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 37.3 (38.4) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 3.36 (3.57) | 11.1× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 3.31 (3.46) | 11.3× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 8.92 (9.27) |  |
|  |  | `ref_tv_batched_nms_cpu` | 13 (13.1) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.84 (1.93) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.038558200001716614}` | |
| clustered_20000 | equal | `sahi_numba_kernel` | 191 (193) |  |
|  |  | `fpp_array` (1 thread) | 14.9 (15.4) | 12.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 17.5 (18.8) | 10.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 560 (561) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 27.9 (28.4) | 20.1× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 31.4 (32.2) | 17.8× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 75.5 (77.1) |  |
|  |  | `ref_tv_batched_nms_cpu` | 163 (186) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 11.4 (11.7) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.559413880109787}` | |
| mixed_scale_500 | equal | `sahi_numba_kernel` | 0.703 (0.796) |  |
|  |  | `fpp_array` (1 thread) | 0.334 (0.366) | 2.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.333 (0.357) | 2.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.744 (0.809) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.338 (0.37) | 2.2× vs `sahi_numba_agnostic_kernel`; 1.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.337 (0.371) | 2.2× vs `sahi_numba_agnostic_kernel`; 1.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.477 (0.518) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.748 (0.82) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.845 (0.904) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0006229355931282043}` | |
| mixed_scale_1000 | equal | `sahi_numba_kernel` | 1.4 (1.47) |  |
|  |  | `fpp_array` (1 thread) | 0.575 (0.657) | 2.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 0.579 (0.665) | 2.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.9 (1.98) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.631 (0.684) | 3.0× vs `sahi_numba_agnostic_kernel`; 2.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 0.624 (0.663) | 3.0× vs `sahi_numba_agnostic_kernel`; 2.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.44 (1.53) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.41 (1.49) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.917 (0.98) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0017864629626274109}` | |
| mixed_scale_2000 | equal | `sahi_numba_kernel` | 3.4 (3.56) |  |
|  |  | `fpp_array` (1 thread) | 1.07 (1.22) | 3.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 1.06 (1.13) | 3.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 9.48 (10.1) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.26 (1.37) | 7.6× vs `sahi_numba_agnostic_kernel`; 3.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 1.28 (1.35) | 7.4× vs `sahi_numba_agnostic_kernel`; 3.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 3.88 (4.03) |  |
|  |  | `ref_tv_batched_nms_cpu` | 3.12 (3.26) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.08 (1.17) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.009077653288841248}` | |
| mixed_scale_5000 | equal | `sahi_numba_kernel` | 13.8 (14.4) |  |
|  |  | `fpp_array` (1 thread) | 2.79 (3.02) | 4.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 2.75 (3.22) | 5.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 39.9 (40.7) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 3.7 (4) | 10.8× vs `sahi_numba_agnostic_kernel`; 4.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 3.73 (3.98) | 10.7× vs `sahi_numba_agnostic_kernel`; 4.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 17.5 (18.3) |  |
|  |  | `ref_tv_batched_nms_cpu` | 16.3 (16.4) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.87 (1.92) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.03922972083091736}` | |
| mixed_scale_20000 | equal | `sahi_numba_kernel` | 204 (206) |  |
|  |  | `fpp_array` (1 thread) | 18.6 (19.1) | 11.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (8 threads) | 20.6 (21.5) | 9.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 634 (641) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 34 (35) | 18.6× vs `sahi_numba_agnostic_kernel`; 6.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (8 threads) | 38.5 (39.7) | 16.4× vs `sahi_numba_agnostic_kernel`; 5.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 223 (225) |  |
|  |  | `ref_tv_batched_nms_cpu` | 183 (218) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 11.8 (11.9) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.6312751919031143}` | |

### merge.nms_postprocess.real (postprocess)

Load average 3.0 → 2.2; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_full` | 2.57 (2.76) |  |
|  |  | `fpp_adapter` (1 thread) | 0.803 (0.872) | 3.2× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 0.81 (0.884) | 3.2× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.002582550048828125}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_full` | 5.24 (5.44) |  |
|  |  | `fpp_adapter` (1 thread) | 1.49 (1.59) | 3.5× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.5 (1.62) | 3.5× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0050644949078559875}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_full` | 1.06 (1.16) |  |
|  |  | `fpp_adapter` (1 thread) | 0.407 (0.434) | 2.6× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 0.409 (0.442) | 2.6× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0009942948818206787}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_full` | 16.2 (16.9) |  |
|  |  | `fpp_adapter` (1 thread) | 3 (3.12) | 5.4× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 2.99 (3.08) | 5.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.015593297779560089}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_full` | 51.3 (52.5) |  |
|  |  | `fpp_adapter` (1 thread) | 7.38 (7.69) | 7.0× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 7.35 (7.7) | 7.0× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.051540881395339966}` | |

### merge.nms_postprocess.synthetic (postprocess)

Load average 2.2 → 2.2; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_full` | 1.96 (2.09) |  |
|  |  | `fpp_adapter` (1 thread) | 0.638 (0.664) | 3.1× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 0.638 (0.733) | 3.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0035758167505264282}` | |
| uniform_1000 | equal | `sahi_numba_full` | 3.78 (3.95) |  |
|  |  | `fpp_adapter` (1 thread) | 1.09 (1.15) | 3.5× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.1 (1.19) | 3.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.003538787364959717}` | |
| uniform_2000 | equal | `sahi_numba_full` | 7.89 (8.26) |  |
|  |  | `fpp_adapter` (1 thread) | 1.76 (1.84) | 4.5× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.78 (1.87) | 4.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.007878072559833527}` | |
| uniform_5000 | equal | `sahi_numba_full` | 25 (27) |  |
|  |  | `fpp_adapter` (1 thread) | 3.9 (4.08) | 6.4× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 3.83 (4.13) | 6.5× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.024844512343406677}` | |
| uniform_20000 | equal | `sahi_numba_full` | 132 (145) |  |
|  |  | `fpp_adapter` (1 thread) | 16.2 (18.1) | 8.1× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 17.4 (18.7) | 7.6× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.13219589740037918}` | |
| seam_500 | equal | `sahi_numba_full` | 2.07 (2.25) |  |
|  |  | `fpp_adapter` (1 thread) | 0.667 (0.769) | 3.1× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 0.666 (0.751) | 3.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0020054802298545837}` | |
| seam_1000 | equal | `sahi_numba_full` | 4.34 (4.9) |  |
|  |  | `fpp_adapter` (1 thread) | 1.14 (1.2) | 3.8× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.15 (1.29) | 3.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.004189148545265198}` | |
| seam_2000 | equal | `sahi_numba_full` | 9.33 (9.64) |  |
|  |  | `fpp_adapter` (1 thread) | 1.78 (1.99) | 5.2× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.83 (1.9) | 5.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.009071409702301025}` | |
| seam_5000 | equal | `sahi_numba_full` | 33.1 (34.5) |  |
|  |  | `fpp_adapter` (1 thread) | 4.19 (4.34) | 7.9× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 4.19 (4.35) | 7.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.03403044492006302}` | |
| seam_20000 | equal | `sahi_numba_full` | 135 (149) |  |
|  |  | `fpp_adapter` (1 thread) | 18.5 (20.9) | 7.3× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 20.3 (21.5) | 6.7× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.13680380582809448}` | |
| clustered_500 | equal | `sahi_numba_full` | 1.96 (2.05) |  |
|  |  | `fpp_adapter` (1 thread) | 0.675 (0.746) | 2.9× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 0.672 (0.754) | 2.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.001859232783317566}` | |
| clustered_1000 | equal | `sahi_numba_full` | 3.77 (3.91) |  |
|  |  | `fpp_adapter` (1 thread) | 1.14 (1.27) | 3.3× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.15 (1.21) | 3.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0037115439772605896}` | |
| clustered_2000 | equal | `sahi_numba_full` | 7.86 (8.77) |  |
|  |  | `fpp_adapter` (1 thread) | 1.84 (1.89) | 4.3× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.85 (1.92) | 4.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.007816508412361145}` | |
| clustered_5000 | equal | `sahi_numba_full` | 24.6 (26.5) |  |
|  |  | `fpp_adapter` (1 thread) | 4.58 (4.95) | 5.4× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 4.57 (4.98) | 5.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.024482406675815582}` | |
| clustered_20000 | equal | `sahi_numba_full` | 237 (240) |  |
|  |  | `fpp_adapter` (1 thread) | 23.2 (24) | 10.2× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 26.5 (28.9) | 8.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.2353486344218254}` | |
| mixed_scale_500 | equal | `sahi_numba_full` | 1.97 (2.13) |  |
|  |  | `fpp_adapter` (1 thread) | 0.689 (0.756) | 2.9× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 0.695 (0.741) | 2.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.001889452338218689}` | |
| mixed_scale_1000 | equal | `sahi_numba_full` | 3.8 (3.98) |  |
|  |  | `fpp_adapter` (1 thread) | 1.24 (1.28) | 3.1× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 1.24 (1.29) | 3.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0036849454045295715}` | |
| mixed_scale_2000 | equal | `sahi_numba_full` | 7.92 (8.18) |  |
|  |  | `fpp_adapter` (1 thread) | 2.06 (2.15) | 3.8× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 2.09 (2.16) | 3.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.007443457841873169}` | |
| mixed_scale_5000 | equal | `sahi_numba_full` | 25.1 (26.5) |  |
|  |  | `fpp_adapter` (1 thread) | 5.04 (5.2) | 5.0× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 5.05 (5.4) | 5.0× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.02465963363647461}` | |
| mixed_scale_20000 | equal | `sahi_numba_full` | 254 (261) |  |
|  |  | `fpp_adapter` (1 thread) | 27.2 (27.7) | 9.4× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (8 threads) | 27.9 (29.5) | 9.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.26475749909877777}` | |

### obb.e2e.dota (end to end)

Load average 2.2 → 2.3; GPU 0: idle processes of other programs (4, 4642 MiB).

InferenceSlicer(overlap_filter=NONE) plus the FastPiPo adapter against InferenceSlicer with its own filter, same callback; e2e_none is the slicer with no filter (inference plus concatenation). The gain is large on dense validation images; images with hundreds of tiles (189 and 363) spend most of the time in inference and sparse DOTA8 tiles gain little. One small model, one threshold.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `e2e_none` | 48 (48.3) |  |
|  |  | `e2e_sv_nms` | 346 (347) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 48.4 (48.7) | 7.2× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 48.4 (48.7) | 7.2× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 163 (164) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 54.7 (56.7) | 3.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 54.1 (54.6) | 3.0× vs `e2e_sv_nmm` |
| P1053__1024__0___90 | equal | `e2e_none` | 49.5 (51.6) |  |
|  |  | `e2e_sv_nms` | 67 (69.1) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 49.7 (51) | 1.3× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 49.7 (51.2) | 1.3× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 61.9 (63.1) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 51.5 (52.7) | 1.2× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 50.8 (51.3) | 1.2× vs `e2e_sv_nmm` |
| P1142__1024__0___824 | equal | `e2e_none` | 47 (47.9) |  |
|  |  | `e2e_sv_nms` | 53 (53.4) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 47.1 (47.4) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 46.9 (48.1) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 51.3 (52) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 47.6 (48.2) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 47.5 (48.7) | 1.1× vs `e2e_sv_nmm` |
| P1161__1024__3296___1648 | equal | `e2e_none` | 44.2 (44.9) |  |
|  |  | `e2e_sv_nms` | 47.4 (48.5) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 44.5 (45) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 44.8 (45.8) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 47.6 (48.6) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 44.9 (45.2) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 44.7 (45.3) | 1.1× vs `e2e_sv_nmm` |
| P1470__1024__3296___1648 | equal | `e2e_none` | 42.1 (44) |  |
|  |  | `e2e_sv_nms` | 45.9 (46.5) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 42.4 (42.7) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 42.3 (44.1) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 45.5 (47.6) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 42.7 (44.1) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 42.9 (45.5) | 1.1× vs `e2e_sv_nmm` |
| P1571__1024__2976___0 | equal | `e2e_none` | 45.6 (46.8) |  |
|  |  | `e2e_sv_nms` | 51.3 (51.5) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 46.4 (49.1) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 46 (46.6) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 49.3 (62.5) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 46.6 (47) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 46.1 (46.5) | 1.1× vs `e2e_sv_nmm` |
| P1580__1024__824___824 | equal | `e2e_none` | 46 (47.4) |  |
|  |  | `e2e_sv_nms` | 51.5 (51.8) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 45.6 (46.1) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 45.8 (49.3) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 49 (49.5) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 46.3 (46.9) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 46.2 (46.7) | 1.1× vs `e2e_sv_nmm` |
| P1724__1024__0___824 | equal | `e2e_none` | 39.5 (39.8) |  |
|  |  | `e2e_sv_nms` | 40.3 (41.2) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 40 (42.9) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 39.7 (41.1) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 39.7 (39.9) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 39.8 (40.4) | 1.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 39.9 (40.8) | 1.0× vs `e2e_sv_nmm` |
| mosaic2x2_0 | equal | `e2e_none` | 114 (115) |  |
|  |  | `e2e_sv_nms` | 268 (272) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 114 (115) | 2.4× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 114 (115) | 2.4× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 207 (210) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 118 (119) | 1.8× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 118 (120) | 1.8× vs `e2e_sv_nmm` |
| mosaic2x2_1 | equal | `e2e_none` | 105 (107) |  |
|  |  | `e2e_sv_nms` | 113 (113) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 105 (106) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 105 (106) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 111 (113) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 106 (107) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 106 (107) | 1.1× vs `e2e_sv_nmm` |
| mosaic4x4 | equal | `e2e_none` | 397 (399) |  |
|  |  | `e2e_sv_nms` | 796 (799) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 398 (402) | 2.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 398 (402) | 2.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 640 (648) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 409 (410) | 1.6× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 409 (411) | 1.6× vs `e2e_sv_nmm` |
| val_P0897 | equal | `e2e_none` | 318 (328) |  |
|  |  | `e2e_sv_nms` | 4.08e+03 (4.11e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 331 (338) | 12.3× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 320 (337) | 12.7× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 2.45e+03 (2.47e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 383 (394) | 6.4× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 385 (396) | 6.3× vs `e2e_sv_nmm` |
| val_P1478 | equal | `e2e_none` | 143 (144) |  |
|  |  | `e2e_sv_nms` | 1.26e+03 (1.28e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 146 (150) | 8.7× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 146 (148) | 8.7× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.57e+03 (1.58e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 194 (194) | 8.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 194 (204) | 8.1× vs `e2e_sv_nmm` |
| val_P0706 | equal | `e2e_none` | 62.2 (62.7) |  |
|  |  | `e2e_sv_nms` | 2.76e+03 (2.77e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 63.9 (65.1) | 43.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 64.2 (65) | 42.9× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.19e+03 (1.2e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 95.6 (97) | 12.4× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 95.7 (98.2) | 12.4× vs `e2e_sv_nmm` |
| val_P1397 | equal | `e2e_none` | 771 (781) |  |
|  |  | `e2e_sv_nms` | 1.68e+03 (1.7e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 775 (784) | 2.2× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 777 (781) | 2.2× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.7e+03 (1.71e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 798 (799) | 2.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 793 (795) | 2.1× vs `e2e_sv_nmm` |
| val_P0262 | ambiguous:1 | `e2e_none` | 158 (160) |  |
|  |  | `e2e_sv_nms` | 1.61e+03 (1.62e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 160 (160) | 10.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 159 (160) | 10.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 928 (934) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 182 (184) | 5.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 182 (185) | 5.1× vs `e2e_sv_nmm` |
| val_P1854 | equal | `e2e_none` | 1.44e+03 (1.45e+03) |  |
|  |  | `e2e_sv_nms` | 2.3e+03 (2.32e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 1.44e+03 (1.45e+03) | 1.6× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (8 threads) | 1.43e+03 (1.44e+03) | 1.6× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 2.21e+03 (2.27e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 1.46e+03 (1.48e+03) | 1.5× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (8 threads) | 1.46e+03 (1.47e+03) | 1.5× vs `e2e_sv_nmm` |

### obb.kernel.dota (kernel)

Load average 2.2 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

The core call (groups only) against supervision's oriented_box_non_max_suppression / _merge, IoU 0.5, class-aware. fpp_merge_groups is the NumPy corner merge alone, the part of greedy_nmm that is not in the core (it must stay in NumPy to be bit-exact with supervision).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `kernel_sv_nms` | 296 (316) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.289 (0.397) | 1021.6× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.303 (0.337) | 976.2× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 94.3 (97.7) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.279 (0.291) | 337.6× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.279 (0.306) | 338.4× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 6.07 (6.28) |  |
|  |  | `fpp_merge_groups` (8 threads) | 6.06 (6.21) |  |
| P1053__1024__0___90 | equal | `kernel_sv_nms` | 17.3 (18.1) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.116 (0.13) | 149.5× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.116 (0.12) | 149.2× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 9.89 (10.2) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.112 (0.128) | 88.2× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.107 (0.119) | 92.3× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.985 (1.03) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.994 (1.05) |  |
| P1142__1024__0___824 | equal | `kernel_sv_nms` | 6.41 (6.71) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.101 (0.125) | 63.4× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.0967 (0.115) | 66.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 3.89 (3.97) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0882 (0.0913) | 44.1× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.0875 (0.091) | 44.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.383 (0.415) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.4 (0.431) |  |
| P1161__1024__3296___1648 | equal | `kernel_sv_nms` | 2.71 (3.01) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0892 (0.1) | 30.3× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.0892 (0.102) | 30.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.48 (2.65) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0865 (0.0898) | 28.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.0883 (0.0981) | 28.1× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.141 (0.152) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.14 (0.159) |  |
| P1470__1024__3296___1648 | equal | `kernel_sv_nms` | 3.67 (3.91) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0976 (0.122) | 37.6× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.0969 (0.126) | 37.9× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.67 (2.75) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0888 (0.103) | 30.1× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.0896 (0.0932) | 29.8× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.391 (0.428) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.386 (0.574) |  |
| P1571__1024__2976___0 | equal | `kernel_sv_nms` | 5.69 (6.04) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0907 (0.119) | 62.7× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.0913 (0.105) | 62.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.65 (2.85) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0871 (0.0888) | 30.4× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.0867 (0.089) | 30.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.463 (0.488) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.446 (0.472) |  |
| P1580__1024__824___824 | equal | `kernel_sv_nms` | 5.36 (5.68) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0913 (0.11) | 58.7× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.0896 (0.093) | 59.8× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.7 (2.81) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0879 (0.0959) | 30.8× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.0863 (0.0967) | 31.3× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.466 (0.508) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.465 (0.488) |  |
| P1724__1024__0___824 | equal | `kernel_sv_nms` | 0.716 (0.766) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0709 (0.085) | 10.1× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.0712 (0.0763) | 10.1× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 0.184 (0.224) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0691 (0.0713) | 2.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.0699 (0.0783) | 2.6× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.138 (0.151) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.139 (0.16) |  |
| mosaic2x2_0 | equal | `kernel_sv_nms` | 152 (155) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.293 (0.32) | 519.3× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.279 (0.301) | 544.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 79.2 (94.8) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.257 (0.286) | 307.6× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.257 (0.266) | 307.6× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 4.04 (4.17) |  |
|  |  | `fpp_merge_groups` (8 threads) | 3.99 (4.23) |  |
| mosaic2x2_1 | equal | `kernel_sv_nms` | 7.81 (7.91) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.104 (0.115) | 75.5× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.104 (0.111) | 75.4× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 4.78 (6.05) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0974 (0.103) | 49.1× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.0974 (0.1) | 49.1× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.581 (0.607) |  |
|  |  | `fpp_merge_groups` (8 threads) | 0.579 (0.633) |  |
| mosaic4x4 | equal | `kernel_sv_nms` | 391 (396) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.511 (0.551) | 764.8× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 0.517 (0.55) | 756.6× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 201 (208) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.468 (0.497) | 429.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 0.444 (0.595) | 452.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 9.37 (9.7) |  |
|  |  | `fpp_merge_groups` (8 threads) | 9.44 (9.67) |  |
| val_P0897 | equal | `kernel_sv_nms` | 3.65e+03 (3.69e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 2.05 (2.27) | 1786.0× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 2.05 (2.17) | 1785.9× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.93e+03 (2.01e+03) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.86 (1.98) | 1042.1× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 1.84 (2.02) | 1053.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 56.3 (57.6) |  |
|  |  | `fpp_merge_groups` (8 threads) | 57.5 (59) |  |
| val_P1478 | equal | `kernel_sv_nms` | 1.12e+03 (1.13e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.52 (3.2) | 733.2× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 1.52 (1.57) | 731.8× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.26e+03 (1.27e+03) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.39 (1.43) | 907.5× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 1.43 (1.49) | 881.6× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 48.6 (50.5) |  |
|  |  | `fpp_merge_groups` (8 threads) | 48 (48.7) |  |
| val_P0706 | equal | `kernel_sv_nms` | 2.7e+03 (2.72e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.49 (1.62) | 1810.6× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 1.46 (1.57) | 1845.7× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.02e+03 (1.04e+03) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.38 (1.44) | 743.4× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 1.38 (1.71) | 742.4× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 31.8 (32.5) |  |
|  |  | `fpp_merge_groups` (8 threads) | 32.1 (34.5) |  |
| val_P1397 | equal | `kernel_sv_nms` | 919 (927) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.24 (1.37) | 743.8× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 1.26 (1.29) | 729.6× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 852 (863) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.13 (1.16) | 757.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 1.08 (1.19) | 786.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 20.4 (20.7) |  |
|  |  | `fpp_merge_groups` (8 threads) | 20.1 (21) |  |
| val_P0262 | ambiguous:1 | `kernel_sv_nms` | 1.44e+03 (1.46e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.12 (1.21) | 1278.8× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 1.08 (1.17) | 1325.2× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 682 (696) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.01 (1.06) | 672.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 1 (1.04) | 679.2× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 23.5 (24.4) |  |
|  |  | `fpp_merge_groups` (8 threads) | 23.7 (24.3) |  |
| val_P1854 | equal | `kernel_sv_nms` | 860 (867) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.28 (1.35) | 673.4× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (8 threads) | 1.29 (1.33) | 667.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 705 (719) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.19 (1.24) | 591.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (8 threads) | 1.12 (1.28) | 626.8× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 20.9 (21.5) |  |
|  |  | `fpp_merge_groups` (8 threads) | 20.8 (22.3) |  |

### obb.postprocess.dota (postprocess)

Load average 1.5 → 2.5; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.supervision.with_nms / with_nmm against Detections.with_nms / with_nmm on oriented boxes (IoU 0.5). The corner merge of with_nmm runs in NumPy, so NMM gains less than NMS.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `post_sv_nms` | 297 (305) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.763 (0.853) | 389.1× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.771 (0.917) | 385.0× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 115 (117) |  |
|  |  | `post_fpp_nmm` (1 thread) | 6.75 (6.94) | 17.0× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 6.79 (7.1) | 16.9× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 150, "kept_nms": 150}` | |
| P1053__1024__0___90 | equal | `post_sv_nms` | 17.6 (18.3) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.5 (0.518) | 35.2× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.499 (0.536) | 35.3× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 12.5 (13) |  |
|  |  | `post_fpp_nmm` (1 thread) | 1.43 (1.52) | 8.7× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 1.39 (1.52) | 8.9× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 17, "kept_nms": 17}` | |
| P1142__1024__0___824 | equal | `post_sv_nms` | 6.5 (6.72) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.463 (0.481) | 14.0× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.478 (0.545) | 13.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 4.47 (4.77) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.725 (0.78) | 6.2× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 0.727 (0.808) | 6.1× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1161__1024__3296___1648 | equal | `post_sv_nms` | 2.88 (2.99) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.452 (0.489) | 6.4× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.446 (0.59) | 6.5× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 2.82 (2.98) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.471 (0.484) | 6.0× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 0.488 (0.522) | 5.8× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1470__1024__3296___1648 | equal | `post_sv_nms` | 3.66 (3.79) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.465 (0.482) | 7.9× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.465 (0.475) | 7.9× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.42 (3.58) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.763 (0.791) | 4.5× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 0.74 (0.789) | 4.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1571__1024__2976___0 | equal | `post_sv_nms` | 5.86 (6.03) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.454 (0.513) | 12.9× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.459 (0.491) | 12.8× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.5 (3.63) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.793 (0.834) | 4.4× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 0.804 (0.84) | 4.4× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 3, "kept_nms": 3}` | |
| P1580__1024__824___824 | equal | `post_sv_nms` | 5.48 (5.79) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.456 (0.483) | 12.0× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.465 (0.514) | 11.8× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.56 (3.79) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.789 (0.824) | 4.5× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 0.804 (0.848) | 4.4× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 3, "kept_nms": 3}` | |
| P1724__1024__0___824 | equal | `post_sv_nms` | 0.804 (0.885) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.412 (0.424) | 2.0× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.421 (0.431) | 1.9× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 0.409 (0.425) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.43 (0.48) | 1.0× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 0.448 (0.469) | 0.9× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1, "kept_nms": 1}` | |
| mosaic2x2_0 | equal | `post_sv_nms` | 152 (155) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.745 (0.773) | 203.6× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.723 (0.753) | 210.0× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 93.3 (95.9) |  |
|  |  | `post_fpp_nmm` (1 thread) | 4.71 (4.97) | 19.8× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 4.61 (5.06) | 20.2× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 181, "kept_nms": 181}` | |
| mosaic2x2_1 | equal | `post_sv_nms` | 7.8 (8.34) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.479 (0.503) | 16.3× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 0.475 (0.49) | 16.4× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 6.19 (6.47) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.958 (0.992) | 6.5× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 0.976 (1.01) | 6.3× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 14, "kept_nms": 14}` | |
| mosaic4x4 | equal | `post_sv_nms` | 392 (416) |  |
|  |  | `post_fpp_nms` (1 thread) | 1.06 (1.14) | 370.6× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 1.08 (1.14) | 361.9× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 234 (236) |  |
|  |  | `post_fpp_nmm` (1 thread) | 10.5 (10.8) | 22.4× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 10.3 (12.9) | 22.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 414, "kept_nms": 414}` | |
| val_P0897 | equal | `post_sv_nms` | 3.67e+03 (3.71e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 3.28 (3.33) | 1118.8× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 3.19 (3.4) | 1151.2× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 2.12e+03 (2.15e+03) |  |
|  |  | `post_fpp_nmm` (1 thread) | 58.8 (59.5) | 36.0× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 59.4 (63.3) | 35.7× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1779, "kept_nms": 1779}` | |
| val_P1478 | equal | `post_sv_nms` | 1.1e+03 (1.13e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 2.43 (2.55) | 453.1× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 2.37 (2.46) | 464.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 1.41e+03 (1.45e+03) |  |
|  |  | `post_fpp_nmm` (1 thread) | 49.9 (51.5) | 28.3× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 49.8 (51.2) | 28.4× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1477, "kept_nms": 1477}` | |
| val_P0706 | equal | `post_sv_nms` | 2.67e+03 (2.73e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 2.32 (2.49) | 1152.9× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 2.36 (2.46) | 1134.7× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 1.12e+03 (1.13e+03) |  |
|  |  | `post_fpp_nmm` (1 thread) | 33.3 (35) | 33.6× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 33.8 (34.9) | 33.1× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 837, "kept_nms": 837}` | |
| val_P1397 | equal | `post_sv_nms` | 895 (905) |  |
|  |  | `post_fpp_nms` (1 thread) | 2.07 (2.18) | 432.7× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 2.12 (2.19) | 422.7× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 925 (931) |  |
|  |  | `post_fpp_nmm` (1 thread) | 21.8 (22.3) | 42.4× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 21.8 (22.9) | 42.4× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1028, "kept_nms": 1028}` | |
| val_P0262 | ambiguous:1 | `post_sv_nms` | 1.42e+03 (1.45e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 1.85 (3.44) | 771.6× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 1.93 (2.05) | 737.2× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 762 (768) |  |
|  |  | `post_fpp_nmm` (1 thread) | 24.8 (25.1) | 30.7× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 24.7 (25.6) | 30.8× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 881, "kept_nms": 881}` | |
| val_P1854 | equal | `post_sv_nms` | 851 (859) |  |
|  |  | `post_fpp_nms` (1 thread) | 1.96 (2.23) | 434.7× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (8 threads) | 2.02 (2.1) | 420.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 773 (784) |  |
|  |  | `post_fpp_nmm` (1 thread) | 22.3 (22.7) | 34.6× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (8 threads) | 22.3 (22.9) | 34.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 979, "kept_nms": 979}` | |

### overhead.call.synthetic (postprocess)

Load average 2.7 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

The fixed cost of one call at N = 10 (validation, dtype handling, dispatch, result objects) for every public function that takes boxes, maps or images, on float32 C-contiguous input. No reference: the references are timed in the benchmark of each feature. decode_vitpose uses the transformers rule (no cv2).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| nms N=10 | unchecked | `fpp_nms` (1 thread) | 0.138 (0.155) |  |
|  |  | `fpp_nms` (8 threads) | 0.138 (0.154) |  |
| greedy_nmm N=10 | unchecked | `fpp_greedy_nmm` (1 thread) | 0.139 (0.156) |  |
|  |  | `fpp_greedy_nmm` (8 threads) | 0.138 (0.151) |  |
| nmm N=10 | unchecked | `fpp_nmm` (1 thread) | 0.14 (0.161) |  |
|  |  | `fpp_nmm` (8 threads) | 0.14 (0.156) |  |
| soft_nms N=10 | unchecked | `fpp_soft_nms` (1 thread) | 0.238 (0.262) |  |
|  |  | `fpp_soft_nms` (8 threads) | 0.238 (0.261) |  |
| weighted_boxes_fusion N=10 | unchecked | `fpp_weighted_boxes_fusion` (1 thread) | 0.389 (0.426) |  |
|  |  | `fpp_weighted_boxes_fusion` (8 threads) | 0.389 (0.421) |  |
| non_maximum_weighted N=10 | unchecked | `fpp_non_maximum_weighted` (1 thread) | 0.467 (0.508) |  |
|  |  | `fpp_non_maximum_weighted` (8 threads) | 0.468 (0.512) |  |
| box_iou N=10 | unchecked | `fpp_box_iou` (1 thread) | 0.103 (0.117) |  |
|  |  | `fpp_box_iou` (8 threads) | 0.103 (0.114) |  |
| mask_iou N=10 | unchecked | `fpp_mask_iou` (1 thread) | 0.284 (0.336) |  |
|  |  | `fpp_mask_iou` (8 threads) | 0.281 (0.337) |  |
| merge_tiles N=10 | unchecked | `fpp_merge_tiles` (1 thread) | 0.323 (0.35) |  |
|  |  | `fpp_merge_tiles` (8 threads) | 0.322 (0.354) |  |
| tile_grid N=10 | unchecked | `fpp_tile_grid` (1 thread) | 0.0989 (0.114) |  |
|  |  | `fpp_tile_grid` (8 threads) | 0.0988 (0.113) |  |
| crop_tiles N=10 | unchecked | `fpp_crop_tiles` (1 thread) | 0.0488 (0.0636) |  |
|  |  | `fpp_crop_tiles` (8 threads) | 0.0487 (0.0585) |  |
| classify N=10 | unchecked | `fpp_classify` (1 thread) | 0.252 (0.277) |  |
|  |  | `fpp_classify` (8 threads) | 0.253 (0.277) |  |
| decode_yolo N=10 | unchecked | `fpp_decode_yolo` (1 thread) | 0.28 (0.307) |  |
|  |  | `fpp_decode_yolo` (8 threads) | 0.279 (0.308) |  |
| decode_end2end N=10 | unchecked | `fpp_decode_end2end` (1 thread) | 0.162 (0.18) |  |
|  |  | `fpp_decode_end2end` (8 threads) | 0.162 (0.177) |  |
| oks_nms N=10 | unchecked | `fpp_oks_nms` (1 thread) | 0.395 (0.427) |  |
|  |  | `fpp_oks_nms` (8 threads) | 0.395 (0.434) |  |
| soft_oks_nms N=10 | unchecked | `fpp_soft_oks_nms` (1 thread) | 0.308 (0.334) |  |
|  |  | `fpp_soft_oks_nms` (8 threads) | 0.307 (0.334) |  |
| decode_simcc N=10 | unchecked | `fpp_decode_simcc` (1 thread) | 0.334 (0.361) |  |
|  |  | `fpp_decode_simcc` (8 threads) | 0.335 (0.363) |  |
| decode_vitpose N=10 | unchecked | `fpp_decode_vitpose` (1 thread) | 5.83 (6.2) |  |
|  |  | `fpp_decode_vitpose` (8 threads) | 3.21 (3.35) |  |
| sahi_nms N=10 | unchecked | `fpp_sahi_nms` (1 thread) | 0.12 (0.138) |  |
|  |  | `fpp_sahi_nms` (8 threads) | 0.12 (0.137) |  |
| sahi_greedy_nmm N=10 | unchecked | `fpp_sahi_greedy_nmm` (1 thread) | 0.121 (0.14) |  |
|  |  | `fpp_sahi_greedy_nmm` (8 threads) | 0.122 (0.139) |  |

### preprocess.full.synthetic (postprocess)

Load average 1.6 → 2.3; GPU 0: idle processes of other programs (4, 4642 MiB).

Preprocessor.__call__ against cv2.resize plus the NumPy chain and against cv2.dnn.blobFromImages on a plain resize. full_cv2_resize_only is the floor both share; FastPiPo does not beat OpenCV at resizing. ResizeCrop(256, 224) gains least: the crop makes the tensor small. full_torchvision_pil_different_resize is a different resize algorithm, a reference point only.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| letterbox640/1080x1920/b1 | equal | `full_fastpipo` (1 thread) | 1.65 (1.75) | 8.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 1.64 (1.71) | 8.4× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 1.64 (1.71) | 8.4× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 1.63 (1.7) | 8.5× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 13.8 (14.3) |  |
|  |  | `full_cv2_resize_only` | 0.887 (0.936) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 2.23 (2.34) | 1.5× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (8 threads) | 2.21 (2.32) | 1.5× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 3.26 (3.36) |  |
| shorter800_max1333/1080x1920/b1 | equal | `full_fastpipo` (1 thread) | 4.63 (4.92) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 4.63 (4.86) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 4.67 (4.9) | 8.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 4.66 (4.97) | 8.1× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 37.8 (39.4) |  |
|  |  | `full_cv2_resize_only` | 2.54 (2.66) |  |
| resizecrop256_224/1080x1920/b1 | equal | `full_fastpipo` (1 thread) | 0.772 (0.804) | 2.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 0.769 (0.844) | 2.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 0.774 (0.829) | 2.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 0.771 (0.834) | 2.9× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 2.2 (2.32) |  |
|  |  | `full_cv2_resize_only` | 0.542 (0.574) |  |
|  |  | `full_torchvision_pil_different_resize` | 11.3 (11.8) |  |
| letterbox640/1080x1920/b8 | equal | `full_fastpipo_workers4` (1 thread) | 14.2 (15.3) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (8 threads) | 14.2 (15) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 20 (20.4) | 5.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 19.9 (20.5) | 5.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 11 (11.5) | 10.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 11 (11.4) | 10.6× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 117 (121) |  |
|  |  | `full_cv2_resize_only` | 5.65 (5.95) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 25 (25.9) | 2.0× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (8 threads) | 24.9 (25.8) | 2.0× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 51 (52) |  |
| shorter800_max1333/1080x1920/b8 | equal | `full_fastpipo_workers4` (1 thread) | 34.1 (38.8) | 9.4× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (8 threads) | 34.2 (38) | 9.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 58.5 (60.4) | 5.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 58.5 (61.1) | 5.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 35.1 (36.1) | 9.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 35.1 (36.4) | 9.1× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 320 (329) |  |
|  |  | `full_cv2_resize_only` | 18.9 (20) |  |
| resizecrop256_224/1080x1920/b8 | equal | `full_fastpipo_workers4` (1 thread) | 4.68 (7.16) | 3.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (8 threads) | 4.65 (7.19) | 3.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 4.17 (4.36) | 3.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 4.13 (4.36) | 3.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 4.14 (4.41) | 3.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 4.17 (4.34) | 3.9× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 16.3 (16.7) |  |
|  |  | `full_cv2_resize_only` | 3.02 (3.23) |  |
|  |  | `full_torchvision_pil_different_resize` | 86.6 (90.8) |  |
| letterbox640/2160x3840/b1 | equal | `full_fastpipo` (1 thread) | 1.8 (1.92) | 7.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 1.81 (1.92) | 7.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 1.8 (1.91) | 7.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 1.8 (1.86) | 7.8× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 14.1 (14.6) |  |
|  |  | `full_cv2_resize_only` | 1.05 (1.1) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 2.69 (2.84) | 1.4× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (8 threads) | 2.69 (2.78) | 1.4× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 3.76 (3.97) |  |
| shorter800_max1333/2160x3840/b1 | equal | `full_fastpipo` (1 thread) | 5.24 (5.59) | 7.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 5.25 (5.6) | 7.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 5.28 (5.48) | 7.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 5.3 (5.65) | 7.0× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 37.4 (39.5) |  |
|  |  | `full_cv2_resize_only` | 3.21 (3.41) |  |
| resizecrop256_224/2160x3840/b1 | equal | `full_fastpipo` (1 thread) | 0.948 (1) | 2.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 0.946 (1.01) | 2.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 0.955 (0.996) | 2.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 0.956 (1.03) | 2.5× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 2.39 (2.56) |  |
|  |  | `full_cv2_resize_only` | 0.723 (0.773) |  |
|  |  | `full_torchvision_pil_different_resize` | 34 (37.5) |  |
| letterbox640/2160x3840/b8 | equal | `full_fastpipo_workers4` (1 thread) | 14.5 (21.5) | 8.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (8 threads) | 14.4 (21.4) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 20.2 (21) | 5.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 20.2 (20.8) | 5.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 11.6 (12.2) | 10.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 11.5 (12.3) | 10.2× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 118 (122) |  |
|  |  | `full_cv2_resize_only` | 6.27 (6.74) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 27.3 (29) | 1.9× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (8 threads) | 27.3 (28.2) | 1.9× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 52.2 (54.8) |  |
| shorter800_max1333/2160x3840/b8 | equal | `full_fastpipo_workers4` (1 thread) | 36.1 (40.1) | 8.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (8 threads) | 36.2 (39.3) | 8.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 63.8 (65.3) | 5.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 63.9 (65.9) | 5.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 40.6 (43) | 7.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 40.6 (43) | 7.9× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 320 (326) |  |
|  |  | `full_cv2_resize_only` | 24.4 (25.2) |  |
| resizecrop256_224/2160x3840/b8 | equal | `full_fastpipo_workers4` (1 thread) | 4.71 (5.29) | 3.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (8 threads) | 4.71 (5.14) | 3.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 4.96 (5.16) | 3.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (8 threads) | 4.93 (5.3) | 3.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 4.93 (5.15) | 3.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (8 threads) | 4.94 (5.11) | 3.5× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 17.1 (17.8) |  |
|  |  | `full_cv2_resize_only` | 3.78 (3.96) |  |
|  |  | `full_torchvision_pil_different_resize` | 268 (288) |  |

### preprocess.kernel.synthetic (kernel)

Load average 2.2 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

The fused pack kernel (pad, channel order, normalize, NCHW in one pass) against the NumPy chain on the same resized image. cv2.resize is not part of this level. Speed is a by-product.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| letterbox640/1080x1920/b1 | equal | `kernel_fastpipo` (1 thread) | 0.69 (0.744) | 18.9× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 0.687 (0.743) | 19.0× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 13 (13.7) |  |
|  |  | `kernel_u16_in_f32_out_fastpipo` (1 thread) | 0.763 (0.827) | 16.4× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_fastpipo` (8 threads) | 0.764 (0.828) | 16.4× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_numpy_chain` | 12.5 (13) |  |
|  |  | `kernel_f32_in_f32_out_fastpipo` (1 thread) | 0.756 (0.805) | 16.5× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_fastpipo` (8 threads) | 0.761 (1.19) | 16.4× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_numpy_chain` | 12.5 (12.9) |  |
|  |  | `kernel_u8_in_f16_out_fastpipo` (1 thread) | 0.547 (0.59) | 31.4× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_fastpipo` (8 threads) | 0.548 (0.619) | 31.3× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_numpy_chain` | 17.2 (18.3) |  |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (1 thread) | 0.492 (0.579) | 29.0× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (8 threads) | 0.5 (0.566) | 28.5× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_numpy_chain` | 14.3 (14.9) |  |
| shorter800_max1333/1080x1920/b1 | equal | `kernel_fastpipo` (1 thread) | 2.03 (2.21) | 17.0× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 2.03 (2.13) | 17.0× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 34.6 (36.4) |  |
| resizecrop256_224/1080x1920/b1 | equal | `kernel_fastpipo` (1 thread) | 0.165 (0.182) | 10.4× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 0.165 (0.192) | 10.5× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 1.73 (1.84) |  |
| letterbox640/1080x1920/b8 | equal | `kernel_fastpipo` (1 thread) | 5.2 (5.47) | 21.3× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 5.21 (5.41) | 21.3× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 111 (114) |  |
| shorter800_max1333/1080x1920/b8 | equal | `kernel_fastpipo` (1 thread) | 16 (16.4) | 18.9× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 16 (16.5) | 18.9× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 302 (307) |  |
| resizecrop256_224/1080x1920/b8 | equal | `kernel_fastpipo` (1 thread) | 1.06 (1.17) | 12.6× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 1.06 (1.13) | 12.6× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 13.4 (14.1) |  |
| letterbox640/2160x3840/b1 | equal | `kernel_fastpipo` (1 thread) | 0.69 (0.752) | 18.8× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 0.687 (0.732) | 18.8× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 13 (13.7) |  |
|  |  | `kernel_u16_in_f32_out_fastpipo` (1 thread) | 0.763 (0.811) | 16.3× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_fastpipo` (8 threads) | 0.76 (0.812) | 16.4× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_numpy_chain` | 12.5 (13) |  |
|  |  | `kernel_f32_in_f32_out_fastpipo` (1 thread) | 0.755 (0.847) | 16.6× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_fastpipo` (8 threads) | 0.752 (0.798) | 16.6× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_numpy_chain` | 12.5 (12.9) |  |
|  |  | `kernel_u8_in_f16_out_fastpipo` (1 thread) | 0.538 (0.585) | 31.9× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_fastpipo` (8 threads) | 0.544 (0.622) | 31.6× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_numpy_chain` | 17.2 (18.2) |  |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (1 thread) | 0.495 (0.672) | 28.9× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (8 threads) | 0.491 (0.533) | 29.1× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_numpy_chain` | 14.3 (14.9) |  |
| shorter800_max1333/2160x3840/b1 | equal | `kernel_fastpipo` (1 thread) | 2.02 (2.14) | 17.3× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 2.02 (2.24) | 17.3× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 34.9 (36.3) |  |
| resizecrop256_224/2160x3840/b1 | equal | `kernel_fastpipo` (1 thread) | 0.168 (0.181) | 10.1× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 0.167 (0.186) | 10.2× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 1.7 (1.84) |  |
| letterbox640/2160x3840/b8 | equal | `kernel_fastpipo` (1 thread) | 5.17 (5.44) | 21.3× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 5.15 (5.37) | 21.4× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 110 (115) |  |
| shorter800_max1333/2160x3840/b8 | equal | `kernel_fastpipo` (1 thread) | 16 (16.7) | 18.8× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 16 (16.7) | 18.8× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 301 (316) |  |
| resizecrop256_224/2160x3840/b8 | equal | `kernel_fastpipo` (1 thread) | 1.05 (1.12) | 12.7× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (8 threads) | 1.05 (1.14) | 12.7× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 13.3 (13.8) |  |

### tiling.inference_slicer.supervision (end to end)

Load average 1.7 → 1.4; GPU 0: idle processes of other programs (4, 4642 MiB).

supervision's InferenceSlicer with its own overlap filter (NMS, IoU 0.5; NMM, IoS 0.5; batch 1 and 8) against the same slicer with overlap_filter=NONE followed by fastpipo.supervision.with_nms / with_nmm. The gain comes from supervision's filter being slow Python, not from a different core; the gain is large on dense images (most for NMS on the 4x4 mosaic) and small on sparse ones. supervision runs no full-image pass and tiles slightly differently from SAHI, so box counts are not comparable to SAHI's.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `nms_iou_b1` | 111 (114) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 77.2 (82.8) | 1.4× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (8 threads) | 76.8 (82.3) | 1.4× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 68.1 (72) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 33.6 (34.2) | 2.0× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (8 threads) | 33.6 (34.2) | 2.0× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 137 (140) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 77.3 (81.6) | 1.8× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (8 threads) | 76.8 (80.6) | 1.8× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 92.9 (94.9) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 33.7 (34.2) | 2.8× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (8 threads) | 33.6 (34.5) | 2.8× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 1097, "boxes_out": 423, "callback_median_ms": 72.83494621515274, "concat_median_ms": 0.1910477876663208, "filter_median_ms": 60.16680225729942}, "nmm_ios_b1_fpp": {"boxes_into_filter": 1097, "boxes_out": 423, "callback_median_ms": 71.98432832956314, "concat_media` | |
| visdrone_mosaic_2x2 | ambiguous:1 | `nms_iou_b1` | 649 (660) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 261 (265) | 2.5× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (8 threads) | 259 (264) | 2.5× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 500 (508) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 112 (115) | 4.5× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (8 threads) | 112 (115) | 4.5× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 453 (461) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 260 (264) | 1.7× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (8 threads) | 259 (262) | 1.8× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 304 (310) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 111 (113) | 2.7× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (8 threads) | 111 (113) | 2.7× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 2861, "boxes_out": 1429, "callback_median_ms": 246.59698829054832, "concat_median_ms": 0.4565827548503876, "filter_median_ms": 193.8619390130043}, "nmm_ios_b1_fpp": {"boxes_into_filter": 2861, "boxes_out": 1429, "callback_median_ms": 245.9113374352455, "concat_me` | |
| 0000333_02157_d_0000012 | equal | `nms_iou_b1` | 76.4 (77.5) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 75.1 (76.6) | 1.0× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (8 threads) | 74.8 (75.9) | 1.0× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 30.7 (31.6) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 29.1 (29.8) | 1.1× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (8 threads) | 29.2 (29.9) | 1.1× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 85.4 (87.1) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 75.1 (78.4) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (8 threads) | 74.7 (76.3) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 39.1 (40.5) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 29.2 (29.5) | 1.3× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (8 threads) | 29.1 (29.7) | 1.3× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 148, "boxes_out": 84, "callback_median_ms": 72.15838506817818, "concat_median_ms": 0.16380846500396729, "filter_median_ms": 9.525034576654434}, "nmm_ios_b1_fpp": {"boxes_into_filter": 148, "boxes_out": 84, "callback_median_ms": 70.90461254119873, "concat_median_m` | |
| 0000129_02411_d_0000138 | equal | `nms_iou_b1` | 144 (152) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 137 (139) | 1.1× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (8 threads) | 136 (139) | 1.1× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 61.3 (62.8) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 55.7 (56.4) | 1.1× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (8 threads) | 55.2 (57.4) | 1.1× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 165 (170) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 137 (149) | 1.2× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (8 threads) | 137 (140) | 1.2× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 84.2 (87.2) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 55.4 (56.3) | 1.5× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (8 threads) | 55.7 (59.3) | 1.5× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 457, "boxes_out": 251, "callback_median_ms": 130.148995667696, "concat_median_ms": 0.222865492105484, "filter_median_ms": 28.862986713647842}, "nmm_ios_b1_fpp": {"boxes_into_filter": 457, "boxes_out": 251, "callback_median_ms": 130.607970058918, "concat_median_ms` | |
| visdrone_mosaic_4x4 | equal | `nms_iou_b1` | 8.94e+03 (9.14e+03) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 1.01e+03 (1.03e+03) | 8.9× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (8 threads) | 1.01e+03 (1.03e+03) | 8.8× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 8.31e+03 (8.61e+03) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 395 (409) | 21.0× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (8 threads) | 389 (415) | 21.3× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 1.72e+03 (1.75e+03) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 1.01e+03 (1.04e+03) | 1.7× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (8 threads) | 1.01e+03 (1.04e+03) | 1.7× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 1.11e+03 (1.15e+03) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 378 (395) | 3.0× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (8 threads) | 378 (391) | 3.0× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 8279, "boxes_out": 4560, "callback_median_ms": 959.1133520007133, "concat_median_ms": 1.5304088592529297, "filter_median_ms": 709.6655257046223}, "nmm_ios_b1_fpp": {"boxes_into_filter": 8279, "boxes_out": 4560, "callback_median_ms": 959.7614780068398, "concat_med` | |

### tiling.sliced_sahi.imgsz1280_bs1 (end to end)

Load average 1.3 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

The context configuration of the same benchmark: imgsz 1280, batch 1, conf 0.25, on the densest image and the 2x2 mosaic. Slower inference leaves less to gain: the array-native path gains less here.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 150 (153) |  |
|  |  | `sahi_adapter` (1 thread) | 132 (136) | 1.1× vs `sahi_numba` |
|  |  | `sahi_adapter` (8 threads) | 132 (134) | 1.1× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 122 (123) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `array_native` (8 threads) | 122 (125) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 157 (162) |  |
| | | extra | `{"outputs": {"array_native_out": 278, "sahi_adapter_out": 278, "sahi_auto_pp_out": 278, "sahi_numba_pp_out": 278}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.1080970764160156, "sahi_auto_pp": 26.49986743927002, "sahi_numba_pp": 20.217180252075195}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 446 (454) |  |
|  |  | `sahi_adapter` (1 thread) | 406 (411) | 1.1× vs `sahi_numba` |
|  |  | `sahi_adapter` (8 threads) | 406 (414) | 1.1× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 379 (384) | 1.2× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `array_native` (8 threads) | 377 (387) | 1.2× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `sahi_auto` | 461 (471) |  |
| | | extra | `{"outputs": {"array_native_out": 948, "sahi_adapter_out": 948, "sahi_auto_pp_out": 948, "sahi_numba_pp_out": 948}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 4.69970703125, "sahi_auto_pp": 58.29942226409912, "sahi_numba_pp": 45.082926750183105}}` | |

### tiling.sliced_sahi.imgsz640_bs8 (end to end)

Load average 1.6 → 2.3; GPU 0: idle processes of other programs (4, 4642 MiB).

get_sliced_prediction on a VisDrone-fine-tuned model, GPU, imgsz 640, batch 8, conf 0.1, GREEDYNMM / IoS 0.5. sahi_numba is the baseline; sahi_adapter swaps in FastGreedyNMMPostprocess (the drop-in); array_native skips ObjectPrediction entirely (one line changed in user code); sahi_auto is SAHI's auto backend (torchvision on GPU), a separate labeled number. The gain is large only for dense images with fast inference; on the median-density and 1920x1080 images it is small.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 103 (105) |  |
|  |  | `sahi_adapter` (1 thread) | 74 (78.6) | 1.4× vs `sahi_numba` |
|  |  | `sahi_adapter` (8 threads) | 73.9 (75.7) | 1.4× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 58.3 (59.3) | 1.8× vs `sahi_numba`; 1.9× vs `sahi_auto` |
|  |  | `array_native` (8 threads) | 58.6 (59.8) | 1.8× vs `sahi_numba`; 1.9× vs `sahi_auto` |
|  |  | `sahi_auto` | 112 (114) |  |
| | | extra | `{"outputs": {"array_native_out": 454, "sahi_adapter_out": 454, "sahi_auto_pp_out": 454, "sahi_numba_pp_out": 454}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.628326416015625, "sahi_auto_pp": 40.25065898895264, "sahi_numba_pp": 31.830787658691406}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 279 (282) |  |
|  |  | `sahi_adapter` (1 thread) | 216 (221) | 1.3× vs `sahi_numba` |
|  |  | `sahi_adapter` (8 threads) | 216 (220) | 1.3× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 177 (179) | 1.6× vs `sahi_numba`; 1.7× vs `sahi_auto` |
|  |  | `array_native` (8 threads) | 176 (178) | 1.6× vs `sahi_numba`; 1.7× vs `sahi_auto` |
|  |  | `sahi_auto` | 301 (305) |  |
| | | extra | `{"outputs": {"array_native_out": 1508, "sahi_adapter_out": 1508, "sahi_auto_pp_out": 1508, "sahi_numba_pp_out": 1508}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 6.602048873901367, "sahi_auto_pp": 91.21906757354736, "sahi_numba_pp": 69.10645961761475}}` | |
| 0000333_02157_d_0000012 | equal | `sahi_numba` | 61.3 (62) |  |
|  |  | `sahi_adapter` (1 thread) | 57.3 (59.1) | 1.1× vs `sahi_numba` |
|  |  | `sahi_adapter` (8 threads) | 57.3 (59.5) | 1.1× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 54.9 (57.2) | 1.1× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `array_native` (8 threads) | 54.4 (56.3) | 1.1× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `sahi_auto` | 64.8 (65.8) |  |
| | | extra | `{"outputs": {"array_native_out": 101, "sahi_adapter_out": 101, "sahi_auto_pp_out": 101, "sahi_numba_pp_out": 101}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 0.6930828094482422, "sahi_auto_pp": 8.255600929260254, "sahi_numba_pp": 4.506349563598633}}` | |
| 0000129_02411_d_0000138 | equal | `sahi_numba` | 114 (116) |  |
|  |  | `sahi_adapter` (1 thread) | 102 (105) | 1.1× vs `sahi_numba` |
|  |  | `sahi_adapter` (8 threads) | 102 (104) | 1.1× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 94.5 (95.8) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `array_native` (8 threads) | 95 (97.5) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 121 (127) |  |
| | | extra | `{"outputs": {"array_native_out": 291, "sahi_adapter_out": 291, "sahi_auto_pp_out": 291, "sahi_numba_pp_out": 291}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 1.6012191772460938, "sahi_auto_pp": 19.512534141540527, "sahi_numba_pp": 12.99142837524414}}` | |
| visdrone_mosaic_4x4 | equal | `sahi_numba` | 951 (971) |  |
|  |  | `sahi_adapter` (1 thread) | 771 (781) | 1.2× vs `sahi_numba` |
|  |  | `sahi_adapter` (8 threads) | 773 (780) | 1.2× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 658 (666) | 1.4× vs `sahi_numba`; 1.5× vs `sahi_auto` |
|  |  | `array_native` (8 threads) | 658 (665) | 1.4× vs `sahi_numba`; 1.5× vs `sahi_auto` |
|  |  | `sahi_auto` | 963 (981) |  |
| | | extra | `{"outputs": {"array_native_out": 4599, "sahi_adapter_out": 4599, "sahi_auto_pp_out": 4599, "sahi_numba_pp_out": 4599}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 17.64392852783203, "sahi_auto_pp": 212.4006748199463, "sahi_numba_pp": 201.38788223266602}}` | |

### tiling.tile_grid_crop.synthetic (postprocess)

Load average 2.3 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

Tile 512, SAHI overlap ratio 0.2, supervision overlap 102 px (the same pixel overlap). Cutting the tiles takes about 0.1 to 0.3 ms per image: it is not where the time goes. What is left is the Python loop of the layout and one slice per tile. Single-threaded, random uint8 images.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 1080x1920 | unchecked | `fastpipo_sahi` (1 thread) | 0.125 (0.138) | 1.2× vs `sahi_slice_image` |
|  |  | `fastpipo_sahi` (8 threads) | 0.126 (0.139) | 1.2× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.155 (0.172) |  |
|  |  | `fastpipo_supervision` (1 thread) | 0.121 (0.138) | 4.3× vs `supervision_generate_offset_crop` |
|  |  | `fastpipo_supervision` (8 threads) | 0.12 (0.133) | 4.3× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 0.519 (0.556) |  |
| 2160x3840 | unchecked | `fastpipo_sahi` (1 thread) | 0.184 (0.207) | 1.5× vs `sahi_slice_image` |
|  |  | `fastpipo_sahi` (8 threads) | 0.184 (0.206) | 1.5× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.284 (0.305) |  |
|  |  | `fastpipo_supervision` (1 thread) | 0.184 (0.208) | 7.0× vs `supervision_generate_offset_crop` |
|  |  | `fastpipo_supervision` (8 threads) | 0.184 (0.206) | 7.0× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 1.3 (1.4) |  |
| 4320x7680 | unchecked | `fastpipo_sahi` (1 thread) | 0.378 (0.409) | 1.9× vs `sahi_slice_image` |
|  |  | `fastpipo_sahi` (8 threads) | 0.38 (0.41) | 1.9× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.725 (0.771) |  |
|  |  | `fastpipo_supervision` (1 thread) | 0.403 (0.431) | 9.7× vs `supervision_generate_offset_crop` |
|  |  | `fastpipo_supervision` (8 threads) | 0.403 (0.438) | 9.7× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 3.92 (4.16) |  |

### top_down.full.synthetic (postprocess)

Load average 1.9 → 2.6; GPU 0: idle processes of other programs (4, 4642 MiB).

fpp.top_down_crop + Preprocessor against rtmlib's per-box preprocess and transformers' VitPoseImageProcessor; decode_simcc against rtmlib's per-box RTMPose.postprocess; decode_vitpose (both rules) against ViTPose.postprocess and keypoints_from_heatmaps per box; decode_rtmo against RTMO.postprocess. The rtmlib rule of decode_vitpose calls cv2.GaussianBlur once per map, as rtmlib does, and that blur is most of its time; at one box the fixed cost of a call is the rest, so the one-box rows gain least.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rtmlib input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 0.975 (1.03) | 1.7× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 0.965 (1.02) | 1.7× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 1.67 (1.73) |  |
| transformers input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 1.41 (1.49) | 5.6× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 1.4 (1.46) | 5.6× vs `transformers_processor` |
|  |  | `transformers_processor` | 7.87 (8.44) |  |
| rtmlib input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 4.29 (4.56) | 2.5× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 4.34 (4.54) | 2.5× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 10.9 (11.1) |  |
| transformers input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 7.55 (7.75) | 6.8× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 7.45 (7.66) | 6.9× vs `transformers_processor` |
|  |  | `transformers_processor` | 51.3 (62.8) |  |
| rtmlib input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 14.3 (14.9) | 2.9× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 14.2 (14.8) | 2.9× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 41.1 (42.9) |  |
| transformers input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 26.1 (26.6) | 7.7× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 25.8 (26.5) | 7.8× vs `transformers_processor` |
|  |  | `transformers_processor` | 202 (204) |  |
| rtmlib input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 68.2 (70.9) | 2.3× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 68.1 (72.9) | 2.4× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 160 (162) |  |
| transformers input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 111 (114) | 7.6× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (8 threads) | 109 (111) | 7.7× vs `transformers_processor` |
|  |  | `transformers_processor` | 843 (851) |  |
| decode_simcc N=1, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 0.309 (0.334) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (8 threads) | 0.303 (0.336) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 0.339 (0.354) |  |
| decode_simcc N=8, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 0.746 (0.775) | 2.1× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (8 threads) | 0.754 (0.783) | 2.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.57 (1.63) |  |
| decode_simcc N=32, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 2.28 (2.34) | 2.4× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (8 threads) | 2.29 (2.36) | 2.4× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 5.41 (5.52) |  |
| decode_simcc N=128, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 8.38 (8.55) | 2.5× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (8 threads) | 8.31 (9.45) | 2.5× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 21.2 (22.1) |  |
| decode_vitpose rtmlib rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 0.928 (0.95) | 1.2× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_vitpose` (8 threads) | 0.911 (0.975) | 1.2× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.08 (1.18) |  |
| decode_vitpose transformers rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 1.09 (1.17) | 2.4× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `fastpipo_decode_vitpose` (8 threads) | 1.1 (1.15) | 2.4× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 2.6 (2.75) |  |
| decode_vitpose rtmlib rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 3.1 (3.19) | 2.0× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_vitpose` (8 threads) | 3.01 (3.21) | 2.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 6.3 (6.53) |  |
| decode_vitpose transformers rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 4.83 (5.02) | 3.8× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `fastpipo_decode_vitpose` (8 threads) | 3.05 (3.15) | 6.0× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 18.3 (19.6) |  |
| decode_vitpose rtmlib rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 10.6 (11.1) | 2.2× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_vitpose` (8 threads) | 10.6 (11.7) | 2.2× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 23.7 (24.4) |  |
| decode_vitpose transformers rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 17.8 (18.7) | 4.0× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `fastpipo_decode_vitpose` (8 threads) | 8.57 (8.96) | 8.3× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 71.1 (82.9) |  |
| decode_rtmo N=2000, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` (1 thread) | 1.18 (1.22) | 8.0× vs `rtmlib_postprocess` |
|  |  | `fastpipo_decode_rtmo` (8 threads) | 1.18 (1.22) | 8.0× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 9.47 (9.66) |  |
| decode_rtmo N=8400, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` (1 thread) | 6.41 (6.71) | 4.3× vs `rtmlib_postprocess` |
|  |  | `fastpipo_decode_rtmo` (8 threads) | 6.28 (6.62) | 4.4× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 27.6 (30.9) |  |

### top_down.kernel.synthetic (kernel)

Load average 2.6 → 2.5; GPU 0: idle processes of other programs (4, 4642 MiB).

The C++ kernels against what they replace: row_argmax against np.argmax + np.amax on SimCC rows, gaussian_reflect against scipy.ndimage.gaussian_filter per map, rtmlib_nms against rtmlib's nms.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| row_argmax 136 rows x 384 | unchecked | `fastpipo_core_row_argmax` (1 thread) | 0.0846 (0.0898) | 1.6× vs `numpy_argmax_amax` |
|  |  | `fastpipo_core_row_argmax` (8 threads) | 0.0848 (0.0873) | 1.6× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 0.138 (0.148) |  |
| row_argmax 4256 rows x 384 | unchecked | `fastpipo_core_row_argmax` (1 thread) | 0.801 (0.828) | 2.4× vs `numpy_argmax_amax` |
|  |  | `fastpipo_core_row_argmax` (8 threads) | 0.804 (0.838) | 2.4× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 1.96 (2.11) |  |
| gaussian_reflect 136 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` (1 thread) | 3.62 (3.67) | 3.8× vs `scipy_gaussian_filter` |
|  |  | `fastpipo_core_gaussian_reflect` (8 threads) | 1.75 (1.96) | 7.9× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 13.7 (16.4) |  |
| gaussian_reflect 1064 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` (1 thread) | 26.8 (27.6) | 3.9× vs `scipy_gaussian_filter` |
|  |  | `fastpipo_core_gaussian_reflect` (8 threads) | 10.3 (10.8) | 10.1× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 104 (110) |  |
| rtmlib_nms N=2000 | unchecked | `fastpipo_core_rtmlib_nms` (1 thread) | 6.14 (6.6) | 7.0× vs `rtmlib_nms` |
|  |  | `fastpipo_core_rtmlib_nms` (8 threads) | 6.05 (6.26) | 7.1× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 42.9 (44.2) |  |
| rtmlib_nms N=8400 | unchecked | `fastpipo_core_rtmlib_nms` (1 thread) | 58.3 (60.4) | 2.9× vs `rtmlib_nms` |
|  |  | `fastpipo_core_rtmlib_nms` (8 threads) | 59 (75.5) | 2.8× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 167 (168) |  |

### ultralytics.e2e.mosaic (end to end)

Load average 2.5 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

model.predict(mosaic, tile=640) with and without the FastPiPo shim registered, on mosaics of the densest 1920x1080 VisDrone validation images (2x2 = 3840x2160, 3x3 = 5760x3240), real detections from a VisDrone-trained model, on --device (run it on a GPU and on the CPU). Ultralytics' own merge is a small part of predict, so the swap gives no gain end to end. Do not pitch this as faster. fastpipo_merge_ms_mean is the time spent inside the merge call.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 2x2 mosaic 3840x2160 device=cuda:0 | equal | `fastpipo_registered` (1 thread) | 351 (359) | 1.0× vs `ultralytics` |
|  |  | `fastpipo_registered` (8 threads) | 349 (352) | 1.0× vs `ultralytics` |
|  |  | `ultralytics` | 347 (349) |  |
| | | extra | `{"fastpipo_registered_merge_ms_mean": 5.567285853127639, "raw_rows_per_predict": 1258.0, "ultralytics_merge_ms_mean": 2.2788203010956445}` | |
| 3x3 mosaic 5760x3240 device=cuda:0 | equal | `fastpipo_registered` (1 thread) | 833 (838) | 1.0× vs `ultralytics` |
|  |  | `fastpipo_registered` (8 threads) | 834 (850) | 1.0× vs `ultralytics` |
|  |  | `ultralytics` | 828 (838) |  |
| | | extra | `{"fastpipo_registered_merge_ms_mean": 11.988225082556406, "raw_rows_per_predict": 2788.0, "ultralytics_merge_ms_mean": 3.175909941395124}` | |

### ultralytics.kernel.synthetic (kernel)

Load average 1.8 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

The fragment test (which boxes a tile window cut) against the reference's N x T broadcast expression in NumPy.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform N=1625 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.074 (0.0801) | 11.5× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (8 threads) | 0.0727 (0.077) | 11.7× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 0.847 (0.888) |  |
| uniform N=8237 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.184 (0.2) | 17.4× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (8 threads) | 0.181 (0.188) | 17.8× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 3.21 (3.27) |  |
| uniform N=32950 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.566 (0.611) | 19.9× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (8 threads) | 0.549 (0.579) | 20.5× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 11.2 (11.7) |  |
| clustered N=1832 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.0762 (0.0879) | 10.6× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (8 threads) | 0.0756 (0.0857) | 10.7× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 0.806 (0.908) |  |
| clustered N=9138 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.187 (0.214) | 16.6× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (8 threads) | 0.189 (0.207) | 16.4× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 3.1 (3.25) |  |
| clustered N=35986 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.594 (0.64) | 18.8× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (8 threads) | 0.6 (0.648) | 18.6× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 11.2 (11.6) |  |

### ultralytics.postprocess.synthetic (postprocess)

Load average 1.8 → 2.3; GPU 0: idle processes of other programs (4, 4642 MiB).

fpp.merge_tiles(semantics='ultralytics') on arrays and the shim on torch payloads against ops.merge_tiles on the same payloads (torch default threads and one thread). Synthetic scenes where 12 to 14 % of the boxes are cut by a window edge ; synthetic only, and the merge is a small part of a real predict call.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform N=1625 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 1.79 (1.82) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 1.76 (1.92) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 3.38 (3.54) | 1.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 3.41 (3.48) | 1.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 4.94 (5.17) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=3356 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 4.25 (4.7) | 2.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 4.26 (4.44) | 2.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 5.74 (5.91) | 1.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 5.79 (6.25) | 1.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 10.4 (10.8) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=8237 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 16.2 (17) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 16.1 (18.2) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 17.7 (18.2) | 2.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 17.9 (18.5) | 2.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 38.2 (39.8) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=32950 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 198 (201) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 198 (199) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 199 (202) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 200 (203) | 2.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 530 (540) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=1832 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 1.8 (1.89) | 2.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 1.82 (1.88) | 2.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 3.47 (3.6) | 1.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 3.52 (3.71) | 1.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 5.28 (5.44) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=3536 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 4.11 (4.35) | 2.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 4.29 (4.35) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 5.91 (7.97) | 1.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 5.74 (5.91) | 1.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 10.3 (10.5) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=9138 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 18 (19.5) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 17.9 (20.4) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 19.6 (20.1) | 2.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 19.7 (20) | 2.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 43.4 (45.6) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=35986 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 215 (229) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (8 threads) | 216 (218) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 217 (228) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (8 threads) | 216 (218) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 598 (610) |  |
| | | extra | `{"kept": 300}` | |

## Run `v0.20`

- machine: Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz, 64 logical CPUs, GPU Quadro RTX 8000, Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12.16
- FastPiPo 0.20.0 (commit 38a25c1); mode `full`, device `cuda:0`
- libraries: fastpipo 0.20.0, numba 0.68.1, numpy 2.5.4, powerboxes 0.3.1, sahi 0.14.2, shapely 2.2.0, supervision 0.33.1, torch 2.11.0+cu126, torchvision 0.26.0+cu126, ultralytics 8.4.231
- threads: numba 64, torch 32; load average 2.0 at the start, 2.0 at the end
- inputs: `dota-captures` (?), `dota-v1` (59e84c52a8e7), `yolo26n-obb` (6f51c78197aa), `yolov8m-seg` (51fa7e5ef385), `visdrone-captures` (?), `visdrone-det-val` (abeea063037e), `visdrone-yolo26n` (22bce564cd5e), `visdrone-mosaic-2x2` (?), `visdrone-mosaic-4x4` (?), `rtmlib-wheel` (ba932b25f7d2)
- rerun: `masks.e2e.inference_slicer`, `merge.greedy_nmm_postprocess.real` at 2026-12-11 09:22 UTC (commit 38a25c1)
- rerun: `merge.greedy_nmm_postprocess.real` at 2026-12-11 09:33 UTC (commit 38a25c1)
- rerun: `masks.e2e.inference_slicer` at 2026-12-11 09:40 UTC (commit 38a25c1)
- rerun: `masks.e2e.inference_slicer` at 2026-12-11 09:49 UTC (commit 38a25c1)

### fusion.oriented.e2e.tta (end to end)

Load average 1.3 → 2.0; GPU 0: idle processes of other programs (4, 4642 MiB).

Three-pass test-time augmentation with yolo26n-obb on the densest DOTA-v1.0 validation images, fused as rotated boxes and as quadrangles with the drop-in against ensemble-boxes. The gain is large where the image has thousands of boxes and close to none where whole-image inference finds few (276 boxes on one large image). Inference is the floor; tta_post_* rows are the fusion alone.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0897 | equal | `tta_infer` | 166 (173) |  |
|  |  | `tta_ref_rotated` | 904 (921) |  |
|  |  | `tta_fpp_rotated` | 189 (193) | 4.8× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 2.25e+03 (2.3e+03) |  |
|  |  | `tta_fpp_quadrangle` | 181 (185) | 12.4× vs `tta_ref_quadrangle` |
| P0897:fusion_only | unchecked | `tta_post_ref_rotated` | 739 (741) |  |
|  |  | `tta_post_fpp_rotated` | 22 (22.4) | 33.6× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 2.08e+03 (2.08e+03) |  |
|  |  | `tta_post_fpp_quadrangle` | 14.6 (15) | 142.2× vs `tta_post_ref_quadrangle` |
| P1478 | equal | `tta_infer` | 168 (184) |  |
|  |  | `tta_ref_rotated` | 866 (897) |  |
|  |  | `tta_fpp_rotated` | 191 (195) | 4.5× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.96e+03 (1.97e+03) |  |
|  |  | `tta_fpp_quadrangle` | 183 (187) | 10.7× vs `tta_ref_quadrangle` |
| P1478:fusion_only | unchecked | `tta_post_ref_rotated` | 701 (707) |  |
|  |  | `tta_post_fpp_rotated` | 22.7 (23.5) | 31.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.78e+03 (1.79e+03) |  |
|  |  | `tta_post_fpp_quadrangle` | 14.5 (14.5) | 123.2× vs `tta_post_ref_quadrangle` |
| P0706 | equal | `tta_infer` | 123 (124) |  |
|  |  | `tta_ref_rotated` | 550 (555) |  |
|  |  | `tta_fpp_rotated` | 141 (144) | 3.9× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.31e+03 (1.32e+03) |  |
|  |  | `tta_fpp_quadrangle` | 133 (136) | 9.9× vs `tta_ref_quadrangle` |
| P0706:fusion_only | unchecked | `tta_post_ref_rotated` | 425 (428) |  |
|  |  | `tta_post_fpp_rotated` | 16.2 (16.2) | 26.3× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.19e+03 (1.19e+03) |  |
|  |  | `tta_post_fpp_quadrangle` | 9.96 (10.1) | 118.9× vs `tta_post_ref_quadrangle` |
| P1397 | equal | `tta_infer` | 333 (334) |  |
|  |  | `tta_ref_rotated` | 676 (690) |  |
|  |  | `tta_fpp_rotated` | 349 (391) | 1.9× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.09e+03 (1.12e+03) |  |
|  |  | `tta_fpp_quadrangle` | 342 (344) | 3.2× vs `tta_ref_quadrangle` |
| P1397:fusion_only | unchecked | `tta_post_ref_rotated` | 339 (344) |  |
|  |  | `tta_post_fpp_rotated` | 16.2 (16.5) | 21.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 748 (759) |  |
|  |  | `tta_post_fpp_quadrangle` | 7.71 (7.73) | 97.1× vs `tta_post_ref_quadrangle` |
| P0262 | equal | `tta_infer` | 107 (112) |  |
|  |  | `tta_ref_rotated` | 434 (436) |  |
|  |  | `tta_fpp_rotated` | 122 (125) | 3.6× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 994 (1.01e+03) |  |
|  |  | `tta_fpp_quadrangle` | 115 (117) | 8.6× vs `tta_ref_quadrangle` |
| P0262:fusion_only | unchecked | `tta_post_ref_rotated` | 326 (329) |  |
|  |  | `tta_post_fpp_rotated` | 15.4 (15.6) | 21.2× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 889 (892) |  |
|  |  | `tta_post_fpp_quadrangle` | 8.5 (8.55) | 104.6× vs `tta_post_ref_quadrangle` |
| P1854 | equal | `tta_infer` | 587 (589) |  |
|  |  | `tta_ref_rotated` | 618 (630) |  |
|  |  | `tta_fpp_rotated` | 593 (604) | 1.0× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 674 (697) |  |
|  |  | `tta_fpp_quadrangle` | 591 (615) | 1.1× vs `tta_ref_quadrangle` |
| P1854:fusion_only | unchecked | `tta_post_ref_rotated` | 31.4 (31.5) |  |
|  |  | `tta_post_fpp_rotated` | 3.83 (3.86) | 8.2× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 80.1 (80.3) |  |
|  |  | `tta_post_fpp_quadrangle` | 2.24 (2.3) | 35.7× vs `tta_post_ref_quadrangle` |

### fusion.oriented.postprocess.wbf (postprocess)

Load average 2.0 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated / _quadrangle against ensemble-boxes 1.0.11 on synthetic 3-model lists, bit for bit, at 1,000 to 10,000 boxes. `breakdown` splits the FastPiPo time into the NumPy calls that must stay in NumPy for exactness and the rest.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rotated/999 | equal | `post_ref` | 139 (145) |  |
|  |  | `post_fpp` | 9.54 (11.2) | 14.6× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 8.512526750564575, "numpy_batch_ms": 0.4096776247024536, "numpy_join_ms": 0.0, "total_ms": 8.922204375267029}}` | |
| rotated/3000 | equal | `post_ref` | 736 (743) |  |
|  |  | `post_fpp` | 25.7 (26.8) | 28.6× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 24.04746785759926, "numpy_batch_ms": 1.2582838535308838, "numpy_join_ms": 0.0, "total_ms": 25.305751711130142}}` | |
| rotated/9999 | equal | `post_ref` | 5.95e+03 (5.97e+03) |  |
|  |  | `post_fpp` | 93.6 (98) | 63.6× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 87.628573179245, "numpy_batch_ms": 3.9269551634788513, "numpy_join_ms": 0.0, "total_ms": 91.55552834272385}}` | |
| quadrangle/999 | equal | `post_ref` | 373 (381) |  |
|  |  | `post_fpp` | 5.22 (6.45) | 71.4× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 2.9158815741539, "numpy_batch_ms": 1.8707215785980225, "numpy_join_ms": 0.0, "total_ms": 4.786603152751923}}` | |
| quadrangle/3000 | equal | `post_ref` | 1.68e+03 (1.69e+03) |  |
|  |  | `post_fpp` | 13.6 (13.8) | 123.4× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 8.147384971380234, "numpy_batch_ms": 4.543166607618332, "numpy_join_ms": 0.0, "total_ms": 12.690551578998566}}` | |
| quadrangle/9999 | equal | `post_ref` | 1.21e+04 (1.21e+04) |  |
|  |  | `post_fpp` | 58.2 (60.3) | 208.2× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 41.4404571056366, "numpy_batch_ms": 13.624012470245361, "numpy_join_ms": 0.0, "total_ms": 55.06446957588196}}` | |

### masks.e2e.inference_slicer (end to end)

Load average 0.9 → 7.2; GPU 0: idle processes of other programs (4, 4642 MiB).

**Busy machine: load average 7.23 > 4.0 at the end.**

sv.InferenceSlicer(overlap_filter=NONE) + fastpipo.supervision.with_nmm against the slicer's own NON_MAX_MERGE filter, YOLOv8m-seg (COCO weights) at imgsz 320, conf 0.1, retina_masks, tiles 320 px with 64 px overlap, on the bus.jpg image shipped with Ultralytics. With dense masks the whole call is several times faster because supervision's dense overlap dominates its own filter; with compact_masks=True the end-to-end time is EQUAL (no gain). A COCO model on a street scene gives only about 100 boxes before merging, so this undercounts the post-processing cost; none with masks trained for a dense domain was available.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 4.09e+03 (4.22e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` | 3.45e+03 (3.61e+03) | 1.2× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 594 (609) |  |
|  |  | `postprocess_fastpipo_with_nmm` | 61.9 (65.1) | 9.6× vs `postprocess_supervision_with_nmm` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 2.99e+03 (3.22e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` | 3.05e+03 (3.15e+03) | 1.0× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 41.7 (54.2) |  |
|  |  | `postprocess_fastpipo_with_nmm` | 15.7 (15.7) | 2.7× vs `postprocess_supervision_with_nmm` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136 | equal | `supervision_slicer_own_filter` | 6.63e+03 (6.8e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` | 6.62e+03 (6.67e+03) | 1.0× vs `supervision_slicer_own_filter` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136:merge_only | unchecked | `postprocess_supervision_with_nmm` | 51.4 (52.8) |  |
|  |  | `postprocess_fastpipo_with_nmm` | 24.1 (24.5) | 2.1× vs `postprocess_supervision_with_nmm` |

### merge.greedy_nmm_postprocess.real (postprocess)

Load average 1.1 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_full` | 11.9 (13.4) |  |
|  |  | `sahi_numpy_full` | 15.4 (16.4) |  |
|  |  | `fpp_adapter` | 1.34 (1.43) | 8.9× vs `sahi_numba_full`; 11.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.343 (0.374) | 34.8× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 18.6 (19.8) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_full` | 29.9 (32) |  |
|  |  | `sahi_numpy_full` | 45 (46.9) |  |
|  |  | `fpp_adapter` | 2.26 (2.37) | 13.2× vs `sahi_numba_full`; 19.9× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.555 (0.598) | 53.8× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 38.6 (42) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_full` | 4.34 (4.71) |  |
|  |  | `sahi_numpy_full` | 5.49 (5.86) |  |
|  |  | `fpp_adapter` | 0.733 (0.899) | 5.9× vs `sahi_numba_full`; 7.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.202 (0.3) | 21.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 8.22 (11.5) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_full` | 63.5 (68.4) |  |
|  |  | `sahi_numpy_full` | 139 (148) |  |
|  |  | `fpp_adapter` | 5.06 (5.28) | 12.5× vs `sahi_numba_full`; 27.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 1.16 (1.29) | 54.9× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 93.9 (101) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_full` | 180 (191) |  |
|  |  | `sahi_numpy_full` | 210 (220) |  |
|  |  | `fpp_adapter` | 13.4 (15.5) | 13.4× vs `sahi_numba_full`; 15.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 2.96 (3.23) | 60.9× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 193 (209) |  |
| | | extra | `{"infeasible": {}}` | |

### merge.nms_kernel.real (kernel)

Load average 2.8 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_kernel` | 1.03 (1.14) |  |
|  |  | `fpp_array` | 0.337 (0.378) | 3.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.987 (1.03) |  |
|  |  | `fpp_array_agnostic` | 0.322 (0.34) | 3.1× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.518 (0.614) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.936 (1.02) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.799 (0.835) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.004923943430185318}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_kernel` | 2.18 (2.39) |  |
|  |  | `fpp_array` | 0.613 (0.73) | 3.6× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 3 (3.07) |  |
|  |  | `fpp_array_agnostic` | 0.619 (0.65) | 4.8× vs `sahi_numba_agnostic_kernel`; 2.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.25 (1.34) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.28 (2.41) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.911 (0.969) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0028157569468021393}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_kernel` | 0.494 (0.525) |  |
|  |  | `fpp_array` | 0.205 (0.233) | 2.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.252 (0.286) |  |
|  |  | `fpp_array_agnostic` | 0.183 (0.204) | 1.4× vs `sahi_numba_agnostic_kernel`; 0.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.171 (0.188) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.457 (0.503) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.71 (0.764) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.00042220577597618103}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_kernel` | 8.93 (9.34) |  |
|  |  | `fpp_array` | 1.35 (1.45) | 6.6× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 13.8 (14.5) |  |
|  |  | `fpp_array_agnostic` | 1.38 (1.46) | 10.0× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 3.39 (3.49) |  |
|  |  | `ref_tv_batched_nms_cpu` | 9.35 (9.5) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.39 (1.47) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.014307618141174316}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_kernel` | 30.4 (31.1) |  |
|  |  | `fpp_array` | 3.29 (3.55) | 9.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 32 (33.1) |  |
|  |  | `fpp_array_agnostic` | 3.66 (3.78) | 8.7× vs `sahi_numba_agnostic_kernel`; 2.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 10.1 (10.4) |  |
|  |  | `ref_tv_batched_nms_cpu` | 36.3 (79) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 4.89 (4.93) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0326712466776371}` | |

### overhead.call.synthetic (postprocess)

Load average 1.8 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

The fixed cost of one call at N = 10 (validation, dtype handling, dispatch, result objects) for every public function that takes boxes, maps or images, on float32 C-contiguous input. No reference: the references are timed in the benchmark of each feature. decode_vitpose uses the transformers rule (no cv2).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| nms N=10 | unchecked | `fpp_nms` | 0.125 (0.138) |  |
| greedy_nmm N=10 | unchecked | `fpp_greedy_nmm` | 0.123 (0.138) |  |
| nmm N=10 | unchecked | `fpp_nmm` | 0.127 (0.138) |  |
| soft_nms N=10 | unchecked | `fpp_soft_nms` | 0.211 (0.247) |  |
| weighted_boxes_fusion N=10 | unchecked | `fpp_weighted_boxes_fusion` | 0.344 (0.42) |  |
| non_maximum_weighted N=10 | unchecked | `fpp_non_maximum_weighted` | 0.415 (0.455) |  |
| box_iou N=10 | unchecked | `fpp_box_iou` | 0.0844 (0.105) |  |
| mask_iou N=10 | unchecked | `fpp_mask_iou` | 0.282 (0.335) |  |
| merge_tiles N=10 | unchecked | `fpp_merge_tiles` | 0.29 (0.317) |  |
| tile_grid N=10 | unchecked | `fpp_tile_grid` | 0.0848 (0.0951) |  |
| crop_tiles N=10 | unchecked | `fpp_crop_tiles` | 0.0419 (0.0519) |  |
| classify N=10 | unchecked | `fpp_classify` | 0.215 (0.24) |  |
| decode_yolo N=10 | unchecked | `fpp_decode_yolo` | 0.238 (0.265) |  |
| decode_end2end N=10 | unchecked | `fpp_decode_end2end` | 0.133 (0.151) |  |
| oks_nms N=10 | unchecked | `fpp_oks_nms` | 0.362 (0.394) |  |
| soft_oks_nms N=10 | unchecked | `fpp_soft_oks_nms` | 0.271 (0.298) |  |
| decode_simcc N=10 | unchecked | `fpp_decode_simcc` | 0.304 (0.331) |  |
| decode_vitpose N=10 | unchecked | `fpp_decode_vitpose` | 5.34 (5.65) |  |
| sahi_nms N=10 | unchecked | `fpp_sahi_nms` | 0.105 (0.121) |  |
| sahi_greedy_nmm N=10 | unchecked | `fpp_sahi_greedy_nmm` | 0.108 (0.121) |  |

### tiling.sliced_sahi.imgsz1280_bs1 (end to end)

Load average 1.8 → 2.1; GPU 0: idle processes of other programs (4, 4642 MiB).

The context configuration of the same benchmark: imgsz 1280, batch 1, conf 0.25, on the densest image and the 2x2 mosaic. Slower inference leaves less to gain: the array-native path gains less here.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 149 (152) |  |
|  |  | `sahi_adapter` | 134 (140) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 124 (126) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 156 (159) |  |
| | | extra | `{"outputs": {"array_native_out": 278, "sahi_adapter_out": 278, "sahi_auto_pp_out": 278, "sahi_numba_pp_out": 278}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.0003318786621094, "sahi_auto_pp": 23.36752414703369, "sahi_numba_pp": 16.902923583984375}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 442 (456) |  |
|  |  | `sahi_adapter` | 410 (416) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 382 (387) | 1.2× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `sahi_auto` | 457 (466) |  |
| | | extra | `{"outputs": {"array_native_out": 948, "sahi_adapter_out": 948, "sahi_auto_pp_out": 948, "sahi_numba_pp_out": 948}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 4.415035247802734, "sahi_auto_pp": 51.523447036743164, "sahi_numba_pp": 37.93156147003174}}` | |

### tiling.sliced_sahi.imgsz640_bs8 (end to end)

Load average 2.1 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

get_sliced_prediction on a VisDrone-fine-tuned model, GPU, imgsz 640, batch 8, conf 0.1, GREEDYNMM / IoS 0.5. sahi_numba is the baseline; sahi_adapter swaps in FastGreedyNMMPostprocess (the drop-in); array_native skips ObjectPrediction entirely (one line changed in user code); sahi_auto is SAHI's auto backend (torchvision on GPU), a separate labeled number. The gain is large only for dense images with fast inference; on the median-density and 1920x1080 images it is small.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 97.4 (103) |  |
|  |  | `sahi_adapter` | 73.6 (79) | 1.3× vs `sahi_numba` |
|  |  | `array_native` | 58.1 (59.6) | 1.7× vs `sahi_numba`; 1.8× vs `sahi_auto` |
|  |  | `sahi_auto` | 106 (111) |  |
| | | extra | `{"outputs": {"array_native_out": 454, "sahi_adapter_out": 454, "sahi_auto_pp_out": 454, "sahi_numba_pp_out": 454}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.5707483291625977, "sahi_auto_pp": 35.04586219787598, "sahi_numba_pp": 26.363015174865723}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 273 (281) |  |
|  |  | `sahi_adapter` | 217 (219) | 1.3× vs `sahi_numba` |
|  |  | `array_native` | 177 (180) | 1.5× vs `sahi_numba`; 1.6× vs `sahi_auto` |
|  |  | `sahi_auto` | 292 (302) |  |
| | | extra | `{"outputs": {"array_native_out": 1508, "sahi_adapter_out": 1508, "sahi_auto_pp_out": 1508, "sahi_numba_pp_out": 1508}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 6.221771240234375, "sahi_auto_pp": 81.4124345779419, "sahi_numba_pp": 62.33036518096924}}` | |
| 0000333_02157_d_0000012 | equal | `sahi_numba` | 60.5 (61.3) |  |
|  |  | `sahi_adapter` | 57.1 (59.4) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 54.3 (55.8) | 1.1× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `sahi_auto` | 64 (67.4) |  |
| | | extra | `{"outputs": {"array_native_out": 101, "sahi_adapter_out": 101, "sahi_auto_pp_out": 101, "sahi_numba_pp_out": 101}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 0.6594657897949219, "sahi_auto_pp": 7.352948188781738, "sahi_numba_pp": 3.9021968841552734}}` | |
| 0000129_02411_d_0000138 | equal | `sahi_numba` | 111 (115) |  |
|  |  | `sahi_adapter` | 102 (105) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 94.2 (96.2) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 118 (125) |  |
| | | extra | `{"outputs": {"array_native_out": 291, "sahi_adapter_out": 291, "sahi_auto_pp_out": 291, "sahi_numba_pp_out": 291}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 1.5600919723510742, "sahi_auto_pp": 17.31252670288086, "sahi_numba_pp": 10.556459426879883}}` | |
| visdrone_mosaic_4x4 | equal | `sahi_numba` | 919 (927) |  |
|  |  | `sahi_adapter` | 759 (769) | 1.2× vs `sahi_numba` |
|  |  | `array_native` | 652 (659) | 1.4× vs `sahi_numba`; 1.4× vs `sahi_auto` |
|  |  | `sahi_auto` | 934 (961) |  |
| | | extra | `{"outputs": {"array_native_out": 4599, "sahi_adapter_out": 4599, "sahi_auto_pp_out": 4599, "sahi_numba_pp_out": 4599}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 16.408562660217285, "sahi_auto_pp": 183.36057662963867, "sahi_numba_pp": 174.0931272506714}}` | |

### tiling.tile_grid_crop.synthetic (postprocess)

Load average 1.8 → 2.2; GPU 0: idle processes of other programs (4, 4642 MiB).

Tile 512, SAHI overlap ratio 0.2, supervision overlap 102 px (the same pixel overlap). Cutting the tiles takes about 0.1 to 0.3 ms per image: it is not where the time goes. What is left is the Python loop of the layout and one slice per tile. Single-threaded, random uint8 images.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 1080x1920 | unchecked | `fastpipo_sahi` | 0.109 (0.122) | 1.3× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.139 (0.155) |  |
|  |  | `fastpipo_supervision` | 0.104 (0.119) | 4.6× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 0.475 (0.522) |  |
| 2160x3840 | unchecked | `fastpipo_sahi` | 0.164 (0.178) | 1.7× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.282 (0.312) |  |
|  |  | `fastpipo_supervision` | 0.163 (0.179) | 7.4× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 1.21 (1.3) |  |
| 4320x7680 | unchecked | `fastpipo_sahi` | 0.346 (0.378) | 2.0× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.68 (0.769) |  |
|  |  | `fastpipo_supervision` | 0.372 (0.399) | 10.0× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 3.71 (3.92) |  |

### top_down.full.synthetic (postprocess)

Load average 2.0 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

fpp.top_down_crop + Preprocessor against rtmlib's per-box preprocess and transformers' VitPoseImageProcessor; decode_simcc against rtmlib's per-box RTMPose.postprocess; decode_vitpose (both rules) against ViTPose.postprocess and keypoints_from_heatmaps per box; decode_rtmo against RTMO.postprocess. The rtmlib rule of decode_vitpose calls cv2.GaussianBlur once per map, as rtmlib does, and that blur is most of its time; at one box the fixed cost of a call is the rest, so the one-box rows gain least.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rtmlib input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` | 0.952 (0.999) | 1.8× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 1.75 (1.8) |  |
| transformers input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` | 1.39 (1.49) | 8.2× vs `transformers_processor` |
|  |  | `transformers_processor` | 11.4 (11.5) |  |
| rtmlib input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` | 4.14 (4.26) | 2.6× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 10.8 (11.3) |  |
| transformers input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` | 7.96 (8.18) | 7.0× vs `transformers_processor` |
|  |  | `transformers_processor` | 55.5 (63.9) |  |
| rtmlib input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` | 14.2 (15.7) | 2.9× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 41.7 (43.7) |  |
| transformers input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` | 26.2 (26.9) | 7.9× vs `transformers_processor` |
|  |  | `transformers_processor` | 206 (231) |  |
| rtmlib input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` | 67.1 (69.4) | 2.4× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 158 (165) |  |
| transformers input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` | 108 (110) | 11.2× vs `transformers_processor` |
|  |  | `transformers_processor` | 1.21e+03 (1.26e+03) |  |
| decode_simcc N=1, K=133 | unchecked | `fastpipo_decode_simcc` | 0.285 (0.289) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 0.305 (0.31) |  |
| decode_simcc N=8, K=133 | unchecked | `fastpipo_decode_simcc` | 0.742 (0.79) | 2.0× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.5 (1.55) |  |
| decode_simcc N=32, K=133 | unchecked | `fastpipo_decode_simcc` | 2.21 (2.3) | 2.4× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 5.3 (5.45) |  |
| decode_simcc N=128, K=133 | unchecked | `fastpipo_decode_simcc` | 8.25 (8.51) | 2.6× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 21.2 (21.6) |  |
| decode_vitpose rtmlib rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 0.87 (0.887) | 1.2× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.05 (1.12) |  |
| decode_vitpose transformers rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 1.02 (1.07) | 2.5× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 2.49 (2.56) |  |
| decode_vitpose rtmlib rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 3.09 (3.33) | 2.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 6.6 (7.15) |  |
| decode_vitpose transformers rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 4.49 (4.76) | 3.9× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 17.7 (18.1) |  |
| decode_vitpose rtmlib rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 10.5 (10.9) | 2.3× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 24 (25.6) |  |
| decode_vitpose transformers rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 15.8 (16.1) | 4.4× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 69.2 (70.1) |  |
| decode_rtmo N=2000, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` | 0.867 (0.927) | 9.9× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 8.62 (9.06) |  |
| decode_rtmo N=8400, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` | 5.93 (10.4) | 5.1× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 30.1 (32.2) |  |

### top_down.kernel.synthetic (kernel)

Load average 1.9 → 2.0; GPU 0: idle processes of other programs (4, 4642 MiB).

The C++ kernels against what they replace: row_argmax against np.argmax + np.amax on SimCC rows, gaussian_reflect against scipy.ndimage.gaussian_filter per map, rtmlib_nms against rtmlib's nms.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| row_argmax 136 rows x 384 | unchecked | `fastpipo_core_row_argmax` | 0.0914 (0.124) | 1.5× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 0.134 (0.163) |  |
| row_argmax 4256 rows x 384 | unchecked | `fastpipo_core_row_argmax` | 0.846 (1.14) | 2.4× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 2.03 (2.1) |  |
| gaussian_reflect 136 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` | 3.2 (3.5) | 4.4× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 14.2 (15.1) |  |
| gaussian_reflect 1064 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` | 24.5 (26.4) | 4.6× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 112 (116) |  |
| rtmlib_nms N=2000 | unchecked | `fastpipo_core_rtmlib_nms` | 5.21 (5.35) | 9.1× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 47.6 (51) |  |
| rtmlib_nms N=8400 | unchecked | `fastpipo_core_rtmlib_nms` | 55.6 (57.3) | 3.2× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 180 (184) |  |

## Run `v0.19`

- machine: Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz, 64 logical CPUs, GPU Quadro RTX 8000, Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12.16
- FastPiPo 0.19.0 (commit 768a359); mode `full`, device `cuda:0`
- libraries: fastpipo 0.19.0, numba 0.68.1, numpy 2.5.4, powerboxes 0.3.1, sahi 0.14.2, shapely 2.2.0, supervision 0.33.1, torch 2.11.0+cu126, torchvision 0.26.0+cu126, ultralytics 8.4.231
- threads: numba 64, torch 1; load average 1.4 at the start, 1.4 at the end
- inputs: `visdrone-det-val` (abeea063037e), `visdrone-yolo26n` (22bce564cd5e), `visdrone-val-ranking` (?), `monai-lung-nodule-bundle` (b5e79231466a), `luna16-fold0-val` (?), `luna16-datasplit` (0b7cfeae77cf), `luna16-ranking` (?), `actionformer` (61ea7eb9308a), `thumos14-i3d-features` (97fd1147641c), `thumos14-actionformer-checkpoint` (e028f7e48771), `dota-captures` (?), `dota-v1` (59e84c52a8e7), `yolo26n-obb` (6f51c78197aa), `yolov8m-seg` (51fa7e5ef385), `visdrone-captures` (?), `dota8` (6f901955660f), `visdrone-mosaic-2x2` (?), `visdrone-mosaic-4x4` (?), `rtmlib-wheel` (ba932b25f7d2)
- rerun: `ultralytics.e2e.mosaic`, `ultralytics.kernel.synthetic`, `ultralytics.postprocess.synthetic` at 2026-12-10 19:11 UTC (commit d983942)
- rerun: `ultralytics.kernel.synthetic` at 2026-12-10 19:21 UTC (commit d983942)

### fusion.hbb.e2e.slicer (end to end)

Load average 1.7 → 2.1; GPU 0: idle processes of other programs (4, 4642 MiB).

InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's soft-NMS / WBF on the densest val images; slicer_none is the slicer alone and fpp_tiles_wbf is the array-native path (tile loop plus merge_tiles(method='wbf'), no Detections).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02200_d_0000032 | equal | `slicer_none` | 24 (24.2) |  |
|  |  | `slicer_sv_soft` | 186 (497) |  |
|  |  | `slicer_fpp_soft` | 27 (28.8) | 6.9× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 73.8 (75.2) |  |
|  |  | `slicer_fpp_wbf` | 25.3 (25.4) | 2.9× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 23.2 (23.3) | 3.2× vs `slicer_sv_wbf` |
| 0000295_02400_d_0000033 | equal | `slicer_none` | 23.9 (24.1) |  |
|  |  | `slicer_sv_soft` | 154 (182) |  |
|  |  | `slicer_fpp_soft` | 26.4 (26.9) | 5.8× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 69.5 (71.4) |  |
|  |  | `slicer_fpp_wbf` | 25.2 (25.4) | 2.8× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 23.2 (23.3) | 3.0× vs `slicer_sv_wbf` |
| 0000295_02000_d_0000031 | equal | `slicer_none` | 22.6 (22.7) |  |
|  |  | `slicer_sv_soft` | 130 (149) |  |
|  |  | `slicer_fpp_soft` | 25 (25.2) | 5.2× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 62.1 (64) |  |
|  |  | `slicer_fpp_wbf` | 23.9 (24.1) | 2.6× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 21.9 (22) | 2.8× vs `slicer_sv_wbf` |
| 0000295_01800_d_0000030 | equal | `slicer_none` | 22.1 (22.2) |  |
|  |  | `slicer_sv_soft` | 102 (102) |  |
|  |  | `slicer_fpp_soft` | 24.6 (24.9) | 4.1× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 55.2 (56.3) |  |
|  |  | `slicer_fpp_wbf` | 23.2 (23.7) | 2.4× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 21.3 (21.4) | 2.6× vs `slicer_sv_wbf` |
| 0000291_05201_d_0000893 | equal | `slicer_none` | 21.9 (22.1) |  |
|  |  | `slicer_sv_soft` | 61.4 (63.1) |  |
|  |  | `slicer_fpp_soft` | 23.4 (23.5) | 2.6× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 44 (46.4) |  |
|  |  | `slicer_fpp_wbf` | 22.9 (23.3) | 1.9× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 21.2 (21.5) | 2.1× vs `slicer_sv_wbf` |
| 0000295_01600_d_0000029 | equal | `slicer_none` | 21.2 (21.3) |  |
|  |  | `slicer_sv_soft` | 74 (75.5) |  |
|  |  | `slicer_fpp_soft` | 23.5 (23.6) | 3.2× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 46.7 (49.3) |  |
|  |  | `slicer_fpp_wbf` | 22.2 (22.7) | 2.1× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 20.4 (20.6) | 2.3× vs `slicer_sv_wbf` |
| 0000291_01201_d_0000874 | equal | `slicer_none` | 20.3 (20.4) |  |
|  |  | `slicer_sv_soft` | 43.3 (43.7) |  |
|  |  | `slicer_fpp_soft` | 21.4 (21.5) | 2.0× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 35.1 (35.6) |  |
|  |  | `slicer_fpp_wbf` | 21.2 (21.4) | 1.7× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 19.5 (19.7) | 1.8× vs `slicer_sv_wbf` |
| 0000295_01400_d_0000028 | equal | `slicer_none` | 20.6 (20.8) |  |
|  |  | `slicer_sv_soft` | 57.6 (59.2) |  |
|  |  | `slicer_fpp_soft` | 22.2 (22.6) | 2.6× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 44.3 (45) |  |
|  |  | `slicer_fpp_wbf` | 21.5 (30.1) | 2.1× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` | 19.7 (20.5) | 2.2× vs `slicer_sv_wbf` |

### fusion.hbb.e2e.tta (end to end)

Load average 2.1 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

Three-pass test-time augmentation (original, horizontal flip, resize by 1.25) with a VisDrone-trained model on the densest val images, fused with the drop-in against ensemble-boxes; tta_infer is the inference alone and the tta_post_* rows are the fusion alone. End to end the gain is small unless boxes are many.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02200_d_0000032 | equal | `tta_infer` | 44.1 (44.4) |  |
|  |  | `tta_ref_wbf` | 63.8 (68.8) |  |
|  |  | `tta_fpp_wbf` | 46 (48.5) | 1.4× vs `tta_ref_wbf` |
| 0000295_02200_d_0000032:fusion_only | unchecked | `tta_post_ref_wbf` | 21 (22.2) |  |
|  |  | `tta_post_fpp_wbf` | 2.27 (2.3) | 9.3× vs `tta_post_ref_wbf` |
| 0000295_02400_d_0000033 | equal | `tta_infer` | 43.2 (47) |  |
|  |  | `tta_ref_wbf` | 63 (63.9) |  |
|  |  | `tta_fpp_wbf` | 45.6 (45.9) | 1.4× vs `tta_ref_wbf` |
| 0000295_02400_d_0000033:fusion_only | unchecked | `tta_post_ref_wbf` | 20 (21.9) |  |
|  |  | `tta_post_fpp_wbf` | 2.24 (2.29) | 8.9× vs `tta_post_ref_wbf` |
| 0000295_02000_d_0000031 | equal | `tta_infer` | 42.9 (43.8) |  |
|  |  | `tta_ref_wbf` | 58.2 (60.4) |  |
|  |  | `tta_fpp_wbf` | 45.2 (46.1) | 1.3× vs `tta_ref_wbf` |
| 0000295_02000_d_0000031:fusion_only | unchecked | `tta_post_ref_wbf` | 15.4 (17.1) |  |
|  |  | `tta_post_fpp_wbf` | 1.89 (1.97) | 8.1× vs `tta_post_ref_wbf` |
| 0000295_01800_d_0000030 | equal | `tta_infer` | 43.1 (43.7) |  |
|  |  | `tta_ref_wbf` | 56.2 (56.7) |  |
|  |  | `tta_fpp_wbf` | 44.5 (45) | 1.3× vs `tta_ref_wbf` |
| 0000295_01800_d_0000030:fusion_only | unchecked | `tta_post_ref_wbf` | 13.5 (13.7) |  |
|  |  | `tta_post_fpp_wbf` | 1.89 (1.95) | 7.2× vs `tta_post_ref_wbf` |
| 0000291_05201_d_0000893 | equal | `tta_infer` | 42.9 (44) |  |
|  |  | `tta_ref_wbf` | 55.9 (56.2) |  |
|  |  | `tta_fpp_wbf` | 45.2 (46.5) | 1.2× vs `tta_ref_wbf` |
| 0000291_05201_d_0000893:fusion_only | unchecked | `tta_post_ref_wbf` | 12.5 (12.7) |  |
|  |  | `tta_post_fpp_wbf` | 1.76 (1.87) | 7.1× vs `tta_post_ref_wbf` |
| 0000295_01600_d_0000029 | equal | `tta_infer` | 43.2 (50.6) |  |
|  |  | `tta_ref_wbf` | 54.8 (63.9) |  |
|  |  | `tta_fpp_wbf` | 45.1 (48.6) | 1.2× vs `tta_ref_wbf` |
| 0000295_01600_d_0000029:fusion_only | unchecked | `tta_post_ref_wbf` | 11.6 (12.6) |  |
|  |  | `tta_post_fpp_wbf` | 1.77 (1.82) | 6.6× vs `tta_post_ref_wbf` |
| 0000291_01201_d_0000874 | equal | `tta_infer` | 43.4 (47.1) |  |
|  |  | `tta_ref_wbf` | 54.5 (55.7) |  |
|  |  | `tta_fpp_wbf` | 44.4 (45.1) | 1.2× vs `tta_ref_wbf` |
| 0000291_01201_d_0000874:fusion_only | unchecked | `tta_post_ref_wbf` | 10.8 (11) |  |
|  |  | `tta_post_fpp_wbf` | 1.62 (1.69) | 6.7× vs `tta_post_ref_wbf` |
| 0000295_01400_d_0000028 | equal | `tta_infer` | 42.6 (45.2) |  |
|  |  | `tta_ref_wbf` | 54.2 (55.4) |  |
|  |  | `tta_fpp_wbf` | 44.1 (45) | 1.2× vs `tta_ref_wbf` |
| 0000295_01400_d_0000028:fusion_only | unchecked | `tta_post_ref_wbf` | 10.6 (11.3) |  |
|  |  | `tta_post_fpp_wbf` | 1.62 (1.73) | 6.6× vs `tta_post_ref_wbf` |

### fusion.hbb.kernel.synthetic (kernel)

Load average 1.8 → 2.1; GPU 0: idle processes of other programs (4, 4642 MiB).

The cores of soft-NMS and NMS against the reference kernels (numba cpu_soft_nms_float, nms_float_fast, supervision's IoU matrix plus decay) on synthetic 3-model lists and clustered boxes. The WBF and NMW kernels have no separable reference kernel. Synthetic sets are not evidence about real data. An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| ensemble_lists_500 | unchecked | `kernel_ref_eb_soft` | 11.8 (16.9) |  |
|  |  | `kernel_fpp_eb_soft` | 0.472 (0.492) | 24.9× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 0.631 (0.672) |  |
|  |  | `kernel_fpp_eb_nms` | 0.265 (0.282) | 2.4× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 16 (20.4) |  |
|  |  | `kernel_fpp_sv_soft` | 0.511 (0.583) | 31.4× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 0.331 (0.454) |  |
|  |  | `kernel_fpp_nmw` | 0.322 (0.342) |  |
|  |  | `kernel_fpp_wbf_sv` | 0.334 (0.375) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_1000 | unchecked | `kernel_ref_eb_soft` | 24.6 (25.7) |  |
|  |  | `kernel_fpp_eb_soft` | 1 (1.09) | 24.5× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 1.68 (1.78) |  |
|  |  | `kernel_fpp_eb_nms` | 0.629 (0.695) | 2.7× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 58.6 (60.1) |  |
|  |  | `kernel_fpp_sv_soft` | 1.23 (1.29) | 47.6× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 0.54 (0.561) |  |
|  |  | `kernel_fpp_nmw` | 0.497 (0.776) |  |
|  |  | `kernel_fpp_wbf_sv` | 0.538 (0.556) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_2000 | unchecked | `kernel_ref_eb_soft` | 55 (58.3) |  |
|  |  | `kernel_fpp_eb_soft` | 2.28 (2.47) | 24.2× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 5.21 (5.47) |  |
|  |  | `kernel_fpp_eb_nms` | 1.45 (1.55) | 3.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 244 (261) |  |
|  |  | `kernel_fpp_sv_soft` | 3.08 (3.3) | 79.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 1.01 (1.17) |  |
|  |  | `kernel_fpp_nmw` | 0.916 (1.12) |  |
|  |  | `kernel_fpp_wbf_sv` | 0.991 (1.2) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_5000 | unchecked | `kernel_ref_eb_soft` | 174 (176) |  |
|  |  | `kernel_fpp_eb_soft` | 9.68 (10.3) | 18.0× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 25.3 (26.5) |  |
|  |  | `kernel_fpp_eb_nms` | 6.2 (6.78) | 4.1× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.08e+04 (2.2e+04) |  |
|  |  | `kernel_fpp_sv_soft` | 16.1 (16.7) | 668.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 3.08 (3.21) |  |
|  |  | `kernel_fpp_nmw` | 2.47 (2.7) |  |
|  |  | `kernel_fpp_wbf_sv` | 2.77 (2.95) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_20000 | unchecked | `kernel_ref_eb_soft` | 1.52e+03 (1.53e+03) |  |
|  |  | `kernel_fpp_eb_soft` | 163 (201) | 9.3× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 314 (325) |  |
|  |  | `kernel_fpp_eb_nms` | 113 (114) | 2.8× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 2.18e+05 (2.24e+05) |  |
|  |  | `kernel_fpp_sv_soft` | 285 (287) | 762.9× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 19.6 (19.6) |  |
|  |  | `kernel_fpp_nmw` | 17.7 (18) |  |
|  |  | `kernel_fpp_wbf_sv` | 17.9 (18.5) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_500 | unchecked | `kernel_ref_eb_soft` | 13.4 (14) |  |
|  |  | `kernel_fpp_eb_soft` | 0.489 (0.519) | 27.4× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 0.675 (0.797) |  |
|  |  | `kernel_fpp_eb_nms` | 0.313 (0.364) | 2.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 17.9 (21.3) |  |
|  |  | `kernel_fpp_sv_soft` | 0.558 (0.626) | 32.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 0.31 (0.411) |  |
|  |  | `kernel_fpp_nmw` | 0.296 (0.369) |  |
|  |  | `kernel_fpp_wbf_sv` | 0.316 (0.339) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_1000 | unchecked | `kernel_ref_eb_soft` | 24.2 (25.7) |  |
|  |  | `kernel_fpp_eb_soft` | 0.929 (0.993) | 26.1× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 1.66 (1.73) |  |
|  |  | `kernel_fpp_eb_nms` | 0.556 (0.647) | 3.0× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 46.1 (47.7) |  |
|  |  | `kernel_fpp_sv_soft` | 1.17 (1.2) | 39.3× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 0.489 (0.528) |  |
|  |  | `kernel_fpp_nmw` | 0.468 (0.485) |  |
|  |  | `kernel_fpp_wbf_sv` | 0.515 (0.531) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_2000 | unchecked | `kernel_ref_eb_soft` | 53.1 (55.3) |  |
|  |  | `kernel_fpp_eb_soft` | 2.36 (2.61) | 22.5× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 5.16 (5.36) |  |
|  |  | `kernel_fpp_eb_nms` | 1.65 (1.81) | 3.1× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 192 (197) |  |
|  |  | `kernel_fpp_sv_soft` | 3.3 (3.52) | 58.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 0.918 (1.07) |  |
|  |  | `kernel_fpp_nmw` | 0.822 (0.879) |  |
|  |  | `kernel_fpp_wbf_sv` | 0.925 (1.01) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_5000 | unchecked | `kernel_ref_eb_soft` | 172 (179) |  |
|  |  | `kernel_fpp_eb_soft` | 9.57 (10.1) | 18.0× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 25.3 (25.9) |  |
|  |  | `kernel_fpp_eb_nms` | 6.11 (6.69) | 4.1× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.23e+03 (1.27e+03) |  |
|  |  | `kernel_fpp_sv_soft` | 15.7 (19.5) | 78.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 2.74 (2.8) |  |
|  |  | `kernel_fpp_nmw` | 2.51 (2.68) |  |
|  |  | `kernel_fpp_wbf_sv` | 2.8 (2.95) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_20000 | unchecked | `kernel_ref_eb_soft` | 1.43e+03 (1.44e+03) |  |
|  |  | `kernel_fpp_eb_soft` | 154 (159) | 9.3× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 326 (337) |  |
|  |  | `kernel_fpp_eb_nms` | 102 (103) | 3.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 2.24e+05 (2.32e+05) |  |
|  |  | `kernel_fpp_sv_soft` | 294 (305) | 762.3× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` | 19.6 (21.2) |  |
|  |  | `kernel_fpp_nmw` | 18.5 (22.9) |  |
|  |  | `kernel_fpp_wbf_sv` | 17.9 (18.4) |  |
| | | extra | `{"skipped": {}}` | |

### fusion.hbb.postprocess.ensemble_boxes (postprocess)

Load average 2.1 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.ensemble_boxes (the drop-in, bit for bit) against ensemble-boxes 1.0.11 on synthetic 3-model lists and clustered boxes split across 3 models. NMW gains most because the reference is quadratic. NMS is included for completeness (powerboxes is the NMS baseline in the merge suite).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| wbf/ensemble_lists_500 | equal | `post_ref` | 7.01 (7.32) |  |
|  |  | `post_fpp` | 1.48 (1.63) | 4.7× vs `post_ref` |
| nmw/ensemble_lists_500 | equal | `post_ref` | 15.6 (16.2) |  |
|  |  | `post_fpp` | 1.37 (1.47) | 11.4× vs `post_ref` |
| soft_nms/ensemble_lists_500 | equal | `post_ref` | 12 (12.8) |  |
|  |  | `post_fpp` | 0.875 (0.937) | 13.7× vs `post_ref` |
| nms/ensemble_lists_500 | equal | `post_ref` | 1.18 (1.36) |  |
|  |  | `post_fpp` | 0.787 (0.891) | 1.5× vs `post_ref` |
| wbf_experimental/ensemble_lists_500 | equal | `post_ref` | 7.21 (7.26) |  |
|  |  | `post_fpp` | 4.54 (4.72) | 1.6× vs `post_ref` |
| wbf/ensemble_lists_1000 | equal | `post_ref` | 14.2 (14.8) |  |
|  |  | `post_fpp` | 1.85 (1.99) | 7.7× vs `post_ref` |
| nmw/ensemble_lists_1000 | equal | `post_ref` | 53.4 (56.3) |  |
|  |  | `post_fpp` | 1.77 (1.88) | 30.2× vs `post_ref` |
| soft_nms/ensemble_lists_1000 | equal | `post_ref` | 25.4 (26) |  |
|  |  | `post_fpp` | 1.5 (1.61) | 16.9× vs `post_ref` |
| nms/ensemble_lists_1000 | equal | `post_ref` | 2.32 (2.38) |  |
|  |  | `post_fpp` | 1.17 (1.19) | 2.0× vs `post_ref` |
| wbf_experimental/ensemble_lists_1000 | equal | `post_ref` | 17.4 (18.5) |  |
|  |  | `post_fpp` | 7.94 (8.27) | 2.2× vs `post_ref` |
| wbf/ensemble_lists_2000 | equal | `post_ref` | 29 (29.6) |  |
|  |  | `post_fpp` | 2.61 (2.75) | 11.1× vs `post_ref` |
| nmw/ensemble_lists_2000 | equal | `post_ref` | 195 (211) |  |
|  |  | `post_fpp` | 2.65 (2.79) | 73.6× vs `post_ref` |
| soft_nms/ensemble_lists_2000 | equal | `post_ref` | 54.7 (57.8) |  |
|  |  | `post_fpp` | 2.86 (3.11) | 19.2× vs `post_ref` |
| nms/ensemble_lists_2000 | equal | `post_ref` | 5.97 (6.09) |  |
|  |  | `post_fpp` | 2.17 (2.24) | 2.7× vs `post_ref` |
| wbf_experimental/ensemble_lists_2000 | equal | `post_ref` | 51 (52.7) |  |
|  |  | `post_fpp` | 15.2 (15.6) | 3.4× vs `post_ref` |
| wbf/ensemble_lists_5000 | equal | `post_ref` | 79.4 (81.4) |  |
|  |  | `post_fpp` | 5 (5.15) | 15.9× vs `post_ref` |
| nmw/ensemble_lists_5000 | equal | `post_ref` | 1.17e+03 (1.21e+03) |  |
|  |  | `post_fpp` | 5.06 (5.45) | 230.5× vs `post_ref` |
| soft_nms/ensemble_lists_5000 | equal | `post_ref` | 176 (182) |  |
|  |  | `post_fpp` | 10.5 (11.1) | 16.8× vs `post_ref` |
| nms/ensemble_lists_5000 | equal | `post_ref` | 27.2 (28.9) |  |
|  |  | `post_fpp` | 7.22 (7.53) | 3.8× vs `post_ref` |
| wbf_experimental/ensemble_lists_5000 | equal | `post_ref` | 385 (405) |  |
|  |  | `post_fpp` | 36.7 (39.8) | 10.5× vs `post_ref` |
| wbf/ensemble_lists_20000 | equal | `post_ref` | 447 (451) |  |
|  |  | `post_fpp` | 23.6 (30.5) | 18.9× vs `post_ref` |
| nmw/ensemble_lists_20000 | equal | `post_ref` | 1.72e+04 (1.73e+04) |  |
|  |  | `post_fpp` | 23.1 (23.4) | 745.2× vs `post_ref` |
| soft_nms/ensemble_lists_20000 | equal | `post_ref` | 1.45e+03 (1.45e+03) |  |
|  |  | `post_fpp` | 172 (175) | 8.4× vs `post_ref` |
| nms/ensemble_lists_20000 | equal | `post_ref` | 318 (321) |  |
|  |  | `post_fpp` | 103 (107) | 3.1× vs `post_ref` |
| wbf/clustered_500 | equal | `post_ref` | 7.34 (7.78) |  |
|  |  | `post_fpp` | 1.39 (1.42) | 5.3× vs `post_ref` |
| nmw/clustered_500 | equal | `post_ref` | 16.2 (18.5) |  |
|  |  | `post_fpp` | 1.34 (1.41) | 12.1× vs `post_ref` |
| soft_nms/clustered_500 | equal | `post_ref` | 12.1 (12.6) |  |
|  |  | `post_fpp` | 0.89 (0.955) | 13.6× vs `post_ref` |
| nms/clustered_500 | equal | `post_ref` | 1.21 (1.28) |  |
|  |  | `post_fpp` | 0.85 (0.934) | 1.4× vs `post_ref` |
| wbf_experimental/clustered_500 | equal | `post_ref` | 7.31 (7.6) |  |
|  |  | `post_fpp` | 4.55 (4.78) | 1.6× vs `post_ref` |
| wbf/clustered_1000 | equal | `post_ref` | 14.4 (15) |  |
|  |  | `post_fpp` | 1.77 (1.86) | 8.1× vs `post_ref` |
| nmw/clustered_1000 | equal | `post_ref` | 52 (52.6) |  |
|  |  | `post_fpp` | 1.75 (1.87) | 29.7× vs `post_ref` |
| soft_nms/clustered_1000 | equal | `post_ref` | 24.9 (25.8) |  |
|  |  | `post_fpp` | 1.46 (1.61) | 17.0× vs `post_ref` |
| nms/clustered_1000 | equal | `post_ref` | 2.35 (4.34) |  |
|  |  | `post_fpp` | 1.19 (1.26) | 2.0× vs `post_ref` |
| wbf_experimental/clustered_1000 | equal | `post_ref` | 17.3 (19.6) |  |
|  |  | `post_fpp` | 7.85 (8.03) | 2.2× vs `post_ref` |
| wbf/clustered_2000 | equal | `post_ref` | 29.2 (30.4) |  |
|  |  | `post_fpp` | 2.57 (2.69) | 11.4× vs `post_ref` |
| nmw/clustered_2000 | equal | `post_ref` | 195 (203) |  |
|  |  | `post_fpp` | 2.51 (2.67) | 77.6× vs `post_ref` |
| soft_nms/clustered_2000 | equal | `post_ref` | 56.5 (58.4) |  |
|  |  | `post_fpp` | 3.02 (3.14) | 18.7× vs `post_ref` |
| nms/clustered_2000 | equal | `post_ref` | 6.22 (6.6) |  |
|  |  | `post_fpp` | 2.38 (2.74) | 2.6× vs `post_ref` |
| wbf_experimental/clustered_2000 | equal | `post_ref` | 51.2 (57.8) |  |
|  |  | `post_fpp` | 15.7 (16.8) | 3.3× vs `post_ref` |
| wbf/clustered_5000 | equal | `post_ref` | 81 (82.2) |  |
|  |  | `post_fpp` | 4.93 (5.77) | 16.4× vs `post_ref` |
| nmw/clustered_5000 | equal | `post_ref` | 1.14e+03 (1.16e+03) |  |
|  |  | `post_fpp` | 4.94 (5.4) | 230.9× vs `post_ref` |
| soft_nms/clustered_5000 | equal | `post_ref` | 180 (183) |  |
|  |  | `post_fpp` | 10.3 (10.8) | 17.4× vs `post_ref` |
| nms/clustered_5000 | equal | `post_ref` | 27.3 (29.3) |  |
|  |  | `post_fpp` | 7.2 (7.6) | 3.8× vs `post_ref` |
| wbf_experimental/clustered_5000 | equal | `post_ref` | 382 (384) |  |
|  |  | `post_fpp` | 37.2 (39.2) | 10.3× vs `post_ref` |
| wbf/clustered_20000 | equal | `post_ref` | 447 (456) |  |
|  |  | `post_fpp` | 22.8 (23.6) | 19.6× vs `post_ref` |
| nmw/clustered_20000 | equal | `post_ref` | 1.73e+04 (1.74e+04) |  |
|  |  | `post_fpp` | 21.9 (22.6) | 789.0× vs `post_ref` |
| soft_nms/clustered_20000 | equal | `post_ref` | 1.44e+03 (1.47e+03) |  |
|  |  | `post_fpp` | 160 (168) | 9.0× vs `post_ref` |
| nms/clustered_20000 | equal | `post_ref` | 329 (340) |  |
|  |  | `post_fpp` | 93.2 (98.4) | 3.5× vs `post_ref` |

### fusion.hbb.postprocess.supervision (postprocess)

Load average 1.6 → 2.5; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.supervision's soft-NMS and weighted-box-fusion array functions and with_soft_nms against supervision 0.33, bit for bit. supervision's soft-NMS builds an N x N matrix: several minutes at 20,000 boxes, so the reference is skipped where it would need more memory than is free or take more than 60 s. An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| sv_soft_array/ensemble_lists_500 | equal | `post_ref` | 16.2 (18.3) |  |
|  |  | `post_fpp` | 0.926 (1.03) | 17.6× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_500 | equal | `post_ref` | 16.7 (17.3) |  |
|  |  | `post_fpp` | 0.984 (1.16) | 17.0× vs `post_ref` |
| sv_wbf_array/ensemble_lists_500 | equal | `post_ref` | 11.7 (12.3) |  |
|  |  | `post_fpp` | 0.892 (1.18) | 13.1× vs `post_ref` |
| sv_soft_array/ensemble_lists_1000 | equal | `post_ref` | 48.7 (50.5) |  |
|  |  | `post_fpp` | 1.81 (2.01) | 26.9× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_1000 | equal | `post_ref` | 49.3 (50.2) |  |
|  |  | `post_fpp` | 1.91 (1.96) | 25.8× vs `post_ref` |
| sv_wbf_array/ensemble_lists_1000 | equal | `post_ref` | 27.8 (31.9) |  |
|  |  | `post_fpp` | 1.2 (1.23) | 23.2× vs `post_ref` |
| sv_soft_array/ensemble_lists_2000 | equal | `post_ref` | 196 (200) |  |
|  |  | `post_fpp` | 4.01 (4.37) | 48.8× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_2000 | equal | `post_ref` | 200 (203) |  |
|  |  | `post_fpp` | 3.91 (5.56) | 51.1× vs `post_ref` |
| sv_wbf_array/ensemble_lists_2000 | equal | `post_ref` | 63.1 (64.6) |  |
|  |  | `post_fpp` | 1.76 (1.82) | 35.8× vs `post_ref` |
| sv_soft_array/ensemble_lists_5000 | equal | `post_ref` | 2.31e+03 (2.54e+03) |  |
|  |  | `post_fpp` | 17.7 (18.2) | 131.0× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_5000 | equal | `post_ref` | 2.37e+03 (2.48e+03) |  |
|  |  | `post_fpp` | 17.5 (18.2) | 135.7× vs `post_ref` |
| sv_wbf_array/ensemble_lists_5000 | equal | `post_ref` | 188 (193) |  |
|  |  | `post_fpp` | 3.79 (3.93) | 49.6× vs `post_ref` |
| sv_soft_array/ensemble_lists_20000 | skipped:reference took 266 s (> 60 s) | | | |
| sv_with_soft_nms/ensemble_lists_20000 | skipped:reference took 232 s (> 60 s) | | | |
| sv_wbf_array/ensemble_lists_20000 | equal | `post_ref` | 1.15e+03 (1.16e+03) |  |
|  |  | `post_fpp` | 20.1 (21.1) | 57.4× vs `post_ref` |
| sv_soft_array/clustered_500 | equal | `post_ref` | 16 (18) |  |
|  |  | `post_fpp` | 0.965 (2.81) | 16.5× vs `post_ref` |
| sv_with_soft_nms/clustered_500 | equal | `post_ref` | 16.3 (17.1) |  |
|  |  | `post_fpp` | 0.99 (1.05) | 16.4× vs `post_ref` |
| sv_wbf_array/clustered_500 | equal | `post_ref` | 11.9 (16.1) |  |
|  |  | `post_fpp` | 0.815 (0.887) | 14.7× vs `post_ref` |
| sv_soft_array/clustered_1000 | equal | `post_ref` | 46.8 (48.6) |  |
|  |  | `post_fpp` | 1.73 (1.79) | 27.2× vs `post_ref` |
| sv_with_soft_nms/clustered_1000 | equal | `post_ref` | 47.8 (50.4) |  |
|  |  | `post_fpp` | 1.81 (1.87) | 26.4× vs `post_ref` |
| sv_wbf_array/clustered_1000 | equal | `post_ref` | 27.7 (28.7) |  |
|  |  | `post_fpp` | 1.13 (1.24) | 24.6× vs `post_ref` |
| sv_soft_array/clustered_2000 | equal | `post_ref` | 196 (199) |  |
|  |  | `post_fpp` | 4.08 (4.35) | 48.0× vs `post_ref` |
| sv_with_soft_nms/clustered_2000 | equal | `post_ref` | 199 (205) |  |
|  |  | `post_fpp` | 4.17 (4.4) | 47.7× vs `post_ref` |
| sv_wbf_array/clustered_2000 | equal | `post_ref` | 63.1 (64.6) |  |
|  |  | `post_fpp` | 1.67 (1.76) | 37.8× vs `post_ref` |
| sv_soft_array/clustered_5000 | equal | `post_ref` | 2.46e+03 (2.48e+03) |  |
|  |  | `post_fpp` | 17.2 (17.3) | 142.8× vs `post_ref` |
| sv_with_soft_nms/clustered_5000 | equal | `post_ref` | 2.45e+03 (2.54e+03) |  |
|  |  | `post_fpp` | 17.1 (17.4) | 143.1× vs `post_ref` |
| sv_wbf_array/clustered_5000 | equal | `post_ref` | 181 (189) |  |
|  |  | `post_fpp` | 3.83 (4.12) | 47.3× vs `post_ref` |
| sv_soft_array/clustered_20000 | skipped:reference took 99 s (> 60 s) | | | |
| sv_with_soft_nms/clustered_20000 | skipped:reference took 95 s (> 60 s) | | | |
| sv_wbf_array/clustered_20000 | equal | `post_ref` | 1.09e+03 (1.11e+03) |  |
|  |  | `post_fpp` | 19.5 (19.7) | 55.7× vs `post_ref` |

### fusion.nd.e2e.luna16 (end to end)

Load average 2.5 → 3.0; GPU 0: idle processes of other programs (4, 4642 MiB).

MONAI lung_nodule_ct_detection (3D RetinaNet) on LUNA16 fold-0 validation scans with flip test-time augmentation (the original and flips along x, y, z), fused with weighted_boxes_fusion_3d: NO MEASURABLE GAIN with the bundle's setting (112 to 292 boxes; the fusion is 5 to 21 ms of 8 to 34 s of inference). With a dense setting (score threshold 0.001, 1,200 boxes) the reference's fusion takes 358 to 442 ms, at most a few percent of the end-to-end time. The detector's fp16 scores tie.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| bundle_default: 28903732 | equal | `infer` | 3.38e+04 (3.41e+04) |  |
|  |  | `e2e_ref` | 3.4e+04 (3.4e+04) |  |
|  |  | `e2e_dropin` | 3.4e+04 (3.4e+04) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` | 3.38e+04 (3.39e+04) | 1.0× vs `e2e_ref` |
| bundle_default: 28903732:fusion_only | unchecked | `post_ref` | 22.6 (24) |  |
|  |  | `post_dropin` | 2.15 (2.31) | 10.5× vs `post_ref` |
|  |  | `post_native` | 1.45 (1.45) | 15.6× vs `post_ref` |
| bundle_default: 73289517 | equal | `infer` | 8.36e+03 (8.56e+03) |  |
|  |  | `e2e_ref` | 8.6e+03 (8.63e+03) |  |
|  |  | `e2e_dropin` | 8.41e+03 (8.42e+03) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` | 8.27e+03 (8.34e+03) | 1.0× vs `e2e_ref` |
| bundle_default: 73289517:fusion_only | unchecked | `post_ref` | 7.23 (9.84) |  |
|  |  | `post_dropin` | 1.78 (1.84) | 4.1× vs `post_ref` |
|  |  | `post_native` | 1.09 (1.1) | 6.6× vs `post_ref` |
| bundle_default: 48200410 | ambiguous:4 | `infer` | 8.96e+03 (9.14e+03) |  |
|  |  | `e2e_ref` | 8.92e+03 (9.08e+03) |  |
|  |  | `e2e_dropin` | 8.95e+03 (9.03e+03) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` | 9.04e+03 (9.05e+03) | 1.0× vs `e2e_ref` |
| bundle_default: 48200410:fusion_only | unchecked | `post_ref` | 5.03 (5.17) |  |
|  |  | `post_dropin` | 1.66 (1.71) | 3.0× vs `post_ref` |
|  |  | `post_native` | 0.995 (1.04) | 5.1× vs `post_ref` |
| dense_0.001: 28903732 | ambiguous:610 | `infer` | 3.47e+04 (3.53e+04) |  |
|  |  | `e2e_ref` | 3.51e+04 (3.55e+04) |  |
|  |  | `e2e_dropin` | 3.47e+04 (3.49e+04) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` | 3.48e+04 (3.51e+04) | 1.0× vs `e2e_ref` |
| dense_0.001: 28903732:fusion_only | unchecked | `post_ref` | 394 (397) |  |
|  |  | `post_dropin` | 4.83 (5.17) | 81.6× vs `post_ref` |
|  |  | `post_native` | 4.62 (6.21) | 85.4× vs `post_ref` |
| dense_0.001: 73289517 | equal | `infer` | 9.36e+03 (9.56e+03) |  |
|  |  | `e2e_ref` | 9.85e+03 (9.96e+03) |  |
|  |  | `e2e_dropin` | 9.29e+03 (9.3e+03) | 1.1× vs `e2e_ref` |
|  |  | `e2e_native` | 9.49e+03 (9.5e+03) | 1.0× vs `e2e_ref` |
| dense_0.001: 73289517:fusion_only | unchecked | `post_ref` | 461 (470) |  |
|  |  | `post_dropin` | 4.84 (4.99) | 95.3× vs `post_ref` |
|  |  | `post_native` | 4.36 (4.58) | 105.8× vs `post_ref` |
| dense_0.001: 48200410 | ambiguous:787 | `infer` | 9.93e+03 (1.03e+04) |  |
|  |  | `e2e_ref` | 1.04e+04 (1.05e+04) |  |
|  |  | `e2e_dropin` | 1e+04 (1.01e+04) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` | 9.96e+03 (9.97e+03) | 1.0× vs `e2e_ref` |
| dense_0.001: 48200410:fusion_only | unchecked | `post_ref` | 447 (456) |  |
|  |  | `post_dropin` | 4.76 (4.89) | 94.0× vs `post_ref` |
|  |  | `post_native` | 4.41 (4.76) | 101.5× vs `post_ref` |

### fusion.nd.e2e.thumos14 (end to end)

Load average 3.0 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

ActionFormer on THUMOS14 (I3D features), the pre-NMS candidates (about 12,000 per video) fused with weighted_boxes_fusion_1d instead of its NMS; the end-to-end gain is large because inference takes tens of milliseconds while the reference fusion takes hundreds. post_actionformer_soft_nms is a different algorithm, for scale only.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| video_test_0000007 | equal | `infer` | 46.2 (46.5) |  |
|  |  | `e2e_ref` | 549 (570) |  |
|  |  | `e2e_dropin` | 54.8 (55.3) | 10.0× vs `e2e_ref` |
|  |  | `e2e_native` | 55.6 (56.2) | 9.9× vs `e2e_ref` |
| video_test_0000007:fusion_only | unchecked | `post_ref` | 509 (518) |  |
|  |  | `post_dropin` | 8.79 (8.99) | 57.9× vs `post_ref` |
|  |  | `post_native` | 9.55 (11.5) | 53.4× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 108 (123) |  |
| video_test_0000188 | equal | `infer` | 48.5 (48.8) |  |
|  |  | `e2e_ref` | 561 (572) |  |
|  |  | `e2e_dropin` | 57.7 (58.1) | 9.7× vs `e2e_ref` |
|  |  | `e2e_native` | 58.8 (61.9) | 9.5× vs `e2e_ref` |
| video_test_0000188:fusion_only | unchecked | `post_ref` | 510 (532) |  |
|  |  | `post_dropin` | 9.57 (9.73) | 53.3× vs `post_ref` |
|  |  | `post_native` | 10.3 (10.5) | 49.6× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 115 (134) |  |
| video_test_0000355 | equal | `infer` | 57.2 (57.6) |  |
|  |  | `e2e_ref` | 542 (556) |  |
|  |  | `e2e_dropin` | 66.4 (66.6) | 8.2× vs `e2e_ref` |
|  |  | `e2e_native` | 67.5 (67.6) | 8.0× vs `e2e_ref` |
| video_test_0000355:fusion_only | unchecked | `post_ref` | 480 (485) |  |
|  |  | `post_dropin` | 9.59 (9.68) | 50.0× vs `post_ref` |
|  |  | `post_native` | 10.3 (12.3) | 46.5× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 65.2 (116) |  |
| video_test_0000379 | equal | `infer` | 66.9 (67.4) |  |
|  |  | `e2e_ref` | 591 (607) |  |
|  |  | `e2e_dropin` | 75.7 (76.1) | 7.8× vs `e2e_ref` |
|  |  | `e2e_native` | 76.3 (78) | 7.7× vs `e2e_ref` |
| video_test_0000379:fusion_only | unchecked | `post_ref` | 527 (531) |  |
|  |  | `post_dropin` | 8.96 (9.48) | 58.8× vs `post_ref` |
|  |  | `post_native` | 9.89 (10.1) | 53.3× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 112 (129) |  |
| video_test_0000464 | equal | `infer` | 60 (60.1) |  |
|  |  | `e2e_ref` | 587 (591) |  |
|  |  | `e2e_dropin` | 68.7 (72.2) | 8.5× vs `e2e_ref` |
|  |  | `e2e_native` | 69.5 (70.6) | 8.5× vs `e2e_ref` |
| video_test_0000464:fusion_only | unchecked | `post_ref` | 526 (531) |  |
|  |  | `post_dropin` | 8.85 (9.1) | 59.4× vs `post_ref` |
|  |  | `post_native` | 9.51 (9.54) | 55.3× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 86.5 (122) |  |
| video_test_0000601 | equal | `infer` | 46.5 (46.7) |  |
|  |  | `e2e_ref` | 557 (574) |  |
|  |  | `e2e_dropin` | 55.3 (55.6) | 10.1× vs `e2e_ref` |
|  |  | `e2e_native` | 56.4 (56.9) | 9.9× vs `e2e_ref` |
| video_test_0000601:fusion_only | unchecked | `post_ref` | 509 (515) |  |
|  |  | `post_dropin` | 8.83 (9.63) | 57.6× vs `post_ref` |
|  |  | `post_native` | 9.73 (10.3) | 52.3× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 59.4 (61.5) |  |

### fusion.nd.kernel.wbf (kernel)

Load average 1.8 → 2.0; GPU 0: idle processes of other programs (4, 4642 MiB).

The clustering of the largest label: the reference's find_matching_box / find_matching_line_segment_quickly loop with get_weighted_box, on the reference's own prefiltered rows, against one C++ call. Cluster counts must agree.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 3d/999 | equal | `kernel_ref` | 22.7 (24.5) |  |
|  |  | `kernel_fpp` | 0.355 (0.375) | 63.9× vs `kernel_ref` |
| 3d/3000 | equal | `kernel_ref` | 174 (181) |  |
|  |  | `kernel_fpp` | 0.773 (0.805) | 224.4× vs `kernel_ref` |
| 3d/9999 | equal | `kernel_ref` | 1.87e+03 (1.88e+03) |  |
|  |  | `kernel_fpp` | 2.93 (3.47) | 636.6× vs `kernel_ref` |
| 1d/999 | equal | `kernel_ref` | 18.7 (19.3) |  |
|  |  | `kernel_fpp` | 0.295 (0.308) | 63.5× vs `kernel_ref` |
| 1d/3000 | equal | `kernel_ref` | 69.4 (71) |  |
|  |  | `kernel_fpp` | 0.589 (0.621) | 117.9× vs `kernel_ref` |
| 1d/9999 | equal | `kernel_ref` | 509 (521) |  |
|  |  | `kernel_fpp` | 1.6 (1.94) | 317.7× vs `kernel_ref` |

### fusion.nd.postprocess.wbf (postprocess)

Load average 2.0 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

weighted_boxes_fusion_3d / _1d of the drop-in and the native fpp.weighted_boxes_fusion against ensemble-boxes 1.0.11 on synthetic 3-model lists. The native call uses FastPiPo's tie rule and can fuse tied boxes differently.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 3d/999 | equal | `post_ref` | 64 (68.4) |  |
|  |  | `post_fpp` | 2.99 (3.17) | 21.4× vs `post_ref` |
|  |  | `post_native` | 2.45 (2.6) | 26.1× vs `post_ref` |
| 3d/3000 | equal | `post_ref` | 504 (506) |  |
|  |  | `post_fpp` | 6.4 (6.87) | 78.7× vs `post_ref` |
|  |  | `post_native` | 6.47 (6.75) | 77.8× vs `post_ref` |
| 3d/9999 | equal | `post_ref` | 5.37e+03 (5.39e+03) |  |
|  |  | `post_fpp` | 20.4 (21.3) | 262.6× vs `post_ref` |
|  |  | `post_native` | 23.3 (23.7) | 229.8× vs `post_ref` |
| 1d/999 | equal | `post_ref` | 50.2 (51.7) |  |
|  |  | `post_fpp` | 1.61 (1.67) | 31.2× vs `post_ref` |
|  |  | `post_native` | 1.23 (1.35) | 40.7× vs `post_ref` |
| 1d/3000 | equal | `post_ref` | 213 (220) |  |
|  |  | `post_fpp` | 2.88 (3.06) | 73.9× vs `post_ref` |
|  |  | `post_native` | 2.46 (2.56) | 86.6× vs `post_ref` |
| 1d/9999 | equal | `post_ref` | 1.45e+03 (1.45e+03) |  |
|  |  | `post_fpp` | 6.89 (7.28) | 210.9× vs `post_ref` |
|  |  | `post_native` | 7.23 (7.36) | 200.9× vs `post_ref` |

### fusion.oriented.e2e.slicer (end to end)

Load average 1.9 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's oriented soft-NMS on the densest DOTA validation images; slicer_none is the slicer alone and fpp_tiles_soft is the array-native path (merge_tiles(method='soft_nms'), no Detections). The gain is smallest where the slicer's own inference takes 0.9 to 1.6 s.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0897 | equal | `slicer_none` | 324 (325) |  |
|  |  | `slicer_sv_soft` | 4.06e+03 (4.12e+03) |  |
|  |  | `slicer_fpp_soft` | 347 (354) | 11.7× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` | 306 (318) | 13.3× vs `slicer_sv_soft` |
| P1478 | equal | `slicer_none` | 145 (147) |  |
|  |  | `slicer_sv_soft` | 1.23e+03 (1.25e+03) |  |
|  |  | `slicer_fpp_soft` | 149 (153) | 8.3× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` | 139 (140) | 8.9× vs `slicer_sv_soft` |
| P0706 | equal | `slicer_none` | 63.1 (65.3) |  |
|  |  | `slicer_sv_soft` | 2.81e+03 (2.85e+03) |  |
|  |  | `slicer_fpp_soft` | 67.3 (69.1) | 41.8× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` | 63.1 (63.4) | 44.6× vs `slicer_sv_soft` |
| P1397 | equal | `slicer_none` | 796 (798) |  |
|  |  | `slicer_sv_soft` | 1.73e+03 (1.74e+03) |  |
|  |  | `slicer_fpp_soft` | 798 (807) | 2.2× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` | 740 (743) | 2.3× vs `slicer_sv_soft` |
| P0262 | equal | `slicer_none` | 161 (162) |  |
|  |  | `slicer_sv_soft` | 1.64e+03 (1.67e+03) |  |
|  |  | `slicer_fpp_soft` | 164 (174) | 10.0× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` | 152 (156) | 10.8× vs `slicer_sv_soft` |
| P1854 | equal | `slicer_none` | 1.49e+03 (1.51e+03) |  |
|  |  | `slicer_sv_soft` | 2.38e+03 (2.4e+03) |  |
|  |  | `slicer_fpp_soft` | 1.5e+03 (1.52e+03) | 1.6× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` | 1.39e+03 (1.41e+03) | 1.7× vs `slicer_sv_soft` |

### fusion.oriented.e2e.tta (end to end)

Load average 1.8 → 2.1; GPU 0: idle processes of other programs (4, 4642 MiB).

Three-pass test-time augmentation with yolo26n-obb on the densest DOTA-v1.0 validation images, fused as rotated boxes and as quadrangles with the drop-in against ensemble-boxes. The gain is large where the image has thousands of boxes and close to none where whole-image inference finds few (276 boxes on one large image). Inference is the floor; tta_post_* rows are the fusion alone.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0897 | equal | `tta_infer` | 153 (157) |  |
|  |  | `tta_ref_rotated` | 912 (931) |  |
|  |  | `tta_fpp_rotated` | 205 (218) | 4.4× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 2.27e+03 (2.31e+03) |  |
|  |  | `tta_fpp_quadrangle` | 209 (219) | 10.8× vs `tta_ref_quadrangle` |
| P0897:fusion_only | unchecked | `tta_post_ref_rotated` | 768 (769) |  |
|  |  | `tta_post_fpp_rotated` | 51.4 (52) | 14.9× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 2.12e+03 (2.12e+03) |  |
|  |  | `tta_post_fpp_quadrangle` | 55.4 (55.8) | 38.3× vs `tta_post_ref_quadrangle` |
| P1478 | equal | `tta_infer` | 167 (170) |  |
|  |  | `tta_ref_rotated` | 875 (889) |  |
|  |  | `tta_fpp_rotated` | 226 (227) | 3.9× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.97e+03 (2e+03) |  |
|  |  | `tta_fpp_quadrangle` | 236 (241) | 8.3× vs `tta_ref_quadrangle` |
| P1478:fusion_only | unchecked | `tta_post_ref_rotated` | 718 (722) |  |
|  |  | `tta_post_fpp_rotated` | 60.1 (63) | 11.9× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.82e+03 (1.82e+03) |  |
|  |  | `tta_post_fpp_quadrangle` | 68.4 (68.5) | 26.6× vs `tta_post_ref_quadrangle` |
| P0706 | equal | `tta_infer` | 122 (124) |  |
|  |  | `tta_ref_rotated` | 563 (571) |  |
|  |  | `tta_fpp_rotated` | 154 (156) | 3.6× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.34e+03 (1.36e+03) |  |
|  |  | `tta_fpp_quadrangle` | 159 (160) | 8.5× vs `tta_ref_quadrangle` |
| P0706:fusion_only | unchecked | `tta_post_ref_rotated` | 437 (439) |  |
|  |  | `tta_post_fpp_rotated` | 31.2 (31.5) | 14.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.22e+03 (1.22e+03) |  |
|  |  | `tta_post_fpp_quadrangle` | 35.6 (36.1) | 34.3× vs `tta_post_ref_quadrangle` |
| P1397 | equal | `tta_infer` | 313 (316) |  |
|  |  | `tta_ref_rotated` | 663 (670) |  |
|  |  | `tta_fpp_rotated` | 341 (343) | 1.9× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.08e+03 (1.09e+03) |  |
|  |  | `tta_fpp_quadrangle` | 343 (352) | 3.2× vs `tta_ref_quadrangle` |
| P1397:fusion_only | unchecked | `tta_post_ref_rotated` | 349 (350) |  |
|  |  | `tta_post_fpp_rotated` | 26.8 (27.6) | 13.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 764 (781) |  |
|  |  | `tta_post_fpp_quadrangle` | 30.6 (31.3) | 25.0× vs `tta_post_ref_quadrangle` |
| P0262 | equal | `tta_infer` | 106 (107) |  |
|  |  | `tta_ref_rotated` | 449 (454) |  |
|  |  | `tta_fpp_rotated` | 138 (141) | 3.3× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.01e+03 (1.02e+03) |  |
|  |  | `tta_fpp_quadrangle` | 145 (150) | 7.0× vs `tta_ref_quadrangle` |
| P0262:fusion_only | unchecked | `tta_post_ref_rotated` | 340 (343) |  |
|  |  | `tta_post_fpp_rotated` | 31.4 (31.6) | 10.8× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 912 (913) |  |
|  |  | `tta_post_fpp_quadrangle` | 39.8 (40.9) | 22.9× vs `tta_post_ref_quadrangle` |
| P1854 | equal | `tta_infer` | 695 (701) |  |
|  |  | `tta_ref_rotated` | 721 (737) |  |
|  |  | `tta_fpp_rotated` | 691 (702) | 1.0× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 769 (788) |  |
|  |  | `tta_fpp_quadrangle` | 689 (697) | 1.1× vs `tta_ref_quadrangle` |
| P1854:fusion_only | unchecked | `tta_post_ref_rotated` | 33.3 (33.9) |  |
|  |  | `tta_post_fpp_rotated` | 5.07 (5.23) | 6.6× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 81.6 (81.6) |  |
|  |  | `tta_post_fpp_quadrangle` | 6.12 (6.2) | 13.3× vs `tta_post_ref_quadrangle` |

### fusion.oriented.kernel.soft_nms (kernel)

Load average 2.1 → 1.4; GPU 0: idle processes of other programs (4, 4642 MiB).

The oriented soft-NMS core (pair search plus decay sum) against supervision's oriented IoU matrix plus decay.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 500 | equal | `kernel_ref` | 286 (287) |  |
|  |  | `kernel_fpp` | 0.581 (0.63) | 491.9× vs `kernel_ref` |
| 1000 | equal | `kernel_ref` | 701 (707) |  |
|  |  | `kernel_fpp` | 1.12 (1.16) | 627.1× vs `kernel_ref` |
| 3000 | equal | `kernel_ref` | 3.23e+03 (3.24e+03) |  |
|  |  | `kernel_fpp` | 3.83 (4.04) | 842.3× vs `kernel_ref` |

### fusion.oriented.postprocess.soft_nms (postprocess)

Load average 1.4 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.supervision.with_soft_nms on oriented detections against Detections.with_soft_nms at 500 to 3,000 boxes (supervision builds an N x N matrix and loops over pairs in Python).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 500 | equal | `post_ref` | 287 (290) |  |
|  |  | `post_fpp` | 1.17 (1.24) | 244.2× vs `post_ref` |
| 1000 | equal | `post_ref` | 701 (705) |  |
|  |  | `post_fpp` | 1.97 (2.01) | 355.4× vs `post_ref` |
| 3000 | equal | `post_ref` | 3.21e+03 (3.22e+03) |  |
|  |  | `post_fpp` | 5.85 (6.14) | 548.1× vs `post_ref` |

### fusion.oriented.postprocess.wbf (postprocess)

Load average 1.9 → 2.5; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated / _quadrangle against ensemble-boxes 1.0.11 on synthetic 3-model lists, bit for bit, at 1,000 to 10,000 boxes. `breakdown` splits the FastPiPo time into the NumPy calls that must stay in NumPy for exactness and the rest.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rotated/999 | equal | `post_ref` | 143 (151) |  |
|  |  | `post_fpp` | 15.3 (15.9) | 9.3× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 7.127378135919571, "numpy_batch_ms": 0.41048601269721985, "numpy_join_ms": 8.516017347574234, "total_ms": 16.053881496191025}}` | |
| rotated/3000 | equal | `post_ref` | 753 (766) |  |
|  |  | `post_fpp` | 44.6 (54.7) | 16.9× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 21.337516605854034, "numpy_batch_ms": 1.081373542547226, "numpy_join_ms": 25.10097250342369, "total_ms": 47.51986265182495}}` | |
| rotated/9999 | equal | `post_ref` | 6.11e+03 (6.15e+03) |  |
|  |  | `post_fpp` | 168 (171) | 36.3× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 89.92411568760872, "numpy_batch_ms": 3.5156644880771637, "numpy_join_ms": 86.67969331145287, "total_ms": 180.11947348713875}}` | |
| quadrangle/999 | equal | `post_ref` | 380 (387) |  |
|  |  | `post_fpp` | 18.8 (20.3) | 20.2× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 6.881464272737503, "numpy_batch_ms": 1.8967874348163605, "numpy_join_ms": 10.425329208374023, "total_ms": 19.203580915927887}}` | |
| quadrangle/3000 | equal | `post_ref` | 1.7e+03 (1.72e+03) |  |
|  |  | `post_fpp` | 54 (55.1) | 31.4× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 19.98920366168022, "numpy_batch_ms": 4.676006734371185, "numpy_join_ms": 30.849482864141464, "total_ms": 55.51469326019287}}` | |
| quadrangle/9999 | equal | `post_ref` | 1.23e+04 (1.24e+04) |  |
|  |  | `post_fpp` | 195 (196) | 63.2× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 81.09565079212189, "numpy_batch_ms": 14.155671000480652, "numpy_join_ms": 101.72002762556076, "total_ms": 196.9713494181633}}` | |

### keypoints.seam.synthetic (postprocess)

Load average 2.5 → 2.5; GPU 0: idle processes of other programs (4, 4642 MiB).

Counts, not times: rows kept, people kept twice or more, people lost, for a box NMS and for OKS NMS at several thresholds, on synthetic skeletons cut by a tile seam.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | unchecked | | | |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | unchecked | | | |

### masks.e2e.inference_slicer (end to end)

Load average 2.5 → 3.1; GPU 0: idle processes of other programs (4, 4642 MiB).

sv.InferenceSlicer(overlap_filter=NONE) + fastpipo.supervision.with_nmm against the slicer's own NON_MAX_MERGE filter, YOLOv8m-seg (COCO weights) at imgsz 320, conf 0.1, retina_masks, tiles 320 px with 64 px overlap, on the bus.jpg image shipped with Ultralytics. With dense masks the whole call is several times faster because supervision's dense overlap dominates its own filter; with compact_masks=True the end-to-end time is EQUAL (no gain). A COCO model on a street scene gives only about 100 boxes before merging, so this undercounts the post-processing cost; none with masks trained for a dense domain was available.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 4.82e+03 (4.92e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` | 3.87e+03 (4.06e+03) | 1.2× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 828 (845) |  |
|  |  | `postprocess_fastpipo_with_nmm` | 199 (199) | 4.2× vs `postprocess_supervision_with_nmm` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 3.25e+03 (3.32e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` | 3.15e+03 (3.36e+03) | 1.0× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 44.8 (45.2) |  |
|  |  | `postprocess_fastpipo_with_nmm` | 16.5 (16.8) | 2.7× vs `postprocess_supervision_with_nmm` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136 | equal | `supervision_slicer_own_filter` | 6.61e+03 (6.8e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` | 6.74e+03 (6.82e+03) | 1.0× vs `supervision_slicer_own_filter` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136:merge_only | unchecked | `postprocess_supervision_with_nmm` | 54.1 (57) |  |
|  |  | `postprocess_fastpipo_with_nmm` | 25.6 (27.4) | 2.1× vs `postprocess_supervision_with_nmm` |

### masks.postprocess.sahi_dropin (postprocess)

Load average 3.1 → 2.8; GPU 0: idle processes of other programs (4, 4642 MiB).

FastGreedyNMMPostprocess against SAHI's GreedyNMMPostprocess on predictions with masks (640x640, IoS 0.3): little gain, because SAHI's polygon merge dominates. FastPiPo is not faster here, and this is stated.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 640x640 39 predictions | equal | `fastpipo_FastGreedyNMMPostprocess` | 16.7 (17.6) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `sahi_GreedyNMMPostprocess` | 17.2 (17.7) |  |
| 640x640 119 predictions | equal | `fastpipo_FastGreedyNMMPostprocess` | 49.1 (50.1) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `sahi_GreedyNMMPostprocess` | 51 (51.7) |  |

### masks.window.synthetic (kernel)

Load average 2.8 → 2.3; GPU 0: idle processes of other programs (4, 4642 MiB).

resize_masks(output='crop') decodes one window per mask against the dense decode followed by CropMasks.from_dense (the v0.8 crop path) on small masks (1.6% of the pixels set). The ratio shrinks as the masks grow, because the dense decode touches the whole image either way. An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 100 maps 160x160 -> 1080x1920 bilinear | unchecked | `crop_window` | 14.4 (15.6) | 32.3× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 465 (479) |  |
|  |  | `dense_only` | 440 (446) |  |
| 100 maps 160x160 -> 1080x1920 nearest | unchecked | `crop_window` | 12.6 (13.3) | 37.2× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 467 (484) |  |
|  |  | `dense_only` | 443 (464) |  |
| 20 maps 160x160 -> 2160x3840 bilinear | unchecked | `crop_window` | 9.13 (9.9) | 39.0× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 356 (365) |  |
|  |  | `dense_only` | 332 (342) |  |
| 20 maps 160x160 -> 2160x3840 nearest | unchecked | `crop_window` | 7.85 (8.11) | 43.9× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 344 (350) |  |
|  |  | `dense_only` | 325 (332) |  |
| 300 maps 80x80 -> 1080x1920 bilinear | unchecked | `crop_window` | 34.2 (36.9) | 39.9× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 1.37e+03 (1.39e+03) |  |
|  |  | `dense_only` | 1.29e+03 (1.3e+03) |  |
| 300 maps 80x80 -> 1080x1920 nearest | unchecked | `crop_window` | 28 (31.9) | 48.8× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 1.37e+03 (1.39e+03) |  |
|  |  | `dense_only` | 1.29e+03 (1.31e+03) |  |

### merge.greedy_nmm_kernel.real (kernel)

Load average 2.3 → 1.5; GPU 0: idle processes of other programs (4, 4642 MiB).

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_kernel` | 1.42 (1.5) |  |
|  |  | `fpp_array` | 0.584 (0.619) | 2.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_kernel` | 2.74 (2.93) |  |
|  |  | `fpp_array` | 0.875 (0.941) | 3.1× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_kernel` | 0.691 (0.75) |  |
|  |  | `fpp_array` | 0.427 (0.47) | 1.6× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_kernel` | 9.09 (9.49) |  |
|  |  | `fpp_array` | 1.59 (1.66) | 5.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_kernel` | 58 (59.4) |  |
|  |  | `fpp_array` | 3.25 (3.92) | 17.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_kernel.synthetic (kernel)

Load average 1.5 → 2.2; GPU 0: idle processes of other programs (4, 4642 MiB).

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_kernel` | 1.03 (1.13) |  |
|  |  | `fpp_array` | 0.537 (0.584) | 1.9× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_1000 | equal | `sahi_numba_kernel` | 1.98 (2.09) |  |
|  |  | `fpp_array` | 0.711 (0.754) | 2.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_2000 | equal | `sahi_numba_kernel` | 4.2 (4.37) |  |
|  |  | `fpp_array` | 1.05 (1.14) | 4.0× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_5000 | equal | `sahi_numba_kernel` | 15.4 (17.6) |  |
|  |  | `fpp_array` | 1.96 (2.06) | 7.9× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_20000 | equal | `sahi_numba_kernel` | 143 (147) |  |
|  |  | `fpp_array` | 7.15 (7.56) | 20.1× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_500 | equal | `sahi_numba_kernel` | 1.09 (1.17) |  |
|  |  | `fpp_array` | 0.552 (0.612) | 2.0× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_1000 | equal | `sahi_numba_kernel` | 2.23 (2.38) |  |
|  |  | `fpp_array` | 0.719 (0.785) | 3.1× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_2000 | equal | `sahi_numba_kernel` | 5.12 (5.34) |  |
|  |  | `fpp_array` | 1.1 (1.2) | 4.6× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_5000 | equal | `sahi_numba_kernel` | 20.6 (21.2) |  |
|  |  | `fpp_array` | 2.11 (2.33) | 9.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_20000 | equal | `sahi_numba_kernel` | 160 (164) |  |
|  |  | `fpp_array` | 7.95 (8.47) | 20.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_500 | equal | `sahi_numba_kernel` | 0.978 (1.05) |  |
|  |  | `fpp_array` | 0.54 (0.569) | 1.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_1000 | equal | `sahi_numba_kernel` | 1.88 (1.98) |  |
|  |  | `fpp_array` | 0.764 (0.813) | 2.5× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_2000 | equal | `sahi_numba_kernel` | 3.85 (3.99) |  |
|  |  | `fpp_array` | 1.14 (1.21) | 3.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_5000 | equal | `sahi_numba_kernel` | 11.3 (11.7) |  |
|  |  | `fpp_array` | 2.24 (2.33) | 5.1× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_20000 | equal | `sahi_numba_kernel` | 103 (108) |  |
|  |  | `fpp_array` | 8.35 (8.95) | 12.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_500 | equal | `sahi_numba_kernel` | 0.977 (1.07) |  |
|  |  | `fpp_array` | 0.591 (0.632) | 1.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_1000 | equal | `sahi_numba_kernel` | 1.79 (1.89) |  |
|  |  | `fpp_array` | 0.883 (0.943) | 2.0× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_2000 | equal | `sahi_numba_kernel` | 3.46 (3.64) |  |
|  |  | `fpp_array` | 1.28 (1.36) | 2.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_5000 | equal | `sahi_numba_kernel` | 10.3 (11.1) |  |
|  |  | `fpp_array` | 2.45 (2.62) | 4.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_20000 | equal | `sahi_numba_kernel` | 89.6 (91.3) |  |
|  |  | `fpp_array` | 9.26 (10.2) | 9.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_postprocess.real (postprocess)

Load average 2.2 → 2.0; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_full` | 12.6 (13.5) |  |
|  |  | `sahi_numpy_full` | 16.2 (16.9) |  |
|  |  | `fpp_adapter` | 2.18 (2.35) | 5.8× vs `sahi_numba_full`; 7.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.599 (0.66) | 21.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 19.4 (20.4) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_full` | 29.9 (31.9) |  |
|  |  | `sahi_numpy_full` | 40.3 (43.9) |  |
|  |  | `fpp_adapter` | 3.66 (3.81) | 8.2× vs `sahi_numba_full`; 11.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.884 (0.966) | 33.8× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 38.5 (40.6) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_full` | 4.42 (5.11) |  |
|  |  | `sahi_numpy_full` | 5.7 (6.08) |  |
|  |  | `fpp_adapter` | 1.12 (1.19) | 3.9× vs `sahi_numba_full`; 5.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.426 (0.476) | 10.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 8.52 (8.92) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_full` | 58.1 (64.4) |  |
|  |  | `sahi_numpy_full` | 110 (115) |  |
|  |  | `fpp_adapter` | 8.02 (8.41) | 7.2× vs `sahi_numba_full`; 13.7× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 1.58 (1.69) | 36.7× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 81.9 (88.4) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_full` | 178 (186) |  |
|  |  | `sahi_numpy_full` | 201 (212) |  |
|  |  | `fpp_adapter` | 20.5 (21.6) | 8.7× vs `sahi_numba_full`; 9.8× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 3.32 (3.74) | 53.6× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 193 (203) |  |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_postprocess.synthetic (postprocess)

Load average 2.0 → 2.4; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_full` | 10.8 (12.3) |  |
|  |  | `sahi_numpy_full` | 13 (14.1) |  |
|  |  | `fpp_adapter` | 1.99 (2.09) | 5.4× vs `sahi_numba_full`; 6.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.527 (0.576) | 20.6× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 14.3 (15.8) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_1000 | equal | `sahi_numba_full` | 24 (25) |  |
|  |  | `sahi_numpy_full` | 30.6 (32.2) |  |
|  |  | `fpp_adapter` | 3.2 (3.31) | 7.5× vs `sahi_numba_full`; 9.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.697 (0.746) | 34.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 29.2 (30.4) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_2000 | equal | `sahi_numba_full` | 46.1 (49.3) |  |
|  |  | `sahi_numpy_full` | 66.7 (70.9) |  |
|  |  | `fpp_adapter` | 5.39 (5.69) | 8.6× vs `sahi_numba_full`; 12.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 1.04 (1.11) | 44.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 56.7 (59.5) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_5000 | equal | `sahi_numba_full` | 119 (126) |  |
|  |  | `sahi_numpy_full` | 244 (251) |  |
|  |  | `fpp_adapter` | 12.1 (12.5) | 9.8× vs `sahi_numba_full`; 20.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 1.99 (2.12) | 59.7× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 148 (155) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_20000 | equal | `sahi_numba_full` | 568 (591) |  |
|  |  | `sahi_numpy_full` | 562 (586) |  |
|  |  | `fpp_adapter` | 44.6 (46.6) | 12.7× vs `sahi_numba_full`; 12.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 7.15 (7.52) | 79.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 548 (587) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_500 | equal | `sahi_numba_full` | 9.17 (10.6) |  |
|  |  | `sahi_numpy_full` | 12.7 (13.3) |  |
|  |  | `fpp_adapter` | 1.96 (2.05) | 4.7× vs `sahi_numba_full`; 6.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.551 (0.623) | 16.7× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 13.5 (14.5) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_1000 | equal | `sahi_numba_full` | 17.4 (19.3) |  |
|  |  | `sahi_numpy_full` | 25.1 (26.5) |  |
|  |  | `fpp_adapter` | 3.27 (3.41) | 5.3× vs `sahi_numba_full`; 7.7× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.741 (0.782) | 23.5× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 23.6 (26.2) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_2000 | equal | `sahi_numba_full` | 38.4 (41.8) |  |
|  |  | `sahi_numpy_full` | 61.2 (63.6) |  |
|  |  | `fpp_adapter` | 5.55 (5.85) | 6.9× vs `sahi_numba_full`; 11.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 1.11 (1.16) | 34.7× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 50.9 (53.6) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_5000 | equal | `sahi_numba_full` | 110 (114) |  |
|  |  | `sahi_numpy_full` | 244 (248) |  |
|  |  | `fpp_adapter` | 12.6 (13.4) | 8.7× vs `sahi_numba_full`; 19.3× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 2.14 (2.23) | 51.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 146 (150) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_20000 | equal | `sahi_numba_full` | 552 (572) |  |
|  |  | `sahi_numpy_full` | 538 (559) |  |
|  |  | `fpp_adapter` | 46.7 (49.7) | 11.8× vs `sahi_numba_full`; 11.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 7.99 (8.33) | 69.1× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 533 (554) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_500 | equal | `sahi_numba_full` | 12.5 (13.2) |  |
|  |  | `sahi_numpy_full` | 14.5 (16.4) |  |
|  |  | `fpp_adapter` | 1.96 (2.37) | 6.4× vs `sahi_numba_full`; 7.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.56 (0.651) | 22.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 16 (16.8) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_1000 | equal | `sahi_numba_full` | 24.9 (26.3) |  |
|  |  | `sahi_numpy_full` | 31 (33.7) |  |
|  |  | `fpp_adapter` | 3.12 (3.25) | 8.0× vs `sahi_numba_full`; 9.9× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.747 (0.807) | 33.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 29.8 (31.5) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_2000 | equal | `sahi_numba_full` | 47.9 (52) |  |
|  |  | `sahi_numpy_full` | 67.7 (71.5) |  |
|  |  | `fpp_adapter` | 5.02 (5.22) | 9.5× vs `sahi_numba_full`; 13.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 1.13 (1.2) | 42.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 57.4 (60.5) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_5000 | equal | `sahi_numba_full` | 121 (128) |  |
|  |  | `sahi_numpy_full` | 240 (248) |  |
|  |  | `fpp_adapter` | 10.4 (10.6) | 11.6× vs `sahi_numba_full`; 23.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 2.25 (2.35) | 53.7× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 147 (156) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_20000 | equal | `sahi_numba_full` | 576 (600) |  |
|  |  | `sahi_numpy_full` | 735 (756) |  |
|  |  | `fpp_adapter` | 34.2 (36.4) | 16.8× vs `sahi_numba_full`; 21.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 8.33 (9.1) | 69.2× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 732 (754) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_500 | equal | `sahi_numba_full` | 11.5 (12.6) |  |
|  |  | `sahi_numpy_full` | 13.2 (14.6) |  |
|  |  | `fpp_adapter` | 1.94 (2.02) | 5.9× vs `sahi_numba_full`; 6.8× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.591 (0.627) | 19.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 14.3 (15.7) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_1000 | equal | `sahi_numba_full` | 25.2 (26.9) |  |
|  |  | `sahi_numpy_full` | 31.2 (32.9) |  |
|  |  | `fpp_adapter` | 2.99 (3.28) | 8.4× vs `sahi_numba_full`; 10.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 0.861 (0.939) | 29.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 30.3 (31.8) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_2000 | equal | `sahi_numba_full` | 52.9 (54.8) |  |
|  |  | `sahi_numpy_full` | 70.9 (75.4) |  |
|  |  | `fpp_adapter` | 4.73 (4.94) | 11.2× vs `sahi_numba_full`; 15.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 1.28 (1.34) | 41.2× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 59.8 (64.1) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_5000 | equal | `sahi_numba_full` | 131 (140) |  |
|  |  | `sahi_numpy_full` | 248 (259) |  |
|  |  | `fpp_adapter` | 9.81 (10.3) | 13.4× vs `sahi_numba_full`; 25.3× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 2.43 (2.51) | 54.1× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 157 (162) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_20000 | equal | `sahi_numba_full` | 604 (639) |  |
|  |  | `sahi_numpy_full` | 807 (850) |  |
|  |  | `fpp_adapter` | 33.1 (36.1) | 18.2× vs `sahi_numba_full`; 24.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` | 9.31 (9.61) | 64.9× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 809 (850) |  |
| | | extra | `{"infeasible": {}}` | |

### merge.nms_kernel.real (kernel)

Load average 2.4 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_kernel` | 1.12 (1.21) |  |
|  |  | `fpp_array` | 0.662 (0.7) | 1.7× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.04 (1.08) |  |
|  |  | `fpp_array_agnostic` | 0.628 (0.699) | 1.7× vs `sahi_numba_agnostic_kernel`; 0.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.577 (0.619) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1 (1.08) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.908 (0.952) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.024889055639505386}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_kernel` | 2.25 (2.39) |  |
|  |  | `fpp_array` | 1 (1.04) | 2.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 3.09 (3.34) |  |
|  |  | `fpp_array_agnostic` | 1.03 (1.07) | 3.0× vs `sahi_numba_agnostic_kernel`; 1.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.32 (1.43) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.48 (2.64) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.02 (1.08) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.003025949001312256}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_kernel` | 0.561 (0.635) |  |
|  |  | `fpp_array` | 0.46 (0.515) | 1.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.3 (0.326) |  |
|  |  | `fpp_array_agnostic` | 0.441 (0.49) | 0.7× vs `sahi_numba_agnostic_kernel`; 0.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.188 (0.22) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.537 (0.619) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.817 (0.884) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0004507601261138916}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_kernel` | 9.29 (10.3) |  |
|  |  | `fpp_array` | 1.76 (1.88) | 5.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 16.2 (17.2) |  |
|  |  | `fpp_array_agnostic` | 1.79 (1.97) | 9.1× vs `sahi_numba_agnostic_kernel`; 2.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 3.57 (3.75) |  |
|  |  | `ref_tv_batched_nms_cpu` | 9.61 (18.9) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.53 (1.67) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.016949769109487534}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_kernel` | 33.4 (34.8) |  |
|  |  | `fpp_array` | 3.74 (4.05) | 8.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 34.7 (36.7) |  |
|  |  | `fpp_array_agnostic` | 4.07 (4.19) | 8.5× vs `sahi_numba_agnostic_kernel`; 2.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 10.7 (11.1) |  |
|  |  | `ref_tv_batched_nms_cpu` | 62.4 (91.9) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 4.98 (5.12) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.03467500954866409}` | |

### merge.nms_kernel.synthetic (kernel)

Load average 1.6 → 1.6; GPU 0: idle processes of other programs (4, 4642 MiB).

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_kernel` | 0.711 (0.777) |  |
|  |  | `fpp_array` | 0.542 (0.592) | 1.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.728 (0.791) |  |
|  |  | `fpp_array_agnostic` | 0.511 (0.562) | 1.4× vs `sahi_numba_agnostic_kernel`; 0.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.389 (0.455) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.691 (0.757) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.826 (0.889) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.001431841403245926}` | |
| uniform_1000 | equal | `sahi_numba_kernel` | 1.39 (1.51) |  |
|  |  | `fpp_array` | 0.735 (0.786) | 1.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.91 (2.02) |  |
|  |  | `fpp_array_agnostic` | 0.697 (0.783) | 2.7× vs `sahi_numba_agnostic_kernel`; 1.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.86 (0.98) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.3 (1.36) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.903 (0.963) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0018107667565345764}` | |
| uniform_2000 | equal | `sahi_numba_kernel` | 3.39 (3.54) |  |
|  |  | `fpp_array` | 1.09 (1.17) | 3.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 10.2 (10.7) |  |
|  |  | `fpp_array_agnostic` | 1.1 (1.21) | 9.3× vs `sahi_numba_agnostic_kernel`; 1.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.7 (1.86) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.37 (2.57) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.06 (1.11) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.009336154907941818}` | |
| uniform_5000 | equal | `sahi_numba_kernel` | 13.9 (14.6) |  |
|  |  | `fpp_array` | 2.07 (2.42) | 6.7× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 22.7 (23.9) |  |
|  |  | `fpp_array_agnostic` | 2.17 (2.6) | 10.5× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 5.15 (5.99) |  |
|  |  | `ref_tv_batched_nms_cpu` | 12.7 (17) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.9 (2.04) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.022191453725099564}` | |
| uniform_20000 | equal | `sahi_numba_kernel` | 90.2 (92.1) |  |
|  |  | `fpp_array` | 7.96 (9.13) | 11.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 753 (757) |  |
|  |  | `fpp_array_agnostic` | 9.51 (10.9) | 79.1× vs `sahi_numba_agnostic_kernel`; 3.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 29 (29.4) |  |
|  |  | `ref_tv_batched_nms_cpu` | 165 (175) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 12.1 (12.2) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.7807000875473022}` | |
| seam_500 | equal | `sahi_numba_kernel` | 0.849 (0.941) |  |
|  |  | `fpp_array` | 0.581 (0.632) | 1.5× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.976 (1.04) |  |
|  |  | `fpp_array_agnostic` | 0.552 (0.598) | 1.8× vs `sahi_numba_agnostic_kernel`; 0.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.438 (0.486) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.806 (0.868) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.876 (1.01) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.000820498913526535}` | |
| seam_1000 | equal | `sahi_numba_kernel` | 1.91 (2.06) |  |
|  |  | `fpp_array` | 0.797 (0.838) | 2.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 2.86 (2.99) |  |
|  |  | `fpp_array_agnostic` | 0.77 (0.843) | 3.7× vs `sahi_numba_agnostic_kernel`; 1.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.97 (1.11) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.65 (1.73) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.999 (1.08) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.002783622592687607}` | |
| seam_2000 | equal | `sahi_numba_kernel` | 4.92 (5.46) |  |
|  |  | `fpp_array` | 1.21 (1.33) | 4.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 10.6 (11.1) |  |
|  |  | `fpp_array_agnostic` | 1.23 (1.31) | 8.6× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 2.03 (2.11) |  |
|  |  | `ref_tv_batched_nms_cpu` | 3.15 (3.34) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.23 (1.29) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.009477756917476654}` | |
| seam_5000 | equal | `sahi_numba_kernel` | 22.9 (23.5) |  |
|  |  | `fpp_array` | 2.39 (2.58) | 9.6× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 23.2 (24.1) |  |
|  |  | `fpp_array_agnostic` | 2.52 (2.91) | 9.2× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 5.95 (6.22) |  |
|  |  | `ref_tv_batched_nms_cpu` | 19.5 (25.6) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 2.37 (2.47) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.02296241745352745}` | |
| seam_20000 | equal | `sahi_numba_kernel` | 94.2 (97.6) |  |
|  |  | `fpp_array` | 9.6 (9.78) | 9.8× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.27e+03 (1.28e+03) |  |
|  |  | `fpp_array_agnostic` | 12.7 (13.1) | 100.3× vs `sahi_numba_agnostic_kernel`; 3.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 37.5 (38.1) |  |
|  |  | `ref_tv_batched_nms_cpu` | 229 (237) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 18.6 (18.7) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 1.2631192170083523}` | |
| clustered_500 | equal | `sahi_numba_kernel` | 0.724 (0.79) |  |
|  |  | `fpp_array` | 0.581 (0.619) | 1.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.732 (0.81) |  |
|  |  | `fpp_array_agnostic` | 0.574 (0.619) | 1.3× vs `sahi_numba_agnostic_kernel`; 0.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.459 (0.519) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.719 (0.779) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.853 (0.93) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0006304085254669189}` | |
| clustered_1000 | equal | `sahi_numba_kernel` | 1.41 (1.48) |  |
|  |  | `fpp_array` | 0.813 (0.908) | 1.7× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.83 (2.01) |  |
|  |  | `fpp_array_agnostic` | 0.858 (0.945) | 2.1× vs `sahi_numba_agnostic_kernel`; 1.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1 (1.15) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.29 (1.38) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.917 (0.991) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.001667127013206482}` | |
| clustered_2000 | equal | `sahi_numba_kernel` | 3.45 (3.6) |  |
|  |  | `fpp_array` | 1.25 (1.35) | 2.8× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 9.21 (9.86) |  |
|  |  | `fpp_array_agnostic` | 1.43 (1.52) | 6.4× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 2.39 (2.5) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.44 (2.66) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.08 (1.16) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.008525364100933075}` | |
| clustered_5000 | equal | `sahi_numba_kernel` | 13.5 (14) |  |
|  |  | `fpp_array` | 2.74 (2.98) | 4.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 38.7 (40.1) |  |
|  |  | `fpp_array_agnostic` | 3.76 (4.18) | 10.3× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 8.92 (9.21) |  |
|  |  | `ref_tv_batched_nms_cpu` | 13 (17.4) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.84 (1.98) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.03921324387192726}` | |
| clustered_20000 | equal | `sahi_numba_kernel` | 190 (193) |  |
|  |  | `fpp_array` | 15.5 (16.6) | 12.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 593 (605) |  |
|  |  | `fpp_array_agnostic` | 28.6 (29.4) | 20.7× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 76.4 (78.6) |  |
|  |  | `ref_tv_batched_nms_cpu` | 154 (195) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 11.4 (11.6) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.5947440676391125}` | |
| mixed_scale_500 | equal | `sahi_numba_kernel` | 0.73 (0.852) |  |
|  |  | `fpp_array` | 0.614 (0.646) | 1.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.758 (0.839) |  |
|  |  | `fpp_array_agnostic` | 0.637 (0.665) | 1.2× vs `sahi_numba_agnostic_kernel`; 0.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.483 (0.63) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.765 (0.83) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.851 (0.925) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0005890130996704102}` | |
| mixed_scale_1000 | equal | `sahi_numba_kernel` | 1.4 (1.56) |  |
|  |  | `fpp_array` | 0.958 (1.02) | 1.5× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.9 (1.99) |  |
|  |  | `fpp_array_agnostic` | 1.01 (1.08) | 1.9× vs `sahi_numba_agnostic_kernel`; 1.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.47 (1.64) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.44 (1.55) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.919 (0.986) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0017803087830543518}` | |
| mixed_scale_2000 | equal | `sahi_numba_kernel` | 3.41 (3.55) |  |
|  |  | `fpp_array` | 1.46 (1.51) | 2.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 9.86 (10.4) |  |
|  |  | `fpp_array_agnostic` | 1.7 (1.78) | 5.8× vs `sahi_numba_agnostic_kernel`; 2.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 3.99 (4.2) |  |
|  |  | `ref_tv_batched_nms_cpu` | 3.1 (3.27) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.08 (1.17) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.008849631994962692}` | |
| mixed_scale_5000 | equal | `sahi_numba_kernel` | 13.9 (14.4) |  |
|  |  | `fpp_array` | 3.19 (3.51) | 4.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 41.7 (43.3) |  |
|  |  | `fpp_array_agnostic` | 4.28 (4.56) | 9.7× vs `sahi_numba_agnostic_kernel`; 4.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 17.7 (18.8) |  |
|  |  | `ref_tv_batched_nms_cpu` | 16.4 (21.6) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.88 (2.01) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.041022252291440964}` | |
| mixed_scale_20000 | equal | `sahi_numba_kernel` | 207 (209) |  |
|  |  | `fpp_array` | 19 (19.5) | 10.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 667 (672) |  |
|  |  | `fpp_array_agnostic` | 35.8 (36.3) | 18.6× vs `sahi_numba_agnostic_kernel`; 6.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 226 (232) |  |
|  |  | `ref_tv_batched_nms_cpu` | 191 (212) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 11.8 (11.9) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.6657689101994038}` | |

### merge.nms_postprocess.real (postprocess)

Load average 1.6 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_full` | 2.67 (2.83) |  |
|  |  | `fpp_adapter` | 1.14 (1.23) | 2.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0026916787028312683}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_full` | 5.52 (7.75) |  |
|  |  | `fpp_adapter` | 1.9 (2.07) | 2.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.005274195224046707}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_full` | 1.12 (1.24) |  |
|  |  | `fpp_adapter` | 0.654 (0.717) | 1.7× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.000981949269771576}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_full` | 16.8 (17.3) |  |
|  |  | `fpp_adapter` | 3.9 (4.18) | 4.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0163692869246006}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_full` | 53.9 (55.3) |  |
|  |  | `fpp_adapter` | 8.98 (9.58) | 6.0× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.05448748171329498}` | |

### merge.nms_postprocess.synthetic (postprocess)

Load average 1.8 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads (v0.21). An 8-thread row that runs right after a slow single-threaded reference wakes its workers on clocked-down cores and can be slower than the 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_full` | 2.02 (2.19) |  |
|  |  | `fpp_adapter` | 0.975 (1.11) | 2.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0037629343569278717}` | |
| uniform_1000 | equal | `sahi_numba_full` | 3.93 (4.19) |  |
|  |  | `fpp_adapter` | 1.53 (1.68) | 2.6× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0037969201803207397}` | |
| uniform_2000 | equal | `sahi_numba_full` | 8.23 (8.59) |  |
|  |  | `fpp_adapter` | 2.42 (2.55) | 3.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.008267533034086227}` | |
| uniform_5000 | equal | `sahi_numba_full` | 25.9 (26.8) |  |
|  |  | `fpp_adapter` | 5.16 (5.52) | 5.0× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.025339122861623764}` | |
| uniform_20000 | equal | `sahi_numba_full` | 137 (142) |  |
|  |  | `fpp_adapter` | 19.6 (20.4) | 7.0× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.1385766565799713}` | |
| seam_500 | equal | `sahi_numba_full` | 2.16 (2.32) |  |
|  |  | `fpp_adapter` | 1.01 (1.08) | 2.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0021005533635616302}` | |
| seam_1000 | equal | `sahi_numba_full` | 4.51 (5.16) |  |
|  |  | `fpp_adapter` | 1.63 (1.79) | 2.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.004353530704975128}` | |
| seam_2000 | equal | `sahi_numba_full` | 9.77 (10.1) |  |
|  |  | `fpp_adapter` | 2.56 (2.75) | 3.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.010147329419851303}` | |
| seam_5000 | equal | `sahi_numba_full` | 34.9 (35.8) |  |
|  |  | `fpp_adapter` | 5.51 (5.78) | 6.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.034614793956279755}` | |
| seam_20000 | equal | `sahi_numba_full` | 141 (146) |  |
|  |  | `fpp_adapter` | 21.7 (23.3) | 6.5× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.1464027501642704}` | |
| clustered_500 | equal | `sahi_numba_full` | 2.03 (2.11) |  |
|  |  | `fpp_adapter` | 0.988 (1.08) | 2.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0019773542881011963}` | |
| clustered_1000 | equal | `sahi_numba_full` | 3.92 (4.11) |  |
|  |  | `fpp_adapter` | 1.56 (1.62) | 2.5× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0036552026867866516}` | |
| clustered_2000 | equal | `sahi_numba_full` | 8.4 (8.62) |  |
|  |  | `fpp_adapter` | 2.69 (2.88) | 3.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.008037757128477097}` | |
| clustered_5000 | equal | `sahi_numba_full` | 25.5 (26) |  |
|  |  | `fpp_adapter` | 5.78 (6.38) | 4.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.025949981063604355}` | |
| clustered_20000 | equal | `sahi_numba_full` | 240 (242) |  |
|  |  | `fpp_adapter` | 27.3 (28.3) | 8.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.24043171107769012}` | |
| mixed_scale_500 | equal | `sahi_numba_full` | 2.03 (2.14) |  |
|  |  | `fpp_adapter` | 1.02 (1.19) | 2.0× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0018425695598125458}` | |
| mixed_scale_1000 | equal | `sahi_numba_full` | 4.03 (4.22) |  |
|  |  | `fpp_adapter` | 1.72 (1.82) | 2.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.003791116178035736}` | |
| mixed_scale_2000 | equal | `sahi_numba_full` | 8.4 (8.9) |  |
|  |  | `fpp_adapter` | 2.84 (2.98) | 3.0× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.008396103978157043}` | |
| mixed_scale_5000 | equal | `sahi_numba_full` | 25.8 (26.6) |  |
|  |  | `fpp_adapter` | 6.24 (6.45) | 4.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.02536158636212349}` | |
| mixed_scale_20000 | equal | `sahi_numba_full` | 257 (262) |  |
|  |  | `fpp_adapter` | 30.8 (31.5) | 8.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.2601887695491314}` | |

### obb.e2e.dota (end to end)

Load average 1.7 → 2.6; GPU 0: idle processes of other programs (4, 4642 MiB).

InferenceSlicer(overlap_filter=NONE) plus the FastPiPo adapter against InferenceSlicer with its own filter, same callback; e2e_none is the slicer with no filter (inference plus concatenation). The gain is large on dense validation images; images with hundreds of tiles (189 and 363) spend most of the time in inference and sparse DOTA8 tiles gain little. One small model, one threshold.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `e2e_none` | 47.9 (48.4) |  |
|  |  | `e2e_sv_nms` | 345 (348) |  |
|  |  | `e2e_fpp_nms` | 48.6 (50.9) | 7.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 163 (167) |  |
|  |  | `e2e_fpp_nmm` | 54.9 (57.4) | 3.0× vs `e2e_sv_nmm` |
| P1053__1024__0___90 | equal | `e2e_none` | 49.9 (50.3) |  |
|  |  | `e2e_sv_nms` | 67.2 (68.1) |  |
|  |  | `e2e_fpp_nms` | 49.6 (50.9) | 1.4× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 62.2 (64.9) |  |
|  |  | `e2e_fpp_nmm` | 50.9 (51.8) | 1.2× vs `e2e_sv_nmm` |
| P1142__1024__0___824 | equal | `e2e_none` | 47.2 (47.5) |  |
|  |  | `e2e_sv_nms` | 53.4 (53.9) |  |
|  |  | `e2e_fpp_nms` | 47.5 (48.5) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 51.5 (53.5) |  |
|  |  | `e2e_fpp_nmm` | 47.5 (48.1) | 1.1× vs `e2e_sv_nmm` |
| P1161__1024__3296___1648 | equal | `e2e_none` | 44.6 (47.3) |  |
|  |  | `e2e_sv_nms` | 47.6 (48.3) |  |
|  |  | `e2e_fpp_nms` | 44.8 (46.7) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 47.5 (47.9) |  |
|  |  | `e2e_fpp_nmm` | 45 (45.8) | 1.1× vs `e2e_sv_nmm` |
| P1470__1024__3296___1648 | equal | `e2e_none` | 42.3 (42.7) |  |
|  |  | `e2e_sv_nms` | 46.1 (46.3) |  |
|  |  | `e2e_fpp_nms` | 42.5 (42.8) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 45.8 (46.2) |  |
|  |  | `e2e_fpp_nmm` | 43.1 (45.7) | 1.1× vs `e2e_sv_nmm` |
| P1571__1024__2976___0 | equal | `e2e_none` | 46.1 (48.7) |  |
|  |  | `e2e_sv_nms` | 51.6 (51.9) |  |
|  |  | `e2e_fpp_nms` | 46.3 (46.7) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 49.5 (50.1) |  |
|  |  | `e2e_fpp_nmm` | 46.7 (47.4) | 1.1× vs `e2e_sv_nmm` |
| P1580__1024__824___824 | equal | `e2e_none` | 46 (46.6) |  |
|  |  | `e2e_sv_nms` | 51.5 (52.9) |  |
|  |  | `e2e_fpp_nms` | 46.3 (46.5) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 49.4 (50.8) |  |
|  |  | `e2e_fpp_nmm` | 46.4 (47) | 1.1× vs `e2e_sv_nmm` |
| P1724__1024__0___824 | equal | `e2e_none` | 40 (40.5) |  |
|  |  | `e2e_sv_nms` | 40.4 (41) |  |
|  |  | `e2e_fpp_nms` | 40.1 (40.6) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 40.1 (41.4) |  |
|  |  | `e2e_fpp_nmm` | 40.1 (40.6) | 1.0× vs `e2e_sv_nmm` |
| mosaic2x2_0 | equal | `e2e_none` | 114 (129) |  |
|  |  | `e2e_sv_nms` | 271 (273) |  |
|  |  | `e2e_fpp_nms` | 116 (121) | 2.3× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 208 (210) |  |
|  |  | `e2e_fpp_nmm` | 118 (120) | 1.8× vs `e2e_sv_nmm` |
| mosaic2x2_1 | equal | `e2e_none` | 106 (108) |  |
|  |  | `e2e_sv_nms` | 115 (118) |  |
|  |  | `e2e_fpp_nms` | 107 (107) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 113 (114) |  |
|  |  | `e2e_fpp_nmm` | 108 (110) | 1.0× vs `e2e_sv_nmm` |
| mosaic4x4 | equal | `e2e_none` | 403 (409) |  |
|  |  | `e2e_sv_nms` | 803 (807) |  |
|  |  | `e2e_fpp_nms` | 406 (413) | 2.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 643 (647) |  |
|  |  | `e2e_fpp_nmm` | 414 (417) | 1.6× vs `e2e_sv_nmm` |
| val_P0897 | equal | `e2e_none` | 319 (334) |  |
|  |  | `e2e_sv_nms` | 4.16e+03 (4.17e+03) |  |
|  |  | `e2e_fpp_nms` | 336 (339) | 12.4× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 2.46e+03 (2.47e+03) |  |
|  |  | `e2e_fpp_nmm` | 393 (397) | 6.3× vs `e2e_sv_nmm` |
| val_P1478 | equal | `e2e_none` | 144 (146) |  |
|  |  | `e2e_sv_nms` | 1.22e+03 (1.24e+03) |  |
|  |  | `e2e_fpp_nms` | 147 (148) | 8.3× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.58e+03 (1.59e+03) |  |
|  |  | `e2e_fpp_nmm` | 194 (196) | 8.1× vs `e2e_sv_nmm` |
| val_P0706 | equal | `e2e_none` | 62.6 (63) |  |
|  |  | `e2e_sv_nms` | 2.75e+03 (2.78e+03) |  |
|  |  | `e2e_fpp_nms` | 64.3 (66) | 42.8× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.19e+03 (1.21e+03) |  |
|  |  | `e2e_fpp_nmm` | 95.8 (96.8) | 12.4× vs `e2e_sv_nmm` |
| val_P1397 | equal | `e2e_none` | 780 (788) |  |
|  |  | `e2e_sv_nms` | 1.7e+03 (1.71e+03) |  |
|  |  | `e2e_fpp_nms` | 782 (786) | 2.2× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.73e+03 (1.74e+03) |  |
|  |  | `e2e_fpp_nmm` | 803 (805) | 2.2× vs `e2e_sv_nmm` |
| val_P0262 | ambiguous:1 | `e2e_none` | 159 (161) |  |
|  |  | `e2e_sv_nms` | 1.61e+03 (1.62e+03) |  |
|  |  | `e2e_fpp_nms` | 160 (164) | 10.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 928 (934) |  |
|  |  | `e2e_fpp_nmm` | 183 (185) | 5.1× vs `e2e_sv_nmm` |
| val_P1854 | equal | `e2e_none` | 1.47e+03 (1.48e+03) |  |
|  |  | `e2e_sv_nms` | 2.34e+03 (2.35e+03) |  |
|  |  | `e2e_fpp_nms` | 1.47e+03 (1.48e+03) | 1.6× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 2.26e+03 (2.28e+03) |  |
|  |  | `e2e_fpp_nmm` | 1.49e+03 (1.5e+03) | 1.5× vs `e2e_sv_nmm` |

### obb.kernel.dota (kernel)

Load average 2.6 → 2.7; GPU 0: idle processes of other programs (4, 4642 MiB).

The core call (groups only) against supervision's oriented_box_non_max_suppression / _merge, IoU 0.5, class-aware. fpp_merge_groups is the NumPy corner merge alone, the part of greedy_nmm that is not in the core (it must stay in NumPy to be bit-exact with supervision).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `kernel_sv_nms` | 297 (301) |  |
|  |  | `kernel_fpp_nms` | 0.295 (0.312) | 1005.0× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 94.5 (96.9) |  |
|  |  | `kernel_fpp_nmm` | 0.282 (0.307) | 335.0× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 6.06 (6.41) |  |
| P1053__1024__0___90 | equal | `kernel_sv_nms` | 17.3 (17.8) |  |
|  |  | `kernel_fpp_nms` | 0.115 (0.128) | 149.8× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 9.74 (10.1) |  |
|  |  | `kernel_fpp_nmm` | 0.108 (0.131) | 89.9× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 1.02 (1.06) |  |
| P1142__1024__0___824 | equal | `kernel_sv_nms` | 6.39 (6.89) |  |
|  |  | `kernel_fpp_nms` | 0.0892 (0.103) | 71.6× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 3.91 (4.11) |  |
|  |  | `kernel_fpp_nmm` | 0.0871 (0.0955) | 44.9× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 0.383 (0.406) |  |
| P1161__1024__3296___1648 | equal | `kernel_sv_nms` | 2.68 (2.9) |  |
|  |  | `kernel_fpp_nms` | 0.0839 (0.0942) | 31.9× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.43 (2.55) |  |
|  |  | `kernel_fpp_nmm` | 0.0819 (0.084) | 29.7× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 0.137 (0.152) |  |
| P1470__1024__3296___1648 | equal | `kernel_sv_nms` | 3.69 (3.87) |  |
|  |  | `kernel_fpp_nms` | 0.0944 (0.124) | 39.1× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.62 (2.89) |  |
|  |  | `kernel_fpp_nmm` | 0.0856 (0.0889) | 30.6× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 0.398 (0.436) |  |
| P1571__1024__2976___0 | equal | `kernel_sv_nms` | 5.56 (5.86) |  |
|  |  | `kernel_fpp_nms` | 0.0856 (0.0976) | 64.9× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.66 (2.78) |  |
|  |  | `kernel_fpp_nmm` | 0.0844 (0.0991) | 31.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 0.453 (0.478) |  |
| P1580__1024__824___824 | equal | `kernel_sv_nms` | 5.35 (5.6) |  |
|  |  | `kernel_fpp_nms` | 0.0885 (0.112) | 60.5× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.79 (2.86) |  |
|  |  | `kernel_fpp_nmm` | 0.0825 (0.087) | 33.8× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 0.454 (0.504) |  |
| P1724__1024__0___824 | equal | `kernel_sv_nms` | 0.706 (0.804) |  |
|  |  | `kernel_fpp_nms` | 0.0681 (0.0896) | 10.4× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 0.188 (0.207) |  |
|  |  | `kernel_fpp_nmm` | 0.065 (0.0788) | 2.9× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 0.14 (0.16) |  |
| mosaic2x2_0 | equal | `kernel_sv_nms` | 151 (154) |  |
|  |  | `kernel_fpp_nms` | 0.269 (0.294) | 563.0× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 77.6 (78.9) |  |
|  |  | `kernel_fpp_nmm` | 0.252 (0.284) | 308.4× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 3.95 (4.26) |  |
| mosaic2x2_1 | equal | `kernel_sv_nms` | 7.72 (8) |  |
|  |  | `kernel_fpp_nms` | 0.104 (0.119) | 74.5× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 4.82 (5.04) |  |
|  |  | `kernel_fpp_nmm` | 0.0974 (0.118) | 49.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 0.601 (0.669) |  |
| mosaic4x4 | equal | `kernel_sv_nms` | 393 (408) |  |
|  |  | `kernel_fpp_nms` | 0.525 (0.559) | 748.7× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 200 (206) |  |
|  |  | `kernel_fpp_nmm` | 0.446 (0.473) | 448.4× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 9.39 (9.77) |  |
| val_P0897 | equal | `kernel_sv_nms` | 3.64e+03 (3.68e+03) |  |
|  |  | `kernel_fpp_nms` | 2.03 (2.21) | 1791.8× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.94e+03 (1.98e+03) |  |
|  |  | `kernel_fpp_nmm` | 1.86 (1.99) | 1046.0× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 57 (57.8) |  |
| val_P1478 | equal | `kernel_sv_nms` | 1.06e+03 (1.07e+03) |  |
|  |  | `kernel_fpp_nms` | 1.58 (1.76) | 670.8× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.26e+03 (1.31e+03) |  |
|  |  | `kernel_fpp_nmm` | 1.43 (1.48) | 883.3× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 48.6 (49.5) |  |
| val_P0706 | equal | `kernel_sv_nms` | 2.7e+03 (2.75e+03) |  |
|  |  | `kernel_fpp_nms` | 1.5 (1.61) | 1800.2× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.02e+03 (1.04e+03) |  |
|  |  | `kernel_fpp_nmm` | 1.4 (1.51) | 726.6× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 32.3 (33.4) |  |
| val_P1397 | equal | `kernel_sv_nms` | 897 (909) |  |
|  |  | `kernel_fpp_nms` | 1.29 (1.5) | 695.1× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 850 (857) |  |
|  |  | `kernel_fpp_nmm` | 1.16 (1.22) | 731.0× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 20.3 (20.9) |  |
| val_P0262 | ambiguous:1 | `kernel_sv_nms` | 1.45e+03 (1.46e+03) |  |
|  |  | `kernel_fpp_nms` | 1.14 (1.18) | 1273.2× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 685 (695) |  |
|  |  | `kernel_fpp_nmm` | 1.02 (1.21) | 673.1× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 23.3 (23.8) |  |
| val_P1854 | equal | `kernel_sv_nms` | 852 (864) |  |
|  |  | `kernel_fpp_nms` | 1.24 (1.33) | 687.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 697 (704) |  |
|  |  | `kernel_fpp_nmm` | 1.21 (1.28) | 577.0× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` | 20.8 (21.3) |  |

### obb.postprocess.dota (postprocess)

Load average 2.7 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

fastpipo.supervision.with_nms / with_nmm against Detections.with_nms / with_nmm on oriented boxes (IoU 0.5). The corner merge of with_nmm runs in NumPy, so NMM gains less than NMS.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `post_sv_nms` | 298 (306) |  |
|  |  | `post_fpp_nms` | 0.766 (0.871) | 389.0× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 113 (116) |  |
|  |  | `post_fpp_nmm` | 6.68 (7.15) | 16.9× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 150, "kept_nms": 150}` | |
| P1053__1024__0___90 | equal | `post_sv_nms` | 17 (17.6) |  |
|  |  | `post_fpp_nms` | 0.482 (0.505) | 35.3× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 12.4 (12.7) |  |
|  |  | `post_fpp_nmm` | 1.37 (1.44) | 9.1× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 17, "kept_nms": 17}` | |
| P1142__1024__0___824 | equal | `post_sv_nms` | 6.53 (6.58) |  |
|  |  | `post_fpp_nms` | 0.445 (0.501) | 14.7× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 4.61 (4.81) |  |
|  |  | `post_fpp_nmm` | 0.698 (0.743) | 6.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1161__1024__3296___1648 | equal | `post_sv_nms` | 2.9 (3) |  |
|  |  | `post_fpp_nms` | 0.433 (0.46) | 6.7× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 2.75 (2.92) |  |
|  |  | `post_fpp_nmm` | 0.48 (0.517) | 5.7× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1470__1024__3296___1648 | equal | `post_sv_nms` | 3.7 (4.04) |  |
|  |  | `post_fpp_nms` | 0.447 (0.469) | 8.3× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.31 (3.6) |  |
|  |  | `post_fpp_nmm` | 0.736 (0.764) | 4.5× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1571__1024__2976___0 | equal | `post_sv_nms` | 5.86 (6.06) |  |
|  |  | `post_fpp_nms` | 0.434 (0.451) | 13.5× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.44 (3.61) |  |
|  |  | `post_fpp_nmm` | 0.797 (0.836) | 4.3× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 3, "kept_nms": 3}` | |
| P1580__1024__824___824 | equal | `post_sv_nms` | 5.57 (5.82) |  |
|  |  | `post_fpp_nms` | 0.428 (0.489) | 13.0× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.68 (3.79) |  |
|  |  | `post_fpp_nmm` | 0.782 (0.891) | 4.7× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 3, "kept_nms": 3}` | |
| P1724__1024__0___824 | equal | `post_sv_nms` | 0.819 (0.903) |  |
|  |  | `post_fpp_nms` | 0.411 (0.443) | 2.0× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 0.416 (0.44) |  |
|  |  | `post_fpp_nmm` | 0.42 (0.473) | 1.0× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1, "kept_nms": 1}` | |
| mosaic2x2_0 | equal | `post_sv_nms` | 154 (157) |  |
|  |  | `post_fpp_nms` | 0.723 (0.819) | 213.3× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 92.7 (94.5) |  |
|  |  | `post_fpp_nmm` | 4.78 (5.17) | 19.4× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 181, "kept_nms": 181}` | |
| mosaic2x2_1 | equal | `post_sv_nms` | 7.65 (8.03) |  |
|  |  | `post_fpp_nms` | 0.447 (0.488) | 17.1× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 6.14 (6.36) |  |
|  |  | `post_fpp_nmm` | 0.931 (0.979) | 6.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 14, "kept_nms": 14}` | |
| mosaic4x4 | equal | `post_sv_nms` | 392 (402) |  |
|  |  | `post_fpp_nms` | 1.07 (1.18) | 365.3× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 234 (235) |  |
|  |  | `post_fpp_nmm` | 10.2 (10.8) | 22.8× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 414, "kept_nms": 414}` | |
| val_P0897 | equal | `post_sv_nms` | 3.63e+03 (3.69e+03) |  |
|  |  | `post_fpp_nms` | 3.2 (3.29) | 1132.4× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 2.12e+03 (2.13e+03) |  |
|  |  | `post_fpp_nmm` | 58.4 (59.5) | 36.3× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1779, "kept_nms": 1779}` | |
| val_P1478 | equal | `post_sv_nms` | 1.05e+03 (1.06e+03) |  |
|  |  | `post_fpp_nms` | 2.43 (2.52) | 432.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 1.42e+03 (1.45e+03) |  |
|  |  | `post_fpp_nmm` | 49.9 (50.8) | 28.4× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1477, "kept_nms": 1477}` | |
| val_P0706 | equal | `post_sv_nms` | 2.7e+03 (2.72e+03) |  |
|  |  | `post_fpp_nms` | 2.38 (2.5) | 1130.2× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 1.11e+03 (1.12e+03) |  |
|  |  | `post_fpp_nmm` | 33.5 (34.3) | 33.2× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 837, "kept_nms": 837}` | |
| val_P1397 | equal | `post_sv_nms` | 892 (912) |  |
|  |  | `post_fpp_nms` | 2.15 (2.24) | 415.7× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 924 (930) |  |
|  |  | `post_fpp_nmm` | 21.8 (22.9) | 42.3× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1028, "kept_nms": 1028}` | |
| val_P0262 | ambiguous:1 | `post_sv_nms` | 1.44e+03 (1.46e+03) |  |
|  |  | `post_fpp_nms` | 1.87 (2.08) | 771.1× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 761 (766) |  |
|  |  | `post_fpp_nmm` | 24.5 (26.4) | 31.0× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 881, "kept_nms": 881}` | |
| val_P1854 | equal | `post_sv_nms` | 855 (866) |  |
|  |  | `post_fpp_nms` | 1.93 (2.18) | 442.1× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 777 (783) |  |
|  |  | `post_fpp_nmm` | 22.5 (23.5) | 34.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 979, "kept_nms": 979}` | |

### preprocess.full.synthetic (postprocess)

Load average 1.9 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

Preprocessor.__call__ against cv2.resize plus the NumPy chain and against cv2.dnn.blobFromImages on a plain resize. full_cv2_resize_only is the floor both share; FastPiPo does not beat OpenCV at resizing. ResizeCrop(256, 224) gains least: the crop makes the tensor small. full_torchvision_pil_different_resize is a different resize algorithm, a reference point only.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| letterbox640/1080x1920/b1 | equal | `full_fastpipo` | 1.66 (1.84) | 8.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 1.64 (1.83) | 8.4× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 13.7 (14.3) |  |
|  |  | `full_cv2_resize_only` | 0.885 (0.949) |  |
|  |  | `plainresize640_fastpipo` | 2.22 (2.34) | 1.5× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 3.25 (3.58) |  |
| shorter800_max1333/1080x1920/b1 | equal | `full_fastpipo` | 4.69 (4.98) | 8.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 4.68 (4.98) | 8.0× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 37.5 (39.3) |  |
|  |  | `full_cv2_resize_only` | 2.6 (2.73) |  |
| resizecrop256_224/1080x1920/b1 | equal | `full_fastpipo` | 0.771 (0.873) | 2.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 0.777 (0.855) | 2.9× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 2.22 (2.41) |  |
|  |  | `full_cv2_resize_only` | 0.535 (0.57) |  |
|  |  | `full_torchvision_pil_different_resize` | 11.3 (12.2) |  |
| letterbox640/1080x1920/b8 | equal | `full_fastpipo_workers4` | 10.1 (10.8) | 10.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo` | 11.1 (11.6) | 9.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 11 (11.4) | 9.8× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 108 (111) |  |
|  |  | `full_cv2_resize_only` | 5.71 (6.31) |  |
|  |  | `plainresize640_fastpipo` | 15.4 (16.4) | 1.7× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 26.3 (27) |  |
| shorter800_max1333/1080x1920/b8 | equal | `full_fastpipo_workers4` | 26.4 (29.1) | 14.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo` | 35.5 (37) | 10.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 35.7 (37.3) | 10.8× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 384 (406) |  |
|  |  | `full_cv2_resize_only` | 19.6 (20.2) |  |
| resizecrop256_224/1080x1920/b8 | equal | `full_fastpipo_workers4` | 4.63 (4.96) | 3.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo` | 4.23 (4.44) | 4.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 4.21 (4.54) | 4.0× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 16.7 (17.3) |  |
|  |  | `full_cv2_resize_only` | 3.12 (3.33) |  |
|  |  | `full_torchvision_pil_different_resize` | 87.1 (91.1) |  |
| letterbox640/2160x3840/b1 | equal | `full_fastpipo` | 1.83 (1.95) | 7.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 1.84 (2.04) | 7.5× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 13.9 (14.8) |  |
|  |  | `full_cv2_resize_only` | 1.07 (1.16) |  |
|  |  | `plainresize640_fastpipo` | 2.72 (2.87) | 1.4× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 3.78 (4.11) |  |
| shorter800_max1333/2160x3840/b1 | equal | `full_fastpipo` | 5.35 (5.73) | 7.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 5.36 (5.67) | 7.1× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 37.8 (39.3) |  |
|  |  | `full_cv2_resize_only` | 3.2 (3.4) |  |
| resizecrop256_224/2160x3840/b1 | equal | `full_fastpipo` | 0.97 (1.05) | 2.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 0.972 (1.07) | 2.5× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 2.44 (2.56) |  |
|  |  | `full_cv2_resize_only` | 0.727 (0.763) |  |
|  |  | `full_torchvision_pil_different_resize` | 34 (35.7) |  |
| letterbox640/2160x3840/b8 | equal | `full_fastpipo_workers4` | 14.5 (15.2) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo` | 20.6 (21.5) | 5.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 11.7 (12.6) | 10.1× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 119 (122) |  |
|  |  | `full_cv2_resize_only` | 6.28 (6.59) |  |
|  |  | `plainresize640_fastpipo` | 27.6 (28.7) | 1.9× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 53.8 (56.2) |  |
| shorter800_max1333/2160x3840/b8 | equal | `full_fastpipo_workers4` | 47.3 (80) | 7.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo` | 131 (144) | 2.8× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 40.8 (42.3) | 8.9× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 364 (402) |  |
|  |  | `full_cv2_resize_only` | 24.4 (25.9) |  |
| resizecrop256_224/2160x3840/b8 | equal | `full_fastpipo_workers4` | 4.74 (7.25) | 3.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo` | 4.86 (5.27) | 3.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` | 4.87 (5.11) | 3.5× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 17.1 (17.9) |  |
|  |  | `full_cv2_resize_only` | 3.73 (3.86) |  |
|  |  | `full_torchvision_pil_different_resize` | 268 (293) |  |

### preprocess.kernel.synthetic (kernel)

Load average 1.9 → 2.0; GPU 0: idle processes of other programs (4, 4642 MiB).

The fused pack kernel (pad, channel order, normalize, NCHW in one pass) against the NumPy chain on the same resized image. cv2.resize is not part of this level. Speed is a by-product.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| letterbox640/1080x1920/b1 | equal | `kernel_fastpipo` | 0.692 (1.06) | 18.6× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 12.9 (13.5) |  |
|  |  | `kernel_u16_in_f32_out_fastpipo` | 0.764 (1.18) | 16.2× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_numpy_chain` | 12.4 (13) |  |
|  |  | `kernel_f32_in_f32_out_fastpipo` | 0.756 (1.16) | 17.0× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_numpy_chain` | 12.9 (13.7) |  |
|  |  | `kernel_u8_in_f16_out_fastpipo` | 0.551 (0.998) | 30.7× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_numpy_chain` | 16.9 (18.2) |  |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` | 0.498 (0.656) | 28.5× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_numpy_chain` | 14.2 (14.9) |  |
| shorter800_max1333/1080x1920/b1 | equal | `kernel_fastpipo` | 2.01 (2.18) | 17.3× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 34.7 (36.9) |  |
| resizecrop256_224/1080x1920/b1 | equal | `kernel_fastpipo` | 0.168 (0.187) | 10.3× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 1.73 (1.89) |  |
| letterbox640/1080x1920/b8 | equal | `kernel_fastpipo` | 5.11 (5.36) | 20.0× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 102 (106) |  |
| shorter800_max1333/1080x1920/b8 | equal | `kernel_fastpipo` | 16 (16.8) | 19.5× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 312 (373) |  |
| resizecrop256_224/1080x1920/b8 | equal | `kernel_fastpipo` | 1.04 (1.09) | 12.9× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 13.4 (14.6) |  |
| letterbox640/2160x3840/b1 | equal | `kernel_fastpipo` | 0.687 (0.895) | 18.8× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 12.9 (13.5) |  |
|  |  | `kernel_u16_in_f32_out_fastpipo` | 0.769 (1.27) | 16.2× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_numpy_chain` | 12.4 (12.9) |  |
|  |  | `kernel_f32_in_f32_out_fastpipo` | 0.746 (1.18) | 16.9× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_numpy_chain` | 12.6 (13.3) |  |
|  |  | `kernel_u8_in_f16_out_fastpipo` | 0.543 (0.986) | 31.6× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_numpy_chain` | 17.2 (17.9) |  |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` | 0.49 (0.676) | 29.2× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_numpy_chain` | 14.3 (14.9) |  |
| shorter800_max1333/2160x3840/b1 | equal | `kernel_fastpipo` | 1.99 (2.1) | 17.2× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 34.3 (36) |  |
| resizecrop256_224/2160x3840/b1 | equal | `kernel_fastpipo` | 0.168 (0.191) | 10.1× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 1.7 (1.8) |  |
| letterbox640/2160x3840/b8 | equal | `kernel_fastpipo` | 5.08 (5.25) | 20.1× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 102 (104) |  |
| shorter800_max1333/2160x3840/b8 | equal | `kernel_fastpipo` | 16 (16.7) | 19.6× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 313 (379) |  |
| resizecrop256_224/2160x3840/b8 | equal | `kernel_fastpipo` | 1.03 (1.09) | 13.0× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 13.4 (13.9) |  |

### tiling.inference_slicer.supervision (end to end)

Load average 2.0 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

supervision's InferenceSlicer with its own overlap filter (NMS, IoU 0.5; NMM, IoS 0.5; batch 1 and 8) against the same slicer with overlap_filter=NONE followed by fastpipo.supervision.with_nms / with_nmm. The gain comes from supervision's filter being slow Python, not from a different core; the gain is large on dense images (most for NMS on the 4x4 mosaic) and small on sparse ones. supervision runs no full-image pass and tiles slightly differently from SAHI, so box counts are not comparable to SAHI's.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `nms_iou_b1` | 111 (118) |  |
|  |  | `nms_iou_b1_fpp` | 76.1 (78.4) | 1.5× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 67.3 (67.7) |  |
|  |  | `nms_iou_b8_fpp` | 33.6 (34.3) | 2.0× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 138 (143) |  |
|  |  | `nmm_ios_b1_fpp` | 76.9 (78.9) | 1.8× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 95.6 (98.4) |  |
|  |  | `nmm_ios_b8_fpp` | 33.8 (34.2) | 2.8× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 1097, "boxes_out": 423, "callback_median_ms": 71.87144085764885, "concat_median_ms": 0.1919139176607132, "filter_median_ms": 62.20175139605999}, "nmm_ios_b1_fpp": {"boxes_into_filter": 1097, "boxes_out": 423, "callback_median_ms": 71.8770269304514, "concat_median` | |
| visdrone_mosaic_2x2 | ambiguous:1 | `nms_iou_b1` | 805 (834) |  |
|  |  | `nms_iou_b1_fpp` | 259 (264) | 3.1× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 662 (695) |  |
|  |  | `nms_iou_b8_fpp` | 111 (112) | 5.9× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 460 (477) |  |
|  |  | `nmm_ios_b1_fpp` | 260 (263) | 1.8× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 312 (322) |  |
|  |  | `nmm_ios_b8_fpp` | 111 (112) | 2.8× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 2861, "boxes_out": 1429, "callback_median_ms": 245.59422954916954, "concat_median_ms": 0.45682303607463837, "filter_median_ms": 201.19403302669525}, "nmm_ios_b1_fpp": {"boxes_into_filter": 2861, "boxes_out": 1429, "callback_median_ms": 245.13155035674572, "concat` | |
| 0000333_02157_d_0000012 | equal | `nms_iou_b1` | 76.8 (78.1) |  |
|  |  | `nms_iou_b1_fpp` | 75.4 (79) | 1.0× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 30.9 (31.6) |  |
|  |  | `nms_iou_b8_fpp` | 29.3 (30) | 1.1× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 86.1 (87.9) |  |
|  |  | `nmm_ios_b1_fpp` | 75.4 (78.1) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 39.6 (41.6) |  |
|  |  | `nmm_ios_b8_fpp` | 29.4 (30.3) | 1.3× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 148, "boxes_out": 84, "callback_median_ms": 72.20686413347721, "concat_median_ms": 0.1627020537853241, "filter_median_ms": 9.9613256752491}, "nmm_ios_b1_fpp": {"boxes_into_filter": 148, "boxes_out": 84, "callback_median_ms": 71.29310630261898, "concat_median_ms":` | |
| 0000129_02411_d_0000138 | equal | `nms_iou_b1` | 144 (146) |  |
|  |  | `nms_iou_b1_fpp` | 136 (144) | 1.1× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 61.7 (64.5) |  |
|  |  | `nms_iou_b8_fpp` | 55.6 (56.8) | 1.1× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 167 (172) |  |
|  |  | `nmm_ios_b1_fpp` | 137 (142) | 1.2× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 85 (87) |  |
|  |  | `nmm_ios_b8_fpp` | 55.9 (58.3) | 1.5× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 457, "boxes_out": 251, "callback_median_ms": 130.84461726248264, "concat_median_ms": 0.21984614431858063, "filter_median_ms": 29.883287847042084}, "nmm_ios_b1_fpp": {"boxes_into_filter": 457, "boxes_out": 251, "callback_median_ms": 130.43877482414246, "concat_med` | |
| visdrone_mosaic_4x4 | equal | `nms_iou_b1` | 8.14e+03 (8.6e+03) |  |
|  |  | `nms_iou_b1_fpp` | 1.03e+03 (1.04e+03) | 7.9× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 7.42e+03 (8.01e+03) |  |
|  |  | `nms_iou_b8_fpp` | 404 (415) | 18.4× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 1.75e+03 (1.77e+03) |  |
|  |  | `nmm_ios_b1_fpp` | 1.02e+03 (1.05e+03) | 1.7× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 1.13e+03 (1.15e+03) |  |
|  |  | `nmm_ios_b8_fpp` | 380 (399) | 3.0× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 8279, "boxes_out": 4560, "callback_median_ms": 970.6397205591202, "concat_median_ms": 1.6944557428359985, "filter_median_ms": 728.7535611540079}, "nmm_ios_b1_fpp": {"boxes_into_filter": 8279, "boxes_out": 4560, "callback_median_ms": 971.0410442203283, "concat_med` | |

### tiling.sliced_sahi.imgsz1280_bs1 (end to end)

Load average 1.8 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

The context configuration of the same benchmark: imgsz 1280, batch 1, conf 0.25, on the densest image and the 2x2 mosaic. Slower inference leaves less to gain: the array-native path gains less here.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 151 (152) |  |
|  |  | `sahi_adapter` | 135 (146) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 124 (129) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 159 (162) |  |
| | | extra | `{"outputs": {"array_native_out": 278, "sahi_adapter_out": 278, "sahi_auto_pp_out": 278, "sahi_numba_pp_out": 278}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.8455257415771484, "sahi_auto_pp": 24.534940719604492, "sahi_numba_pp": 17.72129535675049}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 455 (460) |  |
|  |  | `sahi_adapter` | 419 (431) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 389 (396) | 1.2× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `sahi_auto` | 469 (489) |  |
| | | extra | `{"outputs": {"array_native_out": 948, "sahi_adapter_out": 948, "sahi_auto_pp_out": 948, "sahi_numba_pp_out": 948}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 6.311655044555664, "sahi_auto_pp": 53.832054138183594, "sahi_numba_pp": 43.57731342315674}}` | |

### tiling.sliced_sahi.imgsz640_bs8 (end to end)

Load average 1.7 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

get_sliced_prediction on a VisDrone-fine-tuned model, GPU, imgsz 640, batch 8, conf 0.1, GREEDYNMM / IoS 0.5. sahi_numba is the baseline; sahi_adapter swaps in FastGreedyNMMPostprocess (the drop-in); array_native skips ObjectPrediction entirely (one line changed in user code); sahi_auto is SAHI's auto backend (torchvision on GPU), a separate labeled number. The gain is large only for dense images with fast inference; on the median-density and 1920x1080 images it is small.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 102 (107) |  |
|  |  | `sahi_adapter` | 75.2 (79) | 1.4× vs `sahi_numba` |
|  |  | `array_native` | 59.1 (61) | 1.7× vs `sahi_numba`; 1.9× vs `sahi_auto` |
|  |  | `sahi_auto` | 112 (115) |  |
| | | extra | `{"outputs": {"array_native_out": 454, "sahi_adapter_out": 454, "sahi_auto_pp_out": 454, "sahi_numba_pp_out": 454}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 3.659367561340332, "sahi_auto_pp": 40.544986724853516, "sahi_numba_pp": 29.78384494781494}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 273 (284) |  |
|  |  | `sahi_adapter` | 221 (227) | 1.2× vs `sahi_numba` |
|  |  | `array_native` | 179 (186) | 1.5× vs `sahi_numba`; 1.7× vs `sahi_auto` |
|  |  | `sahi_auto` | 299 (314) |  |
| | | extra | `{"outputs": {"array_native_out": 1508, "sahi_adapter_out": 1508, "sahi_auto_pp_out": 1508, "sahi_numba_pp_out": 1508}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 9.160041809082031, "sahi_auto_pp": 84.44440364837646, "sahi_numba_pp": 61.80906295776367}}` | |
| 0000333_02157_d_0000012 | equal | `sahi_numba` | 61.2 (63.9) |  |
|  |  | `sahi_adapter` | 57.5 (65.1) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 54.8 (56) | 1.1× vs `sahi_numba`; 1.2× vs `sahi_auto` |
|  |  | `sahi_auto` | 64.6 (66.6) |  |
| | | extra | `{"outputs": {"array_native_out": 101, "sahi_adapter_out": 101, "sahi_auto_pp_out": 101, "sahi_numba_pp_out": 101}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 0.9444952011108398, "sahi_auto_pp": 7.924318313598633, "sahi_numba_pp": 4.623889923095703}}` | |
| 0000129_02411_d_0000138 | equal | `sahi_numba` | 115 (120) |  |
|  |  | `sahi_adapter` | 104 (105) | 1.1× vs `sahi_numba` |
|  |  | `array_native` | 95.6 (97.8) | 1.2× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 121 (124) |  |
| | | extra | `{"outputs": {"array_native_out": 291, "sahi_adapter_out": 291, "sahi_auto_pp_out": 291, "sahi_numba_pp_out": 291}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.181410789489746, "sahi_auto_pp": 19.296765327453613, "sahi_numba_pp": 13.044118881225586}}` | |
| visdrone_mosaic_4x4 | equal | `sahi_numba` | 939 (962) |  |
|  |  | `sahi_adapter` | 773 (796) | 1.2× vs `sahi_numba` |
|  |  | `array_native` | 655 (661) | 1.4× vs `sahi_numba`; 1.5× vs `sahi_auto` |
|  |  | `sahi_auto` | 956 (979) |  |
| | | extra | `{"outputs": {"array_native_out": 4599, "sahi_adapter_out": 4599, "sahi_auto_pp_out": 4599, "sahi_numba_pp_out": 4599}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 23.40996265411377, "sahi_auto_pp": 214.31279182434082, "sahi_numba_pp": 181.1692714691162}}` | |

### tiling.tile_grid_crop.synthetic (postprocess)

Load average 1.7 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

Tile 512, SAHI overlap ratio 0.2, supervision overlap 102 px (the same pixel overlap). Cutting the tiles takes about 0.1 to 0.3 ms per image: it is not where the time goes. What is left is the Python loop of the layout and one slice per tile. Single-threaded, random uint8 images.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 1080x1920 | unchecked | `fastpipo_sahi` | 0.139 (0.157) | 1.1× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.152 (0.178) |  |
|  |  | `fastpipo_supervision` | 0.133 (0.15) | 3.9× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 0.525 (0.583) |  |
| 2160x3840 | unchecked | `fastpipo_sahi` | 0.201 (0.223) | 1.5× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.299 (0.327) |  |
|  |  | `fastpipo_supervision` | 0.199 (0.227) | 6.7× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 1.34 (1.45) |  |
| 4320x7680 | unchecked | `fastpipo_sahi` | 0.39 (0.429) | 1.9× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.727 (0.815) |  |
|  |  | `fastpipo_supervision` | 0.418 (0.463) | 9.6× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 4.01 (4.23) |  |

### top_down.full.synthetic (postprocess)

Load average 1.7 → 1.8; GPU 0: idle processes of other programs (4, 4642 MiB).

fpp.top_down_crop + Preprocessor against rtmlib's per-box preprocess and transformers' VitPoseImageProcessor; decode_simcc against rtmlib's per-box RTMPose.postprocess; decode_vitpose (both rules) against ViTPose.postprocess and keypoints_from_heatmaps per box; decode_rtmo against RTMO.postprocess. The rtmlib rule of decode_vitpose calls cv2.GaussianBlur once per map, as rtmlib does, and that blur is most of its time; at one box the fixed cost of a call is the rest, so the one-box rows gain least.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rtmlib input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` | 1.01 (1.08) | 1.8× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 1.83 (1.87) |  |
| transformers input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` | 1.49 (1.54) | 5.4× vs `transformers_processor` |
|  |  | `transformers_processor` | 8.02 (8.49) |  |
| rtmlib input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` | 4.37 (4.45) | 2.6× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 11.5 (12.1) |  |
| transformers input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` | 8.04 (8.83) | 6.5× vs `transformers_processor` |
|  |  | `transformers_processor` | 52 (54.4) |  |
| rtmlib input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` | 14.1 (14.8) | 3.0× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 42 (43.3) |  |
| transformers input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` | 27.1 (27.4) | 7.5× vs `transformers_processor` |
|  |  | `transformers_processor` | 204 (207) |  |
| rtmlib input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` | 53.3 (55.9) | 3.1× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 165 (168) |  |
| transformers input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` | 96.8 (102) | 8.8× vs `transformers_processor` |
|  |  | `transformers_processor` | 851 (868) |  |
| decode_simcc N=1, K=133 | unchecked | `fastpipo_decode_simcc` | 0.373 (0.39) | 0.9× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 0.338 (0.357) |  |
| decode_simcc N=8, K=133 | unchecked | `fastpipo_decode_simcc` | 1.49 (1.54) | 1.0× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.51 (1.58) |  |
| decode_simcc N=32, K=133 | unchecked | `fastpipo_decode_simcc` | 5.14 (5.52) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 5.72 (7.6) |  |
| decode_simcc N=128, K=133 | unchecked | `fastpipo_decode_simcc` | 19.5 (19.7) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 20.9 (21.4) |  |
| decode_vitpose rtmlib rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 1.25 (1.34) | 0.9× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.17 (1.19) |  |
| decode_vitpose transformers rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 1.34 (1.41) | 2.0× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 2.67 (2.8) |  |
| decode_vitpose rtmlib rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 6.26 (6.56) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 6.73 (7.27) |  |
| decode_vitpose transformers rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 7.13 (7.39) | 2.6× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 18.4 (20.5) |  |
| decode_vitpose rtmlib rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 22.8 (23.2) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 25.5 (26.3) |  |
| decode_vitpose transformers rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` | 26.3 (27.7) | 2.8× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 72.3 (73.1) |  |
| decode_rtmo N=2000, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` | 1.2 (1.32) | 8.0× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 9.61 (10.1) |  |
| decode_rtmo N=8400, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` | 6.54 (6.78) | 4.4× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 28.8 (30.6) |  |

### top_down.kernel.synthetic (kernel)

Load average 1.8 → 1.7; GPU 0: idle processes of other programs (4, 4642 MiB).

The C++ kernels against what they replace: row_argmax against np.argmax + np.amax on SimCC rows, gaussian_reflect against scipy.ndimage.gaussian_filter per map, rtmlib_nms against rtmlib's nms.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| row_argmax 136 rows x 384 | unchecked | `fastpipo_core_row_argmax` | 0.102 (0.109) | 1.4× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 0.142 (0.154) |  |
| row_argmax 4256 rows x 384 | unchecked | `fastpipo_core_row_argmax` | 1.47 (1.52) | 1.4× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 2.04 (2.12) |  |
| gaussian_reflect 136 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` | 3.21 (3.39) | 4.3× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 13.7 (14.1) |  |
| gaussian_reflect 1064 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` | 25 (26.7) | 4.2× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 104 (106) |  |
| rtmlib_nms N=2000 | unchecked | `fastpipo_core_rtmlib_nms` | 6.2 (6.47) | 7.2× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 44.4 (45.5) |  |
| rtmlib_nms N=8400 | unchecked | `fastpipo_core_rtmlib_nms` | 58 (58.7) | 3.0× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 171 (174) |  |

### ultralytics.e2e.mosaic (end to end)

Load average 1.1 → 1.9; GPU 0: idle processes of other programs (4, 4642 MiB).

model.predict(mosaic, tile=640) with and without the FastPiPo shim registered, on mosaics of the densest 1920x1080 VisDrone validation images (2x2 = 3840x2160, 3x3 = 5760x3240), real detections from a VisDrone-trained model, on --device (run it on a GPU and on the CPU). Ultralytics' own merge is a small part of predict, so the swap gives no gain end to end. Do not pitch this as faster. fastpipo_merge_ms_mean is the time spent inside the merge call.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 2x2 mosaic 3840x2160 device=cuda:0 | equal | `fastpipo_registered` | 356 (358) | 1.0× vs `ultralytics` |
|  |  | `ultralytics` | 349 (353) |  |
| | | extra | `{"fastpipo_registered_merge_ms_mean": 5.510959463814895, "raw_rows_per_predict": 1258.0, "ultralytics_merge_ms_mean": 2.1454067900776863}` | |
| 3x3 mosaic 5760x3240 device=cuda:0 | equal | `fastpipo_registered` | 845 (850) | 1.0× vs `ultralytics` |
|  |  | `ultralytics` | 836 (842) |  |
| | | extra | `{"fastpipo_registered_merge_ms_mean": 11.366378826399645, "raw_rows_per_predict": 2788.0, "ultralytics_merge_ms_mean": 2.996379199127356}` | |

### ultralytics.kernel.synthetic (kernel)

Load average 1.0 → 1.0; GPU 0: idle processes of other programs (4, 4642 MiB).

The fragment test (which boxes a tile window cut) against the reference's N x T broadcast expression in NumPy.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform N=1625 T=32 | equal | `fastpipo_core_tile_fragments` | 0.0666 (0.0853) | 12.0× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 0.8 (3.01)† |  |
| uniform N=8237 T=32 | equal | `fastpipo_core_tile_fragments` | 0.164 (0.171) | 19.3× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 3.17 (3.28) |  |
| uniform N=32950 T=32 | equal | `fastpipo_core_tile_fragments` | 0.494 (0.533) | 25.1× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 12.4 (13.2) |  |
| clustered N=1832 T=32 | equal | `fastpipo_core_tile_fragments` | 0.0674 (0.0743) | 12.2× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 0.821 (0.851) |  |
| clustered N=9138 T=32 | equal | `fastpipo_core_tile_fragments` | 0.17 (0.179) | 18.8× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 3.21 (3.38) |  |
| clustered N=35986 T=32 | equal | `fastpipo_core_tile_fragments` | 0.526 (0.57) | 21.9× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 11.5 (14.5) |  |

### ultralytics.postprocess.synthetic (postprocess)

Load average 2.1 → 2.4; GPU 0: idle processes of other programs (4, 4642 MiB).

fpp.merge_tiles(semantics='ultralytics') on arrays and the shim on torch payloads against ops.merge_tiles on the same payloads (torch default threads and one thread). Synthetic scenes where 12 to 14 % of the boxes are cut by a window edge ; synthetic only, and the merge is a small part of a real predict call.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform N=1625 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 1.8 (1.93) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 3.33 (3.51) | 1.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 4.94 (5.1) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=1625 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 1.7 (1.82) | 3.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 3.28 (4.62) | 1.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 6.02 (6.24) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=3356 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 4.21 (4.3) | 2.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 5.79 (5.98) | 1.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 10.4 (10.9) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=3356 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 4.23 (4.74) | 3.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 5.7 (6.12) | 2.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 13.3 (15.8) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=8237 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 16.1 (16.7) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 18.1 (18.4) | 2.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 38.1 (39.2) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=8237 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 16.2 (16.6) | 2.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 17.6 (18.4) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 42.4 (51.5) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=32950 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 202 (224) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 202 (227) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 553 (564) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=32950 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 202 (210) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 209 (219) | 2.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 539 (564) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=1832 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 1.79 (1.88) | 2.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 3.42 (3.53) | 1.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 5.16 (5.31) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=1832 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 1.81 (1.89) | 3.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 3.36 (3.48) | 2.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 7.13 (10.1) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=3536 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 4.05 (4.21) | 2.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 5.65 (5.89) | 1.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 10.4 (10.6) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=3536 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 4.09 (4.26) | 3.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 5.71 (5.85) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 13.6 (16.2) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=9138 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 18.1 (18.9) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 19.9 (20.3) | 2.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 43.6 (44.4) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=9138 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 18.4 (19) | 2.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 20 (22.2) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 48.1 (100) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=35986 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` | 221 (223) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 223 (234) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 626 (642) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=35986 T=32, torch threads 32 | equal | `fastpipo_merge_tiles_arrays` | 216 (224) | 2.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` | 229 (242) | 2.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 610 (618) |  |
| | | extra | `{"kept": 300}` | |
