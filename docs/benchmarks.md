# Benchmark results

All numbers on this page come from **a single machine** per run (named in each run's header) and are **not final**: one
machine, one small set of models and inputs, medians of a few to a few dozen runs. Synthetic sets are not evidence about real data. Every number carries its level: *kernel* is the algorithm core,
*postprocess* is the whole post-processing call, *end to end* includes model inference. Every FastPiPo variant is timed
at 1 thread and at a second thread count (each row says which; FastPiPo's default is 1 thread); thread counts of the
references are in each run header. Inputs and their licenses: [`DATA.md`](../benchmarks/DATA.md). A `†` marks a case
whose p95 is more than three times its median (a noisy measurement). The sentence under a benchmark's heading is its
current description from the registry; the table is what this run measured.

Make a run with `python benchmarks/run.py run --suite quick` (CPU, about ten minutes, no downloads) or `--suite full`
(needs a GPU and the inputs of `python benchmarks/run.py fetch --all`), then `python benchmarks/run.py page <run directory>`.


## Run `v0.25`

- machine: Google Colab, T4 High-RAM runtime: Intel(R) Xeon(R) CPU @ 2.00GHz, 8 logical CPUs, 51.0 GiB memory, GPU Tesla T4, Linux x86_64, Python 3.12.3
- FastPiPo 0.24.0 (commit f1cc3fe); mode `full`, device `cuda:0`
- libraries: fastpipo 0.24.0, numba 0.68.1, numpy 2.5.5, powerboxes 0.3.1, sahi 0.16.0, shapely 2.2.0, supervision 0.34.2, torch 2.16.0, torchvision 0.29.2, ultralytics 8.4.254
- threads: FastPiPo 1 and 4 (4 physical cores available), numba 8, torch 4; load average 1.1 at the start, 1.3 at the end
- inputs: `visdrone-det-val` (abeea063037e), `visdrone-yolo26n` (22bce564cd5e), `visdrone-val-ranking` (?), `actionformer` (61ea7eb9308a), `thumos14-i3d-features` (97fd1147641c), `thumos14-actionformer-checkpoint` (e028f7e48771), `dota-captures` (?), `dota-v1` (59e84c52a8e7), `yolo26n-obb` (6f51c78197aa), `yolov8m-seg` (51fa7e5ef385), `visdrone-captures` (?), `dota8` (6f901955660f), `visdrone-mosaic-2x2` (?), `visdrone-mosaic-4x4` (?), `rtmlib-wheel` (ba932b25f7d2), `monai-lung-nodule-bundle` (b5e79231466a), `luna16-fold0-val` (?), `luna16-datasplit` (0b7cfeae77cf)
- rerun: `masks.e2e.inference_slicer` at 2026-12-25 16:12 UTC (FastPiPo 0.25.0, commit ad3f581)
- rerun: `fusion.nd.e2e.luna16` at 2026-12-25 16:14 UTC (FastPiPo 0.25.0, commit ad3f581)
- rerun: `fusion.with_fusion.synthetic` at 2026-12-26 08:16 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `merge.supervision_filters.synthetic` at 2026-12-26 08:17 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `masks.postprocess.sahi_dropin` at 2026-12-26 08:22 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `masks.window.synthetic` at 2026-12-26 08:23 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `overhead.call.synthetic` at 2026-12-26 08:24 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.hbb.kernel.synthetic` at 2026-12-26 08:42 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.hbb.postprocess.ensemble_boxes` at 2026-12-26 08:49 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.hbb.postprocess.supervision` at 2026-12-26 08:55 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.nd.kernel.wbf` at 2026-12-26 09:02 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.nd.postprocess.wbf` at 2026-12-26 09:03 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.oriented.kernel.soft_nms` at 2026-12-26 09:05 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.oriented.postprocess.soft_nms` at 2026-12-26 09:06 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.oriented.postprocess.wbf` at 2026-12-26 09:08 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `masks.e2e.inference_slicer` at 2026-12-26 09:10 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `tiling.inference_slicer.supervision` at 2026-12-26 09:13 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.hbb.e2e.slicer` at 2026-12-26 09:25 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.hbb.e2e.tta` at 2026-12-26 09:28 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `obb.kernel.dota` at 2026-12-26 09:30 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `obb.postprocess.dota` at 2026-12-26 09:39 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `obb.e2e.dota` at 2026-12-26 09:46 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.oriented.e2e.slicer` at 2026-12-26 09:57 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.oriented.e2e.tta` at 2026-12-26 10:04 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)
- rerun: `fusion.nd.e2e.thumos14` at 2026-12-26 10:09 UTC (FastPiPo 0.25.0, commit dc1bd12, sahi 0.18.0, ultralytics 8.4.259)

### fusion.hbb.e2e.slicer (end to end)

Load average 1.0 → 1.3; GPU 0: alone.

InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's soft-NMS / WBF on the densest val images; slicer_none is the slicer alone and fpp_tiles_wbf is the array-native path (tile loop plus merge_tiles(method='wbf'), no Detections).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02200_d_0000032 | equal | `slicer_none` | 59.6 (61) |  |
|  |  | `slicer_sv_soft` | 192 (195) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 61.3 (61.6) | 3.1× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 61.1 (61.8) | 3.1× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 106 (111) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 61 (62.7) | 1.7× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 60.9 (61.1) | 1.7× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 58.8 (59) | 1.8× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 58.7 (58.8) | 1.8× vs `slicer_sv_wbf` |
| 0000295_02400_d_0000033 | equal | `slicer_none` | 59.3 (59.6) |  |
|  |  | `slicer_sv_soft` | 174 (183) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 60.9 (61.4) | 2.9× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 60.9 (61.2) | 2.9× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 104 (116) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 60.8 (61.3) | 1.7× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 60.7 (61) | 1.7× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 58.7 (58.9) | 1.8× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 58.5 (58.8) | 1.8× vs `slicer_sv_wbf` |
| 0000295_02000_d_0000031 | equal | `slicer_none` | 55.1 (55.8) |  |
|  |  | `slicer_sv_soft` | 152 (159) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 56.8 (57.9) | 2.7× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 56.7 (57) | 2.7× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 93.2 (95.1) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 56.5 (57.3) | 1.6× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 56.4 (57.2) | 1.7× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 54.6 (55) | 1.7× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 54.5 (54.6) | 1.7× vs `slicer_sv_wbf` |
| 0000295_01800_d_0000030 | equal | `slicer_none` | 52.4 (52.6) |  |
|  |  | `slicer_sv_soft` | 127 (131) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 54.5 (54.8) | 2.3× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 54.4 (55.1) | 2.3× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 84.7 (91.4) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 53.8 (53.9) | 1.6× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 53.8 (54.1) | 1.6× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 51.5 (52.7) | 1.6× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 51.5 (52.2) | 1.6× vs `slicer_sv_wbf` |
| 0000291_05201_d_0000893 | equal | `slicer_none` | 52.6 (54.3) |  |
|  |  | `slicer_sv_soft` | 98.9 (99.8) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 54.2 (55.3) | 1.8× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 54.3 (55.6) | 1.8× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 75.4 (77.6) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 53.5 (54.2) | 1.4× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 53.7 (54.1) | 1.4× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 51.7 (52.1) | 1.5× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 51.8 (51.9) | 1.5× vs `slicer_sv_wbf` |
| 0000295_01600_d_0000029 | equal | `slicer_none` | 49.4 (49.7) |  |
|  |  | `slicer_sv_soft` | 98.9 (100) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 50.9 (51.5) | 1.9× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 50.4 (51.9) | 2.0× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 72.9 (73.7) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 50.3 (51.8) | 1.4× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 50.4 (50.7) | 1.4× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 48.5 (48.8) | 1.5× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 48.4 (48.8) | 1.5× vs `slicer_sv_wbf` |
| 0000291_01201_d_0000874 | equal | `slicer_none` | 46.6 (46.8) |  |
|  |  | `slicer_sv_soft` | 68.8 (71.5) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 47.5 (48.5) | 1.4× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 47.3 (47.8) | 1.5× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 62.3 (66.6) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 47.5 (47.9) | 1.3× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 47.5 (47.9) | 1.3× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 45.7 (45.9) | 1.4× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 45.8 (45.9) | 1.4× vs `slicer_sv_wbf` |
| 0000295_01400_d_0000028 | equal | `slicer_none` | 47.1 (47.5) |  |
|  |  | `slicer_sv_soft` | 82.4 (84.9) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 48.2 (49) | 1.7× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 48.2 (49.7) | 1.7× vs `slicer_sv_soft` |
|  |  | `slicer_sv_wbf` | 70.5 (71.2) |  |
|  |  | `slicer_fpp_wbf` (1 thread) | 48.3 (48.9) | 1.5× vs `slicer_sv_wbf` |
|  |  | `slicer_fpp_wbf` (4 threads) | 48.2 (48.7) | 1.5× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (1 thread) | 46.2 (46.4) | 1.5× vs `slicer_sv_wbf` |
|  |  | `fpp_tiles_wbf` (4 threads) | 46.2 (46.5) | 1.5× vs `slicer_sv_wbf` |

### fusion.hbb.e2e.tta (end to end)

Load average 1.0 → 1.1; GPU 0: alone.

Three-pass test-time augmentation (original, horizontal flip, resize by 1.25) with a VisDrone-trained model on the densest val images, fused with the drop-in against ensemble-boxes; tta_infer is the inference alone and the tta_post_* rows are the fusion alone. End to end the gain is small unless boxes are many.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02200_d_0000032 | equal | `tta_infer` | 74.9 (76.7) |  |
|  |  | `tta_ref_wbf` | 100 (105) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 76.5 (76.9) | 1.3× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 76.2 (78.7) | 1.3× vs `tta_ref_wbf` |
| 0000295_02200_d_0000032:fusion_only | unchecked | `tta_post_ref_wbf` | 25.2 (25.7) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.64 (1.86) | 15.3× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.8 (2.13) | 14.0× vs `tta_post_ref_wbf` |
| 0000295_02400_d_0000033 | equal | `tta_infer` | 75.1 (77.7) |  |
|  |  | `tta_ref_wbf` | 99.2 (101) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 75.9 (78.6) | 1.3× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 76.4 (77.9) | 1.3× vs `tta_ref_wbf` |
| 0000295_02400_d_0000033:fusion_only | unchecked | `tta_post_ref_wbf` | 23.9 (24.2) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.73 (1.78) | 13.8× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.73 (1.8) | 13.8× vs `tta_post_ref_wbf` |
| 0000295_02000_d_0000031 | equal | `tta_infer` | 74.9 (75.9) |  |
|  |  | `tta_ref_wbf` | 93.3 (94.5) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 75.7 (76.1) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 76.2 (77.2) | 1.2× vs `tta_ref_wbf` |
| 0000295_02000_d_0000031:fusion_only | unchecked | `tta_post_ref_wbf` | 18.2 (18.7) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.5 (1.64) | 12.1× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.44 (1.52) | 12.6× vs `tta_post_ref_wbf` |
| 0000295_01800_d_0000030 | equal | `tta_infer` | 73.7 (75.1) |  |
|  |  | `tta_ref_wbf` | 90.2 (90.5) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 75.7 (76.2) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 75 (77.3) | 1.2× vs `tta_ref_wbf` |
| 0000295_01800_d_0000030:fusion_only | unchecked | `tta_post_ref_wbf` | 16.4 (17) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.41 (1.48) | 11.7× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.49 (1.64) | 11.0× vs `tta_post_ref_wbf` |
| 0000291_05201_d_0000893 | equal | `tta_infer` | 71.8 (75.4) |  |
|  |  | `tta_ref_wbf` | 86.9 (88.6) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 73.2 (73.6) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 73.3 (73.6) | 1.2× vs `tta_ref_wbf` |
| 0000291_05201_d_0000893:fusion_only | unchecked | `tta_post_ref_wbf` | 14.4 (14.9) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.38 (1.52) | 10.4× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.43 (1.57) | 10.1× vs `tta_post_ref_wbf` |
| 0000295_01600_d_0000029 | equal | `tta_infer` | 73.7 (74.1) |  |
|  |  | `tta_ref_wbf` | 87.8 (91) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 75.3 (77.4) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 74.6 (75.8) | 1.2× vs `tta_ref_wbf` |
| 0000295_01600_d_0000029:fusion_only | unchecked | `tta_post_ref_wbf` | 13.8 (14.3) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.34 (1.48) | 10.3× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.31 (1.44) | 10.5× vs `tta_post_ref_wbf` |
| 0000291_01201_d_0000874 | equal | `tta_infer` | 71.7 (74) |  |
|  |  | `tta_ref_wbf` | 84.8 (88) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 73.4 (75) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 73 (78) | 1.2× vs `tta_ref_wbf` |
| 0000291_01201_d_0000874:fusion_only | unchecked | `tta_post_ref_wbf` | 13 (14.1) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.16 (1.32) | 11.2× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.21 (1.36) | 10.7× vs `tta_post_ref_wbf` |
| 0000295_01400_d_0000028 | equal | `tta_infer` | 74.1 (75.9) |  |
|  |  | `tta_ref_wbf` | 87.1 (89.8) |  |
|  |  | `tta_fpp_wbf` (1 thread) | 75.1 (76.1) | 1.2× vs `tta_ref_wbf` |
|  |  | `tta_fpp_wbf` (4 threads) | 75.1 (76.9) | 1.2× vs `tta_ref_wbf` |
| 0000295_01400_d_0000028:fusion_only | unchecked | `tta_post_ref_wbf` | 13 (13.4) |  |
|  |  | `tta_post_fpp_wbf` (1 thread) | 1.15 (1.26) | 11.3× vs `tta_post_ref_wbf` |
|  |  | `tta_post_fpp_wbf` (4 threads) | 1.25 (1.29) | 10.4× vs `tta_post_ref_wbf` |

### fusion.hbb.kernel.synthetic (kernel)

Load average 1.1 → 1.3; GPU 0: alone.

The cores of soft-NMS and NMS against the reference kernels (numba cpu_soft_nms_float, nms_float_fast, supervision's IoU matrix plus decay) on synthetic 3-model lists and clustered boxes. The WBF and NMW kernels have no separable reference kernel. Synthetic sets are not evidence about real data. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| ensemble_lists_500 | unchecked | `kernel_ref_eb_soft` | 12.4 (16.1) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 0.494 (0.524) | 25.0× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 0.493 (0.609) | 25.1× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 0.741 (0.83) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.188 (0.213) | 3.9× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 0.188 (0.205) | 3.9× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 19.7 (20.6) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 0.45 (0.51) | 43.7× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 0.428 (0.469) | 45.9× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.39 (0.416) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 0.391 (0.432) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.366 (0.393) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 0.373 (0.426) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.369 (0.393) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 0.378 (0.405) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_1000 | unchecked | `kernel_ref_eb_soft` | 25.9 (27.7) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 0.958 (1.17) | 27.0× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 1 (1.03) | 25.8× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 1.99 (2.28) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.324 (0.337) | 6.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 0.323 (0.392) | 6.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 54.8 (57.4) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 0.926 (1.07) | 59.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 0.887 (1.03) | 61.8× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.643 (0.666) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 0.643 (0.689) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.614 (0.644) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 0.607 (0.789) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.6 (0.622) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 0.608 (0.688) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_2000 | unchecked | `kernel_ref_eb_soft` | 57.8 (68.6) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 2.29 (2.57) | 25.2× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 2.27 (2.37) | 25.4× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 6.06 (6.42) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.581 (0.621) | 10.4× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 0.584 (0.641) | 10.4× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 179 (185) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 2.33 (2.58) | 76.9× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 2.26 (2.42) | 79.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 1.19 (1.32) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 1.21 (1.26) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 1.1 (1.22) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 1.1 (1.18) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 1.1 (1.19) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 1.1 (1.18) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_5000 | unchecked | `kernel_ref_eb_soft` | 192 (200) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 9.47 (9.87) | 20.3× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 9.48 (10) | 20.3× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 30.7 (35.9) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 1.78 (2.01) | 17.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 1.73 (1.92) | 17.8× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.09e+03 (1.12e+03) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 10.2 (10.6) | 107.0× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 10.2 (10.8) | 106.7× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 3.38 (3.57) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 3.4 (3.62) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 3.01 (3.24) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 3.04 (3.61) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 3.21 (3.49) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 3.29 (3.73) |  |
| | | extra | `{"skipped": {}}` | |
| ensemble_lists_20000 | unchecked | `kernel_ref_eb_soft` | 1.61e+03 (1.66e+03) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 169 (175) | 9.6× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 109 (113) | 14.8× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 379 (379) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 14.3 (15.4) | 26.5× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 5.67 (6.99) | 66.9× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.66e+04 (1.67e+04) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 139 (147) | 119.4× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 78.7 (85) | 210.4× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 23.6 (24) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 8.62 (8.74) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 20.6 (20.9) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 7.76 (7.81) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 23.2 (24) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 8.01 (8.06) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_500 | unchecked | `kernel_ref_eb_soft` | 12.6 (13.7) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 0.497 (0.56) | 25.3× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 0.497 (0.579) | 25.3× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 0.742 (0.929) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.19 (0.238) | 3.9× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 0.188 (0.204) | 3.9× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 14.8 (15.4) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 0.446 (0.473) | 33.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 0.457 (0.485) | 32.3× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.369 (0.409) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 0.371 (0.415) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.361 (0.385) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 0.351 (0.399) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.35 (0.364) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 0.362 (0.39) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_1000 | unchecked | `kernel_ref_eb_soft` | 26.7 (30.2) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 0.938 (1.02) | 28.5× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 0.9 (1) | 29.7× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 1.94 (2.16) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.31 (0.315) | 6.3× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 0.3 (0.342) | 6.5× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 43.8 (46.1) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 0.833 (0.906) | 52.7× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 0.857 (0.986) | 51.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 0.587 (0.643) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 0.591 (0.627) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 0.559 (0.668) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 0.556 (0.595) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 0.566 (0.578) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 0.566 (0.613) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_2000 | unchecked | `kernel_ref_eb_soft` | 58.9 (63.4) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 2.39 (2.72) | 24.7× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 2.33 (2.5) | 25.2× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 6.23 (6.67) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 0.594 (0.631) | 10.5× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 0.595 (0.646) | 10.5× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 176 (181) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 2.3 (2.6) | 76.5× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 2.37 (2.43) | 74.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 1.15 (1.27) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 1.13 (1.24) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 1.03 (1.1) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 1.04 (1.25) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 1.07 (1.21) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 1.09 (1.16) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_5000 | unchecked | `kernel_ref_eb_soft` | 190 (201) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 9.69 (10.1) | 19.6× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 9.56 (10.9) | 19.8× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 30.6 (31.2) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 1.72 (1.93) | 17.8× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 1.79 (1.97) | 17.2× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.09e+03 (1.12e+03) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 9.82 (11.2) | 111.1× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 9.64 (10.5) | 113.2× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 3.41 (3.81) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 3.39 (3.84) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 3.08 (3.36) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 3 (3.34) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 3.32 (3.5) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 3.34 (3.56) |  |
| | | extra | `{"skipped": {}}` | |
| clustered_20000 | unchecked | `kernel_ref_eb_soft` | 1.59e+03 (1.6e+03) |  |
|  |  | `kernel_fpp_eb_soft` (1 thread) | 136 (151) | 11.7× vs `kernel_ref_eb_soft` |
|  |  | `kernel_fpp_eb_soft` (4 threads) | 104 (104) | 15.4× vs `kernel_ref_eb_soft` |
|  |  | `kernel_ref_eb_nms` | 391 (412) |  |
|  |  | `kernel_fpp_eb_nms` (1 thread) | 13.7 (13.7) | 28.6× vs `kernel_ref_eb_nms` |
|  |  | `kernel_fpp_eb_nms` (4 threads) | 5.1 (6.01) | 76.8× vs `kernel_ref_eb_nms` |
|  |  | `kernel_sv_soft` | 1.64e+04 (1.64e+04) |  |
|  |  | `kernel_fpp_sv_soft` (1 thread) | 119 (129) | 138.0× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_sv_soft` (4 threads) | 82.7 (88.2) | 198.3× vs `kernel_sv_soft` |
|  |  | `kernel_fpp_wbf_eb` (1 thread) | 22 (22.1) |  |
|  |  | `kernel_fpp_wbf_eb` (4 threads) | 8.1 (9.88) |  |
|  |  | `kernel_fpp_nmw` (1 thread) | 19.6 (19.9) |  |
|  |  | `kernel_fpp_nmw` (4 threads) | 7.3 (7.95) |  |
|  |  | `kernel_fpp_wbf_sv` (1 thread) | 21.5 (21.5) |  |
|  |  | `kernel_fpp_wbf_sv` (4 threads) | 7.82 (7.88) |  |
| | | extra | `{"skipped": {}}` | |

### fusion.hbb.postprocess.ensemble_boxes (postprocess)

Load average 1.0 → 1.3; GPU 0: alone.

fastpipo.ensemble_boxes (the drop-in, bit for bit) against ensemble-boxes 1.0.11 on synthetic 3-model lists and clustered boxes split across 3 models. NMW gains most because the reference is quadratic. NMS is included for completeness (powerboxes is the NMS baseline in the merge suite).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| wbf/ensemble_lists_500 | equal | `post_ref` | 8.22 (11.1) |  |
|  |  | `post_fpp` (1 thread) | 0.919 (1.18) | 8.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.926 (1.19) | 8.9× vs `post_ref` |
| nmw/ensemble_lists_500 | equal | `post_ref` | 18.3 (19.6) |  |
|  |  | `post_fpp` (1 thread) | 0.851 (0.945) | 21.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.82 (0.886) | 22.3× vs `post_ref` |
| soft_nms/ensemble_lists_500 | equal | `post_ref` | 12.8 (13.3) |  |
|  |  | `post_fpp` (1 thread) | 0.869 (0.917) | 14.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.846 (1.09) | 15.1× vs `post_ref` |
| nms/ensemble_lists_500 | equal | `post_ref` | 1.34 (1.44) |  |
|  |  | `post_fpp` (1 thread) | 0.716 (0.742) | 1.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.733 (0.829) | 1.8× vs `post_ref` |
| wbf_experimental/ensemble_lists_500 | equal | `post_ref` | 7.2 (9.76) |  |
|  |  | `post_fpp` (1 thread) | 1.83 (1.98) | 3.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.77 (1.88) | 4.1× vs `post_ref` |
| wbf/ensemble_lists_1000 | equal | `post_ref` | 16.6 (18.8) |  |
|  |  | `post_fpp` (1 thread) | 1.34 (1.46) | 12.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.39 (1.49) | 11.9× vs `post_ref` |
| nmw/ensemble_lists_1000 | equal | `post_ref` | 62 (62.9) |  |
|  |  | `post_fpp` (1 thread) | 1.26 (1.39) | 49.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.29 (1.46) | 47.9× vs `post_ref` |
| soft_nms/ensemble_lists_1000 | equal | `post_ref` | 26.8 (28.1) |  |
|  |  | `post_fpp` (1 thread) | 1.41 (1.53) | 19.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.42 (1.53) | 18.8× vs `post_ref` |
| nms/ensemble_lists_1000 | equal | `post_ref` | 2.62 (3.3) |  |
|  |  | `post_fpp` (1 thread) | 0.988 (1.03) | 2.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.91 (1) | 2.9× vs `post_ref` |
| wbf_experimental/ensemble_lists_1000 | equal | `post_ref` | 21.6 (22.3) |  |
|  |  | `post_fpp` (1 thread) | 2.64 (2.81) | 8.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.66 (2.87) | 8.1× vs `post_ref` |
| wbf/ensemble_lists_2000 | equal | `post_ref` | 33.4 (37.1) |  |
|  |  | `post_fpp` (1 thread) | 1.95 (2.16) | 17.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.01 (2.07) | 16.6× vs `post_ref` |
| nmw/ensemble_lists_2000 | equal | `post_ref` | 225 (232) |  |
|  |  | `post_fpp` (1 thread) | 1.94 (2.22) | 116.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.88 (1.99) | 119.3× vs `post_ref` |
| soft_nms/ensemble_lists_2000 | equal | `post_ref` | 58.9 (61.5) |  |
|  |  | `post_fpp` (1 thread) | 2.76 (3.04) | 21.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.73 (2.92) | 21.5× vs `post_ref` |
| nms/ensemble_lists_2000 | equal | `post_ref` | 6.92 (7.32) |  |
|  |  | `post_fpp` (1 thread) | 1.35 (1.45) | 5.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.37 (1.43) | 5.0× vs `post_ref` |
| wbf_experimental/ensemble_lists_2000 | equal | `post_ref` | 63.5 (66) |  |
|  |  | `post_fpp` (1 thread) | 4.6 (4.83) | 13.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.69 (4.85) | 13.5× vs `post_ref` |
| wbf/ensemble_lists_5000 | equal | `post_ref` | 93.1 (104) |  |
|  |  | `post_fpp` (1 thread) | 4.47 (4.82) | 20.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.48 (5.05) | 20.8× vs `post_ref` |
| nmw/ensemble_lists_5000 | equal | `post_ref` | 1.33e+03 (1.34e+03) |  |
|  |  | `post_fpp` (1 thread) | 4.39 (4.45) | 302.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.35 (4.48) | 305.4× vs `post_ref` |
| soft_nms/ensemble_lists_5000 | equal | `post_ref` | 191 (202) |  |
|  |  | `post_fpp` (1 thread) | 10.2 (11.2) | 18.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.1 (10.9) | 18.8× vs `post_ref` |
| nms/ensemble_lists_5000 | equal | `post_ref` | 31.6 (32.6) |  |
|  |  | `post_fpp` (1 thread) | 2.97 (3.27) | 10.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.96 (3.08) | 10.7× vs `post_ref` |
| wbf_experimental/ensemble_lists_5000 | equal | `post_ref` | 351 (370) |  |
|  |  | `post_fpp` (1 thread) | 11.7 (12.5) | 29.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 11.7 (12.4) | 30.1× vs `post_ref` |
| wbf/ensemble_lists_20000 | equal | `post_ref` | 532 (548) |  |
|  |  | `post_fpp` (1 thread) | 25.1 (27.5) | 21.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 11.2 (12.9) | 47.5× vs `post_ref` |
| nmw/ensemble_lists_20000 | equal | `post_ref` | 1.99e+04 (2e+04) |  |
|  |  | `post_fpp` (1 thread) | 22.6 (25.3) | 881.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.4 (11.7) | 1913.1× vs `post_ref` |
| soft_nms/ensemble_lists_20000 | equal | `post_ref` | 1.55e+03 (1.6e+03) |  |
|  |  | `post_fpp` (1 thread) | 161 (165) | 9.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 109 (114) | 14.3× vs `post_ref` |
| nms/ensemble_lists_20000 | equal | `post_ref` | 379 (384) |  |
|  |  | `post_fpp` (1 thread) | 18 (19.3) | 21.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 9.56 (9.95) | 39.7× vs `post_ref` |
| wbf/clustered_500 | equal | `post_ref` | 8.41 (10.5) |  |
|  |  | `post_fpp` (1 thread) | 0.914 (1.03) | 9.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.901 (0.97) | 9.3× vs `post_ref` |
| nmw/clustered_500 | equal | `post_ref` | 18.8 (20) |  |
|  |  | `post_fpp` (1 thread) | 0.842 (0.921) | 22.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.87 (0.943) | 21.7× vs `post_ref` |
| soft_nms/clustered_500 | equal | `post_ref` | 12.9 (13.9) |  |
|  |  | `post_fpp` (1 thread) | 0.863 (0.942) | 15.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.945 (1.1) | 13.7× vs `post_ref` |
| nms/clustered_500 | equal | `post_ref` | 1.36 (1.52) |  |
|  |  | `post_fpp` (1 thread) | 0.711 (0.783) | 1.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.75 (0.912) | 1.8× vs `post_ref` |
| wbf_experimental/clustered_500 | equal | `post_ref` | 7.3 (8.19) |  |
|  |  | `post_fpp` (1 thread) | 1.72 (1.89) | 4.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.81 (1.89) | 4.0× vs `post_ref` |
| wbf/clustered_1000 | equal | `post_ref` | 16.9 (18.1) |  |
|  |  | `post_fpp` (1 thread) | 1.31 (1.5) | 12.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.3 (1.46) | 13.0× vs `post_ref` |
| nmw/clustered_1000 | equal | `post_ref` | 60.3 (62.5) |  |
|  |  | `post_fpp` (1 thread) | 1.19 (1.37) | 50.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.19 (1.33) | 50.5× vs `post_ref` |
| soft_nms/clustered_1000 | equal | `post_ref` | 26.6 (30.1) |  |
|  |  | `post_fpp` (1 thread) | 1.36 (1.71) | 19.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.41 (1.5) | 18.8× vs `post_ref` |
| nms/clustered_1000 | equal | `post_ref` | 2.7 (3.1) |  |
|  |  | `post_fpp` (1 thread) | 0.968 (1.04) | 2.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.962 (1.08) | 2.8× vs `post_ref` |
| wbf_experimental/clustered_1000 | equal | `post_ref` | 17 (19) |  |
|  |  | `post_fpp` (1 thread) | 2.75 (3.16) | 6.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.75 (3.05) | 6.2× vs `post_ref` |
| wbf/clustered_2000 | equal | `post_ref` | 34.2 (36.4) |  |
|  |  | `post_fpp` (1 thread) | 1.91 (2.08) | 17.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.85 (2.03) | 18.5× vs `post_ref` |
| nmw/clustered_2000 | equal | `post_ref` | 224 (227) |  |
|  |  | `post_fpp` (1 thread) | 1.84 (2.04) | 121.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.75 (1.95) | 128.1× vs `post_ref` |
| soft_nms/clustered_2000 | equal | `post_ref` | 59.2 (66.5) |  |
|  |  | `post_fpp` (1 thread) | 2.84 (3.15) | 20.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.94 (3.37) | 20.2× vs `post_ref` |
| nms/clustered_2000 | equal | `post_ref` | 7.07 (7.93) |  |
|  |  | `post_fpp` (1 thread) | 1.4 (1.54) | 5.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.39 (1.66) | 5.1× vs `post_ref` |
| wbf_experimental/clustered_2000 | equal | `post_ref` | 48.9 (51.5) |  |
|  |  | `post_fpp` (1 thread) | 4.76 (5.34) | 10.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.75 (4.92) | 10.3× vs `post_ref` |
| wbf/clustered_5000 | equal | `post_ref` | 94.3 (119) |  |
|  |  | `post_fpp` (1 thread) | 4.54 (4.86) | 20.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.5 (4.82) | 21.0× vs `post_ref` |
| nmw/clustered_5000 | equal | `post_ref` | 1.3e+03 (1.31e+03) |  |
|  |  | `post_fpp` (1 thread) | 4.15 (4.23) | 313.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.07 (4.33) | 319.1× vs `post_ref` |
| soft_nms/clustered_5000 | equal | `post_ref` | 193 (204) |  |
|  |  | `post_fpp` (1 thread) | 10.4 (12) | 18.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.6 (11) | 18.3× vs `post_ref` |
| nms/clustered_5000 | equal | `post_ref` | 32 (34.4) |  |
|  |  | `post_fpp` (1 thread) | 2.97 (3.37) | 10.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.98 (3.21) | 10.7× vs `post_ref` |
| wbf_experimental/clustered_5000 | equal | `post_ref` | 334 (348) |  |
|  |  | `post_fpp` (1 thread) | 12 (12.8) | 27.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 12 (12.7) | 27.9× vs `post_ref` |
| wbf/clustered_20000 | equal | `post_ref` | 527 (536) |  |
|  |  | `post_fpp` (1 thread) | 23.8 (24.7) | 22.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.6 (11.2) | 49.7× vs `post_ref` |
| nmw/clustered_20000 | equal | `post_ref` | 2e+04 (2e+04) |  |
|  |  | `post_fpp` (1 thread) | 22.1 (22.1) | 905.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 12.2 (12.3) | 1640.4× vs `post_ref` |
| soft_nms/clustered_20000 | equal | `post_ref` | 1.58e+03 (1.63e+03) |  |
|  |  | `post_fpp` (1 thread) | 156 (158) | 10.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 106 (107) | 15.0× vs `post_ref` |
| nms/clustered_20000 | equal | `post_ref` | 393 (407) |  |
|  |  | `post_fpp` (1 thread) | 17.4 (18) | 22.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 9.37 (10.1) | 42.0× vs `post_ref` |

### fusion.hbb.postprocess.supervision (postprocess)

Load average 1.0 → 1.2; GPU 0: alone.

fastpipo.supervision's soft-NMS and weighted-box-fusion array functions and with_soft_nms against supervision 0.34, bit for bit. supervision's soft-NMS builds an N x N matrix (many seconds at 20,000 boxes); the reference is skipped where it would need more memory than is free or take more than 60 s. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| sv_soft_array/ensemble_lists_500 | equal | `post_ref` | 15.5 (16.6) |  |
|  |  | `post_fpp` (1 thread) | 0.708 (0.802) | 21.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.716 (0.771) | 21.7× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_500 | equal | `post_ref` | 15.2 (16.5) |  |
|  |  | `post_fpp` (1 thread) | 0.762 (0.837) | 20.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.742 (0.816) | 20.5× vs `post_ref` |
| sv_wbf_array/ensemble_lists_500 | equal | `post_ref` | 12.9 (14) |  |
|  |  | `post_fpp` (1 thread) | 0.86 (0.951) | 15.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.888 (0.987) | 14.6× vs `post_ref` |
| sv_soft_array/ensemble_lists_1000 | equal | `post_ref` | 52.2 (54) |  |
|  |  | `post_fpp` (1 thread) | 1.26 (1.42) | 41.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.32 (1.42) | 39.7× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_1000 | equal | `post_ref` | 54 (56.7) |  |
|  |  | `post_fpp` (1 thread) | 1.35 (1.49) | 40.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.36 (1.56) | 39.6× vs `post_ref` |
| sv_wbf_array/ensemble_lists_1000 | equal | `post_ref` | 27 (34.4) |  |
|  |  | `post_fpp` (1 thread) | 1.14 (1.29) | 23.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.19 (1.42) | 22.7× vs `post_ref` |
| sv_soft_array/ensemble_lists_2000 | equal | `post_ref` | 176 (183) |  |
|  |  | `post_fpp` (1 thread) | 2.71 (3.25) | 64.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.7 (2.83) | 65.2× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_2000 | equal | `post_ref` | 178 (191) |  |
|  |  | `post_fpp` (1 thread) | 2.65 (2.95) | 67.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.76 (3.11) | 64.6× vs `post_ref` |
| sv_wbf_array/ensemble_lists_2000 | equal | `post_ref` | 56.7 (58.8) |  |
|  |  | `post_fpp` (1 thread) | 1.71 (2) | 33.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.75 (1.94) | 32.4× vs `post_ref` |
| sv_soft_array/ensemble_lists_5000 | equal | `post_ref` | 1.09e+03 (1.1e+03) |  |
|  |  | `post_fpp` (1 thread) | 10.8 (11.3) | 100.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.6 (11.5) | 101.9× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_5000 | equal | `post_ref` | 1.1e+03 (1.12e+03) |  |
|  |  | `post_fpp` (1 thread) | 10.7 (11) | 102.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.5 (10.8) | 104.9× vs `post_ref` |
| sv_wbf_array/ensemble_lists_5000 | equal | `post_ref` | 168 (176) |  |
|  |  | `post_fpp` (1 thread) | 4.2 (4.29) | 40.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.2 (4.49) | 40.0× vs `post_ref` |
| sv_soft_array/ensemble_lists_20000 | equal | `post_ref` | 1.63e+04 (1.63e+04) |  |
|  |  | `post_fpp` (1 thread) | 145 (154) | 112.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 85.1 (88.2) | 191.5× vs `post_ref` |
| sv_with_soft_nms/ensemble_lists_20000 | equal | `post_ref` | 1.65e+04 (1.65e+04) |  |
|  |  | `post_fpp` (1 thread) | 143 (147) | 115.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 83.1 (84.5) | 198.9× vs `post_ref` |
| sv_wbf_array/ensemble_lists_20000 | equal | `post_ref` | 980 (1.02e+03) |  |
|  |  | `post_fpp` (1 thread) | 24.4 (26.7) | 40.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.2 (10.6) | 96.1× vs `post_ref` |
| sv_soft_array/clustered_500 | equal | `post_ref` | 14.9 (16) |  |
|  |  | `post_fpp` (1 thread) | 0.73 (0.846) | 20.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.739 (0.841) | 20.1× vs `post_ref` |
| sv_with_soft_nms/clustered_500 | equal | `post_ref` | 15.4 (16.4) |  |
|  |  | `post_fpp` (1 thread) | 0.807 (0.976) | 19.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.766 (0.898) | 20.1× vs `post_ref` |
| sv_wbf_array/clustered_500 | equal | `post_ref` | 12.9 (13.5) |  |
|  |  | `post_fpp` (1 thread) | 0.81 (0.865) | 15.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.871 (0.972) | 14.8× vs `post_ref` |
| sv_soft_array/clustered_1000 | equal | `post_ref` | 44.8 (46.6) |  |
|  |  | `post_fpp` (1 thread) | 1.12 (1.25) | 40.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.14 (1.29) | 39.4× vs `post_ref` |
| sv_with_soft_nms/clustered_1000 | equal | `post_ref` | 45.9 (47) |  |
|  |  | `post_fpp` (1 thread) | 1.25 (1.38) | 36.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.24 (1.42) | 36.9× vs `post_ref` |
| sv_wbf_array/clustered_1000 | equal | `post_ref` | 26.6 (28) |  |
|  |  | `post_fpp` (1 thread) | 1.12 (1.31) | 23.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.11 (1.4) | 23.9× vs `post_ref` |
| sv_soft_array/clustered_2000 | equal | `post_ref` | 173 (175) |  |
|  |  | `post_fpp` (1 thread) | 2.57 (2.89) | 67.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.76 (3.01) | 62.6× vs `post_ref` |
| sv_with_soft_nms/clustered_2000 | equal | `post_ref` | 174 (185) |  |
|  |  | `post_fpp` (1 thread) | 2.62 (2.87) | 66.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.61 (2.94) | 66.4× vs `post_ref` |
| sv_wbf_array/clustered_2000 | equal | `post_ref` | 56.5 (59.4) |  |
|  |  | `post_fpp` (1 thread) | 1.7 (1.78) | 33.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.74 (1.82) | 32.4× vs `post_ref` |
| sv_soft_array/clustered_5000 | equal | `post_ref` | 1.07e+03 (1.1e+03) |  |
|  |  | `post_fpp` (1 thread) | 10.5 (12.9) | 102.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.1 (10.5) | 106.8× vs `post_ref` |
| sv_with_soft_nms/clustered_5000 | equal | `post_ref` | 1.08e+03 (1.08e+03) |  |
|  |  | `post_fpp` (1 thread) | 9.98 (10.4) | 107.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 9.82 (10.4) | 109.7× vs `post_ref` |
| sv_wbf_array/clustered_5000 | equal | `post_ref` | 163 (179) |  |
|  |  | `post_fpp` (1 thread) | 4.23 (4.78) | 38.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.2 (4.42) | 38.7× vs `post_ref` |
| sv_soft_array/clustered_20000 | equal | `post_ref` | 1.63e+04 (1.63e+04) |  |
|  |  | `post_fpp` (1 thread) | 120 (131) | 136.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 81 (86) | 201.2× vs `post_ref` |
| sv_with_soft_nms/clustered_20000 | equal | `post_ref` | 1.65e+04 (1.65e+04) |  |
|  |  | `post_fpp` (1 thread) | 118 (120) | 139.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 77.8 (79.5) | 211.7× vs `post_ref` |
| sv_wbf_array/clustered_20000 | equal | `post_ref` | 986 (1.07e+03) |  |
|  |  | `post_fpp` (1 thread) | 23 (24.7) | 42.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.4 (11.3) | 94.9× vs `post_ref` |

### fusion.nd.e2e.luna16 (end to end)

Load average 2.1 → 1.2; GPU 0: alone.

MONAI lung_nodule_ct_detection (3D RetinaNet, the bundle's sliding window) on the LUNA16 fold-0 validation scan with the most boxes, with flip test-time augmentation (the original and flips along x, y, z), fused with weighted_boxes_fusion_3d, with the bundle's setting and a dense one (score threshold 0.001). Inference takes over a minute, so expect NO MEASURABLE GAIN. Needs 11 GB of GPU memory. The detector's fp16 scores may tie.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| bundle_default: 28903732 | equal | `infer` | 1.58e+05 (1.58e+05) |  |
|  |  | `e2e_ref` | 1.58e+05 (1.59e+05) |  |
|  |  | `e2e_dropin` (1 thread) | 1.58e+05 (1.58e+05) | 1.0× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 1.59e+05 (1.59e+05) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 1.58e+05 (1.58e+05) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 1.58e+05 (1.58e+05) | 1.0× vs `e2e_ref` |
| bundle_default: 28903732:fusion_only | unchecked | `post_ref` | 36.5 (38.7) |  |
|  |  | `post_dropin` (1 thread) | 1.87 (1.93) | 19.5× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 1.84 (2.02) | 19.8× vs `post_ref` |
|  |  | `post_native` (1 thread) | 1.2 (1.23) | 30.4× vs `post_ref` |
|  |  | `post_native` (4 threads) | 1.23 (1.24) | 29.6× vs `post_ref` |
| dense_0.001: 28903732 | ambiguous:315 | `infer` | 1.6e+05 (1.6e+05) |  |
|  |  | `e2e_ref` | 1.6e+05 (1.6e+05) |  |
|  |  | `e2e_dropin` (1 thread) | 1.6e+05 (1.6e+05) | 1.0× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 1.59e+05 (1.6e+05) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 1.6e+05 (1.6e+05) | 1.0× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 1.6e+05 (1.6e+05) | 1.0× vs `e2e_ref` |
| dense_0.001: 28903732:fusion_only | unchecked | `post_ref` | 511 (513) |  |
|  |  | `post_dropin` (1 thread) | 3.44 (3.81) | 148.5× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 3.35 (3.63) | 152.6× vs `post_ref` |
|  |  | `post_native` (1 thread) | 3.13 (3.16) | 163.0× vs `post_ref` |
|  |  | `post_native` (4 threads) | 3.1 (3.27) | 164.6× vs `post_ref` |

### fusion.nd.e2e.thumos14 (end to end)

Load average 1.8 → 1.7; GPU 0: alone.

ActionFormer on THUMOS14 (I3D features), the pre-NMS candidates (about 12,000 per video) fused with weighted_boxes_fusion_1d instead of its NMS; the end-to-end gain is large because inference takes tens of milliseconds while the reference fusion takes hundreds. post_actionformer_soft_nms is a different algorithm, for scale only.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| video_test_0000007 | equal | `infer` | 85.7 (92.9) |  |
|  |  | `e2e_ref` | 597 (613) |  |
|  |  | `e2e_dropin` (1 thread) | 95.4 (98.7) | 6.3× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 91.1 (97.7) | 6.6× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 96.2 (97.2) | 6.2× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 91.7 (93.2) | 6.5× vs `e2e_ref` |
| video_test_0000007:fusion_only | unchecked | `post_ref` | 513 (521) |  |
|  |  | `post_dropin` (1 thread) | 10.2 (11.1) | 50.3× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 5.8 (6.17) | 88.4× vs `post_ref` |
|  |  | `post_native` (1 thread) | 10.4 (11.1) | 49.2× vs `post_ref` |
|  |  | `post_native` (4 threads) | 5.99 (6.08) | 85.6× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 68.9 (71.8) |  |
| video_test_0000188 | equal | `infer` | 94.9 (97.3) |  |
|  |  | `e2e_ref` | 615 (635) |  |
|  |  | `e2e_dropin` (1 thread) | 105 (108) | 5.9× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 102 (103) | 6.0× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 106 (107) | 5.8× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 101 (104) | 6.1× vs `e2e_ref` |
| video_test_0000188:fusion_only | unchecked | `post_ref` | 517 (533) |  |
|  |  | `post_dropin` (1 thread) | 11.5 (12.1) | 44.8× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 7.62 (8.04) | 67.9× vs `post_ref` |
|  |  | `post_native` (1 thread) | 11.6 (12.1) | 44.6× vs `post_ref` |
|  |  | `post_native` (4 threads) | 7.91 (8.1) | 65.4× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 80.3 (82.6) |  |
| video_test_0000355 | equal | `infer` | 111 (112) |  |
|  |  | `e2e_ref` | 596 (616) |  |
|  |  | `e2e_dropin` (1 thread) | 121 (123) | 4.9× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 118 (120) | 5.0× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 122 (124) | 4.9× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 119 (120) | 5.0× vs `e2e_ref` |
| video_test_0000355:fusion_only | unchecked | `post_ref` | 483 (500) |  |
|  |  | `post_dropin` (1 thread) | 11.6 (12.4) | 41.5× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 7.42 (8.07) | 65.1× vs `post_ref` |
|  |  | `post_native` (1 thread) | 11.7 (12.9) | 41.4× vs `post_ref` |
|  |  | `post_native` (4 threads) | 7.42 (7.8) | 65.1× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 65.6 (68.5) |  |
| video_test_0000379 | equal | `infer` | 148 (151) |  |
|  |  | `e2e_ref` | 661 (675) |  |
|  |  | `e2e_dropin` (1 thread) | 155 (158) | 4.3× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 153 (154) | 4.3× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 158 (162) | 4.2× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 151 (156) | 4.4× vs `e2e_ref` |
| video_test_0000379:fusion_only | unchecked | `post_ref` | 526 (528) |  |
|  |  | `post_dropin` (1 thread) | 11 (11.2) | 47.9× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 7.87 (8.34) | 66.8× vs `post_ref` |
|  |  | `post_native` (1 thread) | 11.1 (11.4) | 47.2× vs `post_ref` |
|  |  | `post_native` (4 threads) | 7.79 (8.08) | 67.5× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 77 (77.4) |  |
| video_test_0000464 | equal | `infer` | 118 (120) |  |
|  |  | `e2e_ref` | 649 (666) |  |
|  |  | `e2e_dropin` (1 thread) | 128 (131) | 5.1× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 125 (128) | 5.2× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 130 (133) | 5.0× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 126 (127) | 5.2× vs `e2e_ref` |
| video_test_0000464:fusion_only | unchecked | `post_ref` | 514 (582) |  |
|  |  | `post_dropin` (1 thread) | 10.5 (11.2) | 49.1× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 7.09 (7.9) | 72.4× vs `post_ref` |
|  |  | `post_native` (1 thread) | 10.4 (10.7) | 49.3× vs `post_ref` |
|  |  | `post_native` (4 threads) | 7.51 (8.2) | 68.4× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 78.1 (83.2) |  |
| video_test_0000601 | equal | `infer` | 84.4 (90) |  |
|  |  | `e2e_ref` | 611 (626) |  |
|  |  | `e2e_dropin` (1 thread) | 99.5 (110) | 6.1× vs `e2e_ref` |
|  |  | `e2e_dropin` (4 threads) | 95.6 (106) | 6.4× vs `e2e_ref` |
|  |  | `e2e_native` (1 thread) | 99.6 (104) | 6.1× vs `e2e_ref` |
|  |  | `e2e_native` (4 threads) | 91.2 (98) | 6.7× vs `e2e_ref` |
| video_test_0000601:fusion_only | unchecked | `post_ref` | 510 (524) |  |
|  |  | `post_dropin` (1 thread) | 10.5 (12) | 48.5× vs `post_ref` |
|  |  | `post_dropin` (4 threads) | 7.06 (7.69) | 72.3× vs `post_ref` |
|  |  | `post_native` (1 thread) | 10.7 (11.9) | 47.5× vs `post_ref` |
|  |  | `post_native` (4 threads) | 7.08 (7.54) | 72.0× vs `post_ref` |
|  |  | `post_actionformer_soft_nms` | 68.4 (70.5) |  |

### fusion.nd.kernel.wbf (kernel)

Load average 0.8 → 1.0; GPU 0: alone.

The clustering of the largest label: the reference's find_matching_box / find_matching_line_segment_quickly loop with get_weighted_box, on the reference's own prefiltered rows, against one C++ call. Cluster counts must agree.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 3d/999 | equal | `kernel_ref` | 25 (25.4) |  |
|  |  | `kernel_fpp` (1 thread) | 0.349 (0.388) | 71.5× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 0.374 (0.411) | 66.8× vs `kernel_ref` |
| 3d/3000 | equal | `kernel_ref` | 192 (197) |  |
|  |  | `kernel_fpp` (1 thread) | 0.777 (0.895) | 247.1× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 0.784 (0.951) | 245.0× vs `kernel_ref` |
| 3d/9999 | equal | `kernel_ref` | 2.06e+03 (2.09e+03) |  |
|  |  | `kernel_fpp` (1 thread) | 3.04 (3.47) | 677.4× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 3.1 (3.38) | 662.8× vs `kernel_ref` |
| 1d/999 | equal | `kernel_ref` | 16.6 (17.8) |  |
|  |  | `kernel_fpp` (1 thread) | 0.301 (0.339) | 55.1× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 0.298 (0.355) | 55.6× vs `kernel_ref` |
| 1d/3000 | equal | `kernel_ref` | 62.2 (67.6) |  |
|  |  | `kernel_fpp` (1 thread) | 0.691 (0.765) | 90.0× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 0.665 (0.762) | 93.5× vs `kernel_ref` |
| 1d/9999 | equal | `kernel_ref` | 459 (467) |  |
|  |  | `kernel_fpp` (1 thread) | 2 (2.13) | 229.6× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 2.11 (2.32) | 217.9× vs `kernel_ref` |

### fusion.nd.postprocess.wbf (postprocess)

Load average 0.9 → 1.2; GPU 0: alone.

weighted_boxes_fusion_3d / _1d of the drop-in and the native fpp.weighted_boxes_fusion against ensemble-boxes 1.0.11 on synthetic 3-model lists. The native call uses FastPiPo's tie rule and can fuse tied boxes differently.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 3d/999 | equal | `post_ref` | 73 (74.9) |  |
|  |  | `post_fpp` (1 thread) | 1.37 (1.46) | 53.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.32 (1.54) | 55.4× vs `post_ref` |
|  |  | `post_native` (1 thread) | 1.27 (1.52) | 57.5× vs `post_ref` |
|  |  | `post_native` (4 threads) | 1.33 (1.43) | 55.0× vs `post_ref` |
| 3d/3000 | equal | `post_ref` | 568 (585) |  |
|  |  | `post_fpp` (1 thread) | 2.79 (2.89) | 203.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.7 (2.87) | 210.7× vs `post_ref` |
|  |  | `post_native` (1 thread) | 2.58 (2.78) | 220.0× vs `post_ref` |
|  |  | `post_native` (4 threads) | 2.58 (2.78) | 220.4× vs `post_ref` |
| 3d/9999 | equal | `post_ref` | 6.06e+03 (6.08e+03) |  |
|  |  | `post_fpp` (1 thread) | 10.5 (12.7) | 577.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 10.2 (10.4) | 595.5× vs `post_ref` |
|  |  | `post_native` (1 thread) | 10.4 (10.8) | 583.9× vs `post_ref` |
|  |  | `post_native` (4 threads) | 10.3 (10.7) | 587.4× vs `post_ref` |
| 1d/999 | equal | `post_ref` | 47.5 (49.5) |  |
|  |  | `post_fpp` (1 thread) | 1.16 (1.37) | 41.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.2 (1.35) | 39.6× vs `post_ref` |
|  |  | `post_native` (1 thread) | 1.06 (1.18) | 45.0× vs `post_ref` |
|  |  | `post_native` (4 threads) | 1.11 (1.17) | 42.8× vs `post_ref` |
| 1d/3000 | equal | `post_ref` | 208 (219) |  |
|  |  | `post_fpp` (1 thread) | 2.38 (2.48) | 87.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.35 (2.6) | 88.4× vs `post_ref` |
|  |  | `post_native` (1 thread) | 2.26 (3.1) | 91.9× vs `post_ref` |
|  |  | `post_native` (4 threads) | 2.3 (2.44) | 90.3× vs `post_ref` |
| 1d/9999 | equal | `post_ref` | 1.43e+03 (1.46e+03) |  |
|  |  | `post_fpp` (1 thread) | 6.88 (7.17) | 208.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 6.98 (7.24) | 205.4× vs `post_ref` |
|  |  | `post_native` (1 thread) | 7.21 (8.27) | 198.8× vs `post_ref` |
|  |  | `post_native` (4 threads) | 6.92 (7.25) | 206.9× vs `post_ref` |

### fusion.oriented.e2e.slicer (end to end)

Load average 1.0 → 1.3; GPU 0: alone.

InferenceSlicer(overlap_filter=NONE) followed by supervision's or FastPiPo's oriented soft-NMS on the densest DOTA validation images; slicer_none is the slicer alone and fpp_tiles_soft is the array-native path (merge_tiles(method='soft_nms'), no Detections). The gain is smallest where the slicer's own inference takes longest.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0897 | equal | `slicer_none` | 571 (583) |  |
|  |  | `slicer_sv_soft` | 4.39e+03 (4.54e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 580 (654) | 7.6× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 573 (655) | 7.7× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 554 (601) | 7.9× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (4 threads) | 549 (571) | 8.0× vs `slicer_sv_soft` |
| P1478 | equal | `slicer_none` | 241 (244) |  |
|  |  | `slicer_sv_soft` | 1.41e+03 (1.47e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 244 (259) | 5.8× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 243 (251) | 5.8× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 233 (234) | 6.0× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (4 threads) | 233 (239) | 6.0× vs `slicer_sv_soft` |
| P0706 | equal | `slicer_none` | 114 (119) |  |
|  |  | `slicer_sv_soft` | 3e+03 (3.04e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 120 (132) | 24.9× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 124 (129) | 24.1× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 113 (121) | 26.5× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (4 threads) | 115 (118) | 26.1× vs `slicer_sv_soft` |
| P1397 | equal | `slicer_none` | 1.27e+03 (1.29e+03) |  |
|  |  | `slicer_sv_soft` | 2.23e+03 (2.28e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 1.26e+03 (1.28e+03) | 1.8× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 1.26e+03 (1.28e+03) | 1.8× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 1.21e+03 (1.23e+03) | 1.8× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (4 threads) | 1.2e+03 (1.22e+03) | 1.9× vs `slicer_sv_soft` |
| P0262 | equal | `slicer_none` | 245 (252) |  |
|  |  | `slicer_sv_soft` | 1.77e+03 (1.81e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 250 (254) | 7.1× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 254 (277) | 7.0× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 237 (280) | 7.5× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (4 threads) | 234 (249) | 7.6× vs `slicer_sv_soft` |
| P1854 | equal | `slicer_none` | 2.34e+03 (2.36e+03) |  |
|  |  | `slicer_sv_soft` | 3.24e+03 (3.28e+03) |  |
|  |  | `slicer_fpp_soft` (1 thread) | 2.34e+03 (2.38e+03) | 1.4× vs `slicer_sv_soft` |
|  |  | `slicer_fpp_soft` (4 threads) | 2.33e+03 (2.36e+03) | 1.4× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (1 thread) | 2.24e+03 (2.28e+03) | 1.4× vs `slicer_sv_soft` |
|  |  | `fpp_tiles_soft` (4 threads) | 2.29e+03 (2.29e+03) | 1.4× vs `slicer_sv_soft` |

### fusion.oriented.e2e.tta (end to end)

Load average 1.0 → 1.6; GPU 0: alone.

Three-pass test-time augmentation with yolo26n-obb on the densest DOTA-v1.0 validation images, fused as rotated boxes and as quadrangles with the drop-in against ensemble-boxes. The gain is large where the image has thousands of boxes and close to none where whole-image inference finds few (276 boxes on one large image). Inference is the floor; tta_post_* rows are the fusion alone.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0897 | equal | `tta_infer` | 211 (215) |  |
|  |  | `tta_ref_rotated` | 950 (977) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 235 (242) | 4.0× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (4 threads) | 234 (238) | 4.1× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 2.34e+03 (2.42e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 228 (233) | 10.3× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (4 threads) | 228 (232) | 10.3× vs `tta_ref_quadrangle` |
| P0897:fusion_only | unchecked | `tta_post_ref_rotated` | 715 (735) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 21.6 (21.9) | 33.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (4 threads) | 22.1 (22.7) | 32.4× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 2.07e+03 (2.12e+03) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 14.2 (15.4) | 145.5× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (4 threads) | 15 (16.2) | 138.4× vs `tta_post_ref_quadrangle` |
| P1478 | equal | `tta_infer` | 227 (258) |  |
|  |  | `tta_ref_rotated` | 893 (900) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 247 (249) | 3.6× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (4 threads) | 248 (249) | 3.6× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.97e+03 (2.08e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 257 (272) | 7.7× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (4 threads) | 256 (279) | 7.7× vs `tta_ref_quadrangle` |
| P1478:fusion_only | unchecked | `tta_post_ref_rotated` | 657 (666) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 20.1 (21.7) | 32.6× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (4 threads) | 20.3 (20.3) | 32.4× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.7e+03 (1.71e+03) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 13.4 (14.6) | 126.9× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (4 threads) | 13.5 (13.8) | 126.2× vs `tta_post_ref_quadrangle` |
| P0706 | equal | `tta_infer` | 174 (176) |  |
|  |  | `tta_ref_rotated` | 595 (608) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 189 (192) | 3.1× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (4 threads) | 191 (191) | 3.1× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.35e+03 (1.4e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 183 (186) | 7.4× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (4 threads) | 183 (187) | 7.4× vs `tta_ref_quadrangle` |
| P0706:fusion_only | unchecked | `tta_post_ref_rotated` | 422 (436) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 15.7 (16) | 26.9× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (4 threads) | 16.4 (16.5) | 25.7× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 1.19e+03 (1.21e+03) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 10.1 (10.3) | 118.2× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (4 threads) | 9.98 (10.4) | 119.6× vs `tta_post_ref_quadrangle` |
| P1397 | equal | `tta_infer` | 401 (416) |  |
|  |  | `tta_ref_rotated` | 730 (760) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 419 (421) | 1.7× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (4 threads) | 417 (426) | 1.8× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.15e+03 (1.17e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 407 (427) | 2.8× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (4 threads) | 408 (413) | 2.8× vs `tta_ref_quadrangle` |
| P1397:fusion_only | unchecked | `tta_post_ref_rotated` | 325 (326) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 14.1 (14.8) | 23.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (4 threads) | 14.3 (14.7) | 22.7× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 733 (736) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 6.43 (6.48) | 114.0× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (4 threads) | 6.39 (6.62) | 114.8× vs `tta_post_ref_quadrangle` |
| P0262 | equal | `tta_infer` | 166 (172) |  |
|  |  | `tta_ref_rotated` | 498 (506) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 179 (184) | 2.8× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (4 threads) | 178 (187) | 2.8× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 1.09e+03 (1.19e+03) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 173 (181) | 6.3× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (4 threads) | 175 (191) | 6.2× vs `tta_ref_quadrangle` |
| P0262:fusion_only | unchecked | `tta_post_ref_rotated` | 330 (333) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 13.8 (13.8) | 24.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (4 threads) | 13.8 (14.8) | 24.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 915 (919) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 7.47 (7.48) | 122.5× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (4 threads) | 7.83 (7.85) | 116.9× vs `tta_post_ref_quadrangle` |
| P1854 | equal | `tta_infer` | 711 (719) |  |
|  |  | `tta_ref_rotated` | 738 (752) |  |
|  |  | `tta_fpp_rotated` (1 thread) | 705 (726) | 1.0× vs `tta_ref_rotated` |
|  |  | `tta_fpp_rotated` (4 threads) | 716 (727) | 1.0× vs `tta_ref_rotated` |
|  |  | `tta_ref_quadrangle` | 790 (797) |  |
|  |  | `tta_fpp_quadrangle` (1 thread) | 706 (734) | 1.1× vs `tta_ref_quadrangle` |
|  |  | `tta_fpp_quadrangle` (4 threads) | 711 (732) | 1.1× vs `tta_ref_quadrangle` |
| P1854:fusion_only | unchecked | `tta_post_ref_rotated` | 32 (33.1) |  |
|  |  | `tta_post_fpp_rotated` (1 thread) | 3.69 (3.82) | 8.7× vs `tta_post_ref_rotated` |
|  |  | `tta_post_fpp_rotated` (4 threads) | 3.54 (3.8) | 9.0× vs `tta_post_ref_rotated` |
|  |  | `tta_post_ref_quadrangle` | 83.6 (83.7) |  |
|  |  | `tta_post_fpp_quadrangle` (1 thread) | 2.22 (2.23) | 37.6× vs `tta_post_ref_quadrangle` |
|  |  | `tta_post_fpp_quadrangle` (4 threads) | 2.24 (2.39) | 37.3× vs `tta_post_ref_quadrangle` |

### fusion.oriented.kernel.soft_nms (kernel)

Load average 0.8 → 1.1; GPU 0: alone.

The oriented soft-NMS core (pair search plus decay sum) against supervision's oriented IoU matrix plus decay.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 500 | equal | `kernel_ref` | 272 (288) |  |
|  |  | `kernel_fpp` (1 thread) | 0.444 (0.504) | 612.8× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 0.447 (0.475) | 607.9× vs `kernel_ref` |
| 1000 | equal | `kernel_ref` | 662 (722) |  |
|  |  | `kernel_fpp` (1 thread) | 0.822 (0.88) | 805.6× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 0.829 (0.877) | 798.2× vs `kernel_ref` |
| 3000 | equal | `kernel_ref` | 3.08e+03 (3.19e+03) |  |
|  |  | `kernel_fpp` (1 thread) | 2.98 (3.33) | 1034.3× vs `kernel_ref` |
|  |  | `kernel_fpp` (4 threads) | 3.05 (3.41) | 1008.6× vs `kernel_ref` |

### fusion.oriented.postprocess.soft_nms (postprocess)

Load average 0.8 → 1.0; GPU 0: alone.

fastpipo.supervision.with_soft_nms on oriented detections against Detections.with_soft_nms at 500 to 3,000 boxes (supervision builds an N x N matrix and loops over pairs in Python).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 500 | equal | `post_ref` | 264 (272) |  |
|  |  | `post_fpp` (1 thread) | 0.967 (1.11) | 273.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 0.967 (1.09) | 273.1× vs `post_ref` |
| 1000 | equal | `post_ref` | 680 (703) |  |
|  |  | `post_fpp` (1 thread) | 1.49 (1.69) | 454.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.42 (1.69) | 479.2× vs `post_ref` |
| 3000 | equal | `post_ref` | 3.07e+03 (3.17e+03) |  |
|  |  | `post_fpp` (1 thread) | 4.11 (4.35) | 746.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 3.9 (3.97) | 787.1× vs `post_ref` |

### fusion.oriented.postprocess.wbf (postprocess)

Load average 0.9 → 1.1; GPU 0: alone.

fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated / _quadrangle against ensemble-boxes 1.0.11 on synthetic 3-model lists, bit for bit, at 1,000 to 10,000 boxes. `breakdown` splits the FastPiPo time into the NumPy calls that must stay in NumPy for exactness and the rest.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rotated/999 | equal | `post_ref` | 134 (144) |  |
|  |  | `post_fpp` (1 thread) | 8.48 (10.1) | 15.8× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 8.48 (9.17) | 15.8× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 7.90367699937633, "numpy_batch_ms": 0.5318040002748603, "numpy_join_ms": 0.0, "total_ms": 8.43548099965119}}` | |
| rotated/3000 | equal | `post_ref` | 711 (748) |  |
|  |  | `post_fpp` (1 thread) | 22.9 (24.4) | 31.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 23.4 (25.2) | 30.4× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 23.6752320006417, "numpy_batch_ms": 1.0509329995329608, "numpy_join_ms": 0.0, "total_ms": 24.72616500017466}}` | |
| rotated/9999 | equal | `post_ref` | 5.71e+03 (5.84e+03) |  |
|  |  | `post_fpp` (1 thread) | 90 (93) | 63.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 89.6 (92.8) | 63.7× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 88.18563200111385, "numpy_batch_ms": 4.056062999552523, "numpy_join_ms": 0.0, "total_ms": 92.24169500066637}}` | |
| quadrangle/999 | equal | `post_ref` | 354 (381) |  |
|  |  | `post_fpp` (1 thread) | 4.38 (5.13) | 80.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.45 (5.1) | 79.5× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 2.768143000139389, "numpy_batch_ms": 2.091952000228048, "numpy_join_ms": 0.0, "total_ms": 4.860095000367437}}` | |
| quadrangle/3000 | equal | `post_ref` | 1.62e+03 (1.68e+03) |  |
|  |  | `post_fpp` (1 thread) | 11.8 (12.7) | 137.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 12.3 (13.7) | 131.7× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 6.514054000035685, "numpy_batch_ms": 4.150188000494381, "numpy_join_ms": 0.0, "total_ms": 10.664242000530066}}` | |
| quadrangle/9999 | equal | `post_ref` | 1.16e+04 (1.17e+04) |  |
|  |  | `post_fpp` (1 thread) | 53 (53.7) | 219.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 54.5 (56.1) | 213.6× vs `post_ref` |
| | | extra | `{"breakdown": {"cpp_and_loop_ms": 38.93540400076745, "numpy_batch_ms": 15.553246999843395, "numpy_join_ms": 0.0, "total_ms": 54.488651000610844}}` | |

### fusion.with_fusion.synthetic (postprocess)

Load average 1.2 → 1.3; GPU 0: alone.

Detections.with_fusion of the installed supervision (0.34 or later) against fastpipo.supervision.with_fusion, bit for bit: IoU 0.5, class-aware, with the defaults and with three weighted sources. Masks on a 1024 x 1024 image. Synthetic scenes are not evidence about real data.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| default/boxes_1000 | equal | `post_ref` | 28.3 (35.7) |  |
|  |  | `post_fpp` (1 thread) | 1.47 (1.61) | 19.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.36 (1.46) | 20.8× vs `post_ref` |
| sources/boxes_1000 | equal | `post_ref` | 42.9 (43.9) |  |
|  |  | `post_fpp` (1 thread) | 1.78 (1.9) | 24.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.74 (1.77) | 24.7× vs `post_ref` |
| default/boxes_5000 | equal | `post_ref` | 185 (190) |  |
|  |  | `post_fpp` (1 thread) | 4.99 (5.46) | 37.0× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.84 (5.05) | 38.2× vs `post_ref` |
| sources/boxes_5000 | equal | `post_ref` | 286 (293) |  |
|  |  | `post_fpp` (1 thread) | 7.29 (7.97) | 39.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 7.42 (7.87) | 38.5× vs `post_ref` |
| default/oriented_200 | equal | `post_ref` | 85.2 (89.4) |  |
|  |  | `post_fpp` (1 thread) | 1.07 (1.51) | 79.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.07 (1.2) | 79.9× vs `post_ref` |
| sources/oriented_200 | equal | `post_ref` | 98.9 (104) |  |
|  |  | `post_fpp` (1 thread) | 1.3 (1.37) | 76.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 1.29 (1.33) | 76.9× vs `post_ref` |
| default/oriented_1000 | equal | `post_ref` | 502 (530) |  |
|  |  | `post_fpp` (1 thread) | 2.23 (2.5) | 225.3× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.2 (2.51) | 228.1× vs `post_ref` |
| sources/oriented_1000 | equal | `post_ref` | 584 (614) |  |
|  |  | `post_fpp` (1 thread) | 2.48 (2.55) | 235.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.51 (2.74) | 232.5× vs `post_ref` |
| default/dense_masks_50 | equal | `post_ref` | 24.1 (25.9) |  |
|  |  | `post_fpp` (1 thread) | 12.5 (13) | 1.9× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 7.48 (7.64) | 3.2× vs `post_ref` |
| sources/dense_masks_50 | equal | `post_ref` | 35.8 (38.5) |  |
|  |  | `post_fpp` (1 thread) | 9.71 (10.5) | 3.7× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.66 (4.9) | 7.7× vs `post_ref` |
| default/dense_masks_200 | equal | `post_ref` | 105 (107) |  |
|  |  | `post_fpp` (1 thread) | 32.8 (34.1) | 3.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 12.3 (12.7) | 8.5× vs `post_ref` |
| sources/dense_masks_200 | equal | `post_ref` | 144 (153) |  |
|  |  | `post_fpp` (1 thread) | 33.9 (34.3) | 4.2× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 14.7 (15.1) | 9.8× vs `post_ref` |
| default/compact_masks_50 | equal | `post_ref` | 13.3 (13.7) |  |
|  |  | `post_fpp` (1 thread) | 2.08 (2.2) | 6.4× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.04 (2.28) | 6.5× vs `post_ref` |
| sources/compact_masks_50 | equal | `post_ref` | 23.7 (24.2) |  |
|  |  | `post_fpp` (1 thread) | 2.04 (2.42) | 11.6× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 2.04 (2.23) | 11.6× vs `post_ref` |
| default/compact_masks_200 | equal | `post_ref` | 49.6 (52.8) |  |
|  |  | `post_fpp` (1 thread) | 4.73 (4.92) | 10.5× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 3.76 (3.88) | 13.2× vs `post_ref` |
| sources/compact_masks_200 | equal | `post_ref` | 91.4 (111) |  |
|  |  | `post_fpp` (1 thread) | 4.79 (5.8) | 19.1× vs `post_ref` |
|  |  | `post_fpp` (4 threads) | 4.07 (5.39) | 22.4× vs `post_ref` |

### keypoints.seam.synthetic (postprocess)

Load average 0.9 → 0.9; GPU 0: alone.

Counts, not times: rows kept, people kept twice or more, people lost, for a box NMS and for OKS NMS at several thresholds, on synthetic skeletons cut by a tile seam.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 100 people, 1280x1280, tiles 712, overlap 144 px (20%) | unchecked | | | |
| 400 people, 1280x1280, tiles 712, overlap 144 px (20%) | unchecked | | | |

### masks.e2e.inference_slicer (end to end)

Load average 0.9 → 3.0; GPU 0: alone.

sv.InferenceSlicer(overlap_filter=NONE) + fastpipo.supervision.with_nmm against the slicer's own NON_MAX_MERGE filter, YOLOv8m-seg (COCO weights) at imgsz 320, conf 0.1, retina_masks, tiles 320 px with 64 px overlap, on the bus.jpg image shipped with Ultralytics. The merge alone is faster on dense and compact masks, but the model takes nearly all of the time, so the whole call is about EQUAL. A COCO model on a street scene gives only about 100 boxes before merging, so this undercounts the post-processing cost; none with masks trained for a dense domain was available.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 1.17e+03 (1.24e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (1 thread) | 1.06e+03 (1.11e+03) | 1.1× vs `supervision_slicer_own_filter` |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (4 threads) | 1.01e+03 (1.07e+03) | 1.1× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=False tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 162 (164) |  |
|  |  | `postprocess_fastpipo_with_nmm` (1 thread) | 63.8 (64.5) | 2.5× vs `postprocess_supervision_with_nmm` |
|  |  | `postprocess_fastpipo_with_nmm` (4 threads) | 29.3 (30.5) | 5.5× vs `postprocess_supervision_with_nmm` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100 | equal | `supervision_slicer_own_filter` | 856 (888) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (1 thread) | 827 (837) | 1.0× vs `supervision_slicer_own_filter` |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (4 threads) | 824 (848) | 1.0× vs `supervision_slicer_own_filter` |
| 2160x1620 compact=True tiles=63 boxes_before_merge=100:merge_only | unchecked | `postprocess_supervision_with_nmm` | 13.3 (13.7) |  |
|  |  | `postprocess_fastpipo_with_nmm` (1 thread) | 6.66 (7.79) | 2.0× vs `postprocess_supervision_with_nmm` |
|  |  | `postprocess_fastpipo_with_nmm` (4 threads) | 6.26 (6.48) | 2.1× vs `postprocess_supervision_with_nmm` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136 | equal | `supervision_slicer_own_filter` | 1.71e+03 (1.74e+03) |  |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (1 thread) | 1.66e+03 (1.67e+03) | 1.0× vs `supervision_slicer_own_filter` |
|  |  | `fastpipo_slicer_none_plus_with_nmm` (4 threads) | 1.68e+03 (1.69e+03) | 1.0× vs `supervision_slicer_own_filter` |
| 3240x2430 compact=True tiles=130 boxes_before_merge=136:merge_only | unchecked | `postprocess_supervision_with_nmm` | 15.6 (18.2) |  |
|  |  | `postprocess_fastpipo_with_nmm` (1 thread) | 8.66 (9.35) | 1.8× vs `postprocess_supervision_with_nmm` |
|  |  | `postprocess_fastpipo_with_nmm` (4 threads) | 8.8 (8.91) | 1.8× vs `postprocess_supervision_with_nmm` |

### masks.postprocess.sahi_dropin (postprocess)

Load average 1.0 → 1.6; GPU 0: alone.

FastGreedyNMMPostprocess against SAHI's GreedyNMMPostprocess on predictions with masks (640x640, IoS 0.3): little gain, because SAHI's polygon merge dominates. FastPiPo is not faster here, and this is stated.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 640x640 39 predictions | equal | `fastpipo_FastGreedyNMMPostprocess` (1 thread) | 17.7 (19.7) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `fastpipo_FastGreedyNMMPostprocess` (4 threads) | 17.8 (18.1) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `sahi_GreedyNMMPostprocess` | 18.6 (20.1) |  |
| 640x640 119 predictions | equal | `fastpipo_FastGreedyNMMPostprocess` (1 thread) | 59.4 (61.6) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `fastpipo_FastGreedyNMMPostprocess` (4 threads) | 56.1 (60.9) | 1.0× vs `sahi_GreedyNMMPostprocess` |
|  |  | `sahi_GreedyNMMPostprocess` | 58.2 (63.5) |  |

### masks.window.synthetic (kernel)

Load average 1.3 → 1.9; GPU 0: alone.

resize_masks(output='crop') decodes one window per mask against the dense decode followed by CropMasks.from_dense (the v0.8 crop path) on small masks (1.6% of the pixels set). The ratio shrinks as the masks grow, because the dense decode touches the whole image either way. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 100 maps 160x160 -> 1080x1920 bilinear | unchecked | `crop_window` (1 thread) | 7.21 (11) | 9.9× vs `dense_then_from_dense` |
|  |  | `crop_window` (4 threads) | 5.07 (6.1) | 14.0× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 71.1 (77.3) |  |
|  |  | `dense_only` | 23.2 (25) |  |
| 100 maps 160x160 -> 1080x1920 nearest | unchecked | `crop_window` (1 thread) | 12.3 (14.6) | 5.7× vs `dense_then_from_dense` |
|  |  | `crop_window` (4 threads) | 6.03 (7.1) | 11.7× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 70.4 (74.3) |  |
|  |  | `dense_only` | 22 (22.6) |  |
| 20 maps 160x160 -> 2160x3840 bilinear | unchecked | `crop_window` (1 thread) | 2.72 (3.07) | 19.5× vs `dense_then_from_dense` |
|  |  | `crop_window` (4 threads) | 2.53 (2.92) | 21.0× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 53.2 (63.6) |  |
|  |  | `dense_only` | 14.4 (15.8) |  |
| 20 maps 160x160 -> 2160x3840 nearest | unchecked | `crop_window` (1 thread) | 3.03 (3.3) | 17.2× vs `dense_then_from_dense` |
|  |  | `crop_window` (4 threads) | 2.63 (2.78) | 19.9× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 52.2 (54.9) |  |
|  |  | `dense_only` | 14.4 (14.8) |  |
| 300 maps 80x80 -> 1080x1920 bilinear | unchecked | `crop_window` (1 thread) | 10.9 (12.5) | 18.0× vs `dense_then_from_dense` |
|  |  | `crop_window` (4 threads) | 7.35 (8.23) | 26.6× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 196 (205) |  |
|  |  | `dense_only` | 54.5 (57.4) |  |
| 300 maps 80x80 -> 1080x1920 nearest | unchecked | `crop_window` (1 thread) | 9 (9.57) | 21.3× vs `dense_then_from_dense` |
|  |  | `crop_window` (4 threads) | 6.5 (7.41) | 29.5× vs `dense_then_from_dense` |
|  |  | `dense_then_from_dense` | 192 (218) |  |
|  |  | `dense_only` | 50.6 (54.2) |  |

### merge.greedy_nmm_kernel.real (kernel)

Load average 1.8 → 1.3; GPU 0: alone.

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_kernel` | 1.38 (1.59) |  |
|  |  | `fpp_array` (1 thread) | 0.355 (0.404) | 3.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.367 (0.405) | 3.8× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_kernel` | 2.79 (3.14) |  |
|  |  | `fpp_array` (1 thread) | 0.553 (0.618) | 5.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.557 (0.613) | 5.0× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_kernel` | 0.665 (0.737) |  |
|  |  | `fpp_array` (1 thread) | 0.213 (0.234) | 3.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.215 (0.229) | 3.1× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_kernel` | 11.2 (12.3) |  |
|  |  | `fpp_array` (1 thread) | 1.23 (1.36) | 9.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.25 (1.38) | 9.0× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_kernel` | 60.4 (65.2) |  |
|  |  | `fpp_array` (1 thread) | 2.97 (3.31) | 20.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 2.86 (3.23) | 21.1× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_kernel.synthetic (kernel)

Load average 1.0 → 1.3; GPU 0: alone.

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_kernel` | 0.99 (1.17) |  |
|  |  | `fpp_array` (1 thread) | 0.271 (0.324) | 3.7× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.281 (0.317) | 3.5× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_1000 | equal | `sahi_numba_kernel` | 2 (2.23) |  |
|  |  | `fpp_array` (1 thread) | 0.39 (0.446) | 5.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.388 (0.438) | 5.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_2000 | equal | `sahi_numba_kernel` | 4.91 (5.52) |  |
|  |  | `fpp_array` (1 thread) | 0.645 (0.712) | 7.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.646 (0.727) | 7.6× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_5000 | equal | `sahi_numba_kernel` | 20 (21.1) |  |
|  |  | `fpp_array` (1 thread) | 1.52 (1.72) | 13.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.51 (1.66) | 13.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| uniform_20000 | equal | `sahi_numba_kernel` | 153 (159) |  |
|  |  | `fpp_array` (1 thread) | 6.16 (6.85) | 24.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 3.02 (3.64) | 50.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_500 | equal | `sahi_numba_kernel` | 1.02 (1.11) |  |
|  |  | `fpp_array` (1 thread) | 0.281 (0.333) | 3.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.284 (0.313) | 3.6× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_1000 | equal | `sahi_numba_kernel` | 2.27 (2.76) |  |
|  |  | `fpp_array` (1 thread) | 0.39 (0.411) | 5.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.399 (0.441) | 5.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_2000 | equal | `sahi_numba_kernel` | 6.01 (6.33) |  |
|  |  | `fpp_array` (1 thread) | 0.691 (0.743) | 8.7× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.691 (0.751) | 8.7× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_5000 | equal | `sahi_numba_kernel` | 27.1 (27.9) |  |
|  |  | `fpp_array` (1 thread) | 1.72 (1.92) | 15.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.75 (1.96) | 15.5× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| seam_20000 | equal | `sahi_numba_kernel` | 172 (179) |  |
|  |  | `fpp_array` (1 thread) | 7.02 (8.03) | 24.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 3.41 (3.99) | 50.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_500 | equal | `sahi_numba_kernel` | 0.965 (1.09) |  |
|  |  | `fpp_array` (1 thread) | 0.299 (0.32) | 3.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.289 (0.335) | 3.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_1000 | equal | `sahi_numba_kernel` | 1.88 (2.07) |  |
|  |  | `fpp_array` (1 thread) | 0.448 (0.491) | 4.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.44 (0.482) | 4.3× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_2000 | equal | `sahi_numba_kernel` | 4.47 (5.13) |  |
|  |  | `fpp_array` (1 thread) | 0.797 (0.855) | 5.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.763 (0.809) | 5.9× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_5000 | equal | `sahi_numba_kernel` | 14.5 (15.7) |  |
|  |  | `fpp_array` (1 thread) | 1.77 (2.05) | 8.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.76 (2.03) | 8.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| clustered_20000 | equal | `sahi_numba_kernel` | 130 (140) |  |
|  |  | `fpp_array` (1 thread) | 7.68 (8.37) | 17.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 3.41 (3.91) | 38.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_500 | equal | `sahi_numba_kernel` | 0.958 (1.06) |  |
|  |  | `fpp_array` (1 thread) | 0.3 (0.345) | 3.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.302 (0.346) | 3.2× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_1000 | equal | `sahi_numba_kernel` | 1.83 (1.97) |  |
|  |  | `fpp_array` (1 thread) | 0.527 (0.59) | 3.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.523 (0.567) | 3.5× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_2000 | equal | `sahi_numba_kernel` | 4 (4.86) |  |
|  |  | `fpp_array` (1 thread) | 0.906 (0.993) | 4.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.904 (1.08) | 4.4× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_5000 | equal | `sahi_numba_kernel` | 13 (13.7) |  |
|  |  | `fpp_array` (1 thread) | 2.06 (2.2) | 6.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.99 (2.35) | 6.5× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_20000 | equal | `sahi_numba_kernel` | 113 (131) |  |
|  |  | `fpp_array` (1 thread) | 8.99 (9.83) | 12.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 3.84 (4.19) | 29.5× vs `sahi_numba_kernel` |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_postprocess.real (postprocess)

Load average 1.1 → 1.3; GPU 0: alone.

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_full` | 6.94 (7.74) |  |
|  |  | `sahi_numpy_full` | 10.9 (11.7) |  |
|  |  | `fpp_adapter` (1 thread) | 1.56 (1.67) | 4.4× vs `sahi_numba_full`; 7.0× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 1.56 (1.85) | 4.5× vs `sahi_numba_full`; 7.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.34 (0.379) | 20.4× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.35 (0.423) | 19.8× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 7.1 (7.48) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_full` | 17.6 (20.6) |  |
|  |  | `sahi_numpy_full` | 34.3 (40.1) |  |
|  |  | `fpp_adapter` (1 thread) | 2.73 (3.01) | 6.4× vs `sahi_numba_full`; 12.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 2.73 (3.13) | 6.4× vs `sahi_numba_full`; 12.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.553 (0.66) | 31.8× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.584 (0.659) | 30.1× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 17.5 (19.1) |  |
| | | extra | `{"infeasible": {}}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_full` | 2.63 (2.96) |  |
|  |  | `sahi_numpy_full` | 4.01 (4.38) |  |
|  |  | `fpp_adapter` (1 thread) | 0.863 (0.977) | 3.1× vs `sahi_numba_full`; 4.7× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 0.865 (0.934) | 3.0× vs `sahi_numba_full`; 4.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.206 (0.245) | 12.8× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.209 (0.233) | 12.6× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 2.7 (2.89) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_full` | 39.6 (41.8) |  |
|  |  | `sahi_numpy_full` | 112 (122) |  |
|  |  | `fpp_adapter` (1 thread) | 6.16 (6.61) | 6.4× vs `sahi_numba_full`; 18.2× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 6.18 (6.78) | 6.4× vs `sahi_numba_full`; 18.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.13 (1.22) | 35.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 1.13 (1.3) | 35.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 54.3 (57.4) |  |
| | | extra | `{"infeasible": {}}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_full` | 127 (142) |  |
|  |  | `sahi_numpy_full` | 158 (163) |  |
|  |  | `fpp_adapter` (1 thread) | 16.6 (18.1) | 7.6× vs `sahi_numba_full`; 9.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 16.7 (17.9) | 7.6× vs `sahi_numba_full`; 9.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 2.75 (3.11) | 46.2× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 2.83 (3.19) | 44.9× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 121 (133) |  |
| | | extra | `{"infeasible": {}}` | |

### merge.greedy_nmm_postprocess.synthetic (postprocess)

Load average 0.8 → 1.4; GPU 0: alone.

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_full` | 6.88 (7.74) |  |
|  |  | `sahi_numpy_full` | 9.06 (10.9) |  |
|  |  | `fpp_adapter` (1 thread) | 1.4 (1.55) | 4.9× vs `sahi_numba_full`; 6.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 1.38 (1.56) | 5.0× vs `sahi_numba_full`; 6.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.274 (0.309) | 25.1× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.277 (0.322) | 24.9× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 7 (7.8) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_1000 | equal | `sahi_numba_full` | 13.7 (14.7) |  |
|  |  | `sahi_numpy_full` | 20.3 (21.5) |  |
|  |  | `fpp_adapter` (1 thread) | 2.26 (2.4) | 6.0× vs `sahi_numba_full`; 9.0× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 2.25 (2.43) | 6.1× vs `sahi_numba_full`; 9.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.38 (0.413) | 35.9× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.378 (0.423) | 36.2× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 13.8 (14.6) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_2000 | equal | `sahi_numba_full` | 27.7 (30) |  |
|  |  | `sahi_numpy_full` | 65.2 (71.8) |  |
|  |  | `fpp_adapter` (1 thread) | 3.94 (4.28) | 7.0× vs `sahi_numba_full`; 16.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 3.92 (4.27) | 7.1× vs `sahi_numba_full`; 16.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.63 (0.728) | 44.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.639 (0.71) | 43.3× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 28.3 (30.8) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_5000 | equal | `sahi_numba_full` | 77.9 (87) |  |
|  |  | `sahi_numpy_full` | 248 (259) |  |
|  |  | `fpp_adapter` (1 thread) | 9.13 (10.4) | 8.5× vs `sahi_numba_full`; 27.1× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 9.05 (9.58) | 8.6× vs `sahi_numba_full`; 27.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.42 (1.62) | 54.9× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 1.44 (1.57) | 54.2× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 103 (109) |  |
| | | extra | `{"infeasible": {}}` | |
| uniform_20000 | equal | `sahi_numba_full` | 421 (443) |  |
|  |  | `sahi_numpy_full` | 400 (423) |  |
|  |  | `fpp_adapter` (1 thread) | 34.6 (37.5) | 12.2× vs `sahi_numba_full`; 11.6× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 30.6 (37.1) | 13.8× vs `sahi_numba_full`; 13.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 6.28 (7.1) | 67.1× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 2.97 (3.38) | 142.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 404 (419) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_500 | equal | `sahi_numba_full` | 5.84 (6.37) |  |
|  |  | `sahi_numpy_full` | 8.94 (9.38) |  |
|  |  | `fpp_adapter` (1 thread) | 1.46 (1.57) | 4.0× vs `sahi_numba_full`; 6.1× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 1.44 (1.54) | 4.1× vs `sahi_numba_full`; 6.2× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.28 (0.317) | 20.9× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.278 (0.309) | 21.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 5.84 (6.19) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_1000 | equal | `sahi_numba_full` | 11 (12) |  |
|  |  | `sahi_numpy_full` | 18.1 (19) |  |
|  |  | `fpp_adapter` (1 thread) | 2.44 (2.71) | 4.5× vs `sahi_numba_full`; 7.4× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 2.37 (2.63) | 4.6× vs `sahi_numba_full`; 7.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.404 (0.439) | 27.2× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.393 (0.461) | 28.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 10.9 (11.6) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_2000 | equal | `sahi_numba_full` | 23.9 (25.3) |  |
|  |  | `sahi_numpy_full` | 45.8 (48.2) |  |
|  |  | `fpp_adapter` (1 thread) | 4.25 (4.56) | 5.6× vs `sahi_numba_full`; 10.8× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 4.26 (4.48) | 5.6× vs `sahi_numba_full`; 10.8× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.7 (0.762) | 34.1× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.671 (0.762) | 35.6× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 23.9 (25.1) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_5000 | equal | `sahi_numba_full` | 70.9 (77.6) |  |
|  |  | `sahi_numpy_full` | 244 (252) |  |
|  |  | `fpp_adapter` (1 thread) | 9.98 (11.2) | 7.1× vs `sahi_numba_full`; 24.4× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 10.1 (11.4) | 7.0× vs `sahi_numba_full`; 24.2× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.62 (1.85) | 43.8× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 1.63 (1.76) | 43.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 102 (109) |  |
| | | extra | `{"infeasible": {}}` | |
| seam_20000 | equal | `sahi_numba_full` | 397 (412) |  |
|  |  | `sahi_numpy_full` | 373 (398) |  |
|  |  | `fpp_adapter` (1 thread) | 37.8 (42.2) | 10.5× vs `sahi_numba_full`; 9.9× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 33.6 (38) | 11.8× vs `sahi_numba_full`; 11.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 7.09 (7.89) | 56.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 3.32 (3.55) | 119.6× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 377 (410) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_500 | equal | `sahi_numba_full` | 7.14 (7.64) |  |
|  |  | `sahi_numpy_full` | 9.21 (10.9) |  |
|  |  | `fpp_adapter` (1 thread) | 1.41 (1.69) | 5.1× vs `sahi_numba_full`; 6.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 1.41 (1.52) | 5.1× vs `sahi_numba_full`; 6.5× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.293 (0.316) | 24.4× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.285 (0.314) | 25.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 7.09 (7.95) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_1000 | equal | `sahi_numba_full` | 14.1 (15.9) |  |
|  |  | `sahi_numpy_full` | 20.6 (22.8) |  |
|  |  | `fpp_adapter` (1 thread) | 2.33 (2.6) | 6.0× vs `sahi_numba_full`; 8.8× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 2.32 (2.55) | 6.1× vs `sahi_numba_full`; 8.9× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.433 (0.492) | 32.4× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.428 (0.486) | 32.8× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 14.4 (17.1) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_2000 | equal | `sahi_numba_full` | 31.1 (33.2) |  |
|  |  | `sahi_numpy_full` | 50 (53) |  |
|  |  | `fpp_adapter` (1 thread) | 3.86 (4.18) | 8.1× vs `sahi_numba_full`; 13.0× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 3.75 (4.24) | 8.3× vs `sahi_numba_full`; 13.3× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.742 (0.851) | 41.9× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.742 (0.848) | 41.9× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 30.4 (33.1) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_5000 | equal | `sahi_numba_full` | 84.3 (92) |  |
|  |  | `sahi_numpy_full` | 251 (255) |  |
|  |  | `fpp_adapter` (1 thread) | 8.36 (8.98) | 10.1× vs `sahi_numba_full`; 30.1× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 8.12 (9.34) | 10.4× vs `sahi_numba_full`; 30.9× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 1.79 (2.07) | 47.1× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 1.79 (2.06) | 47.0× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 109 (124) |  |
| | | extra | `{"infeasible": {}}` | |
| clustered_20000 | equal | `sahi_numba_full` | 453 (470) |  |
|  |  | `sahi_numpy_full` | 623 (661) |  |
|  |  | `fpp_adapter` (1 thread) | 27.5 (30.2) | 16.5× vs `sahi_numba_full`; 22.7× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 22.5 (26.1) | 20.1× vs `sahi_numba_full`; 27.7× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 7.68 (8.53) | 59.0× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 3.48 (3.78) | 130.2× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 627 (658) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_500 | equal | `sahi_numba_full` | 7.3 (7.96) |  |
|  |  | `sahi_numpy_full` | 9.28 (10.2) |  |
|  |  | `fpp_adapter` (1 thread) | 1.47 (1.61) | 5.0× vs `sahi_numba_full`; 6.3× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 1.45 (1.57) | 5.0× vs `sahi_numba_full`; 6.4× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.317 (0.361) | 23.1× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.312 (0.343) | 23.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 7.43 (8.74) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_1000 | equal | `sahi_numba_full` | 15.2 (17.3) |  |
|  |  | `sahi_numpy_full` | 21.5 (22.4) |  |
|  |  | `fpp_adapter` (1 thread) | 2.25 (2.48) | 6.8× vs `sahi_numba_full`; 9.5× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 2.23 (2.46) | 6.8× vs `sahi_numba_full`; 9.6× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.54 (0.618) | 28.2× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.512 (0.61) | 29.8× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 15.4 (16.6) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_2000 | equal | `sahi_numba_full` | 31.4 (33.6) |  |
|  |  | `sahi_numpy_full` | 50.3 (51.6) |  |
|  |  | `fpp_adapter` (1 thread) | 3.64 (4.18) | 8.6× vs `sahi_numba_full`; 13.8× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 3.55 (3.87) | 8.8× vs `sahi_numba_full`; 14.1× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 0.887 (1.06) | 35.4× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 0.89 (1.01) | 35.2× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 31.7 (34.6) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_5000 | equal | `sahi_numba_full` | 84 (91.2) |  |
|  |  | `sahi_numpy_full` | 251 (263) |  |
|  |  | `fpp_adapter` (1 thread) | 8.01 (9.06) | 10.5× vs `sahi_numba_full`; 31.3× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 7.93 (8.59) | 10.6× vs `sahi_numba_full`; 31.7× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 2.07 (2.32) | 40.6× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 1.98 (2.33) | 42.4× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 106 (113) |  |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_20000 | equal | `sahi_numba_full` | 435 (454) |  |
|  |  | `sahi_numpy_full` | 660 (691) |  |
|  |  | `fpp_adapter` (1 thread) | 26.6 (29.9) | 16.4× vs `sahi_numba_full`; 24.8× vs `sahi_numpy_full` |
|  |  | `fpp_adapter` (4 threads) | 21.3 (23.4) | 20.4× vs `sahi_numba_full`; 31.0× vs `sahi_numpy_full` |
|  |  | `fpp_array` (1 thread) | 8.8 (9.65) | 49.5× vs `sahi_numba_full` |
|  |  | `fpp_array` (4 threads) | 3.79 (4.71) | 114.9× vs `sahi_numba_full` |
|  |  | `sahi_auto_full` | 652 (698) |  |
| | | extra | `{"infeasible": {}}` | |

### merge.nms_kernel.real (kernel)

Load average 1.5 → 1.3; GPU 0: alone.

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes comes closest on the smallest sets. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_kernel` | 0.944 (1.02) |  |
|  |  | `fpp_array` (1 thread) | 0.386 (0.411) | 2.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.377 (0.443) | 2.5× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.06 (1.1) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.392 (0.412) | 2.7× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.382 (0.439) | 2.8× vs `sahi_numba_agnostic_kernel`; 1.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.673 (0.835) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.986 (1.1) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.18 (1.24) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.9422939269989001}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_kernel` | 2.11 (2.34) |  |
|  |  | `fpp_array` (1 thread) | 0.688 (0.791) | 3.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.693 (0.793) | 3.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 3.86 (4.56) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.729 (0.796) | 5.3× vs `sahi_numba_agnostic_kernel`; 2.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.733 (0.822) | 5.3× vs `sahi_numba_agnostic_kernel`; 2.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.63 (1.72) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.51 (2.77) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.45 (1.5) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.004074397998920176}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_kernel` | 0.479 (0.504) |  |
|  |  | `fpp_array` (1 thread) | 0.224 (0.266) | 2.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.227 (0.253) | 2.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.279 (0.305) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.209 (0.232) | 1.3× vs `sahi_numba_agnostic_kernel`; 1.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.214 (0.25) | 1.3× vs `sahi_numba_agnostic_kernel`; 1.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.215 (0.251) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.512 (0.548) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 0.976 (1.06) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0004247779997967882}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_kernel` | 11 (11.6) |  |
|  |  | `fpp_array` (1 thread) | 1.46 (1.63) | 7.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.5 (1.62) | 7.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 16.6 (17.3) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.62 (1.76) | 10.2× vs `sahi_numba_agnostic_kernel`; 2.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 1.61 (1.79) | 10.3× vs `sahi_numba_agnostic_kernel`; 2.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 4.57 (5.12) |  |
|  |  | `ref_tv_batched_nms_cpu` | 8.52 (9.93) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 2.55 (2.69) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.016853252000146313}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_kernel` | 35.3 (37.1) |  |
|  |  | `fpp_array` (1 thread) | 3.38 (3.68) | 10.4× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 3.4 (3.66) | 10.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 42 (45) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 4.3 (4.71) | 9.8× vs `sahi_numba_agnostic_kernel`; 3.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 4.23 (4.69) | 9.9× vs `sahi_numba_agnostic_kernel`; 3.0× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 12.9 (14.5) |  |
|  |  | `ref_tv_batched_nms_cpu` | 32.4 (36.5) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 10.8 (11) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.04398050899908412}` | |

### merge.nms_kernel.synthetic (kernel)

Load average 0.3 → 1.6; GPU 0: alone.

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes comes closest on the smallest sets. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_kernel` | 0.662 (0.71) |  |
|  |  | `fpp_array` (1 thread) | 0.296 (0.347) | 2.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.311 (0.32) | 2.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.729 (0.766) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.286 (0.323) | 2.5× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.274 (0.3) | 2.7× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.448 (0.503) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.679 (0.766) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.07 (1.09) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.4863524319989665}` | |
| uniform_1000 | equal | `sahi_numba_kernel` | 1.35 (1.47) |  |
|  |  | `fpp_array` (1 thread) | 0.415 (0.471) | 3.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.406 (0.471) | 3.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 2.3 (2.46) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.412 (0.483) | 5.6× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.413 (0.466) | 5.6× vs `sahi_numba_agnostic_kernel`; 2.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.977 (1.17) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.32 (1.5) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.25 (1.35) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.001991774000998703}` | |
| uniform_2000 | equal | `sahi_numba_kernel` | 3.73 (4.09) |  |
|  |  | `fpp_array` (1 thread) | 0.711 (0.883) | 5.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.712 (0.824) | 5.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 10.1 (10.7) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.777 (0.848) | 12.9× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.768 (0.87) | 13.1× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 2.09 (2.44) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.3 (2.52) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.63 (1.69) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.010310629000741756}` | |
| uniform_5000 | equal | `sahi_numba_kernel` | 17.9 (19.5) |  |
|  |  | `fpp_array` (1 thread) | 1.59 (1.77) | 11.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.62 (1.85) | 11.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 24.8 (26.3) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.83 (2.09) | 13.6× vs `sahi_numba_agnostic_kernel`; 3.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 1.8 (2) | 13.8× vs `sahi_numba_agnostic_kernel`; 3.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 5.95 (6.57) |  |
|  |  | `ref_tv_batched_nms_cpu` | 11.1 (12.4) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 3.4 (3.54) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.02782603299965558}` | |
| uniform_20000 | equal | `sahi_numba_kernel` | 105 (110) |  |
|  |  | `fpp_array` (1 thread) | 7.74 (8.13) | 13.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 3.61 (3.75) | 29.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 950 (980) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 9.89 (10.2) | 96.0× vs `sahi_numba_agnostic_kernel`; 3.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 9.7 (10.1) | 97.9× vs `sahi_numba_agnostic_kernel`; 3.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 35.9 (39.2) |  |
|  |  | `ref_tv_batched_nms_cpu` | 138 (143) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 25.3 (25.4) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.8634039600001415}` | |
| seam_500 | equal | `sahi_numba_kernel` | 0.777 (0.866) |  |
|  |  | `fpp_array` (1 thread) | 0.314 (0.343) | 2.5× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.31 (0.336) | 2.5× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1 (1.12) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.3 (0.349) | 3.3× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.292 (0.338) | 3.4× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.501 (0.584) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.819 (0.89) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.15 (1.22) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.000882972999534104}` | |
| seam_1000 | equal | `sahi_numba_kernel` | 1.81 (1.98) |  |
|  |  | `fpp_array` (1 thread) | 0.456 (0.505) | 4.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.463 (0.514) | 3.9× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 3.59 (3.89) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.467 (0.519) | 7.7× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.461 (0.528) | 7.8× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.15 (1.28) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.76 (1.89) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.38 (1.46) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.003359147000082885}` | |
| seam_2000 | equal | `sahi_numba_kernel` | 5.51 (5.94) |  |
|  |  | `fpp_array` (1 thread) | 0.814 (0.922) | 6.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.835 (0.964) | 6.6× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 10.3 (10.8) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.9 (1) | 11.5× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.924 (0.993) | 11.2× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 2.45 (2.73) |  |
|  |  | `ref_tv_batched_nms_cpu` | 3.07 (3.5) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.89 (1.96) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.009962547001123312}` | |
| seam_5000 | equal | `sahi_numba_kernel` | 29.5 (31.5) |  |
|  |  | `fpp_array` (1 thread) | 1.97 (2.35) | 15.0× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.99 (2.23) | 14.8× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 25.8 (28.6) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 2.3 (2.6) | 11.2× vs `sahi_numba_agnostic_kernel`; 3.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 2.31 (2.6) | 11.2× vs `sahi_numba_agnostic_kernel`; 3.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 7.28 (8.36) |  |
|  |  | `ref_tv_batched_nms_cpu` | 14.1 (15.5) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 4.5 (4.69) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.03000461100054963}` | |
| seam_20000 | equal | `sahi_numba_kernel` | 114 (118) |  |
|  |  | `fpp_array` (1 thread) | 9.79 (10.5) | 11.6× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 4.69 (5.51) | 24.3× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 1.59e+03 (1.7e+03) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 13.5 (14.5) | 118.2× vs `sahi_numba_agnostic_kernel`; 3.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 13.5 (15) | 118.2× vs `sahi_numba_agnostic_kernel`; 3.4× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 45.5 (50.4) |  |
|  |  | `ref_tv_batched_nms_cpu` | 229 (253) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 37.4 (37.4) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 1.559461351000209}` | |
| clustered_500 | equal | `sahi_numba_kernel` | 0.696 (0.775) |  |
|  |  | `fpp_array` (1 thread) | 0.329 (0.36) | 2.1× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.327 (0.364) | 2.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.737 (0.808) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.319 (0.344) | 2.3× vs `sahi_numba_agnostic_kernel`; 1.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.327 (0.354) | 2.3× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.533 (0.634) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.743 (0.86) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.09 (1.14) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0006243429997994099}` | |
| clustered_1000 | equal | `sahi_numba_kernel` | 1.33 (1.46) |  |
|  |  | `fpp_array` (1 thread) | 0.473 (0.518) | 2.8× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.475 (0.531) | 2.8× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 2.21 (2.32) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.535 (0.592) | 4.1× vs `sahi_numba_agnostic_kernel`; 2.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.546 (0.588) | 4.0× vs `sahi_numba_agnostic_kernel`; 2.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.2 (1.35) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.3 (1.45) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.24 (1.32) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0022120860012364574}` | |
| clustered_2000 | equal | `sahi_numba_kernel` | 3.71 (4.09) |  |
|  |  | `fpp_array` (1 thread) | 0.887 (0.977) | 4.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.894 (1.05) | 4.1× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 10.5 (11.7) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.17 (1.3) | 9.0× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 1.13 (1.42) | 9.2× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 2.89 (3.38) |  |
|  |  | `ref_tv_batched_nms_cpu` | 2.44 (3.1) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.63 (1.77) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.01050557199960167}` | |
| clustered_5000 | equal | `sahi_numba_kernel` | 17.4 (19.3) |  |
|  |  | `fpp_array` (1 thread) | 2.42 (2.84) | 7.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 2.48 (2.82) | 7.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 50 (51.8) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 3.87 (4.24) | 12.9× vs `sahi_numba_agnostic_kernel`; 2.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 3.85 (4.32) | 13.0× vs `sahi_numba_agnostic_kernel`; 2.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 10.9 (12.6) |  |
|  |  | `ref_tv_batched_nms_cpu` | 9.68 (11.7) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 3.35 (3.43) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.04924347999985912}` | |
| clustered_20000 | equal | `sahi_numba_kernel` | 246 (275) |  |
|  |  | `fpp_array` (1 thread) | 16.5 (18.7) | 14.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 6.64 (7.03) | 37.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 717 (779) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 33.5 (35.1) | 21.4× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 33.5 (34.9) | 21.4× vs `sahi_numba_agnostic_kernel`; 2.7× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 90.9 (94) |  |
|  |  | `ref_tv_batched_nms_cpu` | 140 (146) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 24.1 (24.2) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.7212846880011057}` | |
| mixed_scale_500 | equal | `sahi_numba_kernel` | 0.699 (0.812) |  |
|  |  | `fpp_array` (1 thread) | 0.361 (0.411) | 1.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.35 (0.393) | 2.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 0.745 (0.82) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.371 (0.442) | 2.0× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.372 (0.414) | 2.0× vs `sahi_numba_agnostic_kernel`; 1.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 0.579 (0.658) |  |
|  |  | `ref_tv_batched_nms_cpu` | 0.767 (0.844) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.09 (1.23) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0005972819999442436}` | |
| mixed_scale_1000 | equal | `sahi_numba_kernel` | 1.39 (1.59) |  |
|  |  | `fpp_array` (1 thread) | 0.606 (0.664) | 2.3× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 0.622 (0.7) | 2.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 2.31 (2.72) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 0.688 (0.803) | 3.4× vs `sahi_numba_agnostic_kernel`; 2.6× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 0.7 (0.785) | 3.3× vs `sahi_numba_agnostic_kernel`; 2.5× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 1.77 (1.93) |  |
|  |  | `ref_tv_batched_nms_cpu` | 1.54 (1.75) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.25 (1.31) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.002399721999609028}` | |
| mixed_scale_2000 | equal | `sahi_numba_kernel` | 3.81 (4.03) |  |
|  |  | `fpp_array` (1 thread) | 1.19 (1.33) | 3.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 1.18 (1.29) | 3.2× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 11.8 (13.3) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 1.56 (1.75) | 7.6× vs `sahi_numba_agnostic_kernel`; 3.2× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 1.52 (1.76) | 7.8× vs `sahi_numba_agnostic_kernel`; 3.3× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 4.98 (5.77) |  |
|  |  | `ref_tv_batched_nms_cpu` | 3.23 (3.59) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 1.61 (1.7) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.010959833998640534}` | |
| mixed_scale_5000 | equal | `sahi_numba_kernel` | 18.2 (19.2) |  |
|  |  | `fpp_array` (1 thread) | 2.96 (3.31) | 6.2× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 3.03 (3.27) | 6.0× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 52.9 (59.2) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 4.3 (4.79) | 12.3× vs `sahi_numba_agnostic_kernel`; 5.1× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 4.42 (4.93) | 12.0× vs `sahi_numba_agnostic_kernel`; 4.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 21.8 (24.1) |  |
|  |  | `ref_tv_batched_nms_cpu` | 13.5 (15.4) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 3.39 (3.53) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0555745260007825}` | |
| mixed_scale_20000 | equal | `sahi_numba_kernel` | 263 (274) |  |
|  |  | `fpp_array` (1 thread) | 20.4 (20.7) | 12.9× vs `sahi_numba_kernel` |
|  |  | `fpp_array` (4 threads) | 8.11 (10.7) | 32.4× vs `sahi_numba_kernel` |
|  |  | `sahi_numba_agnostic_kernel` | 821 (827) |  |
|  |  | `fpp_array_agnostic` (1 thread) | 40.1 (41.8) | 20.5× vs `sahi_numba_agnostic_kernel`; 6.8× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `fpp_array_agnostic` (4 threads) | 39.5 (41.1) | 20.8× vs `sahi_numba_agnostic_kernel`; 6.9× vs `ref_powerboxes_rtree_nms_agnostic` |
|  |  | `ref_powerboxes_rtree_nms_agnostic` | 272 (280) |  |
|  |  | `ref_tv_batched_nms_cpu` | 187 (194) |  |
|  |  | `ref_tv_batched_nms_gpu_resident` | 24.9 (25.1) |  |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.8571151739997731}` | |

### merge.nms_postprocess.real (postprocess)

Load average 1.4 → 1.3; GPU 0: alone.

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| real_0000129_02411_d_0000138 | equal | `sahi_numba_full` | 1.39 (1.58) |  |
|  |  | `fpp_adapter` (1 thread) | 0.752 (0.879) | 1.8× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 0.725 (0.767) | 1.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.4603350390007108}` | |
| real_0000295_02000_d_0000031 | equal | `sahi_numba_full` | 3.05 (3.21) |  |
|  |  | `fpp_adapter` (1 thread) | 1.3 (1.44) | 2.3× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 1.31 (1.51) | 2.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.002944073999969987}` | |
| real_0000333_02157_d_0000012 | equal | `sahi_numba_full` | 0.682 (0.749) |  |
|  |  | `fpp_adapter` (1 thread) | 0.382 (0.49) | 1.8× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 0.378 (0.427) | 1.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0006225350007298402}` | |
| real_visdrone_mosaic_2x2 | equal | `sahi_numba_full` | 12.4 (14.5) |  |
|  |  | `fpp_adapter` (1 thread) | 2.95 (3.28) | 4.2× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 2.92 (3.27) | 4.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.012730672999168746}` | |
| real_visdrone_mosaic_4x4 | equal | `sahi_numba_full` | 41 (45.6) |  |
|  |  | `fpp_adapter` (1 thread) | 7.68 (8.42) | 5.3× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 7.75 (8.33) | 5.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0406511130004219}` | |

### merge.nms_postprocess.synthetic (postprocess)

Load average 0.6 → 1.2; GPU 0: alone.

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `sahi_numba_full` | 1 (1.06) |  |
|  |  | `fpp_adapter` (1 thread) | 0.537 (0.563) | 1.9× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 0.553 (0.587) | 1.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.46080869199977315}` | |
| uniform_1000 | equal | `sahi_numba_full` | 2.06 (2.18) |  |
|  |  | `fpp_adapter` (1 thread) | 0.931 (1.03) | 2.2× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 0.95 (1.06) | 2.2× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0019406440005695913}` | |
| uniform_2000 | equal | `sahi_numba_full` | 4.92 (5.29) |  |
|  |  | `fpp_adapter` (1 thread) | 1.63 (1.83) | 3.0× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 1.6 (1.92) | 3.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.004538626999419648}` | |
| uniform_5000 | equal | `sahi_numba_full` | 21.4 (22.7) |  |
|  |  | `fpp_adapter` (1 thread) | 3.96 (4.47) | 5.4× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 3.94 (4.42) | 5.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.022431433000747347}` | |
| uniform_20000 | equal | `sahi_numba_full` | 117 (125) |  |
|  |  | `fpp_adapter` (1 thread) | 16.1 (17.7) | 7.3× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 12.5 (13.5) | 9.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.12646673400013242}` | |
| seam_500 | equal | `sahi_numba_full` | 1.18 (1.29) |  |
|  |  | `fpp_adapter` (1 thread) | 0.63 (0.714) | 1.9× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 0.641 (0.726) | 1.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0010547700003371574}` | |
| seam_1000 | equal | `sahi_numba_full` | 2.56 (2.81) |  |
|  |  | `fpp_adapter` (1 thread) | 1.08 (1.21) | 2.4× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 1.09 (1.18) | 2.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.002700527000342845}` | |
| seam_2000 | equal | `sahi_numba_full` | 7.02 (7.53) |  |
|  |  | `fpp_adapter` (1 thread) | 1.91 (2.13) | 3.7× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 1.87 (2.18) | 3.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.006585727000128827}` | |
| seam_5000 | equal | `sahi_numba_full` | 32.8 (34.4) |  |
|  |  | `fpp_adapter` (1 thread) | 4.54 (4.85) | 7.2× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 4.46 (4.8) | 7.4× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.03187985500153445}` | |
| seam_20000 | equal | `sahi_numba_full` | 124 (133) |  |
|  |  | `fpp_adapter` (1 thread) | 19.4 (21.7) | 6.4× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 14.4 (15.4) | 8.6× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.12637103800079785}` | |
| clustered_500 | equal | `sahi_numba_full` | 1.07 (1.16) |  |
|  |  | `fpp_adapter` (1 thread) | 0.663 (0.739) | 1.6× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 0.648 (0.715) | 1.7× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0009679909999249503}` | |
| clustered_1000 | equal | `sahi_numba_full` | 2.1 (2.27) |  |
|  |  | `fpp_adapter` (1 thread) | 1.15 (1.22) | 1.8× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 1.13 (1.28) | 1.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0019356299999344628}` | |
| clustered_2000 | equal | `sahi_numba_full` | 5.07 (5.54) |  |
|  |  | `fpp_adapter` (1 thread) | 2.06 (2.21) | 2.5× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 2.01 (2.22) | 2.5× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.004866503000812372}` | |
| clustered_5000 | equal | `sahi_numba_full` | 19.2 (21.1) |  |
|  |  | `fpp_adapter` (1 thread) | 4.72 (5.6) | 4.1× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 4.68 (5.14) | 4.1× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.021121216001120047}` | |
| clustered_20000 | equal | `sahi_numba_full` | 268 (272) |  |
|  |  | `fpp_adapter` (1 thread) | 28.4 (29.5) | 9.5× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 16.9 (17.5) | 15.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.25842049200036854}` | |
| mixed_scale_500 | equal | `sahi_numba_full` | 1.06 (1.19) |  |
|  |  | `fpp_adapter` (1 thread) | 0.701 (0.765) | 1.5× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 0.694 (0.785) | 1.5× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.0010225239984720247}` | |
| mixed_scale_1000 | equal | `sahi_numba_full` | 2.19 (2.36) |  |
|  |  | `fpp_adapter` (1 thread) | 1.26 (1.41) | 1.7× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 1.25 (1.39) | 1.8× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.002012906999880215}` | |
| mixed_scale_2000 | equal | `sahi_numba_full` | 5.19 (5.57) |  |
|  |  | `fpp_adapter` (1 thread) | 2.34 (2.51) | 2.2× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 2.36 (2.54) | 2.2× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.005276830001093913}` | |
| mixed_scale_5000 | equal | `sahi_numba_full` | 21.5 (23.9) |  |
|  |  | `fpp_adapter` (1 thread) | 5.33 (5.82) | 4.0× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 5.51 (6.03) | 3.9× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.023579769000207307}` | |
| mixed_scale_20000 | equal | `sahi_numba_full` | 278 (281) |  |
|  |  | `fpp_adapter` (1 thread) | 32.2 (33.1) | 8.6× vs `sahi_numba_full` |
|  |  | `fpp_adapter` (4 threads) | 18.2 (18.9) | 15.3× vs `sahi_numba_full` |
| | | extra | `{"infeasible": {}, "slowest_reference_call_s": 0.3223605220009631}` | |

### merge.supervision_filters.synthetic (postprocess)

Load average 1.0 → 1.3; GPU 0: alone.

Detections.with_nms (IoU 0.5) and with_nmm (IoS 0.5) of the installed supervision against fastpipo.supervision, on boxes, class-aware. supervision 0.34 made both much faster than 0.33: a change of the reference shows here without a GPU. Synthetic sets are not evidence about real data. From 12,000 boxes the class buckets run on FastPiPo's threads. On a machine whose idle cores clock down, a multi-threaded row that runs right after a slow single-threaded reference can be slower than its 1-thread row (docs/guide/threads.md, 'The first call after a pause').

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform_500 | equal | `supervision_nms` | 4.05 (4.4) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.423 (0.457) | 9.6× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.431 (0.486) | 9.4× vs `supervision_nms` |
|  |  | `supervision_nmm` | 4.83 (5.36) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.428 (0.511) | 11.3× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.436 (0.519) | 11.1× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| uniform_1000 | equal | `supervision_nms` | 9.98 (10.7) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.557 (0.613) | 17.9× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.553 (0.638) | 18.0× vs `supervision_nms` |
|  |  | `supervision_nmm` | 9.12 (10.9) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.547 (0.602) | 16.7× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.55 (0.677) | 16.6× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| uniform_2000 | equal | `supervision_nms` | 35.2 (38.1) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.806 (0.887) | 43.7× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.824 (0.926) | 42.7× vs `supervision_nms` |
|  |  | `supervision_nmm` | 18.7 (21.6) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.785 (0.892) | 23.8× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.789 (0.831) | 23.7× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| uniform_5000 | equal | `supervision_nms` | 218 (226) |  |
|  |  | `fastpipo_nms` (1 thread) | 1.75 (1.9) | 124.3× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 1.77 (1.91) | 123.0× vs `supervision_nms` |
|  |  | `supervision_nmm` | 57.4 (62.7) |  |
|  |  | `fastpipo_nmm` (1 thread) | 1.6 (1.69) | 35.9× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 1.67 (1.7) | 34.3× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| uniform_20000 | equal | `supervision_nms` | 2.8e+03 (2.82e+03) |  |
|  |  | `fastpipo_nms` (1 thread) | 7.38 (7.57) | 379.4× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 3.69 (3.73) | 758.2× vs `supervision_nms` |
|  |  | `supervision_nmm` | 625 (658) |  |
|  |  | `fastpipo_nmm` (1 thread) | 6.46 (6.51) | 96.9× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 3.02 (3.47) | 207.3× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| seam_500 | equal | `supervision_nms` | 4.59 (5) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.448 (0.477) | 10.2× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.456 (0.573) | 10.1× vs `supervision_nms` |
|  |  | `supervision_nmm` | 5.14 (5.41) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.453 (0.501) | 11.4× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.447 (0.478) | 11.5× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| seam_1000 | equal | `supervision_nms` | 11.9 (12.7) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.587 (0.675) | 20.3× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.572 (0.645) | 20.9× vs `supervision_nms` |
|  |  | `supervision_nmm` | 10.2 (11.2) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.569 (0.598) | 17.9× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.566 (0.621) | 18.0× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| seam_2000 | equal | `supervision_nms` | 47.7 (53.6) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.929 (1.11) | 51.3× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.963 (1.02) | 49.5× vs `supervision_nms` |
|  |  | `supervision_nmm` | 21.2 (24.6) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.873 (0.993) | 24.3× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.863 (0.967) | 24.6× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| seam_5000 | equal | `supervision_nms` | 326 (345) |  |
|  |  | `fastpipo_nms` (1 thread) | 2.11 (2.2) | 154.6× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 2.09 (2.29) | 155.8× vs `supervision_nms` |
|  |  | `supervision_nmm` | 76.2 (78.4) |  |
|  |  | `fastpipo_nmm` (1 thread) | 1.9 (2) | 40.1× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 1.91 (2.1) | 39.9× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| seam_20000 | equal | `supervision_nms` | 4.81e+03 (4.83e+03) |  |
|  |  | `fastpipo_nms` (1 thread) | 9.86 (10.5) | 487.7× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 4.97 (5.23) | 968.1× vs `supervision_nms` |
|  |  | `supervision_nmm` | 835 (925) |  |
|  |  | `fastpipo_nmm` (1 thread) | 7.96 (8.53) | 104.9× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 3.54 (4.09) | 236.2× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| clustered_500 | equal | `supervision_nms` | 4.15 (4.8) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.459 (0.514) | 9.0× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.453 (0.513) | 9.2× vs `supervision_nms` |
|  |  | `supervision_nmm` | 4.69 (5.09) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.448 (0.512) | 10.5× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.451 (0.509) | 10.4× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| clustered_1000 | equal | `supervision_nms` | 10.4 (11.1) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.615 (0.687) | 17.0× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.616 (0.682) | 16.9× vs `supervision_nms` |
|  |  | `supervision_nmm` | 8.75 (10.2) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.596 (0.665) | 14.7× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.61 (0.667) | 14.3× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| clustered_2000 | equal | `supervision_nms` | 36.6 (38.3) |  |
|  |  | `fastpipo_nms` (1 thread) | 1.05 (1.15) | 34.9× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 1.06 (1.13) | 34.6× vs `supervision_nms` |
|  |  | `supervision_nmm` | 15.4 (16.6) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.919 (1.03) | 16.8× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.9 (0.969) | 17.1× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| clustered_5000 | equal | `supervision_nms` | 211 (215) |  |
|  |  | `fastpipo_nms` (1 thread) | 2.75 (2.97) | 76.9× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 2.71 (2.82) | 78.0× vs `supervision_nms` |
|  |  | `supervision_nmm` | 39.3 (40.6) |  |
|  |  | `fastpipo_nmm` (1 thread) | 2.02 (2.16) | 19.5× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 1.96 (2.25) | 20.1× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| clustered_20000 | equal | `supervision_nms` | 2.48e+03 (2.49e+03) |  |
|  |  | `fastpipo_nms` (1 thread) | 19.1 (21.5) | 129.6× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 7.59 (8.77) | 326.5× vs `supervision_nms` |
|  |  | `supervision_nmm` | 225 (236) |  |
|  |  | `fastpipo_nmm` (1 thread) | 7.94 (8.33) | 28.3× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 3.42 (3.48) | 65.8× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_500 | equal | `supervision_nms` | 4.11 (4.34) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.485 (0.52) | 8.5× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.483 (0.548) | 8.5× vs `supervision_nms` |
|  |  | `supervision_nmm` | 4.65 (5.31) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.481 (0.528) | 9.7× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.486 (0.534) | 9.6× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_1000 | equal | `supervision_nms` | 10.2 (10.9) |  |
|  |  | `fastpipo_nms` (1 thread) | 0.748 (0.853) | 13.6× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 0.746 (0.813) | 13.6× vs `supervision_nms` |
|  |  | `supervision_nmm` | 7.15 (8.32) |  |
|  |  | `fastpipo_nmm` (1 thread) | 0.699 (0.825) | 10.2× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 0.697 (0.754) | 10.3× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_2000 | equal | `supervision_nms` | 36.3 (38) |  |
|  |  | `fastpipo_nms` (1 thread) | 1.25 (1.4) | 29.0× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 1.27 (1.41) | 28.6× vs `supervision_nms` |
|  |  | `supervision_nmm` | 12.2 (13.8) |  |
|  |  | `fastpipo_nmm` (1 thread) | 1.05 (1.13) | 11.6× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 1.05 (1.17) | 11.6× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_5000 | equal | `supervision_nms` | 213 (217) |  |
|  |  | `fastpipo_nms` (1 thread) | 3.06 (3.12) | 69.6× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 3.1 (3.15) | 68.8× vs `supervision_nms` |
|  |  | `supervision_nmm` | 31.9 (33.3) |  |
|  |  | `fastpipo_nmm` (1 thread) | 2.25 (2.31) | 14.2× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 2.14 (2.15) | 14.9× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |
| mixed_scale_20000 | equal | `supervision_nms` | 2.64e+03 (2.67e+03) |  |
|  |  | `fastpipo_nms` (1 thread) | 22.4 (24.8) | 117.7× vs `supervision_nms` |
|  |  | `fastpipo_nms` (4 threads) | 8.88 (9.16) | 297.2× vs `supervision_nms` |
|  |  | `supervision_nmm` | 139 (139) |  |
|  |  | `fastpipo_nmm` (1 thread) | 9.45 (10.3) | 14.7× vs `supervision_nmm` |
|  |  | `fastpipo_nmm` (4 threads) | 4.01 (4.21) | 34.6× vs `supervision_nmm` |
| | | extra | `{"infeasible": {}}` | |

### obb.e2e.dota (end to end)

Load average 1.0 → 1.2; GPU 0: alone.

InferenceSlicer(overlap_filter=NONE) plus the FastPiPo adapter against InferenceSlicer with its own filter, same callback; e2e_none is the slicer with no filter (inference plus concatenation). The gain is large on dense validation images; images with hundreds of tiles (189 and 363) spend most of the time in inference and sparse DOTA8 tiles gain little. One small model, one threshold.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `e2e_none` | 86.8 (90) |  |
|  |  | `e2e_sv_nms` | 383 (387) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 87 (92) | 4.4× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 86.6 (88.1) | 4.4× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 202 (205) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 86.6 (88.1) | 2.3× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 87.8 (89.7) | 2.3× vs `e2e_sv_nmm` |
| P1053__1024__0___90 | equal | `e2e_none` | 89 (89.8) |  |
|  |  | `e2e_sv_nms` | 105 (113) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 90.1 (91.4) | 1.2× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 89.5 (92.1) | 1.2× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 100 (104) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 89.6 (90.5) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 88.9 (91.6) | 1.1× vs `e2e_sv_nmm` |
| P1142__1024__0___824 | equal | `e2e_none` | 85.5 (91.5) |  |
|  |  | `e2e_sv_nms` | 92.7 (94.6) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 87.1 (89.9) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 85.7 (91) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 92.1 (94.3) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 86.3 (87.2) | 1.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 86.7 (90.5) | 1.1× vs `e2e_sv_nmm` |
| P1161__1024__3296___1648 | equal | `e2e_none` | 81.8 (83.1) |  |
|  |  | `e2e_sv_nms` | 85.3 (87.2) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 83.8 (85.9) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 82.1 (83.9) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 84.8 (87.3) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 81.7 (85.1) | 1.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 81.6 (86.3) | 1.0× vs `e2e_sv_nmm` |
| P1470__1024__3296___1648 | equal | `e2e_none` | 79 (80.9) |  |
|  |  | `e2e_sv_nms` | 81.3 (86.6) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 81.3 (82.7) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 78.1 (84.6) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 83 (87) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 79.7 (82.4) | 1.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 79.9 (82.6) | 1.0× vs `e2e_sv_nmm` |
| P1571__1024__2976___0 | equal | `e2e_none` | 84.6 (86.7) |  |
|  |  | `e2e_sv_nms` | 88.8 (92.6) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 84.1 (86.5) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 84.4 (89.5) | 1.1× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 87.8 (90.1) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 84.3 (88) | 1.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 84.2 (87.9) | 1.0× vs `e2e_sv_nmm` |
| P1580__1024__824___824 | equal | `e2e_none` | 84.1 (86.9) |  |
|  |  | `e2e_sv_nms` | 88.3 (89.4) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 84.6 (88) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 84.3 (89.5) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 88.3 (93.2) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 84.5 (87.2) | 1.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 84.1 (86.2) | 1.1× vs `e2e_sv_nmm` |
| P1724__1024__0___824 | equal | `e2e_none` | 75.4 (78.1) |  |
|  |  | `e2e_sv_nms` | 76.3 (77.4) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 75.9 (78.5) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 76.2 (77.7) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 76 (77.2) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 75.7 (76.4) | 1.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 75.7 (76.3) | 1.0× vs `e2e_sv_nmm` |
| mosaic2x2_0 | equal | `e2e_none` | 173 (178) |  |
|  |  | `e2e_sv_nms` | 330 (340) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 173 (183) | 1.9× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 177 (179) | 1.9× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 269 (274) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 173 (185) | 1.6× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 173 (178) | 1.6× vs `e2e_sv_nmm` |
| mosaic2x2_1 | equal | `e2e_none` | 163 (166) |  |
|  |  | `e2e_sv_nms` | 170 (172) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 164 (164) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 163 (173) | 1.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 167 (174) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 161 (167) | 1.0× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 162 (165) | 1.0× vs `e2e_sv_nmm` |
| mosaic4x4 | equal | `e2e_none` | 649 (683) |  |
|  |  | `e2e_sv_nms` | 1.04e+03 (1.09e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 649 (663) | 1.6× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 649 (656) | 1.6× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 891 (908) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 651 (666) | 1.4× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 647 (672) | 1.4× vs `e2e_sv_nmm` |
| val_P0897 | ambiguous:3 | `e2e_none` | 537 (592) |  |
|  |  | `e2e_sv_nms` | 4.46e+03 (4.54e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 542 (624) | 8.2× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 558 (611) | 8.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 2.81e+03 (2.89e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 557 (608) | 5.1× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 552 (627) | 5.1× vs `e2e_sv_nmm` |
| val_P1478 | equal | `e2e_none` | 228 (245) |  |
|  |  | `e2e_sv_nms` | 1.36e+03 (1.42e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 231 (239) | 5.9× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 231 (237) | 5.9× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.71e+03 (1.79e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 233 (234) | 7.3× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 231 (234) | 7.4× vs `e2e_sv_nmm` |
| val_P0706 | equal | `e2e_none` | 115 (122) |  |
|  |  | `e2e_sv_nms` | 2.92e+03 (2.95e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 122 (127) | 23.9× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 123 (125) | 23.8× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.28e+03 (1.33e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 118 (127) | 10.8× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 118 (124) | 10.8× vs `e2e_sv_nmm` |
| val_P1397 | equal | `e2e_none` | 1.27e+03 (1.29e+03) |  |
|  |  | `e2e_sv_nms` | 2.19e+03 (2.26e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 1.27e+03 (1.31e+03) | 1.7× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 1.28e+03 (1.29e+03) | 1.7× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 2.26e+03 (2.33e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 1.29e+03 (1.32e+03) | 1.8× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 1.27e+03 (1.29e+03) | 1.8× vs `e2e_sv_nmm` |
| val_P0262 | ambiguous:1 | `e2e_none` | 243 (246) |  |
|  |  | `e2e_sv_nms` | 1.72e+03 (1.79e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 245 (252) | 7.0× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 247 (251) | 7.0× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 1.04e+03 (1.05e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 249 (254) | 4.2× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 248 (250) | 4.2× vs `e2e_sv_nmm` |
| val_P1854 | equal | `e2e_none` | 2.35e+03 (2.39e+03) |  |
|  |  | `e2e_sv_nms` | 3.24e+03 (3.3e+03) |  |
|  |  | `e2e_fpp_nms` (1 thread) | 2.38e+03 (2.39e+03) | 1.4× vs `e2e_sv_nms` |
|  |  | `e2e_fpp_nms` (4 threads) | 2.36e+03 (2.41e+03) | 1.4× vs `e2e_sv_nms` |
|  |  | `e2e_sv_nmm` | 3.19e+03 (3.22e+03) |  |
|  |  | `e2e_fpp_nmm` (1 thread) | 2.35e+03 (2.39e+03) | 1.4× vs `e2e_sv_nmm` |
|  |  | `e2e_fpp_nmm` (4 threads) | 2.36e+03 (2.4e+03) | 1.4× vs `e2e_sv_nmm` |

### obb.kernel.dota (kernel)

Load average 0.8 → 1.1; GPU 0: alone.

The core call (groups only) against supervision's oriented_box_non_max_suppression / _merge, IoU 0.5, class-aware. fpp_merge_groups is the NumPy corner merge alone, the part of greedy_nmm that is not in the core (it must stay in NumPy to be bit-exact with supervision).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `kernel_sv_nms` | 285 (296) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.266 (0.296) | 1071.5× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.284 (0.312) | 1003.4× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 94.1 (106) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.249 (0.28) | 378.3× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.261 (0.289) | 360.6× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.69 (0.799) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.669 (0.725) |  |
| P1053__1024__0___90 | equal | `kernel_sv_nms` | 16.7 (18.5) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.115 (0.147) | 144.8× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.115 (0.127) | 144.2× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 9.69 (10.6) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.109 (0.117) | 88.9× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.112 (0.136) | 86.4× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.48 (0.538) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.468 (0.621) |  |
| P1142__1024__0___824 | equal | `kernel_sv_nms` | 6.59 (7.02) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0851 (0.109) | 77.4× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.0833 (0.116) | 79.1× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 3.68 (4.23) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0792 (0.084) | 46.5× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.0779 (0.0997) | 47.3× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.436 (0.451) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.453 (0.499) |  |
| P1161__1024__3296___1648 | equal | `kernel_sv_nms` | 2.64 (2.88) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0787 (0.0864) | 33.6× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.081 (0.0878) | 32.6× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.44 (2.77) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.077 (0.0806) | 31.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.0817 (0.0935) | 29.8× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.126 (0.161) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.133 (0.15) |  |
| P1470__1024__3296___1648 | equal | `kernel_sv_nms` | 3.46 (3.75) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0863 (0.0899) | 40.1× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.0864 (0.104) | 40.1× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.5 (2.78) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0797 (0.0855) | 31.4× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.0806 (0.0927) | 31.0× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.36 (0.378) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.365 (0.382) |  |
| P1571__1024__2976___0 | equal | `kernel_sv_nms` | 5.27 (6.03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0796 (0.0887) | 66.2× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.0805 (0.0934) | 65.5× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.72 (3.1) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0765 (0.104) | 35.5× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.0744 (0.0838) | 36.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.477 (0.542) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.452 (0.548) |  |
| P1580__1024__824___824 | equal | `kernel_sv_nms` | 5.2 (5.93) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0796 (0.0843) | 65.4× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.082 (0.0886) | 63.4× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 2.61 (2.96) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0777 (0.0882) | 33.6× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.0775 (0.0895) | 33.7× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.451 (0.511) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.444 (0.505) |  |
| P1724__1024__0___824 | equal | `kernel_sv_nms` | 0.74 (0.826) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.0754 (0.0836) | 9.8× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.0811 (0.0942) | 9.1× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 0.18 (0.19) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0706 (0.079) | 2.5× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.0705 (0.073) | 2.5× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.124 (0.157) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.129 (0.149) |  |
| mosaic2x2_0 | equal | `kernel_sv_nms` | 152 (158) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.28 (0.304) | 542.8× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.27 (0.316) | 562.4× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 76.3 (88) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.25 (0.28) | 305.6× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.256 (0.312) | 298.8× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.574 (0.625) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.578 (0.709) |  |
| mosaic2x2_1 | equal | `kernel_sv_nms` | 7.56 (8.33) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.099 (0.108) | 76.4× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.102 (0.11) | 74.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 4.66 (6.01) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.0978 (0.109) | 47.6× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.0919 (0.1) | 50.7× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.467 (0.506) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.465 (0.521) |  |
| mosaic4x4 | equal | `kernel_sv_nms` | 378 (393) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.469 (0.551) | 807.4× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.452 (0.502) | 836.1× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 200 (211) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.424 (0.559) | 472.1× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.417 (0.491) | 480.4× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 0.817 (0.898) |  |
|  |  | `fpp_merge_groups` (4 threads) | 0.768 (0.9) |  |
| val_P0897 | ambiguous:3 | `kernel_sv_nms` | 3.54e+03 (3.64e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.84 (1.98) | 1922.8× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 2.01 (2.2) | 1760.0× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.92e+03 (2.01e+03) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.71 (1.98) | 1121.9× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 1.71 (1.91) | 1125.1× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 2.42 (2.78) |  |
|  |  | `fpp_merge_groups` (4 threads) | 2.37 (2.78) |  |
| val_P1478 | equal | `kernel_sv_nms` | 1.06e+03 (1.12e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.39 (1.52) | 766.6× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 1.4 (1.61) | 761.6× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 1.25e+03 (1.3e+03) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.29 (1.4) | 970.4× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 1.28 (1.48) | 973.7× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 2.09 (2.45) |  |
|  |  | `fpp_merge_groups` (4 threads) | 2.22 (2.52) |  |
| val_P0706 | equal | `kernel_sv_nms` | 2.67e+03 (2.75e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.39 (1.57) | 1922.0× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 1.33 (1.51) | 2006.3× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 991 (1.03e+03) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.31 (1.44) | 758.5× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 1.26 (1.64) | 784.9× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 1.62 (1.81) |  |
|  |  | `fpp_merge_groups` (4 threads) | 1.72 (2.19) |  |
| val_P1397 | equal | `kernel_sv_nms` | 866 (885) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.06 (1.15) | 813.7× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 1.05 (1.28) | 825.7× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 834 (873) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 1.03 (1.15) | 806.7× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.98 (1.13) | 850.6× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 1.21 (1.36) |  |
|  |  | `fpp_merge_groups` (4 threads) | 1.22 (1.32) |  |
| val_P0262 | ambiguous:1 | `kernel_sv_nms` | 1.38e+03 (1.47e+03) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 0.932 (1.01) | 1483.7× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 0.929 (1) | 1488.0× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 674 (695) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.891 (0.997) | 756.3× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 0.892 (0.96) | 755.1× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 1.31 (1.53) |  |
|  |  | `fpp_merge_groups` (4 threads) | 1.33 (1.79) |  |
| val_P1854 | equal | `kernel_sv_nms` | 837 (868) |  |
|  |  | `kernel_fpp_nms` (1 thread) | 1.15 (1.25) | 726.2× vs `kernel_sv_nms` |
|  |  | `kernel_fpp_nms` (4 threads) | 1.17 (1.38) | 715.7× vs `kernel_sv_nms` |
|  |  | `kernel_sv_nmm` | 687 (708) |  |
|  |  | `kernel_fpp_nmm` (1 thread) | 0.998 (1.11) | 688.5× vs `kernel_sv_nmm` |
|  |  | `kernel_fpp_nmm` (4 threads) | 1.04 (1.16) | 659.4× vs `kernel_sv_nmm` |
|  |  | `fpp_merge_groups` (1 thread) | 1.19 (1.27) |  |
|  |  | `fpp_merge_groups` (4 threads) | 1.2 (1.43) |  |

### obb.postprocess.dota (postprocess)

Load average 0.7 → 1.2; GPU 0: alone.

fastpipo.supervision.with_nms / with_nmm against Detections.with_nms / with_nmm on oriented boxes (IoU 0.5). The corner merge of with_nmm runs in NumPy, so NMM gains less than NMS.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| P0861__1024__0___1648 | equal | `post_sv_nms` | 292 (310) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.653 (0.703) | 447.2× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.673 (0.72) | 434.2× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 109 (128) |  |
|  |  | `post_fpp_nmm` (1 thread) | 1.19 (1.41) | 91.6× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 1.15 (1.41) | 94.7× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 150, "kept_nms": 150}` | |
| P1053__1024__0___90 | equal | `post_sv_nms` | 16.6 (18.6) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.433 (0.514) | 38.3× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.424 (0.579) | 39.1× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 12.4 (13.4) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.814 (0.9) | 15.3× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.799 (0.879) | 15.5× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 17, "kept_nms": 17}` | |
| P1142__1024__0___824 | equal | `post_sv_nms` | 6.18 (7.21) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.41 (0.479) | 15.0× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.404 (0.43) | 15.3× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 4.5 (4.77) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.756 (0.901) | 6.0× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.782 (1) | 5.8× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1161__1024__3296___1648 | equal | `post_sv_nms` | 2.7 (3.35) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.421 (0.582) | 6.4× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.412 (0.455) | 6.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 2.74 (3.67) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.49 (0.534) | 5.6× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.478 (0.522) | 5.7× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1470__1024__3296___1648 | equal | `post_sv_nms` | 3.84 (4.27) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.428 (0.455) | 9.0× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.429 (0.45) | 9.0× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.27 (3.71) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.693 (0.739) | 4.7× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.711 (0.751) | 4.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 6, "kept_nms": 6}` | |
| P1571__1024__2976___0 | equal | `post_sv_nms` | 5.97 (7.9) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.441 (0.491) | 13.5× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.428 (0.537) | 13.9× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.58 (3.84) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.871 (0.975) | 4.1× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.87 (0.999) | 4.1× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 3, "kept_nms": 3}` | |
| P1580__1024__824___824 | equal | `post_sv_nms` | 5.58 (6.26) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.425 (0.48) | 13.1× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.414 (0.45) | 13.5× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 3.52 (4.29) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.821 (0.884) | 4.3× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.788 (0.902) | 4.5× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 3, "kept_nms": 3}` | |
| P1724__1024__0___824 | equal | `post_sv_nms` | 0.835 (0.94) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.386 (0.415) | 2.2× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.374 (0.422) | 2.2× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 0.385 (0.459) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.485 (0.61) | 0.8× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.489 (0.553) | 0.8× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1, "kept_nms": 1}` | |
| mosaic2x2_0 | equal | `post_sv_nms` | 165 (174) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.733 (0.84) | 225.2× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.722 (0.788) | 228.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 97.9 (109) |  |
|  |  | `post_fpp_nmm` (1 thread) | 1.29 (1.4) | 75.9× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 1.29 (1.37) | 75.9× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 181, "kept_nms": 181}` | |
| mosaic2x2_1 | equal | `post_sv_nms` | 8.39 (8.95) |  |
|  |  | `post_fpp_nms` (1 thread) | 0.467 (0.494) | 18.0× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 0.477 (0.504) | 17.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 6.47 (6.91) |  |
|  |  | `post_fpp_nmm` (1 thread) | 0.922 (1.02) | 7.0× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 0.894 (0.955) | 7.2× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 14, "kept_nms": 14}` | |
| mosaic4x4 | equal | `post_sv_nms` | 418 (426) |  |
|  |  | `post_fpp_nms` (1 thread) | 1.05 (1.14) | 396.8× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 1.01 (1.12) | 412.4× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 244 (251) |  |
|  |  | `post_fpp_nmm` (1 thread) | 1.74 (2.3) | 140.4× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 1.74 (1.83) | 140.8× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 414, "kept_nms": 414}` | |
| val_P0897 | ambiguous:3 | `post_sv_nms` | 3.72e+03 (3.8e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 2.9 (3.05) | 1281.1× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 2.85 (3.56) | 1303.6× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 2.16e+03 (2.28e+03) |  |
|  |  | `post_fpp_nmm` (1 thread) | 5.02 (5.86) | 430.9× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 5.04 (5.28) | 429.0× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1779, "kept_nms": 1779}` | |
| val_P1478 | equal | `post_sv_nms` | 1.15e+03 (1.19e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 2.16 (2.36) | 534.1× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 2.36 (2.54) | 488.8× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 1.49e+03 (1.53e+03) |  |
|  |  | `post_fpp_nmm` (1 thread) | 4.13 (4.48) | 361.4× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 4.17 (4.54) | 358.5× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1477, "kept_nms": 1477}` | |
| val_P0706 | equal | `post_sv_nms` | 2.8e+03 (2.85e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 2.11 (2.29) | 1327.0× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 2.24 (2.52) | 1248.7× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 1.16e+03 (1.2e+03) |  |
|  |  | `post_fpp_nmm` (1 thread) | 3.57 (4.33) | 324.1× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 3.86 (4.1) | 299.5× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 837, "kept_nms": 837}` | |
| val_P1397 | equal | `post_sv_nms` | 924 (966) |  |
|  |  | `post_fpp_nms` (1 thread) | 1.79 (1.92) | 515.3× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 1.77 (1.83) | 523.0× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 945 (964) |  |
|  |  | `post_fpp_nmm` (1 thread) | 2.87 (3.47) | 329.2× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 2.89 (3.11) | 327.2× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 1028, "kept_nms": 1028}` | |
| val_P0262 | ambiguous:1 | `post_sv_nms` | 1.49e+03 (1.54e+03) |  |
|  |  | `post_fpp_nms` (1 thread) | 1.59 (1.87) | 940.7× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 1.61 (1.86) | 928.1× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 771 (810) |  |
|  |  | `post_fpp_nmm` (1 thread) | 2.7 (3.02) | 285.2× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 2.73 (3.13) | 282.6× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 881, "kept_nms": 881}` | |
| val_P1854 | equal | `post_sv_nms` | 865 (885) |  |
|  |  | `post_fpp_nms` (1 thread) | 1.86 (2.12) | 465.1× vs `post_sv_nms` |
|  |  | `post_fpp_nms` (4 threads) | 1.86 (2.07) | 466.2× vs `post_sv_nms` |
|  |  | `post_sv_nmm` | 773 (808) |  |
|  |  | `post_fpp_nmm` (1 thread) | 2.88 (3.13) | 268.0× vs `post_sv_nmm` |
|  |  | `post_fpp_nmm` (4 threads) | 2.83 (3.18) | 272.9× vs `post_sv_nmm` |
| | | extra | `{"kept_nmm": 979, "kept_nms": 979}` | |

### overhead.call.synthetic (postprocess)

Load average 1.3 → 1.1; GPU 0: alone.

The fixed cost of one call at N = 10 (validation, dtype handling, dispatch, result objects) for every public function that takes boxes, maps or images, on float32 C-contiguous input. No reference: the references are timed in the benchmark of each feature. decode_vitpose uses the transformers rule (no cv2).

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| nms N=10 | unchecked | `fpp_nms` (1 thread) | 0.133 (0.158) |  |
|  |  | `fpp_nms` (4 threads) | 0.134 (0.163) |  |
| greedy_nmm N=10 | unchecked | `fpp_greedy_nmm` (1 thread) | 0.133 (0.156) |  |
|  |  | `fpp_greedy_nmm` (4 threads) | 0.134 (0.155) |  |
| nmm N=10 | unchecked | `fpp_nmm` (1 thread) | 0.134 (0.16) |  |
|  |  | `fpp_nmm` (4 threads) | 0.134 (0.159) |  |
| soft_nms N=10 | unchecked | `fpp_soft_nms` (1 thread) | 0.218 (0.254) |  |
|  |  | `fpp_soft_nms` (4 threads) | 0.219 (0.251) |  |
| weighted_boxes_fusion N=10 | unchecked | `fpp_weighted_boxes_fusion` (1 thread) | 0.353 (0.407) |  |
|  |  | `fpp_weighted_boxes_fusion` (4 threads) | 0.354 (0.406) |  |
| non_maximum_weighted N=10 | unchecked | `fpp_non_maximum_weighted` (1 thread) | 0.372 (0.43) |  |
|  |  | `fpp_non_maximum_weighted` (4 threads) | 0.375 (0.438) |  |
| box_iou N=10 | unchecked | `fpp_box_iou` (1 thread) | 0.101 (0.117) |  |
|  |  | `fpp_box_iou` (4 threads) | 0.0994 (0.116) |  |
| mask_iou N=10 | unchecked | `fpp_mask_iou` (1 thread) | 0.224 (0.268) |  |
|  |  | `fpp_mask_iou` (4 threads) | 0.226 (0.264) |  |
| merge_tiles N=10 | unchecked | `fpp_merge_tiles` (1 thread) | 0.289 (0.335) |  |
|  |  | `fpp_merge_tiles` (4 threads) | 0.285 (0.334) |  |
| tile_grid N=10 | unchecked | `fpp_tile_grid` (1 thread) | 0.0925 (0.111) |  |
|  |  | `fpp_tile_grid` (4 threads) | 0.0924 (0.11) |  |
| crop_tiles N=10 | unchecked | `fpp_crop_tiles` (1 thread) | 0.0479 (0.059) |  |
|  |  | `fpp_crop_tiles` (4 threads) | 0.0485 (0.0598) |  |
| classify N=10 | unchecked | `fpp_classify` (1 thread) | 0.223 (0.263) |  |
|  |  | `fpp_classify` (4 threads) | 0.224 (0.275) |  |
| decode_yolo N=10 | unchecked | `fpp_decode_yolo` (1 thread) | 0.241 (0.275) |  |
|  |  | `fpp_decode_yolo` (4 threads) | 0.241 (0.28) |  |
| decode_end2end N=10 | unchecked | `fpp_decode_end2end` (1 thread) | 0.142 (0.174) |  |
|  |  | `fpp_decode_end2end` (4 threads) | 0.143 (0.166) |  |
| oks_nms N=10 | unchecked | `fpp_oks_nms` (1 thread) | 0.359 (0.417) |  |
|  |  | `fpp_oks_nms` (4 threads) | 0.359 (0.408) |  |
| soft_oks_nms N=10 | unchecked | `fpp_soft_oks_nms` (1 thread) | 0.271 (0.312) |  |
|  |  | `fpp_soft_oks_nms` (4 threads) | 0.271 (0.312) |  |
| decode_simcc N=10 | unchecked | `fpp_decode_simcc` (1 thread) | 0.316 (0.362) |  |
|  |  | `fpp_decode_simcc` (4 threads) | 0.315 (0.36) |  |
| decode_vitpose N=10 | unchecked | `fpp_decode_vitpose` (1 thread) | 1.48 (1.67) |  |
|  |  | `fpp_decode_vitpose` (4 threads) | 1.48 (1.67) |  |
| sahi_nms N=10 | unchecked | `fpp_sahi_nms` (1 thread) | 0.106 (0.124) |  |
|  |  | `fpp_sahi_nms` (4 threads) | 0.106 (0.126) |  |
| sahi_greedy_nmm N=10 | unchecked | `fpp_sahi_greedy_nmm` (1 thread) | 0.107 (0.126) |  |
|  |  | `fpp_sahi_greedy_nmm` (4 threads) | 0.107 (0.129) |  |

### preprocess.full.synthetic (postprocess)

Load average 0.9 → 1.3; GPU 0: alone.

Preprocessor.__call__ against cv2.resize plus the NumPy chain and against cv2.dnn.blobFromImages on a plain resize. full_cv2_resize_only is the floor both share; FastPiPo does not beat OpenCV at resizing. ResizeCrop(256, 224) gains least: the crop makes the tensor small. full_torchvision_pil_different_resize is a different resize algorithm, a reference point only.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| letterbox640/1080x1920/b1 | equal | `full_fastpipo` (1 thread) | 2.3 (3.58) | 7.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 2.34 (3.61) | 7.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 2.2 (2.53) | 8.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 2.2 (2.5) | 8.0× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 17.6 (18.8) |  |
|  |  | `full_cv2_resize_only` | 1.4 (1.56) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 3.26 (5.24) | 1.5× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (4 threads) | 3.4 (5.26) | 1.4× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 4.74 (7.26) |  |
| shorter800_max1333/1080x1920/b1 | equal | `full_fastpipo` (1 thread) | 6.7 (10.7) | 6.4× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 6.77 (10.6) | 6.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 6.54 (7.05) | 6.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 6.5 (6.93) | 6.6× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 42.8 (45.8) |  |
|  |  | `full_cv2_resize_only` | 4.44 (4.77) |  |
| resizecrop256_224/1080x1920/b1 | equal | `full_fastpipo` (1 thread) | 0.949 (1.04) | 2.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 0.942 (1.03) | 2.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 0.965 (1.09) | 2.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 0.964 (1.05) | 2.6× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 2.47 (2.66) |  |
|  |  | `full_cv2_resize_only` | 0.633 (0.714) |  |
|  |  | `full_torchvision_pil_different_resize` | 13.5 (14.5) |  |
| letterbox640/1080x1920/b8 | equal | `full_fastpipo_workers4` (1 thread) | 10.9 (11.7) | 12.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (4 threads) | 10.9 (11.7) | 12.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 22.2 (23.5) | 6.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 22.3 (24.1) | 6.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 15.4 (16.2) | 8.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 15.5 (16.7) | 8.6× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 133 (141) |  |
|  |  | `full_cv2_resize_only` | 7.52 (8.09) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 30.3 (31.8) | 1.8× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (4 threads) | 30.2 (32) | 1.8× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 55 (58) |  |
| shorter800_max1333/1080x1920/b8 | equal | `full_fastpipo_workers4` (1 thread) | 21.1 (33) | 16.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (4 threads) | 21.2 (33.8) | 16.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 68.8 (72.8) | 5.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 69.2 (73.3) | 4.9× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 50.8 (53.8) | 6.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 51.1 (54.7) | 6.7× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 341 (352) |  |
|  |  | `full_cv2_resize_only` | 25.2 (26.9) |  |
| resizecrop256_224/1080x1920/b8 | equal | `full_fastpipo_workers4` (1 thread) | 3.28 (3.69) | 5.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (4 threads) | 3.3 (3.65) | 5.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 5.78 (6.47) | 3.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 5.73 (6.16) | 3.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 5.71 (6.19) | 3.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 5.71 (6.09) | 3.3× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 18.7 (20.4) |  |
|  |  | `full_cv2_resize_only` | 3.93 (4.29) |  |
|  |  | `full_torchvision_pil_different_resize` | 110 (116) |  |
| letterbox640/2160x3840/b1 | equal | `full_fastpipo` (1 thread) | 2.29 (2.43) | 7.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 2.3 (2.44) | 7.0× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 2.28 (2.47) | 7.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 2.3 (2.45) | 7.0× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 16.1 (17.2) |  |
|  |  | `full_cv2_resize_only` | 1.2 (1.29) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 3.62 (3.79) | 1.2× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (4 threads) | 3.6 (3.83) | 1.2× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 4.21 (4.44) |  |
| shorter800_max1333/2160x3840/b1 | equal | `full_fastpipo` (1 thread) | 7.43 (8.1) | 5.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 7.38 (7.92) | 5.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 7.4 (7.96) | 5.5× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 7.39 (8.05) | 5.5× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 40.7 (43.8) |  |
|  |  | `full_cv2_resize_only` | 4.01 (4.37) |  |
| resizecrop256_224/2160x3840/b1 | equal | `full_fastpipo` (1 thread) | 1.09 (1.17) | 2.4× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 1.09 (1.18) | 2.4× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 1.11 (1.2) | 2.4× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 1.11 (1.19) | 2.4× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 2.65 (2.9) |  |
|  |  | `full_cv2_resize_only` | 0.785 (0.859) |  |
|  |  | `full_torchvision_pil_different_resize` | 42.3 (45.7) |  |
| letterbox640/2160x3840/b8 | equal | `full_fastpipo_workers4` (1 thread) | 7.47 (8.25) | 16.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (4 threads) | 7.55 (8.21) | 16.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 15.2 (16.7) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 15.3 (16.2) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 15.2 (16) | 8.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 15.2 (16.1) | 8.2× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 125 (130) |  |
|  |  | `full_cv2_resize_only` | 7.5 (7.98) |  |
|  |  | `plainresize640_fastpipo` (1 thread) | 24.5 (26.2) | 1.6× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_fastpipo` (4 threads) | 24.4 (26.5) | 1.6× vs `plainresize640_cv2_blobFromImages` |
|  |  | `plainresize640_cv2_blobFromImages` | 38.1 (39.3) |  |
| shorter800_max1333/2160x3840/b8 | equal | `full_fastpipo_workers4` (1 thread) | 22.8 (36.1) | 15.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (4 threads) | 22.6 (36.6) | 15.3× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 74.3 (78.9) | 4.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 74.2 (77.2) | 4.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 56.7 (59.5) | 6.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 56.3 (61) | 6.1× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 345 (370) |  |
|  |  | `full_cv2_resize_only` | 30.5 (32) |  |
| resizecrop256_224/2160x3840/b8 | equal | `full_fastpipo_workers4` (1 thread) | 3.36 (3.7) | 5.7× vs `full_numpy_chain` |
|  |  | `full_fastpipo_workers4` (4 threads) | 3.37 (3.67) | 5.6× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (1 thread) | 6.03 (6.53) | 3.2× vs `full_numpy_chain` |
|  |  | `full_fastpipo` (4 threads) | 6.06 (6.59) | 3.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (1 thread) | 6.05 (6.54) | 3.1× vs `full_numpy_chain` |
|  |  | `full_fastpipo_out` (4 threads) | 6.01 (6.39) | 3.2× vs `full_numpy_chain` |
|  |  | `full_numpy_chain` | 19 (20.3) |  |
|  |  | `full_cv2_resize_only` | 4.33 (4.69) |  |
|  |  | `full_torchvision_pil_different_resize` | 341 (356) |  |

### preprocess.kernel.synthetic (kernel)

Load average 0.6 → 1.3; GPU 0: alone.

The fused pack kernel (pad, channel order, normalize, NCHW in one pass) against the NumPy chain on the same resized image. cv2.resize is not part of this level. Speed is a by-product.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| letterbox640/1080x1920/b1 | equal | `kernel_fastpipo` (1 thread) | 1.01 (1.09) | 16.7× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 0.999 (1.08) | 16.9× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 16.8 (18.3) |  |
|  |  | `kernel_u16_in_f32_out_fastpipo` (1 thread) | 0.867 (0.934) | 19.7× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_fastpipo` (4 threads) | 0.872 (0.948) | 19.6× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_numpy_chain` | 17.1 (18.1) |  |
|  |  | `kernel_f32_in_f32_out_fastpipo` (1 thread) | 0.822 (0.885) | 21.5× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_fastpipo` (4 threads) | 0.821 (0.874) | 21.5× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_numpy_chain` | 17.7 (18.6) |  |
|  |  | `kernel_u8_in_f16_out_fastpipo` (1 thread) | 0.69 (0.756) | 33.3× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_fastpipo` (4 threads) | 0.695 (0.763) | 33.1× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_numpy_chain` | 23 (24.5) |  |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (1 thread) | 0.563 (0.616) | 35.2× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (4 threads) | 0.568 (0.628) | 34.8× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_numpy_chain` | 19.8 (21.4) |  |
| shorter800_max1333/1080x1920/b1 | equal | `kernel_fastpipo` (1 thread) | 3.33 (3.6) | 12.2× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 3.3 (3.58) | 12.3× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 40.6 (43.9) |  |
| resizecrop256_224/1080x1920/b1 | equal | `kernel_fastpipo` (1 thread) | 0.235 (0.265) | 7.9× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 0.235 (0.27) | 7.9× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 1.85 (2.06) |  |
| letterbox640/1080x1920/b8 | equal | `kernel_fastpipo` (1 thread) | 7.58 (7.91) | 16.4× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 7.61 (8.06) | 16.4× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 125 (129) |  |
| shorter800_max1333/1080x1920/b8 | equal | `kernel_fastpipo` (1 thread) | 25.9 (28) | 12.4× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 25.8 (27.9) | 12.5× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 321 (345) |  |
| resizecrop256_224/1080x1920/b8 | equal | `kernel_fastpipo` (1 thread) | 1.57 (1.71) | 9.2× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 1.57 (1.75) | 9.2× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 14.5 (15.2) |  |
| letterbox640/2160x3840/b1 | equal | `kernel_fastpipo` (1 thread) | 0.987 (1.07) | 14.5× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 0.978 (1.06) | 14.6× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 14.3 (15) |  |
|  |  | `kernel_u16_in_f32_out_fastpipo` (1 thread) | 0.84 (0.9) | 16.6× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_fastpipo` (4 threads) | 0.834 (0.899) | 16.7× vs `kernel_u16_in_f32_out_numpy_chain` |
|  |  | `kernel_u16_in_f32_out_numpy_chain` | 14 (15.2) |  |
|  |  | `kernel_f32_in_f32_out_fastpipo` (1 thread) | 0.773 (0.821) | 18.2× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_fastpipo` (4 threads) | 0.779 (0.819) | 18.0× vs `kernel_f32_in_f32_out_numpy_chain` |
|  |  | `kernel_f32_in_f32_out_numpy_chain` | 14.1 (15.3) |  |
|  |  | `kernel_u8_in_f16_out_fastpipo` (1 thread) | 0.686 (0.761) | 28.4× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_fastpipo` (4 threads) | 0.694 (0.765) | 28.1× vs `kernel_u8_in_f16_out_numpy_chain` |
|  |  | `kernel_u8_in_f16_out_numpy_chain` | 19.5 (20.9) |  |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (1 thread) | 0.567 (0.636) | 27.9× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_fastpipo` (4 threads) | 0.564 (0.641) | 28.0× vs `kernel_u8_in_i8_quantized_out_numpy_chain` |
|  |  | `kernel_u8_in_i8_quantized_out_numpy_chain` | 15.8 (17.3) |  |
| shorter800_max1333/2160x3840/b1 | equal | `kernel_fastpipo` (1 thread) | 3.29 (3.48) | 12.1× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 3.27 (3.47) | 12.2× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 39.8 (41.5) |  |
| resizecrop256_224/2160x3840/b1 | equal | `kernel_fastpipo` (1 thread) | 0.242 (0.277) | 7.7× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 0.243 (0.284) | 7.7× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 1.87 (2.06) |  |
| letterbox640/2160x3840/b8 | equal | `kernel_fastpipo` (1 thread) | 7.61 (8.23) | 15.5× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 7.59 (8.29) | 15.6× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 118 (127) |  |
| shorter800_max1333/2160x3840/b8 | equal | `kernel_fastpipo` (1 thread) | 25.7 (27) | 12.5× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 25.9 (27.1) | 12.4× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 320 (346) |  |
| resizecrop256_224/2160x3840/b8 | equal | `kernel_fastpipo` (1 thread) | 1.53 (1.73) | 9.3× vs `kernel_numpy_chain` |
|  |  | `kernel_fastpipo` (4 threads) | 1.55 (1.73) | 9.2× vs `kernel_numpy_chain` |
|  |  | `kernel_numpy_chain` | 14.2 (15.4) |  |

### tiling.inference_slicer.supervision (end to end)

Load average 2.1 → 1.2; GPU 0: alone.

supervision's InferenceSlicer with its own overlap filter (NMS, IoU 0.5; NMM, IoS 0.5; batch 1 and 8) against the same slicer with overlap_filter=NONE followed by fastpipo.supervision.with_nms / with_nmm. The gain comes from the filter alone, so it is largest on dense images at batch 8 (most for NMS on the 4x4 mosaic) and close to none on sparse ones. supervision runs no full-image pass and tiles slightly differently from SAHI, so box counts are not comparable to SAHI's.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `nms_iou_b1` | 120 (128) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 108 (113) | 1.1× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (4 threads) | 108 (113) | 1.1× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 90 (91.5) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 78.1 (80.3) | 1.2× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (4 threads) | 78.7 (80.8) | 1.1× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 118 (126) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 108 (114) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (4 threads) | 108 (112) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 87.5 (89.8) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 78.8 (80.4) | 1.1× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (4 threads) | 78.9 (80.2) | 1.1× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 1097, "boxes_out": 423, "callback_median_ms": 103.35306349998064, "concat_median_ms": 0.16010399986043922, "filter_median_ms": 9.318991499640106}, "nmm_ios_b1_fpp": {"boxes_into_filter": 1097, "boxes_out": 423, "callback_median_ms": 102.10451800048759, "concat_me` | |
| visdrone_mosaic_2x2 | equal | `nms_iou_b1` | 430 (444) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 369 (396) | 1.2× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (4 threads) | 369 (383) | 1.2× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 233 (239) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 171 (177) | 1.4× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (4 threads) | 172 (180) | 1.4× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 403 (426) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 368 (381) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (4 threads) | 370 (400) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 202 (216) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 169 (174) | 1.2× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (4 threads) | 170 (176) | 1.2× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 2861, "boxes_out": 1429, "callback_median_ms": 356.3726530014719, "concat_median_ms": 0.42543149947960046, "filter_median_ms": 31.38967400036563}, "nmm_ios_b1_fpp": {"boxes_into_filter": 2861, "boxes_out": 1429, "callback_median_ms": 353.0754290004552, "concat_me` | |
| 0000333_02157_d_0000012 | equal | `nms_iou_b1` | 109 (116) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 107 (115) | 1.0× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (4 threads) | 107 (116) | 1.0× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 61.4 (62.3) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 60.6 (62.2) | 1.0× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (4 threads) | 60.8 (62.9) | 1.0× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 110 (114) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 106 (112) | 1.0× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (4 threads) | 107 (112) | 1.0× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 62 (63.2) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 60.6 (62) | 1.0× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (4 threads) | 60.6 (61.7) | 1.0× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 148, "boxes_out": 84, "callback_median_ms": 103.46375900007843, "concat_median_ms": 0.1477724999858765, "filter_median_ms": 1.8881940000028408}, "nmm_ios_b1_fpp": {"boxes_into_filter": 148, "boxes_out": 84, "callback_median_ms": 101.98503400079062, "concat_median` | |
| 0000129_02411_d_0000138 | equal | `nms_iou_b1` | 198 (214) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 196 (201) | 1.0× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (4 threads) | 196 (206) | 1.0× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 93.7 (103) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 90.4 (99.6) | 1.0× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (4 threads) | 90.1 (94.8) | 1.0× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 201 (211) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 196 (216) | 1.0× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (4 threads) | 196 (204) | 1.0× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 93.3 (103) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 90.1 (99.3) | 1.0× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (4 threads) | 89.6 (101) | 1.0× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 457, "boxes_out": 251, "callback_median_ms": 188.50563049909397, "concat_median_ms": 0.202488499780884, "filter_median_ms": 5.1815780002471}, "nmm_ios_b1_fpp": {"boxes_into_filter": 457, "boxes_out": 251, "callback_median_ms": 188.51421500221477, "concat_median_m` | |
| visdrone_mosaic_4x4 | equal | `nms_iou_b1` | 1.98e+03 (2.02e+03) |  |
|  |  | `nms_iou_b1_fpp` (1 thread) | 1.47e+03 (1.55e+03) | 1.3× vs `nms_iou_b1` |
|  |  | `nms_iou_b1_fpp` (4 threads) | 1.47e+03 (1.53e+03) | 1.3× vs `nms_iou_b1` |
|  |  | `nms_iou_b8` | 1.16e+03 (1.18e+03) |  |
|  |  | `nms_iou_b8_fpp` (1 thread) | 640 (652) | 1.8× vs `nms_iou_b8` |
|  |  | `nms_iou_b8_fpp` (4 threads) | 639 (647) | 1.8× vs `nms_iou_b8` |
|  |  | `nmm_ios_b1` | 1.63e+03 (1.67e+03) |  |
|  |  | `nmm_ios_b1_fpp` (1 thread) | 1.47e+03 (1.52e+03) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b1_fpp` (4 threads) | 1.47e+03 (1.52e+03) | 1.1× vs `nmm_ios_b1` |
|  |  | `nmm_ios_b8` | 798 (833) |  |
|  |  | `nmm_ios_b8_fpp` (1 thread) | 641 (659) | 1.2× vs `nmm_ios_b8` |
|  |  | `nmm_ios_b8_fpp` (4 threads) | 641 (659) | 1.2× vs `nmm_ios_b8` |
| | | extra | `{"nmm_ios_b1": {"boxes_into_filter": 8279, "boxes_out": 4560, "callback_median_ms": 1406.1744890000227, "concat_median_ms": 1.3369379998948716, "filter_median_ms": 158.02331349959786}, "nmm_ios_b1_fpp": {"boxes_into_filter": 8279, "boxes_out": 4560, "callback_median_ms": 1413.3791620079137, "concat_` | |

### tiling.sliced_sahi.imgsz1280_bs1 (end to end)

Load average 0.9 → 1.4; GPU 0: alone.

The context configuration of the same benchmark: imgsz 1280, batch 1, conf 0.25, on the densest image and the 2x2 mosaic. Slower inference leaves less to gain: the array-native path gains less here.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 216 (236) |  |
|  |  | `sahi_adapter` (1 thread) | 210 (219) | 1.0× vs `sahi_numba` |
|  |  | `sahi_adapter` (4 threads) | 206 (214) | 1.0× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 196 (203) | 1.1× vs `sahi_numba`; 1.1× vs `sahi_auto` |
|  |  | `array_native` (4 threads) | 196 (204) | 1.1× vs `sahi_numba`; 1.1× vs `sahi_auto` |
|  |  | `sahi_auto` | 217 (230) |  |
| | | extra | `{"outputs": {"array_native_out": 278, "sahi_adapter_out": 278, "sahi_auto_pp_out": 278, "sahi_numba_pp_out": 278}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.1059513092041016, "sahi_auto_pp": 10.886549949645996, "sahi_numba_pp": 10.89775562286377}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 627 (636) |  |
|  |  | `sahi_adapter` (1 thread) | 608 (626) | 1.0× vs `sahi_numba` |
|  |  | `sahi_adapter` (4 threads) | 608 (632) | 1.0× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 591 (599) | 1.1× vs `sahi_numba`; 1.1× vs `sahi_auto` |
|  |  | `array_native` (4 threads) | 592 (598) | 1.1× vs `sahi_numba`; 1.1× vs `sahi_auto` |
|  |  | `sahi_auto` | 628 (651) |  |
| | | extra | `{"outputs": {"array_native_out": 948, "sahi_adapter_out": 948, "sahi_auto_pp_out": 948, "sahi_numba_pp_out": 948}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 4.907846450805664, "sahi_auto_pp": 25.16186237335205, "sahi_numba_pp": 24.731159210205078}}` | |

### tiling.sliced_sahi.imgsz640_bs8 (end to end)

Load average 1.0 → 1.2; GPU 0: alone.

get_sliced_prediction on a VisDrone-fine-tuned model, GPU, imgsz 640, batch 8, conf 0.1, GREEDYNMM / IoS 0.5. sahi_numba is the baseline; sahi_adapter swaps in FastGreedyNMMPostprocess (the drop-in); array_native skips ObjectPrediction entirely (one line changed in user code); sahi_auto is SAHI's auto backend (torchvision on GPU), a separate labeled number. The gain is large only for dense images with fast inference; on the median-density and 1920x1080 images it is small.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 0000295_02000_d_0000031 | equal | `sahi_numba` | 126 (132) |  |
|  |  | `sahi_adapter` (1 thread) | 113 (117) | 1.1× vs `sahi_numba` |
|  |  | `sahi_adapter` (4 threads) | 113 (118) | 1.1× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 96.9 (101) | 1.3× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `array_native` (4 threads) | 96.1 (98.6) | 1.3× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 124 (132) |  |
| | | extra | `{"outputs": {"array_native_out": 454, "sahi_adapter_out": 454, "sahi_auto_pp_out": 454, "sahi_numba_pp_out": 454}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 2.7098655700683594, "sahi_auto_pp": 16.524553298950195, "sahi_numba_pp": 17.107605934143066}}` | |
| visdrone_mosaic_2x2 | equal | `sahi_numba` | 274 (285) |  |
|  |  | `sahi_adapter` (1 thread) | 237 (256) | 1.2× vs `sahi_numba` |
|  |  | `sahi_adapter` (4 threads) | 238 (250) | 1.2× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 194 (199) | 1.4× vs `sahi_numba`; 1.5× vs `sahi_auto` |
|  |  | `array_native` (4 threads) | 194 (204) | 1.4× vs `sahi_numba`; 1.4× vs `sahi_auto` |
|  |  | `sahi_auto` | 281 (298) |  |
| | | extra | `{"outputs": {"array_native_out": 1508, "sahi_adapter_out": 1508, "sahi_auto_pp_out": 1508, "sahi_numba_pp_out": 1508}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 7.265329360961914, "sahi_auto_pp": 52.935123443603516, "sahi_numba_pp": 41.32974147796631}}` | |
| 0000333_02157_d_0000012 | equal | `sahi_numba` | 84.5 (86.7) |  |
|  |  | `sahi_adapter` (1 thread) | 82.2 (84.2) | 1.0× vs `sahi_numba` |
|  |  | `sahi_adapter` (4 threads) | 82.9 (87.6) | 1.0× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 80.4 (82.8) | 1.1× vs `sahi_numba`; 1.0× vs `sahi_auto` |
|  |  | `array_native` (4 threads) | 80.6 (81.9) | 1.0× vs `sahi_numba`; 1.0× vs `sahi_auto` |
|  |  | `sahi_auto` | 84.2 (88.5) |  |
| | | extra | `{"outputs": {"array_native_out": 101, "sahi_adapter_out": 101, "sahi_auto_pp_out": 101, "sahi_numba_pp_out": 101}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 0.8654594421386719, "sahi_auto_pp": 2.792954444885254, "sahi_numba_pp": 2.77101993560791}}` | |
| 0000129_02411_d_0000138 | equal | `sahi_numba` | 145 (147) |  |
|  |  | `sahi_adapter` (1 thread) | 138 (148) | 1.0× vs `sahi_numba` |
|  |  | `sahi_adapter` (4 threads) | 138 (144) | 1.0× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 130 (136) | 1.1× vs `sahi_numba`; 1.1× vs `sahi_auto` |
|  |  | `array_native` (4 threads) | 130 (136) | 1.1× vs `sahi_numba`; 1.1× vs `sahi_auto` |
|  |  | `sahi_auto` | 145 (152) |  |
| | | extra | `{"outputs": {"array_native_out": 291, "sahi_adapter_out": 291, "sahi_auto_pp_out": 291, "sahi_numba_pp_out": 291}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 1.796722412109375, "sahi_auto_pp": 7.931113243103027, "sahi_numba_pp": 7.603764533996582}}` | |
| visdrone_mosaic_4x4 | equal | `sahi_numba` | 938 (955) |  |
|  |  | `sahi_adapter` (1 thread) | 823 (842) | 1.1× vs `sahi_numba` |
|  |  | `sahi_adapter` (4 threads) | 824 (845) | 1.1× vs `sahi_numba` |
|  |  | `array_native` (1 thread) | 703 (715) | 1.3× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `array_native` (4 threads) | 703 (715) | 1.3× vs `sahi_numba`; 1.3× vs `sahi_auto` |
|  |  | `sahi_auto` | 935 (961) |  |
| | | extra | `{"outputs": {"array_native_out": 4599, "sahi_adapter_out": 4599, "sahi_auto_pp_out": 4599, "sahi_numba_pp_out": 4599}, "sahi_postprocess_median_ms": {"sahi_adapter_pp": 21.253108978271484, "sahi_auto_pp": 133.46600532531738, "sahi_numba_pp": 137.09044456481934}}` | |

### tiling.tile_grid_crop.synthetic (postprocess)

Load average 0.5 → 1.2; GPU 0: alone.

Tile 512, SAHI overlap ratio 0.2, supervision overlap 102 px (the same pixel overlap). Cutting the tiles takes a fraction of a millisecond per image: it is not where the time goes. What is left is the Python loop of the layout and one slice per tile. Single-threaded, random uint8 images.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 1080x1920 | unchecked | `fastpipo_sahi` (1 thread) | 0.134 (0.151) | 1.3× vs `sahi_slice_image` |
|  |  | `fastpipo_sahi` (4 threads) | 0.134 (0.153) | 1.3× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.179 (0.217) |  |
|  |  | `fastpipo_supervision` (1 thread) | 0.126 (0.144) | 6.1× vs `supervision_generate_offset_crop` |
|  |  | `fastpipo_supervision` (4 threads) | 0.127 (0.16) | 6.0× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 0.765 (0.86) |  |
| 2160x3840 | unchecked | `fastpipo_sahi` (1 thread) | 0.205 (0.24) | 1.7× vs `sahi_slice_image` |
|  |  | `fastpipo_sahi` (4 threads) | 0.208 (0.235) | 1.7× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.35 (0.404) |  |
|  |  | `fastpipo_supervision` (1 thread) | 0.209 (0.237) | 9.9× vs `supervision_generate_offset_crop` |
|  |  | `fastpipo_supervision` (4 threads) | 0.207 (0.237) | 10.0× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 2.07 (2.35) |  |
| 4320x7680 | unchecked | `fastpipo_sahi` (1 thread) | 0.412 (0.463) | 2.1× vs `sahi_slice_image` |
|  |  | `fastpipo_sahi` (4 threads) | 0.409 (0.475) | 2.1× vs `sahi_slice_image` |
|  |  | `sahi_slice_image` | 0.869 (0.969) |  |
|  |  | `fastpipo_supervision` (1 thread) | 0.458 (0.517) | 14.1× vs `supervision_generate_offset_crop` |
|  |  | `fastpipo_supervision` (4 threads) | 0.463 (0.511) | 14.0× vs `supervision_generate_offset_crop` |
|  |  | `supervision_generate_offset_crop` | 6.47 (7.11) |  |

### top_down.full.synthetic (postprocess)

Load average 1.0 → 1.1; GPU 0: alone.

fpp.top_down_crop + Preprocessor against rtmlib's per-box preprocess and transformers' VitPoseImageProcessor; decode_simcc against rtmlib's per-box RTMPose.postprocess; decode_vitpose (both rules) against ViTPose.postprocess and keypoints_from_heatmaps per box; decode_rtmo against RTMO.postprocess. The rtmlib rule of decode_vitpose calls cv2.GaussianBlur once per map, as rtmlib does, and that blur is most of its time; at one box the fixed cost of a call is the rest, so the one-box rows gain least.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| rtmlib input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 0.972 (1.05) | 1.8× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 0.967 (1.05) | 1.8× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 1.74 (1.92) |  |
| transformers input N=1, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 1.17 (1.24) | 8.5× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 1.16 (1.24) | 8.5× vs `transformers_processor` |
|  |  | `transformers_processor` | 9.87 (13.4) |  |
| rtmlib input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 3.76 (5.97) | 4.2× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 3.7 (5.52) | 4.3× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 16 (17.1) |  |
| transformers input N=8, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 3.98 (5.96) | 17.3× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 3.86 (5.98) | 17.8× vs `transformers_processor` |
|  |  | `transformers_processor` | 68.7 (70.7) |  |
| rtmlib input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 13 (17.5) | 4.7× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 12.8 (17.4) | 4.8× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 61.6 (72.2) |  |
| transformers input N=32, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 12.3 (13.5) | 21.3× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 12.3 (14) | 21.3× vs `transformers_processor` |
|  |  | `transformers_processor` | 262 (284) |  |
| rtmlib input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 59.8 (66) | 4.1× vs `rtmlib_preprocess_loop` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 57.6 (61.2) | 4.2× vs `rtmlib_preprocess_loop` |
|  |  | `rtmlib_preprocess_loop` | 244 (280) |  |
| transformers input N=128, 256x192 | unchecked | `fastpipo_crop_normalize` (1 thread) | 58.6 (65) | 18.3× vs `transformers_processor` |
|  |  | `fastpipo_crop_normalize` (4 threads) | 57.9 (63.2) | 18.5× vs `transformers_processor` |
|  |  | `transformers_processor` | 1.07e+03 (1.11e+03) |  |
| decode_simcc N=1, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 0.331 (0.344) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (4 threads) | 0.326 (0.355) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 0.351 (0.364) |  |
| decode_simcc N=8, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 0.755 (0.885) | 2.2× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (4 threads) | 0.749 (0.795) | 2.2× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.62 (1.75) |  |
| decode_simcc N=32, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 2.08 (2.24) | 2.8× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (4 threads) | 2.15 (2.3) | 2.7× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 5.79 (6.07) |  |
| decode_simcc N=128, K=133 | unchecked | `fastpipo_decode_simcc` (1 thread) | 7.73 (8.03) | 2.9× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_simcc` (4 threads) | 7.9 (8.15) | 2.8× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 22.3 (25.1) |  |
| decode_vitpose rtmlib rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 0.944 (1.06) | 1.2× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_vitpose` (4 threads) | 0.986 (1.05) | 1.1× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 1.12 (1.2) |  |
| decode_vitpose transformers rule N=1, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 0.744 (0.839) | 4.1× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `fastpipo_decode_vitpose` (4 threads) | 0.734 (0.826) | 4.1× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 3.04 (3.31) |  |
| decode_vitpose rtmlib rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 3.33 (3.82) | 2.0× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_vitpose` (4 threads) | 3.25 (3.69) | 2.0× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 6.62 (7.06) |  |
| decode_vitpose transformers rule N=8, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 1.37 (1.46) | 14.0× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `fastpipo_decode_vitpose` (4 threads) | 1.37 (1.49) | 14.0× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 19.2 (20.9) |  |
| decode_vitpose rtmlib rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 11.2 (12.1) | 2.3× vs `rtmlib_postprocess_loop` |
|  |  | `fastpipo_decode_vitpose` (4 threads) | 11.3 (12.4) | 2.3× vs `rtmlib_postprocess_loop` |
|  |  | `rtmlib_postprocess_loop` | 25.8 (28.3) |  |
| decode_vitpose transformers rule N=32, K=17, 64x48 | unchecked | `fastpipo_decode_vitpose` (1 thread) | 3.5 (3.6) | 21.7× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `fastpipo_decode_vitpose` (4 threads) | 3.39 (3.62) | 22.4× vs `transformers_keypoints_from_heatmaps_loop` |
|  |  | `transformers_keypoints_from_heatmaps_loop` | 76.1 (79.2) |  |
| decode_rtmo N=2000, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` (1 thread) | 1.03 (1.2) | 8.2× vs `rtmlib_postprocess` |
|  |  | `fastpipo_decode_rtmo` (4 threads) | 1.03 (1.11) | 8.2× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 8.44 (8.77) |  |
| decode_rtmo N=8400, K=17, score_thr 0.7 | unchecked | `fastpipo_decode_rtmo` (1 thread) | 4.73 (4.92) | 5.4× vs `rtmlib_postprocess` |
|  |  | `fastpipo_decode_rtmo` (4 threads) | 4.69 (5.83) | 5.4× vs `rtmlib_postprocess` |
|  |  | `rtmlib_postprocess` | 25.4 (28.4) |  |

### top_down.kernel.synthetic (kernel)

Load average 1.2 → 1.8; GPU 0: alone.

The C++ kernels against what they replace: row_argmax against np.argmax + np.amax on SimCC rows, gaussian_reflect against scipy.ndimage.gaussian_filter per map, rtmlib_nms against rtmlib's nms.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| row_argmax 136 rows x 384 | unchecked | `fastpipo_core_row_argmax` (1 thread) | 0.0781 (0.0848) | 1.8× vs `numpy_argmax_amax` |
|  |  | `fastpipo_core_row_argmax` (4 threads) | 0.0825 (0.108) | 1.7× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 0.139 (0.147) |  |
| row_argmax 4256 rows x 384 | unchecked | `fastpipo_core_row_argmax` (1 thread) | 0.773 (0.804) | 2.5× vs `numpy_argmax_amax` |
|  |  | `fastpipo_core_row_argmax` (4 threads) | 0.773 (0.828) | 2.5× vs `numpy_argmax_amax` |
|  |  | `numpy_argmax_amax` | 1.97 (2.02) |  |
| gaussian_reflect 136 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` (1 thread) | 2.24 (2.35) | 6.3× vs `scipy_gaussian_filter` |
|  |  | `fastpipo_core_gaussian_reflect` (4 threads) | 1.07 (1.12) | 13.1× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 14 (17.3) |  |
| gaussian_reflect 1064 maps 64x48, radius 5 | unchecked | `fastpipo_core_gaussian_reflect` (1 thread) | 17.1 (20.4) | 6.4× vs `scipy_gaussian_filter` |
|  |  | `fastpipo_core_gaussian_reflect` (4 threads) | 6.39 (6.79) | 17.1× vs `scipy_gaussian_filter` |
|  |  | `scipy_gaussian_filter` | 109 (114) |  |
| rtmlib_nms N=2000 | unchecked | `fastpipo_core_rtmlib_nms` (1 thread) | 2.14 (2.4) | 19.1× vs `rtmlib_nms` |
|  |  | `fastpipo_core_rtmlib_nms` (4 threads) | 2.09 (2.17) | 19.6× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 41 (43.7) |  |
| rtmlib_nms N=8400 | unchecked | `fastpipo_core_rtmlib_nms` (1 thread) | 14.9 (15.9) | 10.8× vs `rtmlib_nms` |
|  |  | `fastpipo_core_rtmlib_nms` (4 threads) | 15.2 (15.8) | 10.7× vs `rtmlib_nms` |
|  |  | `rtmlib_nms` | 162 (165) |  |

### ultralytics.e2e.mosaic (end to end)

Load average 1.7 → 1.4; GPU 0: alone.

model.predict(mosaic, tile=640) with and without the FastPiPo shim registered, on mosaics of the densest 1920x1080 VisDrone validation images (2x2 = 3840x2160, 3x3 = 5760x3240), real detections from a VisDrone-trained model, on --device (run it on a GPU and on the CPU). Ultralytics' own merge is a small part of predict, so the swap gives no gain end to end. Do not pitch this as faster. fastpipo_merge_ms_mean is the time spent inside the merge call.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| 2x2 mosaic 3840x2160 device=cuda:0 | equal | `fastpipo_registered` (1 thread) | 635 (648) | 1.0× vs `ultralytics` |
|  |  | `fastpipo_registered` (4 threads) | 628 (638) | 1.0× vs `ultralytics` |
|  |  | `ultralytics` | 624 (638) |  |
| | | extra | `{"fastpipo_registered_merge_ms_mean": 7.078106208003494, "raw_rows_per_predict": 1258.0, "ultralytics_merge_ms_mean": 3.1775594998180168}` | |
| 3x3 mosaic 5760x3240 device=cuda:0 | equal | `fastpipo_registered` (1 thread) | 1.56e+03 (1.57e+03) | 1.0× vs `ultralytics` |
|  |  | `fastpipo_registered` (4 threads) | 1.56e+03 (1.58e+03) | 1.0× vs `ultralytics` |
|  |  | `ultralytics` | 1.56e+03 (1.57e+03) |  |
| | | extra | `{"fastpipo_registered_merge_ms_mean": 14.357815833288138, "raw_rows_per_predict": 2788.0, "ultralytics_merge_ms_mean": 4.112990583962528}` | |

### ultralytics.kernel.synthetic (kernel)

Load average 0.5 → 0.7; GPU 0: alone.

The fragment test (which boxes a tile window cut) against the reference's N x T broadcast expression in NumPy.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform N=1625 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.0836 (0.0958) | 10.0× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (4 threads) | 0.0887 (0.102) | 9.5× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 0.839 (0.853) |  |
| uniform N=8237 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.236 (0.268) | 13.7× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (4 threads) | 0.233 (0.255) | 13.8× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 3.23 (3.34) |  |
| uniform N=32950 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.702 (0.761) | 18.4× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (4 threads) | 0.699 (0.751) | 18.5× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 12.9 (14.2) |  |
| clustered N=1832 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.0869 (0.102) | 9.6× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (4 threads) | 0.0907 (0.128) | 9.2× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 0.836 (0.872) |  |
| clustered N=9138 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.223 (0.248) | 14.8× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (4 threads) | 0.224 (0.24) | 14.7× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 3.29 (3.47) |  |
| clustered N=35986 T=32 | equal | `fastpipo_core_tile_fragments` (1 thread) | 0.7 (0.78) | 18.0× vs `numpy_broadcast` |
|  |  | `fastpipo_core_tile_fragments` (4 threads) | 0.73 (0.802) | 17.3× vs `numpy_broadcast` |
|  |  | `numpy_broadcast` | 12.6 (13.3) |  |

### ultralytics.postprocess.synthetic (postprocess)

Load average 0.3 → 1.3; GPU 0: alone.

fpp.merge_tiles(semantics='ultralytics') on arrays and the shim on torch payloads against ops.merge_tiles on the same payloads (torch default threads and one thread). Synthetic scenes where 12 to 14 % of the boxes are cut by a window edge ; synthetic only, and the merge is a small part of a real predict call.

| case | check | variant | median (p95) ms | ratio |
| --- | --- | --- | ---: | ---: |
| uniform N=1625 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 0.829 (0.94) | 6.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 0.856 (0.92) | 6.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 2.33 (2.4) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 2.4 (3.38) | 2.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 5.66 (5.93) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=1625 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 0.873 (0.95) | 5.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 0.841 (0.905) | 6.0× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 2.45 (2.53) | 2.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 2.43 (2.55) | 2.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 5.08 (5.68) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=3356 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 1.29 (1.41) | 9.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 1.32 (1.45) | 9.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 3 (3.13) | 4.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 2.95 (3.28) | 4.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 12.5 (13.2) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=3356 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 1.29 (1.54) | 8.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 1.25 (1.43) | 8.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 2.87 (3.47) | 3.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 2.9 (3.75) | 3.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 10.5 (12.1) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=8237 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 3.29 (3.65) | 16.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 3.34 (3.46) | 16.0× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 5 (5.13) | 10.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 4.93 (5.37) | 10.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 53.4 (55.2) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=8237 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 3.31 (3.45) | 12.7× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 3.25 (3.64) | 12.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 4.87 (5.26) | 8.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 4.91 (5.3) | 8.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 42 (42.9) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=32950 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 13.3 (14.3) | 52.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 13.1 (13.5) | 53.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 15.7 (17.3) | 44.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 15.7 (16.7) | 44.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 705 (725) |  |
| | | extra | `{"kept": 300}` | |
| uniform N=32950 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 13.3 (13.8) | 51.0× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 13.3 (14.5) | 50.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 16.8 (18.3) | 40.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 17 (17.7) | 39.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 677 (727) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=1832 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 0.939 (1.01) | 6.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 0.92 (1.1) | 6.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 2.61 (2.73) | 2.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 2.61 (2.85) | 2.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 6.04 (6.37) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=1832 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 0.944 (1.12) | 5.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 0.916 (0.958) | 6.0× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 2.58 (2.78) | 2.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 2.5 (2.72) | 2.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 5.48 (6.6) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=3536 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 1.64 (1.81) | 7.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 1.66 (1.7) | 7.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 3.2 (3.46) | 3.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 3.19 (3.36) | 3.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 12.5 (13) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=3536 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 1.6 (1.79) | 7.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 1.65 (1.79) | 7.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 3.24 (3.37) | 3.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 3.32 (3.5) | 3.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 11.7 (12.1) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=9138 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 4.06 (4.19) | 13.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 4.11 (4.39) | 13.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 5.71 (5.98) | 9.4× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 5.79 (6.02) | 9.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 53.9 (54.5) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=9138 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 4.09 (4.31) | 11.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 4 (4.58) | 12.1× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 5.91 (6.5) | 8.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 5.88 (6.04) | 8.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 48.3 (53.7) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=35986 T=32, torch threads 1 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 25.1 (26.8) | 32.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 25.4 (28.2) | 31.8× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 28.7 (29.9) | 28.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 27.7 (29.3) | 29.2× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 809 (878) |  |
| | | extra | `{"kept": 300}` | |
| clustered N=35986 T=32, torch threads 4 | equal | `fastpipo_merge_tiles_arrays` (1 thread) | 24.8 (27.6) | 32.3× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_arrays` (4 threads) | 26.1 (27.7) | 30.6× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (1 thread) | 28.7 (31.5) | 27.9× vs `ultralytics_ops_merge_tiles` |
|  |  | `fastpipo_merge_tiles_payloads` (4 threads) | 28.1 (29.3) | 28.5× vs `ultralytics_ops_merge_tiles` |
|  |  | `ultralytics_ops_merge_tiles` | 801 (829) |  |
| | | extra | `{"kept": 300}` | |
