# Benchmark results

All numbers on this page come from **a single machine** per run (named in each run's header, shared with other users'
processes unless stated) and are **not final**: one machine, one small set of models and inputs, medians of a few to a few
dozen runs. Synthetic sets are not evidence about real data. Every number carries its level: *kernel* is the algorithm core,
*postprocess* is the whole post-processing call, *end to end* includes model inference. Runs from v0.21 time every FastPiPo
variant at 1 thread and at its default thread count (each row says which; earlier runs are single-threaded); thread counts
of the references are in each run header. Inputs and their licenses: [`DATA.md`](../benchmarks/DATA.md). A `†` marks a case
whose p95 is more than three times its median (a noisy measurement). The sentence under a benchmark's heading is its
current description from the registry; the table is what this run measured.

Make a run with `python benchmarks/run.py run --suite quick` (CPU, about ten minutes, no downloads) or `--suite full`
(needs a GPU and the inputs of `python benchmarks/run.py fetch --all`), then `python benchmarks/run.py page <run directory>`.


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

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes.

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

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets.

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

The cores of soft-NMS and NMS against the reference kernels (numba cpu_soft_nms_float, nms_float_fast, supervision's IoU matrix plus decay) on synthetic 3-model lists and clustered boxes. The WBF and NMW kernels have no separable reference kernel. Synthetic sets are not evidence about real data.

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

fastpipo.supervision's soft-NMS and weighted-box-fusion array functions and with_soft_nms against supervision 0.33, bit for bit. supervision's soft-NMS builds an N x N matrix: several minutes at 20,000 boxes, so the reference is skipped where it would need more memory than is free or take more than 60 s.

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

resize_masks(output='crop') decodes one window per mask against the dense decode followed by CropMasks.from_dense (the v0.8 crop path) on small masks (1.6% of the pixels set). The ratio shrinks as the masks grow, because the dense decode touches the whole image either way.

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

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware.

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

Grouping step only (SAHI numba kernel against the FastPiPo array function), IoS 0.5, class-aware.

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

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes.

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

The whole SAHI GreedyNMMPostprocess call on ObjectPrediction lists against FastPiPo's drop-in class and its array function; IoS 0.5, class-aware. sahi_auto_full is 'vs auto' (torchvision on a GPU machine), a separate labeled number. Synthetic sets are not evidence about real data. The drop-in's time above the array function is the Python object traffic of SAHI's list API: three attribute reads per input prediction and the new ObjectPrediction objects of the merged boxes.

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

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets.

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

NMS (IoU 0.5): SAHI numba against FastPiPo; class-agnostic FastPiPo against SAHI numba and powerboxes rtree_nms; ref_tv_* rows are torchvision batched_nms, a different algorithm, a reference point only. powerboxes is faster on the smallest sets.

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

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware.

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

The whole SAHI NMSPostprocess call against FastPiPo's drop-in class; IoU 0.5, class-aware.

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
