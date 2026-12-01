# Spike day 2: array-native merge path, SAHI adapter, three-level benchmarks

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

Measured 30 Nov 2026 with `benchmarks/python/run_day2.sh`. Raw data is in the JSON files in this directory. Tables below are generated from them by `benchmarks/python/summarize_day2.py`.

**Single-machine measurements on a shared machine. Not final numbers, and synthetic sets are not evidence about real data.** Real-data numbers are the `real_*` rows and level 3.

## Gate verdict

The criteria were fixed in `.kiro/specs/spike-day2-array-native/requirements.md` and plan §8 before any day 2 run, including the rule that a ratio between 0.95× and 1× of a threshold is rerun once and reported as "within noise", never as a pass. No result fell in that band.

| Criterion | Rule | Measured | Verdict |
| --- | --- | --- | --- |
| Golden tests | 100% match | `pytest tests/python`: 425 passed, 8 skipped (backend-specific cases). Keepers, order, members, classes exact; scores bit-exact; boxes bit-exact on every case with no near-threshold pair. Day 2 added `merge_tiles`, adapter, clustered and mixed-scale golden tests. Array-native output equals SAHI's on all 5 real images (up to 8,457 boxes) | **pass** |
| Level 2, real and seam, N ≥ 1,000 | adapter ≥ 2.0× vs SAHI numba | 7 gated cases, 5.4× to 11.0× (lowest: `seam_1000` 5.4×; real: 7.6× to 8.7×) | **pass** |
| Level 2, clustered | adapter ≥ 1.0× | 5 cases, 6.5× to 16.4× | **pass** |
| Level 3, densest image | array-native ≥ 1.3× vs SAHI numba | **1.66×** (ceiling with zero merge cost: 1.73×) | **pass** |
| Level 3, 2×2 mosaic | array-native ≥ 1.3× vs SAHI numba | **1.51×** (ceiling: 1.52×) | **pass** |

All gate criteria pass, with large margin at level 2 and moderate margin at level 3. The conditional optimization pass (tasks.md Task 9) was therefore not needed and was not done: no code was changed to improve a result.

## What the numbers do not say

- **The level 3 gain depends on how much of the time is not inference.** On the gate config (imgsz 640, batch 8) it is 1.66× and 1.51× on the dense images, but only 1.11× to 1.18× on the median-density and 1920×1080 images, and 1.16× to 1.22× on the context config (imgsz 1280, batch 1, conf 0.25), which is below 1.3×. A user with slow inference or sparse images gains little. This matches the step 0 prediction (6–36% of time is postprocessing on GPU) and is stated in plan §1.
- **The drop-in adapter alone gives 1.06× to 1.31× end-to-end** (1.31× and 1.23× on the gate images). The array-native path is what adds the rest.
- **Level 2 ratios of 4.6× to 16× are for the postprocess call alone.** They shrink to the level 3 numbers once inference is included.
- **Level 2 "array" ratios (13× to 78×) are not like-for-like.** That variant takes and returns arrays and skips `ObjectPrediction` objects entirely, while SAHI's input and output are objects. It is the postprocess-level view of the array-native path, nothing more.
- **Level 1 compares unequal work.** FastPiPo's `fpp_array` runs phase 1 and phase 2 (merging). SAHI's kernel is phase 1 only. The 2.0× to 20× kernel ratios therefore understate FastPiPo's advantage.
- **SAHI's `auto` backend (torchvision on GPU) is no faster than numba here** (1% to 9% slower end-to-end at level 3; between 0.97× and 2.0× of numba's time at level 2). Headline ratios are against numba; "vs auto" is its own column (adapter vs auto at level 2: 7.2× to 22×).

## Setup

| Item | Value |
| --- | --- |
| Machine | Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz, 64 logical CPUs, Quadro RTX 8000 (GPU0 only: `CUDA_VISIBLE_DEVICES=0`), Linux-5.4.0-216-generic-x86_64-with-glibc2.31. Shared machine: load average 2.3 at the start of the level 1/2 run and 2.4 at the end |
| Software | Python 3.12.16, sahi 0.14.1, numba 0.68.1, numpy 2.5.4, torch 2.7.1+cu118, torchvision 0.22.1+cu118, ultralytics 8.4.222, supervision 0.32.3, shapely 2.2.0, fastpipo 0.0.1.dev0 (pre-release spike code, before v0.1.0; the spike scripts are in this repository) |
| Threads | SAHI's numba kernels are `@njit(cache=True)` without `parallel`, and FastPiPo's core is single-threaded, so both baselines are single-threaded. torch uses 32 threads (torchvision CPU reference only) |
| Model | [dronefreak/visdrone-yolo26n](https://huggingface.co/dronefreak/visdrone-yolo26n) (AGPL-3.0, downloaded for timing, not in the repo) |
| Images | The step 0 images and mosaics (`benchmarks/results/step0/README.md`): densest 1360×765, 1920×1080, median, 2×2 mosaic (the gate images are the densest and the 2×2 mosaic), 4×4 mosaic |
| Postprocess | GREEDYNMM, IoS, threshold 0.5, class-aware, `perform_standard_pred=True`, slice 512, overlap 0.2 |
| Protocol | Variants alternate every repeat in rotating order. Warm-up 3 untimed calls, then 30 timed calls (levels 1 and 2) or 20 (level 3). Input lists are copied outside the timed region. The garbage collector is disabled inside each timed call and run just before it (see below). Before timing each case, FastPiPo's output is checked against SAHI's (keepers, members, classes, scores, boxes); a mismatch aborts |
| Equivalence | 25 level 1/2 cases and 5 end-to-end images: 0 split pairs, 0 near-threshold pairs on real data, 1 phase 2 keeper near the threshold on `clustered_5000` (excluded from the box comparison, as in the golden tests). Synthetic sets drop ambiguous boxes first (counts at the end of the level 1/2 section) |

### Levels 1 and 2: SAHI numba vs FastPiPo (median ms, IoS 0.5, class-aware)

L1 = SAHI numba kernel (phase 1 only) / `fpp_array` (phase 1 and 2). L2 adapter = SAHI numba full / `FastGreedyNMMPostprocess`. L2 array = SAHI numba full / `fpp_array`. "vs auto" = SAHI auto full (torchvision on GPU) / adapter.

| Case | N | SAHI kernel | fpp_array | L1 | SAHI full | adapter | L2 adapter | L2 array | SAHI auto full | vs auto | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 0.92 | 0.38 | 2.4× | 10.2 | 1.60 | 6.4× | 27× | 13.2 | 8.3× |  |
| uniform_1000 | 1,000 | 1.79 | 0.51 | 3.5× | 19.3 | 2.66 | 7.2× | 38× | 23.5 | 8.8× |  |
| uniform_2000 | 2,000 | 4.04 | 0.83 | 4.9× | 39.7 | 4.74 | 8.4× | 48× | 48.1 | 10.1× |  |
| uniform_5000 | 5,000 | 14.81 | 1.70 | 8.7× | 102.1 | 10.78 | 9.5× | 60× | 137.1 | 12.7× |  |
| uniform_20000 | 19,995 | 128.48 | 6.42 | 20.0× | 503.7 | 40.32 | 12.5× | 78× | 489.5 | 12.1× |  |
| seam_500 | 500 | 0.96 | 0.38 | 2.5× | 8.4 | 1.67 | 5.0× | 22× | 12.0 | 7.2× |  |
| seam_1000 | 1,000 | 2.08 | 0.53 | 3.9× | 15.5 | 2.85 | 5.4× | 29× | 21.5 | 7.5× | pass (≥2.0×) |
| seam_2000 | 2,000 | 4.94 | 0.89 | 5.5× | 32.4 | 5.01 | 6.5× | 36× | 43.4 | 8.7× | pass (≥2.0×) |
| seam_5000 | 5,000 | 19.82 | 1.82 | 10.9× | 88.8 | 11.31 | 7.9× | 49× | 131.6 | 11.6× | pass (≥2.0×) |
| seam_20000 | 19,996 | 143.20 | 7.05 | 20.3× | 462.4 | 42.06 | 11.0× | 66× | 450.9 | 10.7× | pass (≥2.0×) |
| clustered_500 | 499 | 0.89 | 0.39 | 2.3× | 10.5 | 1.60 | 6.5× | 27× | 13.5 | 8.4× | pass (≥1.0×) |
| clustered_1000 | 1,000 | 1.71 | 0.56 | 3.1× | 20.8 | 2.65 | 7.9× | 37× | 24.8 | 9.4× | pass (≥1.0×) |
| clustered_2000 | 2,000 | 3.63 | 0.92 | 3.9× | 42.0 | 4.48 | 9.4× | 46× | 50.0 | 11.2× | pass (≥1.0×) |
| clustered_5000 | 4,997 | 10.98 | 1.94 | 5.7× | 107.8 | 8.97 | 12.0× | 56× | 137.2 | 15.3× | pass (≥1.0×) |
| clustered_20000 | 19,936 | 97.31 | 7.67 | 12.7× | 508.8 | 31.03 | 16.4× | 66× | 661.2 | 21.3× | pass (≥1.0×) |
| mixed_scale_500 | 500 | 0.89 | 0.42 | 2.1× | 10.3 | 1.69 | 6.1× | 24× | 13.2 | 7.8× |  |
| mixed_scale_1000 | 1,000 | 1.68 | 0.70 | 2.4× | 21.4 | 2.68 | 8.0× | 31× | 25.0 | 9.3× |  |
| mixed_scale_2000 | 2,000 | 3.28 | 1.11 | 3.0× | 42.8 | 4.23 | 10.1× | 39× | 49.8 | 11.8× |  |
| mixed_scale_5000 | 4,997 | 9.72 | 2.64 | 3.7× | 109.3 | 9.33 | 11.7× | 41× | 141.5 | 15.2× |  |
| mixed_scale_20000 | 19,953 | 83.10 | 11.83 | 7.0× | 517.1 | 32.54 | 15.9× | 44× | 717.9 | 22.1× |  |
| real_0000129_02411_d_0000138 | 611 | 1.28 | 0.45 | 2.9× | 10.9 | 1.90 | 5.7× | 24× | 17.6 | 9.3× |  |
| real_0000295_02000_d_0000031 | 1,309 | 2.56 | 0.71 | 3.6× | 26.4 | 3.35 | 7.9× | 37× | 35.0 | 10.4× | pass (≥2.0×) |
| real_0000333_02157_d_0000012 | 210 | 0.64 | 0.31 | 2.0× | 4.0 | 0.87 | 4.6× | 13× | 8.0 | 9.2× |  |
| real_visdrone_mosaic_2x2 | 3,161 | 8.46 | 1.26 | 6.7× | 55.3 | 7.24 | 7.6× | 44× | 77.1 | 10.6× | pass (≥2.0×) |
| real_visdrone_mosaic_4x4 | 8,457 | 51.49 | 2.82 | 18.2× | 161.0 | 18.45 | 8.7× | 57× | 176.1 | 9.5× | pass (≥2.0×) |

### Reference: torchvision `batched_nms` (different algorithm: IoU NMS, not merging)

Median ms, IoU 0.5, class-aware. `fpp IoU` is `fpp.sahi.greedy_nmm` with IoU 0.5 (full merge). GPU rows: `resident` = boxes already on the GPU; `+transfer` = includes host-to-device and device-to-host copies.

| Case | N | tv CPU | tv GPU resident | tv GPU +transfer | fpp IoU (merge, CPU) |
| --- | --- | --- | --- | --- | --- |
| uniform_500 | 500 | 0.68 | 0.79 | 0.86 | 0.38 |
| uniform_1000 | 1,000 | 1.31 | 0.85 | 0.93 | 0.51 |
| uniform_2000 | 2,000 | 2.25 | 1.02 | 1.12 | 0.83 |
| uniform_5000 | 5,000 | 12.33 | 2.06 | 1.92 | 1.72 |
| uniform_20000 | 19,995 | 158.82 | 12.00 | 12.26 | 6.89 |
| seam_5000 | 5,000 | 18.99 | 2.75 | 2.41 | 1.90 |
| clustered_20000 | 19,936 | 154.03 | 11.38 | 11.62 | 13.04 |
| mixed_scale_20000 | 19,953 | 155.04 | 11.74 | 11.99 | 52.19 |
| real_0000129_02411_d_0000138 | 611 | 0.89 | 0.82 | 0.89 | 0.45 |
| real_0000295_02000_d_0000031 | 1,309 | 2.15 | 0.99 | 1.07 | 0.76 |
| real_0000333_02157_d_0000012 | 210 | 0.50 | 0.74 | 0.81 | 0.31 |
| real_visdrone_mosaic_2x2 | 3,161 | 8.75 | 1.64 | 1.51 | 1.32 |
| real_visdrone_mosaic_4x4 | 8,457 | 63.11 | 5.52 | 5.04 | 2.97 |

Machine load average at start / end: 2.26 / 2.39. Variants flagged noisy (p95 > 3× median): 0. Boxes dropped by the ambiguity filter on synthetic sets: uniform_20000 5, seam_20000 4, clustered_500 1, clustered_5000 3, clustered_20000 64, mixed_scale_5000 3, mixed_scale_20000 47.

### Level 3, Config A (gate): imgsz 640, batch 8, conf 0.1

Median ms per image. Ratios are SAHI numba / variant (> 1 means faster than the baseline). `SAHI post` is SAHI's own postprocess time inside the call.

| Image | SAHI numba | SAHI + adapter | array-native | SAHI auto | array-native | adapter | array-native vs auto | SAHI post (numba) | merge (array-native) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0000295_02000_d_0000031 | 98.8 | 75.6 | 59.4 | 107.4 | **1.66×** | 1.31× | 1.81× | 26.6 | 0.71 | pass (≥1.3×) |
| visdrone_mosaic_2x2 | 274.7 | 223.4 | 181.5 | 295.0 | **1.51×** | 1.23× | 1.62× | 57.6 | 1.34 | pass (≥1.3×) |
| 0000333_02157_d_0000012 | 64.7 | 61.3 | 58.3 | 68.0 | **1.11×** | 1.06× | 1.17× | 4.0 | 0.30 |  |
| 0000129_02411_d_0000138 | 116.6 | 108.5 | 99.2 | 123.2 | **1.18×** | 1.07× | 1.24× | 11.0 | 0.46 |  |
| visdrone_mosaic_4x4 | 962.3 | 806.6 | 690.1 | 972.1 | **1.39×** | 1.19× | 1.41× | 173.0 | 3.00 |  |

Load average at start / end: 2.28 / 2.29. Reruns: 0. Noisy variants: 0.

### Level 3, Config B (context): imgsz 1280, batch 1, conf 0.25

Median ms per image. Ratios are SAHI numba / variant (> 1 means faster than the baseline). `SAHI post` is SAHI's own postprocess time inside the call.

| Image | SAHI numba | SAHI + adapter | array-native | SAHI auto | array-native | adapter | array-native vs auto | SAHI post (numba) | merge (array-native) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0000295_02000_d_0000031 | 154.6 | 138.8 | 126.7 | 162.1 | **1.22×** | 1.11× | 1.28× | 19.3 | 0.53 |  |
| visdrone_mosaic_2x2 | 459.6 | 426.5 | 397.2 | 472.9 | **1.16×** | 1.08× | 1.19× | 40.9 | 1.04 |  |

Load average at start / end: 2.27 / 1.53. Reruns: 0. Noisy variants: 0.

### supervision 0.32.3 `InferenceSlicer` (imgsz 640, conf 0.1, slice 512, overlap 102 px)

`filter` is the NMS or NMM step the slicer runs at the end. `ceiling` = total / (total − filter). supervision runs no full-image pass, so box counts differ from SAHI's.

| Image | Variant | Total ms | Inference ms | Filter ms | Filter share | Ceiling | Boxes in → out |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0000295_02000_d_0000031 | nms_iou_b1 | 124.7 | 74.8 | 45.4 | 36% | 1.57× | 1,097 → 536 |
| 0000295_02000_d_0000031 | nms_iou_b8 | 81.0 | 32.0 | 45.5 | 56% | 2.28× | 1,097 → 536 |
| 0000295_02000_d_0000031 | nmm_ios_b1 | 139.1 | 74.4 | 60.8 | 44% | 1.78× | 1,097 → 423 |
| 0000295_02000_d_0000031 | nmm_ios_b8 | 95.6 | 31.8 | 60.1 | 63% | 2.70× | 1,097 → 423 |
| 0000295_02000_d_0000031 | `fpp.greedy_nmm` on the same boxes | 0.55 | | | | | 1,097 (different semantics) |
| visdrone_mosaic_2x2 | nms_iou_b1 | 712.6 | 252.7 | 448.2 | 63% | 2.69× | 2,861 → 1,771 |
| visdrone_mosaic_2x2 | nms_iou_b8 | 565.1 | 107.5 | 446.9 | 79% | 4.78× | 2,861 → 1,771 |
| visdrone_mosaic_2x2 | nmm_ios_b1 | 453.2 | 251.7 | 188.6 | 42% | 1.71× | 2,861 → 1,429 |
| visdrone_mosaic_2x2 | nmm_ios_b8 | 309.0 | 107.8 | 190.3 | 62% | 2.60× | 2,861 → 1,429 |
| visdrone_mosaic_2x2 | `fpp.greedy_nmm` on the same boxes | 1.11 | | | | | 2,861 (different semantics) |


## Where the level 3 gain comes from

Per image (config A), medians in ms. "Floor" is inference plus slicing, the part no postprocess change can remove.

| Image | SAHI numba total | array-native total | Floor | Saved | of which SAHI postprocess | of which other SAHI object work |
| --- | --- | --- | --- | --- | --- | --- |
| densest | 98.8 | 59.4 | 57.1 | 39.4 | 25.9 | 13.5 |
| 2×2 mosaic | 274.7 | 181.5 | 180.3 | 93.1 | 56.2 | 36.9 |
| 4×4 mosaic | 962.3 | 690.1 | 689.3 | 272.2 | 170.1 | 102.2 |

"Other SAHI object work" is `convert_original_predictions`, `get_shifted_object_prediction` and list building, which the array-native path does not do. The array-native merge itself costs 0.7 ms (densest), 1.3 ms (2×2) and 3.0 ms (4×4), the transfer from device to host 0.1 to 0.3 ms. The measured speedup is 91% and 98% of the gain that a zero-cost merge would give on the two gate images, so little remains to be won on the merge side there.

## Findings

1. **All three gate criteria pass.** The array-native path matches SAHI's result exactly on real data and is 1.51× to 1.66× faster end-to-end on the two gate images at imgsz 640, batch 8.
2. **The merge is no longer the cost; inference is.** With FastPiPo the merge is 0.3 to 3 ms of 58 to 690 ms. Further gains need a faster inference setup, not a faster merge.
3. **The compatibility adapter is small but real.** 1.31× and 1.23× on the gate images, 1.06× to 1.19× elsewhere.
4. **Merging costs about as much as plain NMS, or less.** `fpp.sahi.greedy_nmm` (IoU 0.5, CPU, full merge) takes 0.5 to 7 ms for 1,000 to 20,000 boxes, against torchvision `batched_nms` at 1.3 to 159 ms on CPU and 0.9 to 12 ms on GPU including transfer (different algorithm; reference only). The exceptions are `clustered_20000` (13 ms, about equal to GPU NMS) and `mixed_scale_20000` (52 ms, 4× slower than GPU NMS).
5. **The uniform grid has a weak case: mixed-scale boxes with IoU.** At 20,000 boxes `mixed_scale` takes 52 ms with IoU against 12 ms with IoS, and the kernel ratio is 20× on uniform data but 7.0× on mixed-scale (both at 20,000 boxes). It still beat SAHI by 16× on the full postprocess, so this does not threaten the gate. It is the first thing to improve if large mixed-scale inputs matter (candidate: cell size from a lower quantile, or an R-tree).
6. **supervision's merge step is a large share of its tiled inference.** With `InferenceSlicer` at batch 8, the NMS filter takes 56% (densest) and 79% (2×2 mosaic) of the time, and NMM takes 63% and 62%; the zero-cost ceilings are 2.3× to 4.8×. The NMS filter alone costs 45 ms and 447 ms on 1,097 and 2,861 boxes. `fpp.greedy_nmm` on the same boxes takes 0.55 and 1.1 ms, but that is SAHI's greedy NMM, not supervision's NMS or NMM (different results), so **no supervision speedup is claimed**. It shows that a supervision adapter with supervision semantics (v0.1 mode, v0.5 adapter) is worth building if the semantics can be matched.

## Method note: garbage collection

The first run (kept in `first_run_gc_on/`) left Python's garbage collector on. Six variant-cases were flagged noisy, five of them the adapter and one the GPU NMS reference (a second collector-on run flagged 11), with p95 5× to 14× the median. A direct measurement with `gc.callbacks` found 44 full (generation 2) collections of 120 to 170 ms in 30 repeats, landing on whichever variant allocated next, including SAHI's. Each full collection scans the many `ObjectPrediction` objects alive. The harness now follows `timeit`: it runs `gc.collect()` before each timed call and disables the collector inside it. This applies equally to every variant. With the collector on, all gate verdicts were the same (level 2 lowest gated ratio 6.9× against 5.4× here, level 3 ratios 1.69× and 1.52× against 1.66× and 1.51×). A real pipeline does run with the collector on, which penalizes SAHI's object-heavy path more than FastPiPo's.

Also found: with the collector on, the adapter at 20,000 boxes was 40% slower (58 ms against 41 ms), because it still creates `ObjectPrediction` objects for merged keepers.

## Caveats

- One machine, shared with other users (load average about 2.3). The collector-on runs and the final run agree on every verdict; the collector-on results are kept in `first_run_gc_on/`.
- PyTorch eager inference only. A faster engine (TensorRT, ONNX Runtime GPU) would shrink the floor and raise the array-native gain `[unverified]`; a slower setup lowers it (config B).
- Real data are three single images and two mosaics, mostly from one sequence. Only three real cases have N ≥ 1,000, so the level 2 gate on real data rests on those three (7.9×, 7.6×, 8.7×) plus four seam cases.
- Synthetic sets are generators, not measurements of real detectors.
- conf below 0.1 was not measured: SAHI switches GREEDYNMM to NMS there.
- Array-native phase 2 starts from float32-rounded shifted boxes while SAHI keeps float64 sums (plan §16, 30 Nov 2026 row). Boxes were bit-identical on all real images; with other images they may differ by up to half a float32 ULP, inside the tolerance.
- The array-native script reads the private attribute `_original_predictions` of SAHI's model wrapper. A public route is needed before a SAHI integration (v0.5).
- supervision's tiling and lack of a full-image pass make its box counts differ from SAHI's (1,097 and 2,861 against 1,309 and 3,161), so its timings are not comparable with SAHI's.
- The weights are AGPL-3.0 and were used for timing only. Raw outputs are kept in `WORK_DIR`, outside the repository.

## Recommendation (the decision is the developer's)

Continue to v0.1 with array-native merging as the headline, as planned. The gate passes on every row, the array-native result is identical to SAHI's on real data, and the measured gain on the two gate images is 91% and 98% of the best any postprocess change could give (ceilings 1.73× and 1.52×).

State the limits in the pitch: the gain is large (1.5× to 1.7×) for dense images with fast GPU inference, and small (1.1× to 1.2×) for sparse images or slow inference. Priorities for v0.1 that the numbers suggest, in order: supervision semantics and a supervision adapter (finding 6), the grid's mixed-scale weakness (finding 5), then NMS and transitive NMM for completeness. Plan §10.1 checkpoint: report the credit total to the developer before starting v0.1.

## Reproduction

```bash
pip install -e . && pip install -r requirements-bench.txt
VISDRONE_DIR=/path/to/VisDrone2019-DET-val VD_MODEL=/path/to/visdrone-yolo26n.pt GPU=0 \
  bash benchmarks/python/run_day2.sh
python benchmarks/python/summarize_day2.py benchmarks/results/spike_day2   # tables above
```

The VisDrone-fine-tuned weights are AGPL-3.0; see `run_step0.sh` for the download link. Run levels 1 and 2 on a quiet machine and compare the load average with the one recorded in the JSON files.
