# v0.5 benchmarks: rotated and quadrangle fusion and oriented soft-NMS

Question: how much faster is FastPiPo than the two reference libraries it reproduces bit for bit on oriented boxes, ensemble-boxes 1.0.11 (`weighted_boxes_fusion_rotated`, `weighted_boxes_fusion_quadrangle`) and supervision 0.32.3 (`oriented_box_soft_non_max_suppression`)? Three levels, as always: kernel, full postprocess, end to end. `benchmarks/python/bench_v0_5.py` produces `v0_5.json`; `benchmarks/python/summarize_v0_5.py` renders the tables below.

**There is no speed gate for v0.5: correctness is the gate.** Before a result is timed, the script checks that the FastPiPo output equals the reference output (bit for bit, or as a set of rows when the scores tie, because the references order ties with an unstable sort). Every comparison here passed. The step 0 estimate (`benchmarks/results/v0.5_step0/README.md`) was a go/no-go check, not a target.

What was timed:

- Level 1, kernel: only the oriented soft-NMS has a separable kernel: supervision's oriented IoU matrix plus decay against FastPiPo's pair search plus sum (not exactly like for like: supervision's number includes the dense N×N matrix, FastPiPo's is sparse, and the `exp` runs in NumPy in the full call). The two fusion loops cannot be separated from the reference's Python. Their level 2 table shows where FastPiPo's own time goes: the NumPy calls that must stay in NumPy to keep the bits (the alignment and corner computation of every join, and the batched per-input precompute) against the C++ steps and the Python loop around them.
- Level 2, full postprocess: `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` / `_quadrangle` against `ensemble_boxes` on synthetic 3-model lists (`ensemble_rotated_lists`, `ensemble_quad_lists`; box counts are totals over models), and `fastpipo.supervision.with_soft_nms` against `Detections.with_soft_nms` on synthetic oriented detections (`obb_clustered`).
- Level 3, end to end, on the 6 densest DOTA-v1.0 **validation** images by raw box count (ranked by `yolo26n-obb` on 512 px tiles, as in v0.3; the model was trained on the train split), conf 0.1, Ultralytics `max_det` 3000. The weights and images are not in the repository (the weights are AGPL-3.0, the images are for academic use, see the v0.3 README). 3a: test-time augmentation with three whole-image passes (original, horizontal flip, 1.25× resize, imgsz 1280), fused as rotated boxes (`cx, cy, w, h` normalized by `max(width, height)`, angle in degrees) and as quadrangles (x by width, y by height); `inference only` is the three passes. 3b: `InferenceSlicer(overlap_filter=NONE)` (512 px tiles, 20% overlap, imgsz 640, batch 8) followed by oriented soft-NMS; `slicer alone` is the slicer with no filter, and the last column is the array-native path (tile loop with `fpp.tile_grid` / `crop_tiles`, then `merge_tiles(method="soft_nms")`, no `Detections` objects).

Median (p95) in ms, variants of one case timed interleaved (7 repeats end to end, 11 at levels 1 and 2, 3 where one reference call takes seconds). Ratios are of medians.

### Level 2: `weighted_boxes_fusion_rotated` / `_quadrangle` (ensemble-boxes / FastPiPo, ms, median (p95)) and where the FastPiPo time goes (ms)

| Function | Boxes | ensemble-boxes / FastPiPo | NumPy per join | NumPy batched | C++ steps and loop |
| --- | ---: | ---: | ---: | ---: | ---: |
| rotated | 999 | 139.6 (155.0) / 15.1 (24.0) = **9.27×** | 7.6 | 0.7 | 6.7 |
| rotated | 3000 | 736.4 (748.3) / 44.3 (45.1) = **16.6×** | 23.8 | 1.5 | 20.9 |
| rotated | 9999 | 5943.0 (5976.9) / 163.7 (165.4) = **36.3×** | 80.5 | 4.4 | 92.1 |
| quadrangle | 999 | 370.0 (387.1) / 17.0 (17.6) = **21.8×** | 10.0 | 2.0 | 5.1 |
| quadrangle | 3000 | 1698.6 (1723.9) / 49.5 (59.8) = **34.3×** | 30.8 | 4.9 | 15.5 |
| quadrangle | 9999 | 11983.7 (12200.8) / 168.5 (173.4) = **71.1×** | 102.0 | 14.5 | 64.4 |

### Levels 1 and 2: oriented soft-NMS (supervision / FastPiPo, ms, median (p95)). Kernel: supervision's oriented IoU matrix plus decay against the pair search plus sum (the `exp` runs in NumPy in the full call)

| Boxes | kernel | `with_soft_nms` |
| --- | ---: | ---: |
| 500 | 264.8 (275.3) / 0.38 (0.40) = **704.2×** | 266.5 (276.5) / 0.88 (0.95) = **301.8×** |
| 1000 | 680.6 (715.3) / 0.74 (0.79) = **916.8×** | 690.2 (716.6) / 1.57 (1.92) = **440.6×** |
| 3000 | 3195.5 (3207.7) / 2.72 (2.76) = **1175.6×** | 3177.9 (3231.6) / 4.54 (4.77) = **699.8×** |

### Level 3a, rotated: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes | + FastPiPo | fusion alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0897 | 4020 | 164.6 (166.5) | 889.8 (927.6) | 210.5 (231.8) | 725.6 (760.9) / 50.6 (50.6) = **14.3×** |
| P1478 | 4181 | 195.0 (198.0) | 904.2 (919.1) | 254.0 (256.1) | 698.5 (722.4) / 58.5 (61.8) = **11.9×** |
| P0706 | 2172 | 143.8 (145.1) | 575.1 (613.1) | 175.1 (178.9) | 435.3 (437.3) / 31.8 (35.0) = **13.7×** |
| P1397 | 1880 | 446.4 (469.9) | 795.8 (841.3) | 468.4 (550.4) | 339.3 (345.8) / 27.1 (28.7) = **12.5×** |
| P0262 | 2135 | 113.0 (116.4) | 443.8 (445.3) | 142.3 (144.3) | 332.1 (334.2) / 30.7 (32.7) = **10.8×** |
| P1854 | 276 | 856.7 (937.2) | 955.7 (980.1) | 879.2 (938.3) | 30.8 (31.0) / 4.89 (4.99) = **6.30×** |

### Level 3a, quadrangle: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes | + FastPiPo | fusion alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0897 | 4020 | 164.6 (166.5) | 2251.6 (2289.3) | 211.4 (221.3) | 2099.9 (2141.6) / 51.9 (65.7) = **40.4×** |
| P1478 | 4181 | 195.0 (198.0) | 2040.7 (2054.4) | 257.1 (259.1) | 1806.1 (1815.7) / 61.5 (63.2) = **29.4×** |
| P0706 | 2172 | 143.8 (145.1) | 1359.5 (1376.3) | 175.8 (177.8) | 1217.0 (1218.3) / 33.0 (33.2) = **36.9×** |
| P1397 | 1880 | 446.4 (469.9) | 1229.4 (1313.7) | 437.6 (487.7) | 772.0 (780.0) / 28.9 (31.1) = **26.8×** |
| P0262 | 2135 | 113.0 (116.4) | 1011.1 (1016.3) | 148.1 (153.0) | 901.9 (903.5) / 35.2 (35.5) = **25.6×** |
| P1854 | 276 | 856.7 (937.2) | 963.8 (1022.3) | 894.9 (920.7) | 79.4 (81.2) / 5.75 (5.77) = **13.8×** |

### Level 3b: `InferenceSlicer(overlap_filter=NONE)` plus oriented soft-NMS, end to end (ms, median (p95))

| Image | Raw boxes | slicer alone | soft-NMS sv / FastPiPo | array-native tiles + `merge_tiles` |
| --- | ---: | ---: | ---: | ---: |
| P0897 | 2989 | 409.4 (426.8) | 4096.5 (4312.2) / 433.0 (444.3) = **9.46×** | 398.8 (406.2) |
| P1478 | 2569 | 160.1 (165.7) | 1298.8 (1311.3) / 164.7 (166.3) = **7.88×** | 157.0 (158.7) |
| P0706 | 1627 | 71.3 (88.3) | 2828.6 (2859.3) / 79.8 (80.9) = **35.4×** | 70.9 (75.3) |
| P1397 | 1417 | 868.5 (897.6) | 1777.7 (1791.0) / 869.7 (873.9) = **2.04×** | 827.3 (847.4) |
| P0262 | 1385 | 174.7 (176.7) | 1616.3 (1626.3) / 177.3 (180.2) = **9.11×** | 166.5 (169.1) |
| P1854 | 1374 | 1604.6 (1642.1) | 2465.7 (2526.2) / 1611.3 (1642.7) = **1.53×** | 1527.6 (1560.7) |

Agreement: every timed result equal to the reference

## Findings

- **Rotated and quadrangle fusion** (level 2): 9× to 36× faster for rotated and 22× to 71× for quadrangle, from 1,000 to 10,000 boxes. The gain grows with the box count because the references loop over every cluster in Python for every box. At 10,000 boxes FastPiPo spends about half of its time (80 of 177 ms rotated, 102 of 181 ms quadrangle) in the NumPy calls that cannot move to C++ without changing the bits (`np.cos`/`np.sin`/`np.log`/`np.arctan2` and the BLAS `dot`, one set per join), so the remaining speedup is bounded by NumPy, not by the C++ core.
- **Oriented soft-NMS** (levels 1 and 2): 300× to 700× on `with_soft_nms` (0.9 to 4.5 ms against 0.27 to 3.2 s for 500 to 3,000 boxes). supervision computes a dense N×N matrix and runs a Python loop over every overlapping pair for the polygon intersection; FastPiPo clips only the overlapping pairs in C++.
- **Test-time augmentation** (3a): the fusion alone is 6× to 14× faster for rotated boxes and 14× to 40× for quadrangles. Inside a whole TTA call the three inference passes dominate once fusion is fast: the call is 1.7× to 4.2× faster for rotated boxes and 2.8× to 10.7× for quadrangles on the five dense images, and 1.1× for both on the image where whole-image inference finds only 276 boxes (P1854, a very large image: 1,374 raw boxes by tiles).
- **Slicer plus soft-NMS** (3b): 1.5× to 35× end to end. The slicer's own inference is the floor: where it takes 0.9 to 1.6 s (P1397, P1854, probably GPU contention, see below) the filter is a small part of the total and the gain is 1.5× to 2×. The array-native path (no `Detections` objects) is as fast as the slicer alone.

## Limits

- Single machine, one small model, one set of thresholds (`iou_thr` 0.55, `skip_box_thr` 0.1, `sigma` 0.5), 6 real images, synthetic data for levels 1 and 2. Not final numbers.
- The machine is shared (Intel Xeon Gold 5218, 64 logical CPUs, Quadro RTX 8000 with other users' processes holding GPU memory). Two images (P1397, P1854) show slower inference than the others, which looks like contention; their end-to-end ratios are the most affected.
- Box counts come from `yolo26n-obb` at conf 0.1; a larger model or another threshold changes them. The images are the densest of the validation split, so they favor FastPiPo by construction.
- FastPiPo is a drop-in only where the inputs are in the shapes of the references: rotated boxes need one normalization scale (see `docs/semantics.md`), and `fpp.weighted_boxes_fusion` and `merge_tiles(method="wbf")` still reject `(N, 4, 2)` corners because neither reference defines WBF on them.
- The fusion speedups grow with the box count and shrink with sparse input: at a thousand boxes rotated fusion is 9× faster and the gain keeps growing with the count; for a few hundred boxes the fixed cost of NumPy and of the Python loop takes a larger share.
- Library versions at the time of the run: supervision 0.32.3, ensemble-boxes 1.0.11, ultralytics 8.4.222, torch 2.11.0+cu126, numpy 2.5.4, Python 3.12.16; torch threads 32. FastPiPo was built from commit `dbc0d5f` (the package still reported 0.4.0 at that point; the benchmark files were not committed yet).

DOTA images and annotations (DOTA8 is a subset; the validation images come from Ultralytics' `DOTAv1.zip`) are for academic use only (https://captain-whu.github.io/DOTA/dataset.html). They are used here for benchmarking by a non-commercial project and are not redistributed; no image, label or weight is in this repository. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object Detection in Aerial Images", CVPR 2018.

## Reproduce

Prepare the DOTA images, `yolo26n-obb.pt` and the cached ranking (`~/datasets/work_v0.3/val_counts.json`) as in `benchmarks/results/v0.3/README.md`, then:

```bash
python benchmarks/python/bench_v0_5.py --out benchmarks/results/v0.5/v0_5.json
python benchmarks/python/summarize_v0_5.py benchmarks/results/v0.5/v0_5.json
```

`--skip-e2e` runs levels 1 and 2 only (no GPU, no weights).
