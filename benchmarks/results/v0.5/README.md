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
| rotated | 999 | 139.2 (148.1) / 15.3 (22.6) = **9.12×** | 8.3 | 0.7 | 7.4 |
| rotated | 3000 | 734.3 (738.9) / 45.4 (53.1) = **16.2×** | 24.9 | 1.3 | 22.1 |
| rotated | 9999 | 5903.0 (5937.7) / 167.6 (169.4) = **35.2×** | 81.9 | 4.7 | 88.9 |
| quadrangle | 999 | 366.6 (376.0) / 18.4 (18.9) = **19.9×** | 10.0 | 1.7 | 6.8 |
| quadrangle | 3000 | 1654.2 (1655.5) / 52.3 (53.4) = **31.6×** | 30.2 | 4.5 | 21.0 |
| quadrangle | 9999 | 11911.3 (11974.2) / 189.0 (190.2) = **63.0×** | 98.5 | 13.2 | 83.1 |

### Levels 1 and 2: oriented soft-NMS (supervision / FastPiPo, ms, median (p95)). Kernel: supervision's oriented IoU matrix plus decay against the pair search plus sum (the `exp` runs in NumPy in the full call)

| Boxes | kernel | `with_soft_nms` |
| --- | ---: | ---: |
| 500 | 268.6 (272.4) / 0.38 (0.41) = **711.7×** | 267.3 (270.9) / 0.95 (1.01) = **282.4×** |
| 1000 | 671.1 (698.6) / 0.71 (0.78) = **949.2×** | 683.1 (691.2) / 1.56 (1.83) = **436.6×** |
| 3000 | 3198.0 (3202.1) / 2.73 (2.82) = **1172.2×** | 3214.6 (3253.7) / 4.84 (4.95) = **664.3×** |

### Level 3a, rotated: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes | + FastPiPo | fusion alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0897 | 4020 | 160.5 (163.4) | 894.5 (915.4) | 213.6 (216.9) | 730.3 (733.8) / 51.8 (51.9) = **14.1×** |
| P1478 | 4181 | 191.6 (193.9) | 894.3 (910.2) | 251.5 (253.6) | 702.4 (709.0) / 58.8 (60.8) = **12.0×** |
| P0706 | 2172 | 142.8 (143.3) | 568.7 (572.3) | 173.9 (175.6) | 428.3 (428.7) / 31.6 (31.8) = **13.5×** |
| P1397 | 1880 | 353.4 (588.3) | 677.2 (1310.0) | 407.6 (548.7) | 338.4 (338.8) / 26.8 (27.0) = **12.6×** |
| P0262 | 2135 | 111.0 (112.4) | 437.6 (450.3) | 142.0 (143.6) | 328.9 (333.1) / 30.5 (31.7) = **10.8×** |
| P1854 | 276 | 834.3 (864.9) | 871.0 (895.4) | 824.9 (845.0) | 30.9 (31.9) / 4.74 (4.81) = **6.53×** |

### Level 3a, quadrangle: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes | + FastPiPo | fusion alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0897 | 4020 | 160.5 (163.4) | 2266.6 (2296.4) | 217.2 (220.2) | 2081.0 (2105.9) / 54.9 (55.7) = **37.9×** |
| P1478 | 4181 | 191.6 (193.9) | 2011.6 (2029.8) | 261.7 (264.7) | 1799.2 (1812.7) / 68.9 (69.9) = **26.1×** |
| P0706 | 2172 | 142.8 (143.3) | 1342.1 (1362.6) | 178.1 (180.8) | 1188.1 (1194.7) / 35.1 (35.3) = **33.8×** |
| P1397 | 1880 | 353.4 (588.3) | 1107.0 (1320.8) | 364.9 (476.0) | 748.1 (752.6) / 30.3 (30.5) = **24.7×** |
| P0262 | 2135 | 111.0 (112.4) | 998.7 (1004.8) | 149.4 (150.5) | 892.2 (892.3) / 39.2 (39.8) = **22.8×** |
| P1854 | 276 | 834.3 (864.9) | 913.2 (934.2) | 840.1 (863.0) | 80.2 (81.0) / 5.89 (5.93) = **13.6×** |

### Level 3b: `InferenceSlicer(overlap_filter=NONE)` plus oriented soft-NMS, end to end (ms, median (p95))

| Image | Raw boxes | slicer alone | soft-NMS sv / FastPiPo | array-native tiles + `merge_tiles` |
| --- | ---: | ---: | ---: | ---: |
| P0897 | 2989 | 407.3 (417.9) | 4031.4 (4100.9) / 431.2 (435.2) = **9.35×** | 391.7 (406.7) |
| P1478 | 2569 | 160.9 (162.8) | 1282.0 (1290.0) / 164.0 (165.4) = **7.82×** | 155.0 (156.3) |
| P0706 | 1627 | 70.9 (71.5) | 2718.9 (2761.6) / 78.0 (80.2) = **34.8×** | 70.4 (74.1) |
| P1397 | 1417 | 870.3 (886.3) | 1763.8 (1776.2) / 876.9 (893.3) = **2.01×** | 815.5 (820.5) |
| P0262 | 1385 | 173.7 (175.6) | 1601.5 (1610.7) / 176.7 (177.7) = **9.06×** | 164.0 (166.3) |
| P1854 | 1374 | 1623.6 (1647.3) | 2463.0 (2485.4) / 1631.7 (1632.0) = **1.51×** | 1518.1 (1526.9) |

Agreement: every timed result equal to the reference

Agreement: every timed result equal to the reference

## Findings

- **Rotated and quadrangle fusion** (level 2): 9× to 35× faster for rotated and 20× to 63× for quadrangle, from 1,000 to 10,000 boxes. The gain grows with the box count because the references loop over every cluster in Python for every box. At 10,000 boxes FastPiPo spends about half of its time (82 of 168 ms rotated, 99 of 189 ms quadrangle) in the NumPy calls that cannot move to C++ without changing the bits (`np.cos`/`np.sin`/`np.log`/`np.arctan2` and the BLAS `dot`, one set per join), so the remaining speedup is bounded by NumPy, not by the C++ core.
- **Oriented soft-NMS** (levels 1 and 2): 280× to 660× on `with_soft_nms` (0.9 to 4.8 ms against 0.27 to 3.2 s for 500 to 3,000 boxes). supervision computes a dense N×N matrix and runs a Python loop over every overlapping pair for the polygon intersection; FastPiPo clips only the overlapping pairs in C++.
- **Test-time augmentation** (3a): the fusion alone is 6.5× to 14× faster for rotated boxes and 14× to 38× for quadrangles. Inside a whole TTA call the three inference passes dominate once fusion is fast: the call is 1.7× to 4.2× faster for rotated boxes and 3.0× to 10.4× for quadrangles on the five dense images, and 1.1× for both on the image where whole-image inference finds only 276 boxes (P1854, a very large image: 1,374 raw boxes by tiles).
- **Slicer plus soft-NMS** (3b): 1.5× to 35× end to end. The slicer's own inference is the floor: where it takes 0.9 to 1.6 s (P1397, P1854, probably GPU contention, see below) the filter is a small part of the total and the gain is 1.5× to 2×. The array-native path (no `Detections` objects) is as fast as the slicer alone.

## Limits

- Single machine, one small model, one set of thresholds (`iou_thr` 0.55, `skip_box_thr` 0.1, `sigma` 0.5), 6 real images, synthetic data for levels 1 and 2. Not final numbers.
- The machine is shared (Intel Xeon Gold 5218, 64 logical CPUs, Quadro RTX 8000 with other users' processes holding GPU memory). Two images (P1397, P1854) show slower inference than the others, which looks like contention; their end-to-end ratios are the most affected.
- Box counts come from `yolo26n-obb` at conf 0.1; a larger model or another threshold changes them. The images are the densest of the validation split, so they favor FastPiPo by construction.
- FastPiPo is a drop-in only where the inputs are in the shapes of the references: rotated boxes need one normalization scale (see `docs/semantics.md`), and `fpp.weighted_boxes_fusion` and `merge_tiles(method="wbf")` still reject `(N, 4, 2)` corners because neither reference defines WBF on them.
- The fusion speedups grow with the box count and shrink with sparse input: at a thousand boxes rotated fusion is 9× faster and the gain keeps growing with the count; for a few hundred boxes the fixed cost of NumPy and of the Python loop takes a larger share.
- Library versions at the time of the run: supervision 0.32.3, ensemble-boxes 1.0.11, ultralytics 8.4.222, torch 2.11.0+cu126, numpy 2.5.4, Python 3.12.16; torch threads 32. FastPiPo 0.5.0 was built from commit `985649e`; the whole benchmark was re-run on that commit (the first run, on `dbc0d5f`, gave the same ratios within about 10%).

DOTA images and annotations (DOTA8 is a subset; the validation images come from Ultralytics' `DOTAv1.zip`) are for academic use only (https://captain-whu.github.io/DOTA/dataset.html). They are used here for benchmarking by a non-commercial project and are not redistributed; no image, label or weight is in this repository. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object Detection in Aerial Images", CVPR 2018.

## Reproduce

Prepare the DOTA images, `yolo26n-obb.pt` and the cached ranking (`~/datasets/work_v0.3/val_counts.json`) as in `benchmarks/results/v0.3/README.md`, then:

```bash
python benchmarks/python/bench_v0_5.py --out benchmarks/results/v0.5/v0_5.json
python benchmarks/python/summarize_v0_5.py benchmarks/results/v0.5/v0_5.json
```

`--skip-e2e` runs levels 1 and 2 only (no GPU, no weights).
