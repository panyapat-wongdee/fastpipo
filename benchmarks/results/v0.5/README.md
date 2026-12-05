# v0.5 benchmarks: rotated and quadrangle fusion and oriented soft-NMS

Question: how much faster is FastPiPo than the two reference libraries it reproduces bit for bit on oriented boxes, ensemble-boxes 1.0.11 (`weighted_boxes_fusion_rotated`, `weighted_boxes_fusion_quadrangle`) and supervision 0.32.3 (`oriented_box_soft_non_max_suppression`)? Three levels, as always: kernel, full postprocess, end to end. `benchmarks/python/bench_v0_5.py` produces `v0_5.json`; `benchmarks/python/summarize_v0_5.py` renders the tables below.

**There is no speed gate for v0.5: correctness is the gate.** Before a result is timed, the script checks that the FastPiPo output equals the reference output (bit for bit; the benchmark inputs have distinct scores, and the script would also accept the same rows in another order. Since v0.6 the drop-in matches the reference's own order of tied scores, see `tests/python/golden/test_eb_ties_golden.py`). Every comparison here passed. The step 0 estimate (`benchmarks/results/v0.5_step0/README.md`) was a go/no-go check, not a target.

What was timed:

- Level 1, kernel: only the oriented soft-NMS has a separable kernel: supervision's oriented IoU matrix plus decay against FastPiPo's pair search plus sum (not exactly like for like: supervision's number includes the dense N×N matrix, FastPiPo's is sparse, and the `exp` runs in NumPy in the full call). The two fusion loops cannot be separated from the reference's Python. Their level 2 table shows where FastPiPo's own time goes: the NumPy calls that must stay in NumPy to keep the bits (the alignment and corner computation of every join, and the batched per-input precompute) against the C++ steps and the Python loop around them.
- Level 2, full postprocess: `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` / `_quadrangle` against `ensemble_boxes` on synthetic 3-model lists (`ensemble_rotated_lists`, `ensemble_quad_lists`; box counts are totals over models), and `fastpipo.supervision.with_soft_nms` against `Detections.with_soft_nms` on synthetic oriented detections (`obb_clustered`).
- Level 3, end to end, on the 6 densest DOTA-v1.0 **validation** images by raw box count (ranked by `yolo26n-obb` on 512 px tiles, as in v0.3; the model was trained on the train split), conf 0.1, Ultralytics `max_det` 3000. The weights and images are not in the repository (the weights are AGPL-3.0, the images are for academic use, see the v0.3 README). 3a: test-time augmentation with three whole-image passes (original, horizontal flip, 1.25× resize, imgsz 1280), fused as rotated boxes (`cx, cy, w, h` normalized by `max(width, height)`, angle in degrees) and as quadrangles (x by width, y by height); `inference only` is the three passes. 3b: `InferenceSlicer(overlap_filter=NONE)` (512 px tiles, 20% overlap, imgsz 640, batch 8) followed by oriented soft-NMS; `slicer alone` is the slicer with no filter, and the last column is the array-native path (tile loop with `fpp.tile_grid` / `crop_tiles`, then `merge_tiles(method="soft_nms")`, no `Detections` objects).

Median (p95) in ms, variants of one case timed interleaved (7 repeats end to end, 11 at levels 1 and 2, 3 where one reference call takes seconds). Ratios are of medians.

### Level 2: `weighted_boxes_fusion_rotated` / `_quadrangle` (ensemble-boxes / FastPiPo, ms, median (p95)) and where the FastPiPo time goes (ms)

| Function | Boxes | ensemble-boxes / FastPiPo | NumPy per join | NumPy batched | C++ steps and loop |
| --- | ---: | ---: | ---: | ---: | ---: |
| rotated | 999 | 136.0 (139.1) / 15.0 (15.3) = **9.09×** | 10.5 | 1.0 | 9.7 |
| rotated | 3000 | 731.5 (752.1) / 45.0 (46.7) = **16.2×** | 25.5 | 1.2 | 21.7 |
| rotated | 9999 | 5878.4 (5891.4) / 163.4 (165.9) = **36.0×** | 83.4 | 4.3 | 87.2 |
| quadrangle | 999 | 366.0 (388.1) / 17.8 (20.1) = **20.5×** | 10.2 | 1.8 | 6.8 |
| quadrangle | 3000 | 1672.3 (1683.9) / 52.7 (53.6) = **31.7×** | 29.6 | 4.5 | 19.3 |
| quadrangle | 9999 | 12022.5 (12094.4) / 189.2 (195.7) = **63.5×** | 100.1 | 14.2 | 81.0 |

### Levels 1 and 2: oriented soft-NMS (supervision / FastPiPo, ms, median (p95)). Kernel: supervision's oriented IoU matrix plus decay against the pair search plus sum (the `exp` runs in NumPy in the full call)

| Boxes | kernel | `with_soft_nms` |
| --- | ---: | ---: |
| 500 | 273.4 (277.0) / 0.35 (0.38) = **779.1×** | 275.4 (282.6) / 0.89 (1.00) = **311.2×** |
| 1000 | 682.8 (691.0) / 0.70 (0.76) = **977.2×** | 685.1 (700.5) / 1.51 (1.56) = **452.5×** |
| 3000 | 3200.5 (3242.0) / 2.65 (2.67) = **1209.3×** | 3232.9 (3288.9) / 4.69 (4.89) = **688.8×** |

### Level 3a, rotated: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes | + FastPiPo | fusion alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0897 | 4020 | 162.1 (164.4) | 897.5 (908.9) | 213.6 (219.8) | 733.3 (745.6) / 55.7 (59.1) = **13.2×** |
| P1478 | 4181 | 191.4 (192.2) | 893.9 (908.2) | 250.0 (254.3) | 697.6 (705.7) / 58.5 (60.2) = **11.9×** |
| P0706 | 2172 | 141.9 (145.1) | 571.5 (600.7) | 175.1 (178.6) | 426.7 (441.3) / 31.3 (31.7) = **13.6×** |
| P1397 | 1880 | 335.4 (336.1) | 672.2 (678.3) | 360.9 (366.9) | 338.9 (340.5) / 26.6 (26.8) = **12.7×** |
| P0262 | 2135 | 110.3 (112.2) | 439.0 (443.9) | 141.6 (146.4) | 322.0 (324.3) / 30.2 (30.6) = **10.7×** |
| P1854 | 276 | 580.0 (592.9) | 612.7 (625.9) | 588.4 (604.1) | 30.7 (31.0) / 4.93 (5.04) = **6.22×** |

### Level 3a, quadrangle: test-time augmentation (original + flip + 1.25× resize), end to end (ms, median (p95))

| Image | TTA boxes | inference only | + ensemble-boxes | + FastPiPo | fusion alone, ref / FastPiPo |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0897 | 4020 | 162.1 (164.4) | 2275.7 (2324.6) | 217.5 (221.5) | 2088.7 (2097.2) / 55.0 (56.7) = **38.0×** |
| P1478 | 4181 | 191.4 (192.2) | 2012.7 (2084.0) | 258.7 (259.8) | 1807.5 (1809.7) / 67.8 (70.6) = **26.7×** |
| P0706 | 2172 | 141.9 (145.1) | 1360.9 (1431.9) | 177.3 (180.7) | 1213.0 (1220.6) / 35.3 (35.3) = **34.4×** |
| P1397 | 1880 | 335.4 (336.1) | 1098.5 (1125.1) | 362.3 (364.2) | 759.8 (766.0) / 29.9 (29.9) = **25.4×** |
| P0262 | 2135 | 110.3 (112.2) | 1009.8 (1061.0) | 148.3 (152.5) | 888.6 (890.2) / 37.0 (37.5) = **24.0×** |
| P1854 | 276 | 580.0 (592.9) | 665.2 (670.1) | 586.1 (624.9) | 79.8 (80.3) / 5.88 (5.97) = **13.6×** |

### Level 3b: `InferenceSlicer(overlap_filter=NONE)` plus oriented soft-NMS, end to end (ms, median (p95))

| Image | Raw boxes | slicer alone | soft-NMS sv / FastPiPo | array-native tiles + `merge_tiles` |
| --- | ---: | ---: | ---: | ---: |
| P0897 | 2989 | 407.5 (420.7) | 4145.2 (4185.0) / 427.9 (431.1) = **9.69×** | 395.1 (404.9) |
| P1478 | 2569 | 161.4 (162.4) | 1292.4 (1303.7) / 164.6 (168.2) = **7.85×** | 154.7 (156.3) |
| P0706 | 1627 | 70.1 (71.4) | 2813.0 (2832.8) / 78.4 (78.8) = **35.9×** | 70.2 (73.3) |
| P1397 | 1417 | 865.5 (876.0) | 1780.7 (1787.8) / 867.5 (874.6) = **2.05×** | 818.7 (842.1) |
| P0262 | 1385 | 173.2 (175.0) | 1621.7 (1666.0) / 176.0 (177.7) = **9.21×** | 163.9 (166.1) |
| P1854 | 1374 | 1611.2 (1631.1) | 2487.2 (2516.2) / 1617.1 (1656.7) = **1.54×** | 1532.2 (1593.4) |

Agreement: every timed result equal to the reference

## Findings

- **Rotated and quadrangle fusion** (level 2): 9× to 36× faster for rotated and 20× to 64× for quadrangle, from 1,000 to 10,000 boxes. The gain grows with the box count because the references loop over every cluster in Python for every box. At 10,000 boxes FastPiPo spends about half of its time (83 of 163 ms rotated, 100 of 189 ms quadrangle) in the NumPy calls that cannot move to C++ without changing the bits (`np.cos`/`np.sin`/`np.log`/`np.arctan2` and the BLAS `dot`, one set per join), so the remaining speedup is bounded by NumPy, not by the C++ core.
- **Oriented soft-NMS** (levels 1 and 2): 310× to 690× on `with_soft_nms` (0.9 to 4.7 ms against 0.28 to 3.2 s for 500 to 3,000 boxes). supervision computes a dense N×N matrix and runs a Python loop over every overlapping pair for the polygon intersection; FastPiPo clips only the overlapping pairs in C++.
- **Test-time augmentation** (3a): the fusion alone is 6.2× to 14× faster for rotated boxes and 14× to 38× for quadrangles. Inside a whole TTA call the three inference passes dominate once fusion is fast: the call is 1.9× to 4.2× faster for rotated boxes and 3.0× to 10.5× for quadrangles on the five dense images, and 1.0× (rotated) and 1.1× (quadrangle) on the image where whole-image inference finds only 276 boxes (P1854, a very large image: 1,374 raw boxes by tiles).
- **Slicer plus soft-NMS** (3b): 1.5× to 36× end to end. The slicer's own inference is the floor: where it takes 0.9 to 1.6 s (P1397, P1854, probably GPU contention, see below) the filter is a small part of the total and the gain is 1.5× to 2×. The array-native path (no `Detections` objects) is as fast as the slicer alone.

## Limits

- Single machine, one small model, one set of thresholds (`iou_thr` 0.55, `skip_box_thr` 0.1, `sigma` 0.5), 6 real images, synthetic data for levels 1 and 2. Not final numbers.
- The machine is shared (Intel Xeon Gold 5218, 64 logical CPUs, Quadro RTX 8000 with other users' processes holding GPU memory). Two images (P1397, P1854) show slower inference than the others, which looks like contention; their end-to-end ratios are the most affected.
- Box counts come from `yolo26n-obb` at conf 0.1; a larger model or another threshold changes them. The images are the densest of the validation split, so they favor FastPiPo by construction.
- FastPiPo is a drop-in only where the inputs are in the shapes of the references: rotated boxes need one normalization scale (see `docs/semantics.md`), and `fpp.weighted_boxes_fusion` and `merge_tiles(method="wbf")` still reject `(N, 4, 2)` corners because neither reference defines WBF on them.
- The fusion speedups grow with the box count and shrink with sparse input: at a thousand boxes rotated fusion is 9× faster and the gain keeps growing with the count; for a few hundred boxes the fixed cost of NumPy and of the Python loop takes a larger share.
- Library versions at the time of the run: supervision 0.32.3, ensemble-boxes 1.0.11, ultralytics 8.4.222, torch 2.11.0+cu126, numpy 2.5.4, Python 3.12.16; torch threads 32. FastPiPo 0.6.0 at commit `fc4d6e0` (re-run on 5 Dec 2026 after the tie-order change of the drop-in; the earlier run of 4 Dec 2026 on `985649e` gave the same ratios within about 10%, except where the shared machine was busy).

DOTA images and annotations (DOTA8 is a subset; the validation images come from Ultralytics' `DOTAv1.zip`) are for academic use only (https://captain-whu.github.io/DOTA/dataset.html). They are used here for benchmarking by a non-commercial project and are not redistributed; no image, label or weight is in this repository. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object Detection in Aerial Images", CVPR 2018.

## Reproduce

Prepare the DOTA images, `yolo26n-obb.pt` and the cached ranking (`~/datasets/work_v0.3/val_counts.json`) as in `benchmarks/results/v0.3/README.md`, then:

```bash
python benchmarks/python/bench_v0_5.py --out benchmarks/results/v0.5/v0_5.json
python benchmarks/python/summarize_v0_5.py benchmarks/results/v0.5/v0_5.json
```

`--skip-e2e` runs levels 1 and 2 only (no GPU, no weights).
