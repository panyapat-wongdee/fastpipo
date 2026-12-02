# v0.3 benchmarks: oriented boxes against supervision 0.32.3

Question: how much faster is FastPiPo's OBB path than supervision's own oriented-box filter, at the kernel, the full postprocess call and end to end? **Correctness is the v0.3 gate** (bit-exact golden tests); speed is measured and reported with the box counts, with no target.

Setup: Ultralytics `yolo26n-obb` (DOTA-trained, weights not committed). Tiles from `fpp.tile_grid(..., 512, overlap_px=102, semantics="supervision")`, imgsz 640, conf 0.1, batch 8, GPU Quadro RTX 8000 (shared machine; another process held about 13 GB of the second GPU's memory and the GPU was idle during timing). Raw per-tile boxes are shifted to image coordinates as `InferenceSlicer` does (float32 corners plus int64 offsets give float64), then each filter runs on the same boxes: threshold 0.5, IoU, class-aware. Inputs: the 8 DOTA8 images (1024 × 1024), two 2×2 mosaics and one 4×4 mosaic of them (as in step 0), and the 6 densest of the 458 DOTA-v1.0 **validation** images by raw box count (the model was trained on the train split). Median (p95) in ms, 11 interleaved repeats for levels 1 and 2 and 7 for level 3 (fewer than step 0 because supervision takes seconds on the dense images). A ratio is supervision's median divided by FastPiPo's median.

Levels:

1. **Kernel.** `oriented_box_non_max_suppression` / `oriented_box_non_max_merge` (groups only) against the FastPiPo core call (`_core.run_obb_f64`, groups only). `fpp_merge_groups` is the NumPy corner and score merge of `fpp.greedy_nmm`, the part that is not in the core, timed alone.
2. **Full postprocess.** `Detections.with_nms` / `with_nmm` against `fastpipo.supervision.with_nms` / `with_nmm`.
3. **End to end.** `InferenceSlicer` with its own filter against `InferenceSlicer(overlap_filter=NONE)` plus the adapter, same callback (`yolo26n-obb` through `Detections.from_ultralytics`). `e2e_none` is the slicer without a filter (tile inference plus concatenation), the floor for both.

### Level 1: kernel (supervision / FastPiPo core, ms; groups only)

| Image | Raw boxes | NMS | greedy NMM | fpp_merge_groups |
| --- | ---: | ---: | ---: | ---: |
| P0861__1024__0___1648 | 295 | 300.9 (320.1) / 0.3 (0.3) = **1008.4×** | 95.1 (98.9) / 0.3 (0.3) = **337.3×** | 6.1 (6.5) |
| P1053__1024__0___90 | 37 | 17.5 (24.2) / 0.1 (0.1) = **152.9×** | 10.0 (11.3) / 0.1 (0.2) = **91.6×** | 1.0 (1.2) |
| P1142__1024__0___824 | 9 | 6.3 (6.8) / 0.1 (0.1) = **68.8×** | 3.7 (3.9) / 0.1 (0.1) = **42.7×** | 0.4 (0.4) |
| P1161__1024__3296___1648 | 6 | 2.7 (2.9) / 0.1 (0.1) = **31.8×** | 2.5 (2.7) / 0.1 (0.1) = **29.3×** | 0.1 (0.2) |
| P1470__1024__3296___1648 | 8 | 3.7 (4.0) / 0.1 (0.1) = **37.9×** | 2.7 (2.8) / 0.1 (0.1) = **30.4×** | 0.4 (0.5) |
| P1571__1024__2976___0 | 8 | 5.6 (7.5) / 0.1 (0.1) = **63.1×** | 2.7 (2.9) / 0.1 (0.1) = **33.1×** | 0.5 (0.5) |
| P1580__1024__824___824 | 10 | 5.5 (6.2) / 0.1 (0.1) = **62.5×** | 2.7 (3.2) / 0.1 (0.1) = **31.6×** | 0.5 (0.5) |
| P1724__1024__0___824 | 1 | 0.8 (0.9) / 0.1 (0.1) = **10.3×** | 0.2 (0.2) / 0.1 (0.1) = **2.2×** | 0.2 (0.2) |
| mosaic2x2_0 | 249 | 152.5 (173.4) / 0.3 (0.3) = **570.8×** | 78.4 (91.9) / 0.3 (0.3) = **307.0×** | 4.0 (6.2) |
| mosaic2x2_1 | 21 | 7.7 (7.8) / 0.1 (0.1) = **79.3×** | 4.8 (7.3) / 0.1 (0.1) = **51.5×** | 0.6 (0.7) |
| mosaic4x4 | 595 | 389.8 (401.2) / 0.5 (0.5) = **832.6×** | 198.0 (202.7) / 0.5 (0.5) = **434.0×** | 9.5 (9.9) |
| val_P0897 | 2989 | 3849.7 (4015.1) / 2.2 (2.4) = **1787.0×** | 1935.8 (1952.8) / 2.0 (2.2) = **975.1×** | 58.2 (62.9) |
| val_P1478 | 2569 | 1239.2 (1328.8) / 1.6 (1.7) = **785.9×** | 1265.0 (1284.2) / 1.5 (1.7) = **838.5×** | 50.2 (51.2) |
| val_P0706 | 1627 | 2719.4 (2760.8) / 1.6 (1.6) = **1721.4×** | 1007.9 (1021.4) / 1.5 (1.6) = **691.7×** | 32.7 (35.4) |
| val_P1397 | 1417 | 902.5 (912.0) / 1.3 (1.3) = **712.6×** | 845.6 (852.0) / 1.2 (1.3) = **696.0×** | 20.6 (22.1) |
| val_P0262 | 1385 | 1455.1 (1509.5) / 1.1 (1.2) = **1349.5×** | 680.4 (690.8) / 1.1 (1.1) = **629.8×** | 23.8 (25.5) |
| val_P1854 | 1374 | 851.0 (927.2) / 1.3 (1.3) = **647.6×** | 696.7 (702.1) / 1.2 (1.3) = **589.9×** | 21.0 (21.6) |

### Level 2: full postprocess (`Detections.with_*` / `fastpipo.supervision.with_*`, ms)

| Image | Raw boxes | NMS | NMM |
| --- | ---: | ---: | ---: |
| P0861__1024__0___1648 | 295 | 299.7 (304.0) / 0.7 (0.7) = **453.6×** | 114.2 (118.6) / 6.9 (7.3) = **16.6×** |
| P1053__1024__0___90 | 37 | 17.2 (18.0) / 0.4 (0.4) = **42.7×** | 12.4 (12.9) / 1.3 (1.5) = **9.4×** |
| P1142__1024__0___824 | 9 | 6.4 (6.8) / 0.4 (0.4) = **17.5×** | 4.4 (4.6) / 0.6 (0.7) = **6.8×** |
| P1161__1024__3296___1648 | 6 | 2.9 (3.1) / 0.4 (0.5) = **7.8×** | 2.8 (2.9) / 0.4 (0.5) = **7.5×** |
| P1470__1024__3296___1648 | 8 | 3.8 (4.8) / 0.4 (0.4) = **10.2×** | 3.3 (5.2) / 0.6 (0.7) = **5.3×** |
| P1571__1024__2976___0 | 8 | 5.7 (8.4) / 0.4 (0.4) = **15.4×** | 3.4 (3.8) / 0.7 (0.7) = **4.9×** |
| P1580__1024__824___824 | 10 | 5.5 (6.6) / 0.4 (0.5) = **15.3×** | 3.6 (5.3) / 0.7 (0.8) = **5.2×** |
| P1724__1024__0___824 | 1 | 0.9 (0.9) / 0.4 (0.4) = **2.3×** | 0.3 (0.3) / 0.3 (0.4) = **0.9×** |
| mosaic2x2_0 | 249 | 156.2 (177.9) / 0.6 (0.8) = **249.8×** | 92.2 (114.4) / 4.6 (4.8) = **20.2×** |
| mosaic2x2_1 | 21 | 7.6 (7.8) / 0.4 (0.4) = **20.5×** | 6.1 (6.3) / 0.8 (0.9) = **7.3×** |
| mosaic4x4 | 595 | 392.5 (401.3) / 0.9 (0.9) = **429.3×** | 232.6 (255.9) / 10.2 (16.4) = **22.8×** |
| val_P0897 | 2989 | 3813.0 (3927.5) / 3.1 (3.3) = **1239.7×** | 2124.1 (2153.4) / 60.1 (67.3) = **35.3×** |
| val_P1478 | 2569 | 1245.2 (1299.3) / 2.2 (3.0) = **553.5×** | 1420.8 (1433.4) / 50.5 (52.0) = **28.1×** |
| val_P0706 | 1627 | 2723.9 (2777.8) / 2.3 (2.5) = **1199.9×** | 1103.0 (1120.8) / 34.6 (34.9) = **31.9×** |
| val_P1397 | 1417 | 902.0 (917.6) / 1.9 (2.0) = **464.6×** | 917.6 (931.6) / 22.4 (23.1) = **41.0×** |
| val_P0262 | 1385 | 1444.2 (1450.4) / 1.8 (1.9) = **801.6×** | 757.4 (761.4) / 25.1 (25.9) = **30.2×** |
| val_P1854 | 1374 | 845.2 (863.1) / 1.8 (1.9) = **470.1×** | 769.3 (777.6) / 23.2 (23.8) = **33.2×** |

### Level 3: end to end (`InferenceSlicer` own filter / filter NONE + adapter, ms)

| Image | Raw boxes | NMS | NMM | e2e_none |
| --- | ---: | ---: | ---: | ---: |
| P0861__1024__0___1648 | 295 | 354.1 (361.8) / 54.0 (55.2) = **6.6×** | 168.6 (183.3) / 60.4 (63.2) = **2.8×** | 54.4 (57.7) |
| P1053__1024__0___90 | 37 | 71.8 (74.2) / 55.4 (57.0) = **1.3×** | 67.3 (70.2) / 55.5 (56.9) = **1.2×** | 54.2 (56.5) |
| P1142__1024__0___824 | 9 | 56.7 (57.7) / 50.7 (52.0) = **1.1×** | 56.0 (58.2) / 52.3 (54.6) = **1.1×** | 50.8 (51.6) |
| P1161__1024__3296___1648 | 6 | 50.0 (53.6) / 47.9 (51.2) = **1.0×** | 49.8 (51.5) / 47.9 (48.3) = **1.0×** | 47.6 (48.0) |
| P1470__1024__3296___1648 | 8 | 48.7 (49.6) / 46.3 (53.5) = **1.1×** | 47.0 (50.4) / 45.6 (47.9) = **1.0×** | 45.7 (46.7) |
| P1571__1024__2976___0 | 8 | 55.4 (58.0) / 50.0 (53.1) = **1.1×** | 53.1 (54.2) / 50.9 (55.3) = **1.0×** | 50.6 (55.6) |
| P1580__1024__824___824 | 10 | 63.0 (64.3) / 57.1 (59.7) = **1.1×** | 62.5 (64.0) / 58.0 (61.2) = **1.1×** | 57.3 (58.5) |
| P1724__1024__0___824 | 1 | 46.6 (48.0) / 46.0 (47.0) = **1.0×** | 45.8 (46.6) / 46.0 (49.4) = **1.0×** | 45.7 (46.5) |
| mosaic2x2_0 | 249 | 278.3 (285.0) / 126.1 (136.4) = **2.2×** | 222.4 (240.3) / 129.2 (140.6) = **1.7×** | 124.3 (131.0) |
| mosaic2x2_1 | 21 | 120.5 (135.9) / 114.8 (146.4) = **1.1×** | 121.9 (127.6) / 114.1 (125.1) = **1.1×** | 115.2 (125.8) |
| mosaic4x4 | 595 | 829.7 (844.5) / 442.1 (446.7) = **1.9×** | 675.2 (687.6) / 451.7 (459.6) = **1.5×** | 444.0 (449.5) |
| val_P0897 | 2989 | 4273.0 (4352.5) / 366.8 (369.0) = **11.6×** | 2482.5 (2557.0) / 422.2 (431.3) = **5.9×** | 351.4 (364.6) |
| val_P1478 | 2569 | 1404.7 (1496.4) / 161.7 (167.5) = **8.7×** | 1588.7 (1593.6) / 210.3 (215.6) = **7.6×** | 161.0 (163.6) |
| val_P0706 | 1627 | 2760.6 (2812.9) / 74.9 (78.3) = **36.9×** | 1189.3 (1193.9) / 103.7 (105.9) = **11.5×** | 69.8 (70.5) |
| val_P1397 | 1417 | 1750.0 (1759.9) / 853.6 (863.3) = **2.1×** | 1780.0 (1802.0) / 871.7 (878.3) = **2.0×** | 853.3 (857.4) |
| val_P0262 | 1385 | 1607.6 (1634.0) / 174.7 (176.2) = **9.2×** | 934.2 (937.4) / 197.2 (198.6) = **4.7×** | 172.8 (174.3) |
| val_P1854 | 1374 | 2465.3 (2521.6) / 1588.9 (1605.2) = **1.6×** | 2365.3 (2388.7) / 1607.2 (1656.5) = **1.5×** | 1587.0 (1607.8) |

### Agreement and sizes

| Image | Size | Tiles | Raw boxes | Kept NMS | Kept NMM | Tied pairs | Equal outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| P0861__1024__0___1648 | 1024×1024 | 9 | 295 | 150 | 150 | 0 | all |
| P1053__1024__0___90 | 1024×1024 | 9 | 37 | 17 | 17 | 0 | all |
| P1142__1024__0___824 | 1024×1024 | 9 | 9 | 6 | 6 | 0 | all |
| P1161__1024__3296___1648 | 1024×1024 | 9 | 6 | 6 | 6 | 0 | all |
| P1470__1024__3296___1648 | 1024×1024 | 9 | 8 | 6 | 6 | 0 | all |
| P1571__1024__2976___0 | 1024×1024 | 9 | 8 | 3 | 3 | 0 | all |
| P1580__1024__824___824 | 1024×1024 | 9 | 10 | 3 | 3 | 0 | all |
| P1724__1024__0___824 | 1024×1024 | 9 | 1 | 1 | 1 | 0 | all |
| mosaic2x2_0 | 2048×2048 | 25 | 249 | 181 | 181 | 0 | all |
| mosaic2x2_1 | 2048×2048 | 25 | 21 | 14 | 14 | 0 | all |
| mosaic4x4 | 4096×4096 | 100 | 595 | 414 | 414 | 0 | all |
| val_P0897 | 2331×5028 | 78 | 2989 | 1779 | 1779 | 9 | NOT: with_nmm, e2e_nmm |
| val_P1478 | 1877×1986 | 25 | 2569 | 1477 | 1477 | 3 | all |
| val_P0706 | 1111×1182 | 9 | 1627 | 837 | 837 | 1 | all |
| val_P1397 | 8374×3466 | 189 | 1417 | 1028 | 1028 | 0 | all |
| val_P0262 | 2284×2438 | 36 | 1385 | 881 | 881 | 1 | NOT: with_nmm, e2e_nmm |
| val_P1854 | 13383×4287 | 363 | 1374 | 979 | 979 | 0 | all |


## Findings

- **Kernel.** The core is 2× faster at one box and 1,787× faster at 2,989 boxes; from 6 boxes on it is at least 29× faster. The ratio grows with the box count because supervision's cost is Python polygon clipping per overlapping pair.
- **Full postprocess.** `with_nms` is 2 to 1,240× faster. `with_nmm` is 0.9 to 41× faster because the corner merge, envelope and weighted score of every multi-member group run in NumPy (`fpp_merge_groups`): 58 ms of the 60 ms `with_nmm` on the densest image (2,989 boxes). That loop is one NumPy call sequence per group with members. A batched version is possible only if it stays bit-identical to supervision's per-group calls, which has not been checked; it is not planned unless it matters in practice.
- **End to end** depends on how much of the call is the filter. When supervision's filter is large against inference it dominates: 36.9× for NMS and 11.5× for NMM on `val_P0706` (1,627 boxes, 9 tiles), 11.6× and 5.9× on `val_P0897`. When tile inference dominates (`val_P1854`: 363 tiles, 1.6 s of inference, 1,374 boxes) the gain is 1.6× and 1.5×. Below about 40 raw boxes the end-to-end gain is within 1.0–1.3×, and at 1 box FastPiPo is not faster (the filter is not the cost).
- supervision's OBB filter takes seconds on dense images (3.8 s for NMS at 2,989 boxes). Step 0 (11 images, at most 595 boxes) understated this.
- **Agreement.** On DOTA8, its mosaics and the 4 other val images the outputs of FastPiPo and supervision are bit-identical (boxes, corners, confidences, class ids) at levels 2 and 3. On `val_P0897` and `val_P0262` the `with_nmm` outputs differ: both have confidences that tie within a class (9 and 1 tied pairs), and supervision breaks ties with an unstable sort where FastPiPo uses its deterministic rule (documented in `docs/semantics.md`). The box counts are equal. With the ties broken by a unique perturbation of the confidences (`+ rank * 1e-12`, applied to both), the two outputs are bit-identical on both images. NMS agreed on every image.

## Limits

Single machine, one small model, one threshold and metric, 17 inputs, median of 7–11 runs; not final numbers. The GPU box was shared with another idle process. Box counts come from `yolo26n-obb` at conf 0.1; a larger model or another threshold changes them. The dense val images are the densest of the validation split by raw box count, so they favor FastPiPo by construction; the DOTA8 rows show the sparse case. Library versions at the time of the run: supervision 0.32.3, ultralytics 8.4.222, torch 2.7.1+cu118, numpy 2.5.4, numba 0.68.1; torch threads 1; 64 logical CPUs (Intel Xeon Gold 5218), Linux 5.4, Python 3.12.16. FastPiPo was built from the v0.3 development tree (commit `bc1d974`, package version still 0.2.0 at that point).

Densest val images used (raw boxes, tiles): P0897 (2,989, 78), P1478 (2,569, 25), P0706 (1,627, 9), P1397 (1,417, 189), P0262 (1,385, 36), P1854 (1,374, 363). The capture pass over all 458 validation images used the same model and settings.

## Data license

DOTA images and annotations (DOTA8 is a subset; the validation images come from Ultralytics' `DOTAv1.zip`) are for academic use only (https://captain-whu.github.io/DOTA/dataset.html). They are used here for benchmarking by a non-commercial project and are not redistributed; no image, label or weight is in this repository. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object Detection in Aerial Images", CVPR 2018.

## Reproduce

Download `yolo26n-obb.pt` and `dota8.zip` from the Ultralytics assets releases and `DOTAv1.zip` from the same place, unzip them under `~/datasets`, then:

```bash
python benchmarks/python/bench_obb.py --repeats 11 --e2e-repeats 7 --out benchmarks/results/v0.3/obb.json
python benchmarks/python/summarize_v0_3.py benchmarks/results/v0.3/obb.json
```

The first run captures raw boxes for every validation image into `~/datasets/work_v0.3` (a few minutes on this GPU) and reuses them afterwards.
