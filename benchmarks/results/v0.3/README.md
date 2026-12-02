# v0.3 benchmarks: oriented boxes against supervision 0.32.3

Question: how much faster is FastPiPo's OBB path than supervision's own oriented-box filter, at the kernel, the full postprocess call and end to end? **Correctness is the v0.3 gate** (bit-exact golden tests); speed is measured and reported with the box counts, with no target.

Setup: Ultralytics `yolo26n-obb` (DOTA-trained, weights not committed). Tiles from `fpp.tile_grid(..., 512, overlap_px=102, semantics="supervision")`, imgsz 640, conf 0.1, batch 8, GPU Quadro RTX 8000 (shared machine; other users' processes held GPU memory and the GPUs were idle during timing). Software stack: torch 2.11.0+cu126, torchvision 0.26.0+cu126. This is not the pin in `requirements-bench.txt` (torch 2.13.0): 2.13.0 cannot open the GPU on the driver of this machine (525.85, `docs/decisions.md`), so the benchmarks use the newest torch that runs here. An earlier run on torch 2.7.1+cu118 gave the same box counts and speedups within 1.0× (largest differences: `val_P1478` NMS end to end 8.7× then, 7.7× now; `val_P0897` NMS 11.6× then, 10.7× now). Raw per-tile boxes are shifted to image coordinates as `InferenceSlicer` does (float32 corners plus int64 offsets give float64), then each filter runs on the same boxes: threshold 0.5, IoU, class-aware. Inputs: the 8 DOTA8 images (1024 × 1024), two 2×2 mosaics and one 4×4 mosaic of them (as in step 0), and the 6 densest of the 458 DOTA-v1.0 **validation** images by raw box count (the model was trained on the train split). Median (p95) in ms, 11 interleaved repeats for levels 1 and 2 and 7 for level 3 (fewer than step 0 because supervision takes seconds on the dense images). A ratio is supervision's median divided by FastPiPo's median.

Levels:

1. **Kernel.** `oriented_box_non_max_suppression` / `oriented_box_non_max_merge` (groups only) against the FastPiPo core call (`_core.run_obb_f64`, groups only). `fpp_merge_groups` is the NumPy corner and score merge of `fpp.greedy_nmm`, the part that is not in the core, timed alone.
2. **Full postprocess.** `Detections.with_nms` / `with_nmm` against `fastpipo.supervision.with_nms` / `with_nmm`.
3. **End to end.** `InferenceSlicer` with its own filter against `InferenceSlicer(overlap_filter=NONE)` plus the adapter, same callback (`yolo26n-obb` through `Detections.from_ultralytics`). `e2e_none` is the slicer without a filter (tile inference plus concatenation), the floor for both.

### Level 1: kernel (supervision / FastPiPo core, ms; groups only)

| Image | Raw boxes | NMS | greedy NMM | fpp_merge_groups |
| --- | ---: | ---: | ---: | ---: |
| P0861__1024__0___1648 | 295 | 296.4 (305.9) / 0.3 (0.3) = **1042.6×** | 94.2 (96.8) / 0.3 (0.3) = **347.2×** | 6.3 (6.8) |
| P1053__1024__0___90 | 37 | 17.0 (17.7) / 0.1 (0.1) = **154.0×** | 9.7 (10.2) / 0.1 (0.1) = **95.2×** | 1.0 (1.1) |
| P1142__1024__0___824 | 9 | 6.3 (6.5) / 0.1 (0.1) = **69.6×** | 3.7 (3.8) / 0.1 (0.1) = **43.7×** | 0.4 (0.4) |
| P1161__1024__3296___1648 | 6 | 2.6 (2.7) / 0.1 (0.1) = **31.0×** | 2.3 (2.5) / 0.1 (0.1) = **27.1×** | 0.1 (0.1) |
| P1470__1024__3296___1648 | 8 | 3.6 (3.7) / 0.1 (0.1) = **39.0×** | 2.6 (2.7) / 0.1 (0.1) = **30.3×** | 0.4 (0.4) |
| P1571__1024__2976___0 | 8 | 5.7 (6.0) / 0.1 (0.1) = **64.5×** | 2.6 (2.8) / 0.1 (0.1) = **31.6×** | 0.5 (0.5) |
| P1580__1024__824___824 | 10 | 5.4 (5.7) / 0.1 (0.1) = **60.6×** | 2.7 (2.8) / 0.1 (0.1) = **31.2×** | 0.4 (0.5) |
| P1724__1024__0___824 | 1 | 0.7 (0.7) / 0.1 (0.1) = **9.9×** | 0.1 (0.2) / 0.1 (0.1) = **2.3×** | 0.1 (0.1) |
| mosaic2x2_0 | 249 | 153.1 (153.8) / 0.3 (0.3) = **569.5×** | 78.4 (79.5) / 0.2 (0.3) = **317.6×** | 4.2 (4.4) |
| mosaic2x2_1 | 21 | 7.7 (8.0) / 0.1 (0.1) = **78.9×** | 4.7 (5.5) / 0.1 (0.1) = **49.8×** | 0.6 (0.6) |
| mosaic4x4 | 595 | 391.0 (398.4) / 0.5 (0.5) = **817.5×** | 199.6 (216.2) / 0.4 (0.5) = **473.1×** | 9.7 (10.2) |
| val_P0897 | 2989 | 3686.3 (4002.7) / 2.1 (2.4) = **1720.2×** | 1930.4 (1941.7) / 1.8 (2.1) = **1083.7×** | 59.7 (60.6) |
| val_P1478 | 2569 | 1155.3 (1250.5) / 1.6 (1.9) = **721.5×** | 1290.2 (1313.6) / 1.5 (1.8) = **885.2×** | 50.6 (52.6) |
| val_P0706 | 1627 | 2693.4 (2767.2) / 1.5 (1.7) = **1796.7×** | 1023.0 (1068.4) / 1.4 (1.7) = **722.0×** | 33.6 (35.1) |
| val_P1397 | 1417 | 889.7 (902.7) / 1.2 (1.3) = **728.5×** | 835.3 (839.5) / 1.1 (1.2) = **738.3×** | 21.1 (21.8) |
| val_P0262 | 1385 | 1439.2 (1463.1) / 1.1 (1.2) = **1315.2×** | 677.8 (688.0) / 1.0 (1.1) = **664.9×** | 24.5 (24.9) |
| val_P1854 | 1374 | 851.4 (869.8) / 1.3 (1.3) = **658.6×** | 698.1 (711.8) / 1.2 (1.3) = **586.6×** | 21.6 (21.9) |

### Level 2: full postprocess (`Detections.with_*` / `fastpipo.supervision.with_*`, ms)

| Image | Raw boxes | NMS | NMM |
| --- | ---: | ---: | ---: |
| P0861__1024__0___1648 | 295 | 296.4 (317.0) / 0.7 (0.7) = **454.1×** | 113.3 (115.7) / 7.0 (8.6) = **16.3×** |
| P1053__1024__0___90 | 37 | 17.1 (17.5) / 0.4 (0.4) = **43.5×** | 12.3 (12.6) / 1.4 (1.4) = **9.0×** |
| P1142__1024__0___824 | 9 | 6.4 (6.6) / 0.4 (0.4) = **18.0×** | 4.5 (4.6) / 0.6 (0.7) = **6.9×** |
| P1161__1024__3296___1648 | 6 | 2.7 (2.8) / 0.3 (0.4) = **7.9×** | 2.7 (2.8) / 0.4 (0.4) = **6.8×** |
| P1470__1024__3296___1648 | 8 | 3.7 (4.1) / 0.4 (0.4) = **10.0×** | 3.2 (3.3) / 0.6 (0.7) = **5.0×** |
| P1571__1024__2976___0 | 8 | 5.7 (5.9) / 0.4 (0.4) = **15.4×** | 3.4 (3.5) / 0.7 (0.9) = **4.9×** |
| P1580__1024__824___824 | 10 | 5.4 (5.9) / 0.4 (0.4) = **15.1×** | 3.5 (3.6) / 0.7 (0.8) = **4.8×** |
| P1724__1024__0___824 | 1 | 0.7 (0.8) / 0.3 (0.4) = **2.1×** | 0.3 (0.3) / 0.4 (0.4) = **0.8×** |
| mosaic2x2_0 | 249 | 152.9 (155.3) / 0.6 (0.7) = **247.4×** | 92.0 (94.8) / 4.6 (4.8) = **19.8×** |
| mosaic2x2_1 | 21 | 7.8 (8.0) / 0.4 (0.4) = **20.6×** | 5.9 (6.1) / 0.9 (0.9) = **6.9×** |
| mosaic4x4 | 595 | 391.3 (402.3) / 0.9 (1.0) = **420.0×** | 231.0 (235.2) / 10.4 (11.0) = **22.3×** |
| val_P0897 | 2989 | 3675.5 (3745.0) / 3.1 (3.3) = **1177.8×** | 2114.2 (2157.0) / 61.2 (64.6) = **34.6×** |
| val_P1478 | 2569 | 1142.6 (1186.8) / 2.3 (2.7) = **492.0×** | 1454.6 (1490.1) / 52.3 (55.2) = **27.8×** |
| val_P0706 | 1627 | 2734.3 (2781.5) / 2.2 (2.5) = **1260.7×** | 1113.8 (1146.4) / 35.5 (36.0) = **31.4×** |
| val_P1397 | 1417 | 891.6 (893.6) / 1.9 (2.0) = **457.9×** | 907.8 (925.9) / 22.4 (24.3) = **40.5×** |
| val_P0262 | 1385 | 1438.5 (1452.6) / 1.7 (1.8) = **849.2×** | 757.0 (766.6) / 26.2 (26.9) = **28.9×** |
| val_P1854 | 1374 | 851.8 (866.3) / 1.8 (1.9) = **479.9×** | 772.1 (790.7) / 23.6 (24.7) = **32.7×** |

### Level 3: end to end (`InferenceSlicer` own filter / filter NONE + adapter, ms)

| Image | Raw boxes | NMS | NMM | e2e_none |
| --- | ---: | ---: | ---: | ---: |
| P0861__1024__0___1648 | 295 | 348.2 (349.8) / 52.6 (53.5) = **6.6×** | 166.1 (167.2) / 59.5 (60.1) = **2.8×** | 52.7 (52.8) |
| P1053__1024__0___90 | 37 | 72.2 (74.3) / 55.9 (56.3) = **1.3×** | 66.9 (68.3) / 57.1 (58.9) = **1.2×** | 54.9 (55.5) |
| P1142__1024__0___824 | 9 | 58.5 (59.3) / 52.9 (53.7) = **1.1×** | 56.1 (62.1) / 53.1 (55.3) = **1.1×** | 52.3 (53.0) |
| P1161__1024__3296___1648 | 6 | 51.3 (51.9) / 49.2 (49.5) = **1.0×** | 51.4 (53.2) / 49.2 (50.1) = **1.0×** | 48.5 (48.9) |
| P1470__1024__3296___1648 | 8 | 48.9 (49.2) / 45.6 (46.5) = **1.1×** | 48.4 (48.8) / 46.0 (49.2) = **1.1×** | 45.1 (45.9) |
| P1571__1024__2976___0 | 8 | 55.3 (55.7) / 50.5 (52.0) = **1.1×** | 53.5 (55.3) / 50.7 (53.8) = **1.1×** | 49.8 (50.7) |
| P1580__1024__824___824 | 10 | 55.1 (56.7) / 50.3 (50.6) = **1.1×** | 53.1 (54.5) / 50.7 (51.4) = **1.0×** | 50.1 (50.8) |
| P1724__1024__0___824 | 1 | 42.4 (42.5) / 42.2 (42.7) = **1.0×** | 41.9 (42.2) / 42.2 (43.5) = **1.0×** | 41.9 (42.8) |
| mosaic2x2_0 | 249 | 285.0 (289.0) / 127.2 (131.4) = **2.2×** | 220.0 (222.5) / 130.5 (131.4) = **1.7×** | 125.7 (129.4) |
| mosaic2x2_1 | 21 | 122.6 (125.3) / 115.3 (119.7) = **1.1×** | 121.2 (124.6) / 116.2 (121.9) = **1.0×** | 115.5 (117.2) |
| mosaic4x4 | 595 | 855.5 (863.2) / 458.6 (465.2) = **1.9×** | 690.7 (698.9) / 468.1 (476.7) = **1.5×** | 457.1 (463.1) |
| val_P0897 | 2989 | 4067.7 (4139.2) / 378.6 (383.7) = **10.7×** | 2485.1 (2509.2) / 433.6 (440.3) = **5.7×** | 359.3 (366.2) |
| val_P1478 | 2569 | 1292.7 (1300.4) / 167.2 (171.2) = **7.7×** | 1609.4 (1628.9) / 216.8 (219.6) = **7.4×** | 163.3 (167.5) |
| val_P0706 | 1627 | 2779.6 (2867.0) / 73.6 (77.1) = **37.8×** | 1199.8 (1219.1) / 106.8 (117.4) = **11.2×** | 71.6 (75.1) |
| val_P1397 | 1417 | 1774.7 (1792.8) / 880.4 (920.8) = **2.0×** | 1810.5 (1846.8) / 897.5 (923.3) = **2.0×** | 879.2 (895.6) |
| val_P0262 | 1385 | 1611.2 (1630.6) / 178.4 (179.8) = **9.0×** | 940.2 (956.7) / 201.4 (204.6) = **4.7×** | 176.9 (181.6) |
| val_P1854 | 1374 | 2484.9 (2549.6) / 1619.4 (1642.0) = **1.5×** | 2417.8 (2475.9) / 1644.6 (1695.4) = **1.5×** | 1639.5 (1660.5) |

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
| val_P0897 | 2331×5028 | 78 | 2989 | 1779 | 1779 | 3 | all |
| val_P1478 | 1877×1986 | 25 | 2569 | 1477 | 1477 | 3 | all |
| val_P0706 | 1111×1182 | 9 | 1627 | 837 | 837 | 1 | all |
| val_P1397 | 8374×3466 | 189 | 1417 | 1028 | 1028 | 1 | all |
| val_P0262 | 2284×2438 | 36 | 1385 | 881 | 881 | 1 | NOT: with_nmm, e2e_nmm |
| val_P1854 | 13383×4287 | 363 | 1374 | 979 | 979 | 0 | all |


## Findings

- **Kernel.** The core is 2.3× faster at one box and 1,720× faster at 2,989 boxes; from 6 boxes on it is at least 27× faster. The ratio grows with the box count because supervision's cost is Python polygon clipping per overlapping pair.
- **Full postprocess.** `with_nms` is 2.1 to 1,261× faster. `with_nmm` is 0.8 to 41× faster because the corner merge, envelope and weighted score of every multi-member group run in NumPy (`fpp_merge_groups`): 60 ms of the 61 ms `with_nmm` on the densest image (2,989 boxes). That loop is one NumPy call sequence per group with members. A batched version is possible only if it stays bit-identical to supervision's per-group calls, which has not been checked; it is not planned unless it matters in practice.
- **End to end** depends on how much of the call is the filter. When supervision's filter is large against inference it dominates: 37.8× for NMS and 11.2× for NMM on `val_P0706` (1,627 boxes, 9 tiles), 10.7× and 5.7× on `val_P0897`. When tile inference dominates (`val_P1854`: 363 tiles, 1.6 s of inference, 1,374 boxes) the gain is 1.5× for both. Below about 40 raw boxes the end-to-end gain is within 1.0–1.3×, and at 1 box FastPiPo is not faster (the filter is not the cost).
- supervision's OBB filter takes seconds on dense images (3.7 s for NMS at 2,989 boxes). Step 0 (11 images, at most 595 boxes) understated this.
- **Agreement.** On every input except `val_P0262` the outputs of FastPiPo and supervision are bit-identical (boxes, corners, confidences, class ids) at levels 2 and 3, for NMS and NMM. On `val_P0262` the `with_nmm` output differs: it has one pair of confidences that tie within a class, and supervision breaks ties with an unstable sort where FastPiPo uses its deterministic rule (documented in `docs/semantics.md`). The box counts are equal. With the tie broken by a unique perturbation of the confidences (`+ rank * 1e-12`, applied to both), the two outputs are bit-identical. NMS agreed on every image. On the earlier torch 2.7.1 run `val_P0897` also differed for the same reason (its tied pairs went from 9 to 3 between the two runs, because confidences differ by about 2e-6 across torch versions).

## Limits

Single machine, one small model, one threshold and metric, 17 inputs, median of 7–11 runs; not final numbers. The machine was shared with other users' processes, which were idle on the GPU. Box counts come from `yolo26n-obb` at conf 0.1; a larger model or another threshold changes them. The dense val images are the densest of the validation split by raw box count, so they favor FastPiPo by construction; the DOTA8 rows show the sparse case. Library versions at the time of the run: supervision 0.32.3, ultralytics 8.4.222, torch 2.11.0+cu126, torchvision 0.26.0+cu126, numpy 2.5.4, numba 0.68.1; torch threads 1; 64 logical CPUs (Intel Xeon Gold 5218), Linux 5.4, Python 3.12.16. FastPiPo 0.3.0 was built from commit `9ea4c30`.

Densest val images used (raw boxes, tiles): P0897 (2,989, 78), P1478 (2,569, 25), P0706 (1,627, 9), P1397 (1,417, 189), P0262 (1,385, 36), P1854 (1,374, 363). The capture pass over all 458 validation images used the same model and settings.

## Data license

DOTA images and annotations (DOTA8 is a subset; the validation images come from Ultralytics' `DOTAv1.zip`) are for academic use only (https://captain-whu.github.io/DOTA/dataset.html). They are used here for benchmarking by a non-commercial project and are not redistributed; no image, label or weight is in this repository. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object Detection in Aerial Images", CVPR 2018.

## Reproduce

Download `yolo26n-obb.pt` and `dota8.zip` from the Ultralytics assets releases and `DOTAv1.zip` from the same place, unzip them under `~/datasets`, then:

```bash
python benchmarks/python/bench_obb.py --repeats 11 --e2e-repeats 7 --out benchmarks/results/v0.3/obb.json
python benchmarks/python/summarize_v0_3.py benchmarks/results/v0.3/obb.json
```

Install torch for your driver (on this machine `pip install torch==2.11.0+cu126 torchvision==0.26.0+cu126 --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple`); `requirements-bench.txt` pins 2.13.0, which needs a newer driver.

The first run captures raw boxes for every validation image into `~/datasets/work_v0.3` (a few minutes on this GPU) and reuses them afterwards.
