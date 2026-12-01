# Multi-level grid: before and after

Greedy NMM kernel (`fpp._api._greedy_nmm_impl`, threshold 0.5, class-aware, `pair_search="auto"`),
median of 30 runs with `gc.collect()` before and `gc.disable()` during each call, single thread,
Xeon Gold 5218 (shared machine, GCC 9.4). Reproduce with `benchmarks/python/bench_grid.py`.
"before" is the day 2 grid (one level plus overflow list, the pre-release spike code), measured on 30 Nov;
"after" is the released multi-level grid with area pruning (v0.1.0 code), measured on 1 Dec. The machine is shared, so ratios between about 0.93 and 1.07 are noise. Raw rows:
`grid_before.json`, `grid_after.json`.

| case | metric | before (ms) | after (ms) | before / after |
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

Requirement 4.4 (single-machine targets):

- Not slower than the day 1 grid by more than 10% on `uniform`, `seam`, `clustered` and `real` at
  20,000 boxes (real: the 2×2 and 4×4 mosaics, 3,161 and 8,457 boxes): met. The largest slowdown is
  8% (`clustered_20000` and the 2×2 mosaic with IoU, 0.92).
- At least 3× faster on `mixed_scale` with IoU at 20,000 boxes: **missed by 2% in this run**
  (54.6 ms to 18.5 ms, 2.94×; the first run measured 18.1 ms, 3.02×). Without the area pruning
  described below it was 22.0 ms (2.5×). With IoS the gain is 1.31× (11.1 ms to 8.5 ms), because IoS
  can match boxes of very different size.

Design deviations found while tuning (the first version, doubling levels with a size rule, was
about 30% slower than day 2 on uniform sets):

- Level cell size grows by 4× per level instead of 2×, which gives fewer non-empty levels per query.
- A box goes to the finest level where it covers at most 36 cells, instead of the finest level
  whose cell size is at least its extent.
- For IoU, pairs whose area ratio is below 0.999 × threshold are skipped (IoU is at most
  min(area) / max(area)), and whole levels whose area range cannot hold a match are not scanned.
  Results are unchanged; the full test suite passes.
