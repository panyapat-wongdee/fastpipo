# v0.16 Ultralytics tiling benchmarks

The adapter rows below were measured with `fastpipo.ultralytics`, which no longer exists in the package: the script now imports the same code from `tests/python/golden/ultralytics_shim.py`. Record only: v0.16 has no speed gate (equality with Ultralytics 8.4.222 is the gate, see `tests/python/golden/`). Single-machine numbers, not final.

- Script: `benchmarks/python/bench_ultralytics_tiles.py` (`--part kernel`, `merge`, `e2e`); tables from `benchmarks/python/summarize_v0_16.py`. Data: `ultralytics_tiles.json`.
- Code measured: commit `3fde72b` (`git_dirty: false`, package version 0.15.0 at that commit; the 0.16.0 bump changes no code). Measured on 9 Dec 2026.
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (64 logical CPUs, shared host), Quadro RTX 8000 for the model, Linux 5.4, Python 3.12, NumPy 2.5.4, torch 2.11.0+cu126, torchvision 0.26.0, ultralytics 8.4.222. FastPiPo is single-threaded. The reference runs on the CPU with torch's thread count set to 1 and to 32 (the default); on this shared host the 32-thread runs are slower than the single-thread ones (thread oversubscription), so the single-thread rows are the conservative comparison.
- Protocol: median (p95) in ms, 7 repeats after 1 warm-up, variants interleaved (garbage collection outside the timed region). Every merge row first checks that FastPiPo keeps the same rows as `ops.merge_tiles` on the same payloads.
- Data: `benchmarks/datasets/synthetic.py` `uniform` and `clustered` at 3840 x 2160, cut by the Ultralytics layout (tile 640, overlap 0.2, 32 windows) the way a detector reports objects (a window reports an object when at least 25 % of it is visible), so seam objects appear whole in one window and cut in its neighbours. N is the number of rows after cutting. `max_det` 300, threshold 0.7, class-aware.
- Level 1 compares the C++ fragment kernel with the reference's N x T broadcast expression written in NumPy. Level 2 times the array call `fpp.merge_tiles(semantics="ultralytics")` and the test shim's `merge_tiles_payloads` (the former adapter: torch tensors in and out, both include the torch/NumPy conversion) against `ops.merge_tiles` on the same payloads. Level 3 is `model.predict(image, tile=640, conf=0.1)` with the shim's `register()` against without, on GPU 0, with the VisDrone-fine-tuned `yolo26n` (weights not committed), on three VisDrone validation images.
- **What the numbers say.** On synthetic scenes where 12 to 14 % of the rows are cut by a window edge (the reference's N x T broadcast runs on every one of them) the merge is 30 to 65 times faster than the reference on one reference thread (1.6 ms against 94 ms at 1,600 rows, 175 ms against 5.3 s at 33,000 rows). **Real detections do not look like that, and the end-to-end gain is not measurable** (see "mosaic" below and "e2e": 0.99x to 1.02x). Do not extrapolate the level-2 ratios to a whole predict call.
- The adapter (now the shim) costs 0.3 to 0.6 ms more than the array call at 1,600 to 3,500 rows (the tensor conversions) and nothing measurable above 8,000 rows.

## mosaic (large images, real detections)

`--part mosaic`: the densest 1920 x 1080 VisDrone validation images (by annotation count) tiled into a 2 x 2 (3840 x 2160, 32 windows, 1,258 raw boxes) and a 3 x 3 mosaic (5760 x 3240, 72 windows, 2,788 raw boxes), `predict(tile=640, conf=0.1)` with the VisDrone-fine-tuned `yolo26n` (`max_det` 300 caps the result). Median (p95) ms, 9 repeats on GPU (5 on CPU), merge time measured inside the call.
Files: `ultralytics_tiles_mosaic.json` (GPU 0, commit `595918b`) and `ultralytics_tiles_mosaic_cpu.json` (CPU), both `git_dirty: false`.

| case | device | predict with `register()` | predict without | ratio | merge call, adapter | merge call, Ultralytics |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 x 2, 1,258 raw boxes | GPU | 365.8 (381.3) | 360.6 (365.0) | 0.99x | 5.1 ms | 2.0 ms |
| 3 x 3, 2,788 raw boxes | GPU | 868.2 (915.2) | 856.8 (867.7) | 0.99x | 10.8 ms | 2.8 ms |
| 2 x 2, 1,258 raw boxes | CPU | 3453.5 (3484.3) | 3516.0 (3543.0) | 1.02x | 3.1 ms | 4.7 ms |

The merge is 0.1 to 1.3 % of the call. On the GPU Ultralytics' merge is already fast (its broadcasts run there) and the adapter is slower (conversions to NumPy and back, torchvision's kernel on the device); on the CPU they are on par. With real detections few boxes are cut by a window edge, so the N x T broadcast that costs the reference 94 ms on the synthetic scenes does not appear. **Conclusion: swapping the merge inside `predict` does not pay, so the adapter was removed from the package (decision log, 9 Dec 2026) and lives on as a test shim**; the level-2 speed claims hold for fragment-rich input only. A run at `conf` 0.001 (up to 6,700 and 15,634 raw rows, GPU; 6,700 rows, CPU; not stored) gave the same picture: Ultralytics' merge 4 to 11 ms on the GPU against 10 to 26 ms for the adapter, 39 ms on the CPU against 25 ms, 0.97x to 1.00x end to end.

## kernel

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| tile_fragments: tile_fragments vs numpy_broadcast | uniform N=1625 T=32 | 0.08 (0.12) | 0.79 (0.84) | 10.32x |
| tile_fragments: tile_fragments vs numpy_broadcast | uniform N=8237 T=32 | 0.20 (0.20) | 3.15 (3.17) | 16.00x |
| tile_fragments: tile_fragments vs numpy_broadcast | uniform N=32950 T=32 | 0.55 (0.65) | 12.33 (12.55) | 22.37x |
| tile_fragments: tile_fragments vs numpy_broadcast | clustered N=1832 T=32 | 0.08 (0.08) | 0.76 (0.84) | 9.90x |
| tile_fragments: tile_fragments vs numpy_broadcast | clustered N=9138 T=32 | 0.19 (0.20) | 3.09 (3.19) | 16.45x |
| tile_fragments: tile_fragments vs numpy_broadcast | clustered N=35986 T=32 | 0.61 (0.64) | 11.18 (11.35) | 18.23x |

## merge

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=1625 T=32, torch threads 1 | 1.64 (1.68) | 93.70 (94.89) | 57.22x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=1625 T=32, torch threads 1 | 2.06 (2.14) | 93.70 (94.89) | 45.55x |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=1625 T=32, torch threads 32 | 1.60 (1.72) | 103.55 (145.54) | 64.58x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=1625 T=32, torch threads 32 | 2.04 (2.09) | 103.55 (145.54) | 50.87x |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=3356 T=32, torch threads 1 | 3.84 (3.99) | 192.67 (194.27) | 50.13x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=3356 T=32, torch threads 1 | 4.23 (4.63) | 192.67 (194.27) | 45.50x |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=3356 T=32, torch threads 32 | 3.96 (4.00) | 196.93 (201.21) | 49.79x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=3356 T=32, torch threads 32 | 4.41 (4.64) | 196.93 (201.21) | 44.63x |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=8237 T=32, torch threads 1 | 14.71 (15.13) | 565.78 (569.65) | 38.46x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=8237 T=32, torch threads 1 | 15.12 (15.59) | 565.78 (569.65) | 37.41x |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=8237 T=32, torch threads 32 | 14.73 (15.02) | 4351.03 (4402.97) | 295.33x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=8237 T=32, torch threads 32 | 14.78 (15.72) | 4351.03 (4402.97) | 294.42x |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=32950 T=32, torch threads 1 | 175.22 (179.69) | 5309.71 (5317.53) | 30.30x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=32950 T=32, torch threads 1 | 175.48 (193.11) | 5309.71 (5317.53) | 30.26x |
| merge_tiles: arrays vs ops.merge_tiles | uniform N=32950 T=32, torch threads 32 | 173.70 (177.51) | 42688.87 (44551.47) | 245.76x |
| merge_tiles: payloads vs ops.merge_tiles | uniform N=32950 T=32, torch threads 32 | 177.95 (179.70) | 42688.87 (44551.47) | 239.89x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=1832 T=32, torch threads 1 | 1.72 (1.79) | 98.43 (109.34) | 57.15x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=1832 T=32, torch threads 1 | 2.32 (3.28) | 98.43 (109.34) | 42.49x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=1832 T=32, torch threads 32 | 1.78 (1.83) | 109.56 (134.01) | 61.58x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=1832 T=32, torch threads 32 | 2.26 (2.37) | 109.56 (134.01) | 48.47x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=3536 T=32, torch threads 1 | 3.82 (3.92) | 191.22 (205.54) | 50.11x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=3536 T=32, torch threads 1 | 4.17 (4.38) | 191.22 (205.54) | 45.83x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=3536 T=32, torch threads 32 | 3.77 (4.02) | 257.50 (264.07) | 68.32x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=3536 T=32, torch threads 32 | 4.31 (4.68) | 257.50 (264.07) | 59.73x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=9138 T=32, torch threads 1 | 15.74 (17.02) | 601.50 (613.30) | 38.22x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=9138 T=32, torch threads 1 | 15.99 (16.20) | 601.50 (613.30) | 37.62x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=9138 T=32, torch threads 32 | 15.98 (17.53) | 4360.15 (4958.62) | 272.86x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=9138 T=32, torch threads 32 | 16.57 (25.48) | 4360.15 (4958.62) | 263.21x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=35986 T=32, torch threads 1 | 190.96 (195.43) | 5776.94 (5977.36) | 30.25x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=35986 T=32, torch threads 1 | 188.38 (194.17) | 5776.94 (5977.36) | 30.67x |
| merge_tiles: arrays vs ops.merge_tiles | clustered N=35986 T=32, torch threads 32 | 185.96 (194.01) | 44543.28 (45589.06) | 239.54x |
| merge_tiles: payloads vs ops.merge_tiles | clustered N=35986 T=32, torch threads 32 | 195.92 (198.13) | 44543.28 (45589.06) | 227.36x |

## e2e

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| predict(tile=640): fastpipo_registered vs ultralytics | 0000001_02999_d_0000005 1920x1080 boxes=173 device=cuda:0 | 96.92 (97.97) | 98.03 (101.15) | 1.01x |
| predict(tile=640): fastpipo_registered vs ultralytics | 0000196_04512_d_0000144 1920x1080 boxes=108 device=cuda:0 | 96.42 (97.37) | 97.93 (101.33) | 1.02x |
| predict(tile=640): fastpipo_registered vs ultralytics | 0000295_02000_d_0000031 1360x765 boxes=300 device=cuda:0 | 74.93 (85.79) | 74.67 (76.30) | 1.00x |
