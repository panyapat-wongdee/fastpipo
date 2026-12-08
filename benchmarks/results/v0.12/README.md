# v0.12 pairwise IoU, nearest resizing and crop-window benchmarks

Record only: v0.12 has no speed gate (correctness against supervision, cv2 and torch is the gate). Single-machine numbers,
not final.

- Script: `benchmarks/python/bench_masks.py` (`--part iou`, `--part modes`, `--part window`); tables from
  `benchmarks/python/summarize_v0_12.py`. Data: `masks_iou.json`, `masks_modes.json`, `masks_window.json`.
- Code measured: commit `6408893` for `masks_iou.json` and `masks_modes.json` and commit `f434d66` for `masks_window.json` (the
  window margin changed in between; the JSON files say `git_dirty: false`; their `libs.fastpipo` field reads the version of the
  installed build, which was 0.11.0 for the first two). Measured on 7 Dec 2026.
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (AVX2 and AVX-512; 64 logical CPUs, shared host, load average 2 to 3), Linux 5.4,
  Python 3.12.16, NumPy 2.5.5, torch 2.11.0 (CPU), opencv-python 5.1.0, supervision 0.32.3. FastPiPo is single-threaded; torch
  and cv2 run with 1 thread (`--threads 1`); supervision's mask overlap is a NumPy matmul (BLAS, the host default).
- Protocol: median (p95) in ms, 10 repeats after 2 warm-ups, variants interleaved. The host is shared, so p95 can be far
  above the median (the 5,000-box row of supervision's `box_iou_batch` is the worst case).
- Data: random boxes in a 4,000 px square (HBB) and the clustered OBB set of `benchmarks/datasets/synthetic.py`; random
  blobs of about 6% of the shorter image side at 1080p for masks; Gaussian logit bumps (1.6% of the pixels set) for the
  crop-window rows. Synthetic data only.

## Pairwise overlap (`fpp.box_iou`, `fpp.mask_iou`)

| case | what | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| box_iou HBB float32 N=M=1000 | box_iou vs supervision_box_iou_batch | 13.45 (14.34) | 35.12 (36.99) | 2.61x |
| box_iou HBB float32 N=M=5000 | box_iou vs supervision_box_iou_batch | 348.62 (371.78) | 2839.10 (4551.68) | 8.14x |
| box_iou OBB float32 N=M=1000 | box_iou vs supervision_oriented_box_iou_batch | 8.06 (9.13) | 1092.23 (1099.11) | 135.51x |
| box_iou OBB float32 N=M=2000 | box_iou vs supervision_oriented_box_iou_batch | 37.00 (37.52) | 3034.64 (3230.61) | 82.03x |
| mask_iou 1080x1920 N=M=100 | mask_iou, crops vs supervision_mask_iou_batch_compact | 2.08 (2.19) | 8.56 (8.59) | 4.11x |
| mask_iou 1080x1920 N=M=100 | mask_iou, crops vs supervision_mask_iou_batch_dense | 2.08 (2.19) | 9403.16 (10272.98) | 4520.05x |
| mask_iou 1080x1920 N=M=100 | mask_iou, dense input vs supervision_mask_iou_batch_dense | 55.56 (68.98) | 9403.16 (10272.98) | 169.24x |
| mask_iou 1080x1920 N=M=500 | mask_iou, crops vs supervision_mask_iou_batch_compact | 24.33 (29.67) | 177.49 (197.04) | 7.29x |

- HBB: FastPiPo evaluates the same float64 formula as `box_iou_batch` in a loop over pairs, so the gain over NumPy's
  vectorized version is 2.6x to 8x. OBB: supervision clips each overlapping pair in Python (about 1 s for 1,000 boxes);
  FastPiPo runs the same clipping in C++ (82x to 136x). The values are equal bit for bit (`tests/python/golden/test_pairwise_iou_golden.py`).
- Masks: `CompactMask` is supervision's fast path (4x to 7x slower than FastPiPo on crops); its dense path builds `(N, H*W)`
  float32 matrices (9.4 s for 100 masks at 1080p) and was not run for 500 masks. With dense input FastPiPo first converts to crops
  (55 ms in total for 100 masks, against 2 ms on crops), which is why `CropMasks` input is the fast form.

## Nearest resizing (`mode="nearest"`, `"nearest_cv2"`)

| case | what | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| resize_modes 100 maps 160x160 -> 1080x1920, dense | bilinear vs torch_bilinear_gt | 430.32 (449.75) | 968.64 (970.00) | 2.25x |
| resize_modes 100 maps 160x160 -> 1080x1920, dense | nearest vs torch_nearest_gt | 423.01 (461.16) | 726.89 (748.87) | 1.72x |
| resize_modes 100 maps 160x160 -> 1080x1920, dense | nearest_cv2 vs cv2_nearest_gt | 440.37 (506.39) | 5247.11 (6269.01) | 11.92x |
| semantic_modes 19 classes 270x480 -> 1080x1920 | semantic_masks nearest vs torch_nearest_argmax | 105.06 (118.83) | 512.05 (517.99) | 4.87x |

- `"nearest"` is 1.7x faster than torch's `interpolate(mode="nearest")` followed by `> 0`, and `"nearest_cv2"` is 12x faster than
  a per-map `cv2.resize` loop followed by `> 0`. Bilinear is shown for comparison. Writing 100 masks of 2 MB each takes most of
  the time in the dense case, so nearest and bilinear cost about the same.
- `semantic_masks` with 19 classes: 4.9x faster than torch nearest + argmax (the bilinear call of v0.8 was measured in `benchmarks/results/v0.8/`).

## Crop windows (`resize_masks(output="crop")`)

`crop_window` is the new path; `dense_then_from_dense` is what `output="crop"` did before v0.12 (decode dense, then cut crops);
`dense_only` is the dense call alone.

| case | what | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| crop_window 100 maps 160x160 -> 1080x1920 bilinear, 1.57% of pixels set | crop window vs dense_then_from_dense | 16.84 (17.22) | 430.02 (437.61) | 25.53x |
| crop_window 100 maps 160x160 -> 1080x1920 bilinear, 1.57% of pixels set | crop window vs dense_only | 16.84 (17.22) | 402.75 (426.98) | 23.91x |
| crop_window 100 maps 160x160 -> 1080x1920 nearest, 1.57% of pixels set | crop window vs dense_then_from_dense | 15.79 (16.01) | 439.35 (447.41) | 27.83x |
| crop_window 100 maps 160x160 -> 1080x1920 nearest, 1.57% of pixels set | crop window vs dense_only | 15.79 (16.01) | 403.34 (411.46) | 25.55x |
| crop_window 20 maps 160x160 -> 2160x3840 bilinear, 1.57% of pixels set | crop window vs dense_then_from_dense | 8.33 (8.45) | 338.68 (340.18) | 40.65x |
| crop_window 20 maps 160x160 -> 2160x3840 bilinear, 1.57% of pixels set | crop window vs dense_only | 8.33 (8.45) | 317.85 (318.77) | 38.15x |
| crop_window 20 maps 160x160 -> 2160x3840 nearest, 1.57% of pixels set | crop window vs dense_then_from_dense | 7.67 (7.81) | 339.86 (342.71) | 44.32x |
| crop_window 20 maps 160x160 -> 2160x3840 nearest, 1.57% of pixels set | crop window vs dense_only | 7.67 (7.81) | 319.79 (320.09) | 41.71x |
| crop_window 300 maps 80x80 -> 1080x1920 bilinear, 1.56% of pixels set | crop window vs dense_then_from_dense | 34.14 (34.30) | 1263.94 (1277.42) | 37.02x |
| crop_window 300 maps 80x80 -> 1080x1920 bilinear, 1.56% of pixels set | crop window vs dense_only | 34.14 (34.30) | 1195.11 (1196.28) | 35.00x |
| crop_window 300 maps 80x80 -> 1080x1920 nearest, 1.57% of pixels set | crop window vs dense_then_from_dense | 28.68 (29.33) | 1332.16 (1333.07) | 46.45x |
| crop_window 300 maps 80x80 -> 1080x1920 nearest, 1.57% of pixels set | crop window vs dense_only | 28.68 (29.33) | 1251.50 (1253.44) | 43.63x |

- The cost now follows the area of the masks, not the image: 25x to 46x faster than the v0.8 crop path and 24x to 44x faster
  than the dense call, on masks that cover 1.6% of the pixels. Masks that cover the whole image gain nothing (the window is the
  image); this was not measured. A large value elsewhere in a map (a `-1e9` sentinel) does not widen the window (tested in `tests/python/test_crop_windows.py`).
