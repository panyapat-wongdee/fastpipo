# v0.7 preprocessing benchmarks

Record only: v0.7 has no speed gate and makes no speed claim. The goal of `fpp.Preprocessor` is one complete, easy
way to prepare input for every model family; speed is a by-product. This page reports what was measured, including the
cases where FastPiPo is slower.

- Script: `benchmarks/python/bench_preprocess.py --repeat 60` (tables: `benchmarks/python/summarize_v0_7.py`), data in `preprocess.json`.
- Measured on 5 Dec 2026 on commit `777ebe8` (the code of 0.7.0; the version strings were bumped afterwards, so the JSON still says 0.6.0).
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (64 logical CPUs, shared host), Linux 5.4, Python 3.12.16, NumPy 2.5.4, OpenCV 5.1.0,
  torch 2.11.0, torchvision 0.26.0. Threads: 1 for cv2 and torch (`--threads 1`); the FastPiPo kernel is single-threaded.
- Input: uint8 BGR, output float32 NCHW RGB. Batches repeat one image; 60 timed calls after 5 warm-ups, variants interleaved.
  Median (p95) in ms.

## Two levels

- **Kernel.** `_core.pack_u8_f32` (pad, BGR→RGB, `(x / divisor - mean) / std` in float32, NCHW, one pass) against the usual
  NumPy chain (`np.full`, slice, reverse the channels, `astype`, divide, subtract, divide, transpose, `ascontiguousarray`)
  on the same, already resized image. `cv2.resize` is not included.
- **Full.** `Preprocessor.__call__` (cv2.resize plus the kernel, allocating the output) against `cv2.resize` plus the same
  NumPy chain. The last column is `cv2.resize` alone, the floor both share.

| input | batch | case | kernel: NumPy chain / FastPiPo | full: NumPy chain / FastPiPo | cv2.resize alone |
| --- | ---: | --- | --- | --- | ---: |
| 1080×1920 | 1 | Letterbox(640), `unit` | 15.2 (15.7) / 6.19 (6.72) = **2.45×** | 15.5 (16.5) / 8.85 (9.13) = **1.75×** | 1.08 (1.30) |
| 1080×1920 | 1 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 37.8 (39.3) / 25.4 (26.5) = **1.49×** | 39.4 (42.2) / 32.3 (33.6) = **1.22×** | 3.67 (3.81) |
| 1080×1920 | 1 | ResizeCrop(256, 224), `imagenet` | 1.67 (1.78) / 1.34 (1.40) = **1.25×** | 2.17 (2.28) / 1.90 (1.99) = **1.14×** | 0.51 (0.54) |
| 1080×1920 | 8 | Letterbox(640), `unit` | 117.2 (121.2) / 49.3 (51.4) = **2.38×** | 123.5 (125.9) / 65.0 (69.3) = **1.90×** | 5.77 (5.94) |
| 1080×1920 | 8 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 305.1 (312.7) / 205.8 (213.6) = **1.48×** | 326.4 (344.3) / 254.3 (265.9) = **1.28×** | 24.1 (24.9) |
| 1080×1920 | 8 | ResizeCrop(256, 224), `imagenet` | 13.4 (13.9) / 10.4 (11.1) = **1.28×** | 16.7 (17.1) / 13.8 (14.6) = **1.21×** | 3.12 (3.48) |
| 2160×3840 | 1 | Letterbox(640), `unit` | 13.1 (13.7) / 6.22 (6.44) = **2.11×** | 14.2 (14.7) / 7.29 (7.52) = **1.94×** | 1.04 (1.09) |
| 2160×3840 | 1 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 37.8 (39.1) / 25.6 (27.4) = **1.48×** | 39.0 (42.2) / 32.2 (33.3) = **1.21×** | 3.24 (3.38) |
| 2160×3840 | 1 | ResizeCrop(256, 224), `imagenet` | 1.70 (1.84) / 1.31 (1.38) = **1.30×** | 2.38 (2.48) / 2.08 (2.16) = **1.14×** | 0.70 (0.74) |
| 2160×3840 | 8 | Letterbox(640), `unit` | 111.6 (116.1) / 49.0 (52.8) = **2.28×** | 119.3 (123.7) / 64.7 (66.5) = **1.84×** | 6.26 (6.61) |
| 2160×3840 | 8 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 300.1 (313.2) / 204.3 (209.0) = **1.47×** | 324.0 (334.5) / 252.2 (258.8) = **1.28×** | 24.1 (26.7) |
| 2160×3840 | 8 | ResizeCrop(256, 224), `imagenet` | 13.2 (14.1) / 10.4 (11.2) = **1.27×** | 17.0 (18.4) / 14.1 (15.0) = **1.20×** | 3.71 (3.87) |

Reading the table: the saving is the NumPy chain's extra passes and temporaries, so it is largest where the output is large
and the resize is cheap (`Letterbox(640)`: 1.75× to 1.94× full) and smallest where the output is small (`ResizeCrop`: 1.14×
to 1.21× full). The 224×224 case costs about 2 ms either way. The output is bit-identical to the NumPy chain (the test
suite checks `array_equal`).

`full_fastpipo_out` (a preallocated `out=` buffer) removes the cost of allocating and page-faulting the output: at batch 8 it saves
9 to 10 ms for `Letterbox(640)` and 23 to 26 ms for `ResizeShorter(800, max_size=1333)`, at batch 1 0 to 4 ms, and nothing for the
224×224 output (per-variant numbers in `preprocess.json`).

## Where FastPiPo is not faster

| input | batch | `Resize(640, 640)` + `unit`: cv2.dnn.blobFromImages / FastPiPo | ResizeCrop(256, 224): torchvision PIL pipeline / FastPiPo |
| --- | ---: | --- | --- |
| 1080×1920 | 1 | 5.11 (7.01) / 13.6 (14.2) = **0.38×** | 11.1 (11.6) / 1.90 (1.99) = **5.83×** |
| 1080×1920 | 8 | 50.4 (51.3) / 103.0 (104.7) = **0.49×** | 86.9 (89.5) / 13.8 (14.6) = **6.30×** |
| 2160×3840 | 1 | 3.80 (3.92) / 12.4 (12.9) = **0.31×** | 33.5 (35.6) / 2.08 (2.16) = **16.07×** |
| 2160×3840 | 8 | 52.8 (54.3) / 104.1 (106.0) = **0.51×** | 268.0 (303.9) / 14.1 (15.0) = **18.94×** |


- **`cv2.dnn.blobFromImages` is faster than FastPiPo at a plain resize with a divisor** (2× to 3× here). It does less
  (no std, no per-channel pad, no quantize, no metadata, no order check) and multiplies by `1 / 255` where FastPiPo
  divides, which is what keeps the output bit-identical to torchvision and Ultralytics. FastPiPo's kernel is scalar C++
  compiled for generic x86-64 (about 10 ns per output value, dominated by two float divisions), not yet vectorized. This is
  a known follow-up, not a claim.
- The torchvision column is a different pipeline: PIL antialiased bilinear resize, `ToTensor`, `Normalize`. Its pixels differ
  from the cv2 resize FastPiPo uses, so the ratio compares two ways to prepare an input, not two implementations of the
  same operation.
- Not measured: ARM, other batch contents, multi-threaded cv2, GPU preprocessing (DALI, torchvision on CUDA), PIL input.
