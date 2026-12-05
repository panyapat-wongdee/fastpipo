# v0.7 preprocessing benchmarks

Record only: v0.7 has no speed gate and makes no speed claim. The goal of `fpp.Preprocessor` is one complete, easy
way to prepare input for every model family; speed is a by-product. This page reports what was measured.

- Script: `benchmarks/python/bench_preprocess.py --repeat 60` (tables: `benchmarks/python/summarize_v0_7.py`), data in `preprocess.json`
  (commit `e3f8f69`, lookup-table kernel) and `preprocess_scalar_kernel.json` (commit `777ebe8`, the first scalar kernel).
- Measured on 5 Dec 2026. Machine: Intel Xeon Gold 5218 @ 2.30 GHz (64 logical CPUs, shared host), Linux 5.4, Python 3.12.16,
  NumPy 2.5.4, OpenCV 5.1.0, torch 2.11.0, torchvision 0.26.0. Threads: 1 for cv2 and torch (`--threads 1`); the FastPiPo kernel
  is single-threaded and releases the GIL.
- Input: uint8 BGR, output float32 NCHW RGB. Batches repeat one image; 60 timed calls after 5 warm-ups, variants interleaved.
  Median (p95) in ms. The JSON of the later run also says 0.6.0 for the version string only, which was bumped after the first run.

## Two levels

- **Kernel.** `_core.pack_u8_f32` (pad, BGR→RGB, `(x / divisor - mean) / std` in float32, NCHW, one pass) against the usual
  NumPy chain (`np.full`, slice, reverse the channels, `astype`, divide, subtract, divide, transpose, `ascontiguousarray`)
  on the same, already resized image. `cv2.resize` is not included.
- **Full.** `Preprocessor.__call__` (cv2.resize plus the kernel, allocating the output) against `cv2.resize` plus the same
  NumPy chain. The last column is `cv2.resize` alone, the floor both share.

| input | batch | case | kernel: NumPy chain / FastPiPo | full: NumPy chain / FastPiPo | cv2.resize alone |
| --- | ---: | --- | --- | --- | ---: |
| 1080×1920 | 1 | Letterbox(640), `unit` | 15.6 (16.4) / 1.22 (1.57) = **12.84×** | 15.0 (16.4) / 3.96 (4.15) = **3.79×** | 1.09 (1.14) |
| 1080×1920 | 1 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 37.2 (39.0) / 2.58 (2.83) = **14.41×** | 39.2 (42.5) / 9.43 (9.95) = **4.16×** | 3.61 (3.78) |
| 1080×1920 | 1 | ResizeCrop(256, 224), `imagenet` | 1.69 (1.90) / 0.19 (0.26) = **8.85×** | 2.18 (2.43) / 0.75 (1.01) = **2.91×** | 0.50 (0.65) |
| 1080×1920 | 8 | Letterbox(640), `unit` | 114.6 (120.2) / 9.63 (10.55) = **11.89×** | 120.8 (123.4) / 24.7 (25.9) = **4.89×** | 5.60 (5.96) |
| 1080×1920 | 8 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 299.9 (305.3) / 20.3 (20.8) = **14.80×** | 320.6 (330.9) / 65.2 (66.9) = **4.92×** | 19.7 (21.1) |
| 1080×1920 | 8 | ResizeCrop(256, 224), `imagenet` | 13.3 (14.1) / 1.21 (1.34) = **10.92×** | 16.3 (17.1) / 4.35 (4.62) = **3.75×** | 3.02 (3.12) |
| 2160×3840 | 1 | Letterbox(640), `unit` | 12.8 (13.4) / 1.19 (1.34) = **10.77×** | 13.8 (14.3) / 2.28 (2.40) = **6.06×** | 1.02 (1.07) |
| 2160×3840 | 1 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 37.7 (39.8) / 2.58 (2.73) = **14.58×** | 40.3 (42.0) / 6.99 (7.19) = **5.76×** | 3.09 (3.28) |
| 2160×3840 | 1 | ResizeCrop(256, 224), `imagenet` | 1.65 (1.76) / 0.19 (0.21) = **8.85×** | 2.34 (2.46) / 0.95 (1.03) = **2.46×** | 0.70 (0.74) |
| 2160×3840 | 8 | Letterbox(640), `unit` | 110.6 (114.8) / 9.64 (10.27) = **11.47×** | 118.2 (120.3) / 25.2 (26.2) = **4.69×** | 6.18 (6.32) |
| 2160×3840 | 8 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 296.5 (311.5) / 20.3 (23.9) = **14.59×** | 321.8 (340.5) / 67.9 (72.0) = **4.74×** | 24.2 (31.6) |
| 2160×3840 | 8 | ResizeCrop(256, 224), `imagenet` | 13.2 (14.0) / 1.23 (2.10) = **10.69×** | 16.9 (17.9) / 5.09 (5.34) = **3.33×** | 3.72 (4.06) |

The output is bit-identical to the NumPy chain (the test suite checks `array_equal`, with all 256 input values per channel).
The kernel is 9× to 15× faster. The full call is 2.5× to 6× faster; what remains is `cv2.resize`, the Python-side validation and
geometry, and allocating the output. `full_fastpipo_out` (a preallocated `out=` buffer) removes the allocation and page faults of the
output: at batch 8 it saves 9 ms for `Letterbox(640)` and 23 to 26 ms for `ResizeShorter(800, max_size=1333)`, at batch 1
0 to 4 ms, and nothing for the 224×224 output (per-variant numbers in `preprocess.json`).

## How the kernel got faster

The first kernel (`777ebe8`) computed `(x / divisor - mean) / std` for every value, two float divisions each, and wrote the pad
value over the whole output before the image. For uint8 input the kernel now builds a 256-entry table per output channel with the
same float32 expression and looks each pixel up, writes pad cells only outside the image, and walks one source row at a time
(all output channels read it while it is in cache). Table entries use the same code path, so every output type (float32, float16,
uint8, int8, quantized) keeps the same bits. uint16 and float32 input still use the per-value formula.

| input | batch | case | kernel before → after | full before → after |
| --- | ---: | --- | --- | --- |
| 1080×1920 | 1 | Letterbox(640) | 6.19 → 1.22 ms | 8.85 → 3.96 ms |
| 1080×1920 | 1 | ResizeShorter(800, max_size=1333) | 25.4 → 2.58 ms | 32.3 → 9.43 ms |
| 1080×1920 | 1 | ResizeCrop(256, 224) | 1.34 → 0.19 ms | 1.90 → 0.75 ms |
| 1080×1920 | 8 | Letterbox(640) | 49.3 → 9.63 ms | 65.0 → 24.7 ms |
| 1080×1920 | 8 | ResizeShorter(800, max_size=1333) | 205.8 → 20.3 ms | 254.3 → 65.2 ms |
| 1080×1920 | 8 | ResizeCrop(256, 224) | 10.4 → 1.21 ms | 13.8 → 4.35 ms |
| 2160×3840 | 1 | Letterbox(640) | 6.22 → 1.19 ms | 7.29 → 2.28 ms |
| 2160×3840 | 1 | ResizeShorter(800, max_size=1333) | 25.6 → 2.58 ms | 32.2 → 6.99 ms |
| 2160×3840 | 1 | ResizeCrop(256, 224) | 1.31 → 0.19 ms | 2.08 → 0.95 ms |
| 2160×3840 | 8 | Letterbox(640) | 49.0 → 9.64 ms | 64.7 → 25.2 ms |
| 2160×3840 | 8 | ResizeShorter(800, max_size=1333) | 204.3 → 20.3 ms | 252.2 → 67.9 ms |
| 2160×3840 | 8 | ResizeCrop(256, 224) | 10.4 → 1.23 ms | 14.1 → 5.09 ms |

## Other pipelines

| input | batch | `Resize(640, 640)` + `unit`: cv2.dnn.blobFromImages / FastPiPo | ResizeCrop(256, 224): torchvision PIL pipeline / FastPiPo |
| --- | ---: | --- | --- |
| 1080×1920 | 1 | 5.12 (7.22) / 4.17 (4.41) = **1.23×** | 11.0 (12.4) / 0.75 (1.01) = **14.66×** |
| 1080×1920 | 8 | 50.1 (51.3) / 26.5 (27.6) = **1.89×** | 85.1 (89.3) / 4.35 (4.62) = **19.58×** |
| 2160×3840 | 1 | 3.70 (3.87) / 2.86 (2.97) = **1.29×** | 33.1 (36.2) / 0.95 (1.03) = **34.73×** |
| 2160×3840 | 8 | 52.5 (53.4) / 28.8 (29.7) = **1.82×** | 265.4 (314.8) / 5.09 (5.34) = **52.12×** |


- `cv2.dnn.blobFromImages` does less (no std, no per-channel pad, no quantize, no metadata, no order check) and multiplies by
  `1 / 255`, where FastPiPo divides, which keeps its output bit-identical to torchvision and Ultralytics. With the lookup table
  FastPiPo is 1.2× to 1.9× faster than it on this plain resize.
- The torchvision column is a different pipeline: PIL antialiased bilinear resize, `ToTensor`, `Normalize`. Its pixels differ
  from the cv2 resize FastPiPo uses, so the ratio compares two ways to prepare an input, not two implementations of the
  same operation.
- Not measured: ARM, uint16 and float32 input (still the per-value path), other batch contents, multi-threaded cv2, GPU
  preprocessing (DALI, torchvision on CUDA), PIL input.
