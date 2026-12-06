# v0.7 preprocessing benchmarks

Record only: v0.7 has no speed gate and makes no speed claim. The goal of `fpp.Preprocessor` is one complete, easy
way to prepare input for every model family; speed is a by-product. This page reports what was measured.

- Script: `benchmarks/python/bench_preprocess.py --repeat 60` (tables: `benchmarks/python/summarize_v0_7.py`). Data:
  `preprocess.json` (the current kernel), `preprocess_lookup_table_kernel.json` (`e3f8f69`) and
  `preprocess_scalar_kernel.json` (`777ebe8`).
- Measured on 5 and 6 Dec 2026. Machine: Intel Xeon Gold 5218 @ 2.30 GHz (AVX2 and AVX-512; 64 logical CPUs, shared host),
  Linux 5.4, Python 3.12.16, NumPy 2.5.4, OpenCV 5.1.0, torch 2.11.0, torchvision 0.26.0. Threads: 1 for cv2 and torch
  (`--threads 1`). The FastPiPo kernel is single-threaded and releases the GIL; `workers=N` runs the images of a batch on
  N Python threads.
- Input: uint8 BGR, output float32 NCHW RGB unless a table says otherwise. Batches repeat one image; 60 timed calls after
  5 warm-ups, variants interleaved. Median (p95) in ms. The `fastpipo` version string in the JSON files is 0.6.0 (bumped later),
  and `preprocess.json` records the commit it started from (`b48a575`) with the kernel changes still uncommitted.
  The code that was measured is committed in `430c8d6` (the vectorized kernel with run-time AVX2 dispatch); the numbers were
  published with a working tree that was not yet committed, which the project rule "published numbers come from published
  code" does not allow. They were not re-measured; this note names the commit that holds the measured code.

## Two levels

- **Kernel.** `_core.pack_u8_f32` (pad, BGR→RGB, `(x / divisor - mean) / std` in float32, NCHW, one pass) against the usual
  NumPy chain (`np.full`, slice, reverse the channels, `astype`, divide, subtract, divide, transpose, `ascontiguousarray`)
  on the same, already resized image. `cv2.resize` is not included.
- **Full.** `Preprocessor.__call__` (cv2.resize plus the kernel, allocating the output) against `cv2.resize` plus the same
  NumPy chain. The last column is `cv2.resize` alone, the floor both share.

| input | batch | case | kernel: NumPy chain / FastPiPo | full: NumPy chain / FastPiPo | cv2.resize alone |
| --- | ---: | --- | --- | --- | ---: |
| 1080×1920 | 1 | Letterbox(640), `unit` | 15.8 (16.3) / 0.71 (1.19) = **22.15×** | 15.9 (16.8) / 3.40 (3.61) = **4.68×** | 1.13 (1.26) |
| 1080×1920 | 1 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 38.5 (40.4) / 2.08 (2.29) = **18.57×** | 39.3 (42.1) / 7.87 (8.10) = **4.99×** | 2.55 (2.65) |
| 1080×1920 | 1 | ResizeCrop(256, 224), `imagenet` | 1.74 (1.82) / 0.17 (0.19) = **10.34×** | 2.24 (2.35) / 0.76 (0.80) = **2.96×** | 0.53 (0.59) |
| 1080×1920 | 8 | Letterbox(640), `unit` | 118.7 (123.0) / 5.25 (5.66) = **22.60×** | 125.9 (130.4) / 20.1 (20.8) = **6.26×** | 5.79 (6.12) |
| 1080×1920 | 8 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 310.4 (317.7) / 16.2 (17.6) = **19.17×** | 331.4 (336.5) / 61.3 (62.3) = **5.40×** | 20.5 (21.4) |
| 1080×1920 | 8 | ResizeCrop(256, 224), `imagenet` | 13.6 (14.0) / 1.03 (1.10) = **13.24×** | 16.8 (17.5) / 4.25 (4.44) = **3.95×** | 3.12 (3.35) |
| 2160×3840 | 1 | Letterbox(640), `unit` | 13.3 (13.9) / 0.70 (0.75) = **19.04×** | 14.3 (15.2) / 1.81 (1.91) = **7.90×** | 1.05 (1.16) |
| 2160×3840 | 1 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 38.4 (39.7) / 2.05 (2.16) = **18.69×** | 39.8 (42.3) / 8.46 (8.77) = **4.70×** | 3.23 (3.46) |
| 2160×3840 | 1 | ResizeCrop(256, 224), `imagenet` | 1.75 (1.81) / 0.16 (0.18) = **10.64×** | 2.45 (2.59) / 0.93 (0.99) = **2.62×** | 0.71 (0.76) |
| 2160×3840 | 8 | Letterbox(640), `unit` | 112.7 (116.3) / 5.14 (5.53) = **21.92×** | 120.6 (122.4) / 20.4 (20.8) = **5.91×** | 6.30 (6.64) |
| 2160×3840 | 8 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 308.3 (315.3) / 16.2 (16.8) = **19.01×** | 332.7 (339.8) / 64.4 (65.9) = **5.16×** | 32.1 (33.2) |
| 2160×3840 | 8 | ResizeCrop(256, 224), `imagenet` | 13.7 (14.1) / 1.02 (1.15) = **13.38×** | 17.5 (19.3) / 4.88 (5.07) = **3.59×** | 3.79 (3.94) |

The output is bit-identical to the NumPy chain (the test suite checks `array_equal`). The kernel is 10× to 23× faster than the
chain and the full call 2.6× to 7.9× faster. What remains in the full call is `cv2.resize`, allocating and page-faulting the
output (`full_fastpipo_out`, a preallocated `out=` buffer, saves 1.8 ms for `Letterbox(640)` at batch 1, 9 ms at batch 8 and 23 to
25 ms for `ResizeShorter(800, max_size=1333)` at batch 8; per-variant numbers in `preprocess.json`), and a little Python.

### Other input and output types (kernel level, `Letterbox(640)`, batch 1)

| input | uint16 in, float32 out | float32 in, float32 out | uint8 in, float16 out | uint8 in, int8 quantized out |
| --- | --- | --- | --- | --- |
| 1080×1920 | 16.1 (16.8) / 0.78 (1.16) = **20.77×** | 16.6 (17.7) / 0.77 (1.21) = **21.58×** | 19.7 (20.6) / 0.55 (1.08) = **35.79×** | 18.3 (19.1) / 0.50 (0.72) = **36.90×** |
| 2160×3840 | 12.8 (13.5) / 0.76 (0.87) = **16.76×** | 13.0 (13.5) / 0.76 (0.80) = **17.07×** | 17.3 (17.8) / 0.55 (0.59) = **31.68×** | 14.5 (15.2) / 0.48 (0.57) = **30.20×** |

### Batch of 8: `workers=1` and `workers=4` (full call)

| input | case | workers=1 | workers=4 | speedup |
| --- | --- | ---: | ---: | ---: |
| 1080×1920 | Letterbox(640), `unit` | 20.1 (20.8) | 19.7 (21.9) | **1.02×** |
| 1080×1920 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 61.3 (62.3) | 33.7 (35.5) | **1.82×** |
| 1080×1920 | ResizeCrop(256, 224), `imagenet` | 4.25 (4.44) | 4.54 (5.08) | **0.93×** |
| 2160×3840 | Letterbox(640), `unit` | 20.4 (20.8) | 14.4 (21.4) | **1.42×** |
| 2160×3840 | ResizeShorter(800, max_size=1333, stride=32), `imagenet` | 64.4 (65.9) | 35.8 (38.4) | **1.80×** |
| 2160×3840 | ResizeCrop(256, 224), `imagenet` | 4.88 (5.07) | 4.65 (5.10) | **1.05×** |

`workers=4` helps when the per-image work is large (resize and kernel of an 800×1333 output: 1.8×) and does not help when it is
small (224×224 outputs: 0.9× to 1.05×); for 640×640 outputs it was 1.0× to 1.4× (the two input sizes differ, p95 is wide). Thread
hand-off costs about as much as the work there. The default is `workers=1`.

## How the kernel got faster

| Version | Change |
| --- | --- |
| `777ebe8` | Scalar loop: two float divisions per value, the pad value written over the whole output before the image. |
| `e3f8f69` | uint8 input: a 256-entry table per output channel (built with the same float32 expression), pad written only outside the image, rows outermost. |
| this run | uint16 and float32 input run the formula over chunks of a row with constant source strides (1, 3, 4) so the loads vectorize. An AVX2 build of the loops is chosen at run time (`__builtin_cpu_supports`, not ifunc, so musl works), and F16C and `roundps` convert float16 and quantized int8 / uint8 output. The kernel moved from `module.cpp` (nanobind compiles it with `-Os`, which switches the vectorizer off) to `src/core/pack.cpp` (`-O3`). |

Every variant computes the same IEEE 754 divisions and subtractions in the same order, so the bits do not change. The tests run the
vector and the baseline loops on random bit patterns of float32 and compare both with NumPy.

| input | batch | case | kernel: scalar → table → vector loops | full: scalar → table → vector loops |
| --- | ---: | --- | --- | --- |
| 1080×1920 | 1 | Letterbox(640) | 6.19 → 1.22 → 0.71 ms | 8.85 → 3.96 → 3.40 ms |
| 1080×1920 | 1 | ResizeShorter(800, max_size=1333) | 25.4 → 2.58 → 2.08 ms | 32.3 → 9.43 → 7.87 ms |
| 1080×1920 | 1 | ResizeCrop(256, 224) | 1.34 → 0.19 → 0.17 ms | 1.90 → 0.75 → 0.76 ms |
| 1080×1920 | 8 | Letterbox(640) | 49.3 → 9.63 → 5.25 ms | 65.0 → 24.7 → 20.1 ms |
| 1080×1920 | 8 | ResizeShorter(800, max_size=1333) | 205.8 → 20.3 → 16.2 ms | 254.3 → 65.2 → 61.3 ms |
| 1080×1920 | 8 | ResizeCrop(256, 224) | 10.4 → 1.21 → 1.03 ms | 13.8 → 4.35 → 4.25 ms |
| 2160×3840 | 1 | Letterbox(640) | 6.22 → 1.19 → 0.70 ms | 7.29 → 2.28 → 1.81 ms |
| 2160×3840 | 1 | ResizeShorter(800, max_size=1333) | 25.6 → 2.58 → 2.05 ms | 32.2 → 6.99 → 8.46 ms |
| 2160×3840 | 1 | ResizeCrop(256, 224) | 1.31 → 0.19 → 0.16 ms | 2.08 → 0.95 → 0.93 ms |
| 2160×3840 | 8 | Letterbox(640) | 49.0 → 9.64 → 5.14 ms | 64.7 → 25.2 → 20.4 ms |
| 2160×3840 | 8 | ResizeShorter(800, max_size=1333) | 204.3 → 20.3 → 16.2 ms | 252.2 → 67.9 → 64.4 ms |
| 2160×3840 | 8 | ResizeCrop(256, 224) | 10.4 → 1.23 → 1.02 ms | 14.1 → 5.09 → 4.88 ms |

## Other pipelines

| input | batch | `Resize(640, 640)` + `unit`: cv2.dnn.blobFromImages / FastPiPo | ResizeCrop(256, 224): torchvision PIL pipeline / FastPiPo |
| --- | ---: | --- | --- |
| 1080×1920 | 1 | 4.76 (5.13) / 3.68 (4.31) = **1.29×** | 11.5 (13.0) / 0.76 (0.80) = **15.15×** |
| 1080×1920 | 8 | 51.6 (53.8) / 25.2 (25.9) = **2.05×** | 88.1 (92.5) / 4.25 (4.44) = **20.75×** |
| 2160×3840 | 1 | 3.78 (3.98) / 2.72 (2.92) = **1.39×** | 34.4 (36.2) / 0.93 (0.99) = **36.80×** |
| 2160×3840 | 8 | 53.1 (54.0) / 27.4 (27.9) = **1.94×** | 273.4 (284.0) / 4.88 (5.07) = **56.02×** |

- `cv2.dnn.blobFromImages` does less (no std, no per-channel pad, no quantize, no metadata, no order check) and multiplies by
  `1 / 255`, where FastPiPo divides, which keeps its output bit-identical to torchvision and Ultralytics. FastPiPo is 1.3× to 2.1×
  faster than it on this plain resize.
- The torchvision column is a different pipeline: PIL antialiased bilinear resize, `ToTensor`, `Normalize`. Its pixels differ
  from the cv2 resize FastPiPo uses, so the ratio compares two ways to prepare an input, not two implementations of the
  same operation.
- Not measured: ARM (the baseline loops run there; NEON is not hand-tuned), other batch contents, multi-threaded cv2, GPU
  preprocessing (DALI, torchvision on CUDA), PIL input. What is left to gain in the full call is mostly in `cv2.resize`.
