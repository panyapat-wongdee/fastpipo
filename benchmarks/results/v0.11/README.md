# v0.11: AVX2 loops under MSVC

Single run of `benchmarks/python/bench_simd.py` at the end of the Windows job of `ci.yml`
(`test (windows, py3.12, numpy 2.x)`, 7 Dec 2026). It shows that the MSVC dispatch picks the AVX2 loops and
what they gain. It is **one GitHub-hosted runner, one run: not a result to quote as final**.

| Item | Value |
| --- | --- |
| Machine | GitHub `windows-2025` runner, `Intel64 Family 6 Model 207 Stepping 2, GenuineIntel` (AMD64) |
| Software | FastPiPo 0.11.0 built with MSVC 19.52 (no `/arch` flag), Python 3.12.10, NumPy 2.5.5 |
| `_simd_info()` | `{'pack_avx2': True, 'masks_avx2': True}` |
| Method | median of 30 runs after 3 warm-ups; SIMD switch on and off (`_masks_set_simd`, `_pack_set_simd`); both loops give the same bits (tests) |

| Case | SIMD (ms) | Baseline (ms) | Baseline / SIMD |
| --- | --- | --- | --- |
| Mask bilinear resize, 160x160 to 640x640, one map | 1.055 | 3.861 | 3.66x |
| `pack` float32 to float16, 1080x1920x3 to NCHW | 14.044 | 28.122 | 2.00x |
| `pack` float32 to int8 quantized, same input | 14.675 | 23.634 | 1.61x |

For comparison, a local Linux x86-64 run (GCC, Xeon Gold 5218, not a CI runner) gave 3.0-3.2x for the resize and
3.2-3.3x for both pack cases. The pack gain on the shared runner is smaller, which fits its noisier timing and the
memory-bound part of the loop; one run cannot separate the two.

## Platform test results (same push)

| Job | Result |
| --- | --- |
| Windows, Python 3.12, NumPy 2.x | 5371 passed, 53 skipped; C++ tests 114/114 |
| Windows, Python 3.10, NumPy 1.26 | 5371 passed, 53 skipped; C++ tests 114/114 |
| macOS arm64, Python 3.12, NumPy 2.x | 5371 passed, 53 skipped; C++ tests 113/113 |

The goldens against SAHI 0.14.1, supervision 0.32.3 and ensemble-boxes 1.0.11 are part of these runs.
