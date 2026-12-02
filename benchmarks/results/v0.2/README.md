# v0.2 tile cutting timings (record only)

There is no speed claim and no gate for v0.2. Day 2 measured the `slice` stage at 0.11 ms and 0.14 ms of 58 ms and 185 ms per image, so tile cutting is not where tiled inference spends its time. These numbers record the cost of the new functions. Correctness against SAHI 0.14.1 and supervision 0.32.3 is the v0.2 criterion (`tests/python/golden/test_tiling_golden.py`).

Single machine, synthetic uint8 HWC 3-channel images, tile 512, SAHI overlap ratio 0.2, supervision overlap 102 px (the same pixel overlap). Each row is tile layout plus cropping views, 200 timed runs after 10 warm-ups, variants interleaved, single-threaded Python. Not a final number.

| Image (H×W) | Variant | Tiles | Median (ms) | p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| 1080×1920 | `fastpipo_sahi` | 15 | 0.126 | 0.151 |
| 1080×1920 | `sahi_slice_image` | 15 | 0.144 | 0.167 |
| 1080×1920 | `fastpipo_supervision` | 15 | 0.119 | 0.141 |
| 1080×1920 | `supervision_generate_offset_crop` | 15 | 0.489 | 0.530 |
| 2160×3840 | `fastpipo_sahi` | 60 | 0.174 | 0.194 |
| 2160×3840 | `sahi_slice_image` | 60 | 0.254 | 0.288 |
| 2160×3840 | `fastpipo_supervision` | 60 | 0.171 | 0.191 |
| 2160×3840 | `supervision_generate_offset_crop` | 60 | 1.219 | 1.300 |
| 4320×7680 | `fastpipo_sahi` | 209 | 0.327 | 0.353 |
| 4320×7680 | `sahi_slice_image` | 209 | 0.607 | 0.661 |
| 4320×7680 | `fastpipo_supervision` | 209 | 0.353 | 0.381 |
| 4320×7680 | `supervision_generate_offset_crop` | 209 | 3.662 | 3.886 |

Variants: `fastpipo_*` is `fpp.crop_tiles(image, fpp.tile_grid(...))` for the given semantics; `sahi_slice_image` is `sahi.slicing.slice_image(array, ...).images`; `supervision_generate_offset_crop` is `InferenceSlicer._generate_offset` plus `crop_image` per tile.

Machine: Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz (64 logical CPUs), Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12.16. Libraries: sahi 0.14.1, numpy 2.5.4, supervision 0.32.3, fastpipo 0.2.0. Load average at start: 0.60.

Reproduce: `python benchmarks/python/bench_tiling.py --out benchmarks/results/v0.2/tiling.json` (needs `sahi` and `supervision`).
