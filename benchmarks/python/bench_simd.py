"""Times the AVX2 loops against the baseline loops of the native module.

    python benchmarks/python/bench_simd.py

Each case runs with the SIMD switch on and off (`_core._masks_set_simd`, `_core._pack_set_simd`) and prints
the median of 30 runs after 3 warm-ups. The ratio is baseline / SIMD. Both loops give the same bits (the
tests check that), so this measures speed only. On a CPU without AVX2 both columns run the baseline loop.
The CI Windows job runs this last; its log is the source of the numbers in the CHANGELOG.
"""

import platform
import statistics
import time

import numpy as np

from fastpipo import _core

WARMUP, RUNS = 3, 30


def median_ms(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


def pack_case(kind_out, quantize):
    """Normalize a (1080, 1920, 3) float32 image into a (3, 1080, 1920) buffer, without resizing.

    float32 input, because uint8 input goes through a lookup table that has no SIMD loop.
    """
    image = np.random.default_rng(1).random((1080, 1920, 3), dtype=np.float32) * 255
    dst = np.zeros((3, 1080, 1920), dtype={"f16": np.uint16, "i8": np.int8}[kind_out])
    fn = getattr(_core, f"pack_f32_{kind_out}")
    q_scale, q_zp = (0.05, -3) if quantize else (1.0, 0)
    return lambda: fn(image, dst, 0, 0, [0, 1, 2], [255.0] * 3, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225],
                      [114.0] * 3, quantize, q_scale, q_zp, True)


def mask_case():
    src = np.random.default_rng(2).normal(size=(1, 160, 160)).astype(np.float32)
    return lambda: _core.bilinear_f32(src, 640, 640)


def compare(name, make, switch):
    fn = make()
    results = {}
    for label, on in (("simd", True), ("baseline", False)):
        previous = switch(on)
        try:
            results[label] = median_ms(fn)
        finally:
            switch(previous)
    print(f"{name:34s} simd {results['simd']:9.3f} ms   baseline {results['baseline']:9.3f} ms   "
          f"ratio {results['baseline'] / results['simd']:5.2f}x")


def main():
    import fastpipo

    print(f"fastpipo {fastpipo.__version__}, numpy {np.__version__}, python {platform.python_version()}")
    print(f"machine {platform.machine()}, processor {platform.processor() or 'unknown'}, system {platform.system()}")
    print(f"_simd_info {_core._simd_info()}")
    compare("masks bilinear 160x160 -> 640x640", mask_case, _core._masks_set_simd)
    compare("pack f32 -> f16 (1080x1920x3, NCHW)", lambda: pack_case("f16", False), _core._pack_set_simd)
    compare("pack f32 -> i8 quantized (same)", lambda: pack_case("i8", True), _core._pack_set_simd)


if __name__ == "__main__":
    main()
