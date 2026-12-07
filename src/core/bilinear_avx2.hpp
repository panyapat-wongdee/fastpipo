#pragma once

#include <cmath>
#include <cstdint>

#include "fastpipo/detail/cpu.hpp"
#include "fastpipo/masks/bilinear.hpp"

#ifdef FASTPIPO_X86_DISPATCH
namespace fastpipo::masks {

// One output row of the bilinear resize, columns [c0, c1), written with AVX2 and FMA intrinsics.
// Per column: top = fma(w0, a, w1 * b), bot = fma(w0, c, w1 * d), out = fma(h0, top, h1 * bot),
// the same operations in the same order as the baseline loop in masks.cpp, so the bits are equal.
// The products stay separate multiplies (never contracted). Call it only when cpu_features()
// reports avx2 and fma.
FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE inline void bilinear_row_avx2_intrin(const float* p0, const float* p1, float h0,
                                                       float h1, const Axis& x, std::int32_t c0,
                                                       std::int32_t c1, float* o) {
    const std::int32_t* xi0 = x.i0.data();
    const std::int32_t* xi1 = x.i1.data();
    const float* xl0 = x.l0.data();
    const float* xl1 = x.l1.data();
    const __m256 vh0 = _mm256_set1_ps(h0), vh1 = _mm256_set1_ps(h1);
    std::int32_t c = c0;
    for (; c + 8 <= c1; c += 8) {
        const __m256i ia = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xi0 + c));
        const __m256i ib = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xi1 + c));
        const __m256 w0 = _mm256_loadu_ps(xl0 + c), w1 = _mm256_loadu_ps(xl1 + c);
        const __m256 top = _mm256_fmadd_ps(w0, _mm256_i32gather_ps(p0, ia, 4),
                                           _mm256_mul_ps(w1, _mm256_i32gather_ps(p0, ib, 4)));
        const __m256 bot = _mm256_fmadd_ps(w0, _mm256_i32gather_ps(p1, ia, 4),
                                           _mm256_mul_ps(w1, _mm256_i32gather_ps(p1, ib, 4)));
        _mm256_storeu_ps(o + (c - c0), _mm256_fmadd_ps(vh0, top, _mm256_mul_ps(vh1, bot)));
    }
    for (; c < c1; ++c) {
        const std::int32_t xa = xi0[c], xb = xi1[c];
        const float w0 = xl0[c], w1 = xl1[c];
        const float top = std::fma(w0, p0[xa], w1 * p0[xb]);
        const float bot = std::fma(w0, p1[xa], w1 * p1[xb]);
        o[c - c0] = std::fma(h0, top, h1 * bot);
    }
}

}  // namespace fastpipo::masks
#endif
