#pragma once

#include <cmath>
#include <cstdint>

#include "fastpipo/detail/cpu.hpp"
#include "fastpipo/masks/bilinear.hpp"

#ifdef FASTPIPO_X86_DISPATCH
namespace fastpipo::masks {

// The row kernels of the mask resize, written with AVX2 and FMA intrinsics (one copy for GCC, clang
// and MSVC). An output pixel is fma(h0, top, h1 * bot), with top = fma(w0, a, w1 * b) and
// bot = fma(w0, c, w1 * d): `row_across` computes `top` or `bot` for a source row, the three
// others combine two such rows. They do the operations of the scalar loops in masks.cpp in the same
// order and never contract a product, so the bits are equal. Call them only when cpu_features()
// reports avx2 and fma.

// p[i], p[i + 1], p[j], p[j + 1] in the low half, the same for k and l in the high half.
FASTPIPO_TARGET("avx2,fma")
inline __m256 load_pairs(const float* p, std::int32_t i, std::int32_t j, std::int32_t k,
                         std::int32_t l) {
    const auto at = [p](std::int32_t n) { return reinterpret_cast<const __m64*>(p + n); };
    const __m128 lo = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), at(i)), at(j));
    const __m128 hi = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), at(k)), at(l));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

FASTPIPO_TARGET("avx2,fma")
inline __m256 load_eight(const float* p, const std::int32_t* i) {
    return _mm256_setr_ps(p[i[0]], p[i[1]], p[i[2]], p[i[3]], p[i[4]], p[i[5]], p[i[6]], p[i[7]]);
}

// Source row `p` sampled at the columns [c0, c1) of `x`.
FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE inline void row_across_avx2(const float* p, const Axis& x, std::int32_t c0,
                                              std::int32_t c1, float* o) {
    const std::int32_t* xi0 = x.i0.data();
    const std::int32_t* xi1 = x.i1.data();
    const float* xl0 = x.l0.data();
    const float* xl1 = x.l1.data();
    std::int32_t c = c0;
    // Indices do not decrease, so when the last of eight pixels reads p[i], p[i + 1] the others do
    // too. Each pair is one 64-bit load (gathers are slower on the CPUs that fixed "Downfall").
    for (; c + 8 <= c1 && xi1[c + 7] == xi0[c + 7] + 1; c += 8) {
        const __m256 ab01 = load_pairs(p, xi0[c], xi0[c + 1], xi0[c + 4], xi0[c + 5]);
        const __m256 ab23 = load_pairs(p, xi0[c + 2], xi0[c + 3], xi0[c + 6], xi0[c + 7]);
        const __m256 a = _mm256_shuffle_ps(ab01, ab23, 0x88);
        const __m256 b = _mm256_shuffle_ps(ab01, ab23, 0xDD);
        _mm256_storeu_ps(o + (c - c0), _mm256_fmadd_ps(_mm256_loadu_ps(xl0 + c), a,
                                                       _mm256_mul_ps(_mm256_loadu_ps(xl1 + c), b)));
    }
    // the clamped end of a bilinear axis, and nearest axes (both indices equal)
    for (; c + 8 <= c1; c += 8) {
        const __m256 a = load_eight(p, xi0 + c), b = load_eight(p, xi1 + c);
        _mm256_storeu_ps(o + (c - c0), _mm256_fmadd_ps(_mm256_loadu_ps(xl0 + c), a,
                                                       _mm256_mul_ps(_mm256_loadu_ps(xl1 + c), b)));
    }
    for (; c < c1; ++c) o[c - c0] = std::fma(xl0[c], p[xi0[c]], xl1[c] * p[xi1[c]]);
}

// Eight pixels of fma(h0, t, h1 * b).
FASTPIPO_TARGET("avx2,fma")
inline __m256 blend8(const float* t, const float* b, __m256 h0, __m256 h1) {
    return _mm256_fmadd_ps(h0, _mm256_loadu_ps(t), _mm256_mul_ps(h1, _mm256_loadu_ps(b)));
}

// The output row itself.
FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE inline void row_down_avx2(const float* t, const float* b, float h0, float h1,
                                            std::int32_t n, float* o) {
    const __m256 v0 = _mm256_set1_ps(h0), v1 = _mm256_set1_ps(h1);
    std::int32_t k = 0;
    for (; k + 8 <= n; k += 8) _mm256_storeu_ps(o + k, blend8(t + k, b + k, v0, v1));
    for (; k < n; ++k) o[k] = std::fma(h0, t[k], h1 * b[k]);
}

// `output > threshold` as 0 or 1.
FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE inline void row_above_avx2(const float* t, const float* b, float h0, float h1,
                                             std::int32_t n, float threshold, std::uint8_t* d) {
    const __m256 v0 = _mm256_set1_ps(h0), v1 = _mm256_set1_ps(h1), thr = _mm256_set1_ps(threshold);
    const __m256i one = _mm256_set1_epi8(1);
    // the two packs interleave the 128-bit lanes; this puts the eight groups of four back in order
    const __m256i lanes = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    std::int32_t k = 0;
    for (; k + 32 <= n; k += 32) {
        __m256i m[4];
        for (int j = 0; j < 4; ++j)
            m[j] = _mm256_castps_si256(_mm256_cmp_ps(
                blend8(t + k + std::ptrdiff_t{8} * j, b + k + std::ptrdiff_t{8} * j, v0, v1), thr,
                _CMP_GT_OQ));
        const __m256i bytes =
            _mm256_packs_epi16(_mm256_packs_epi32(m[0], m[1]), _mm256_packs_epi32(m[2], m[3]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + k),
                            _mm256_and_si256(_mm256_permutevar8x32_epi32(bytes, lanes), one));
    }
    for (; k < n; ++k) d[k] = std::fma(h0, t[k], h1 * b[k]) > threshold;
}

// Where the output exceeds `best`: best = output, label = `cls`.
FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE inline void row_argmax_avx2(const float* t, const float* b, float h0, float h1,
                                              std::int32_t n, float* best, std::int32_t* label,
                                              std::int32_t cls) {
    const __m256 v0 = _mm256_set1_ps(h0), v1 = _mm256_set1_ps(h1);
    const __m256i vc = _mm256_set1_epi32(cls);
    std::int32_t k = 0;
    for (; k + 8 <= n; k += 8) {
        const __m256 v = blend8(t + k, b + k, v0, v1), cur = _mm256_loadu_ps(best + k);
        const __m256 gt = _mm256_cmp_ps(v, cur, _CMP_GT_OQ);
        auto* l = reinterpret_cast<__m256i*>(label + k);
        _mm256_storeu_ps(best + k, _mm256_blendv_ps(cur, v, gt));
        _mm256_storeu_si256(l,
                            _mm256_blendv_epi8(_mm256_loadu_si256(l), vc, _mm256_castps_si256(gt)));
    }
    for (; k < n; ++k) {
        const float v = std::fma(h0, t[k], h1 * b[k]);
        if (v > best[k]) {
            best[k] = v;
            label[k] = cls;
        }
    }
}

}  // namespace fastpipo::masks
#endif
