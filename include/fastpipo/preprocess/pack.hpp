#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "fastpipo/detail/parallel.hpp"

// Runtime dispatch to an AVX2 build of the float loops on x86-64 (GCC, clang and MSVC; see
// detail/cpu.hpp). The arithmetic is division and subtraction only, which IEEE 754 defines exactly,
// so the AVX2 and the baseline loop give the same bits. No ifunc is used (it does not exist on
// musl).
#include "fastpipo/detail/cpu.hpp"
#if defined(__GNUC__) || defined(__clang__)
#define FASTPIPO_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define FASTPIPO_ALWAYS_INLINE inline
#endif

namespace fastpipo::preprocess {

// Parameters of one fused pass. Per output channel k (0..out_channels-1):
//   y = (float(src[..., src_channel[k]]) / divisor[k] - mean[k]) / stdv[k]
// All arithmetic is float32, in exactly this order.
struct PackParams {
    int out_channels = 3;  // 1..4
    int src_channel[4] = {0, 1, 2, 3};
    float divisor[4] = {1.f, 1.f, 1.f, 1.f};
    float mean[4] = {0.f, 0.f, 0.f, 0.f};
    float stdv[4] = {1.f, 1.f, 1.f, 1.f};
    bool quantize = false;
    float q_scale = 1.f;
    int q_zero_point = 0;
    bool nchw = true;
    // v0.15: uint8 input only. With f64_arith the table is built as
    //   float((double(v) / divisor64[k] - mean64[k]) / stdv64[k])
    // (the arithmetic of rtmlib, which normalizes with float64 constants and casts once). The float
    // fields above are ignored for the table in that case.
    bool f64_arith = false;
    double divisor64[4] = {1.0, 1.0, 1.0, 1.0};
    double mean64[4] = {0.0, 0.0, 0.0, 0.0};
    double stdv64[4] = {1.0, 1.0, 1.0, 1.0};
};

// float32 -> IEEE 754 binary16 bits, round to nearest even; overflow gives inf, NaN becomes a quiet
// NaN. Branch free (all three ranges are computed and one is selected), so the loops that call it
// can be vectorized.
inline std::uint16_t float_to_half(float v) {
    std::uint32_t f;
    std::memcpy(&f, &v, sizeof f);
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    f &= 0x7fffffffu;
    // >= 65520, inf or NaN
    const std::uint32_t big = f > 0x7f800000u ? 0x7e00u : 0x7c00u;
    // below 2^-14: adding 0.5 rounds the value to a multiple of 2^-24 (nearest even); the low bits
    // are the half bits
    float ff;
    std::memcpy(&ff, &f, sizeof ff);
    ff += 0.5f;
    std::uint32_t fu;
    std::memcpy(&fu, &ff, sizeof fu);
    const std::uint32_t small = fu - 0x3f000000u;
    // normal range: rebias the exponent and round to nearest even on the low 13 bits
    const std::uint32_t odd = (f >> 13) & 1u;
    const std::uint32_t normal = (f + 0xc8000fffu + odd) >> 13;
    const std::uint32_t o = f >= 0x477ff000u ? big : (f < 0x38800000u ? small : normal);
    return static_cast<std::uint16_t>(o | sign);
}

namespace detail {

#if defined(__GNUC__) || defined(__clang__)
#define FASTPIPO_RESTRICT __restrict__
#else
#define FASTPIPO_RESTRICT
#endif

// Output conversion with the quantization constants passed by value, so a loop that stores through
// a uint8_t / int8_t pointer (which may alias anything) does not reload them from PackParams on
// every element.
struct Quant {
    bool on;
    float scale;
    float zero_point;
    float lo;
    float hi;
};

template <class Out>
FASTPIPO_ALWAYS_INLINE Quant make_quant(const PackParams& p) {
    Quant q{p.quantize, p.q_scale, static_cast<float>(p.q_zero_point), 0.f, 0.f};
    if constexpr (std::is_integral_v<Out>) {
        q.lo = static_cast<float>(std::numeric_limits<Out>::min());
        q.hi = static_cast<float>(std::numeric_limits<Out>::max());
    }
    return q;
}

template <class Out>
FASTPIPO_ALWAYS_INLINE Out convert(float y, const Quant& q) {
    if constexpr (std::is_same_v<Out, float>) {
        return y;
    } else if constexpr (std::is_same_v<Out, std::uint16_t>) {
        return float_to_half(y);
    } else {
        // Clamp before the cast: converting an out-of-range float to an integer is undefined. The
        // comparisons are written so that NaN falls to the lower bound, as the AVX2 path does
        // (_mm256_max_ps).
        float v = y;
        if (q.on) {
            // round half to even in the default rounding mode, as np.rint
            v = std::rint(y / q.scale) + q.zero_point;
        }
        v = v >= q.lo ? v : q.lo;
        v = v <= q.hi ? v : q.hi;
        return static_cast<Out>(v);
    }
}

constexpr int kChunk = 2048;

// Test and diagnostic switch: false forces the baseline loops (same bits, slower).
inline std::atomic<bool>& simd_enabled() {
    static std::atomic<bool> v{true};
    return v;
}

#ifdef FASTPIPO_X86_DISPATCH
// AVX2 + F16C conversion of n float32 values to a contiguous destination. float16: hardware round
// to nearest even (the same bits as float_to_half for every non-NaN input). Quantized int8/uint8:
// the division by the scale, the round half to even, the zero point and the clamp, as in convert().
// Returns false when there is nothing to do faster (float output, unquantized integer output).
template <class Out>
FASTPIPO_TARGET("avx2,f16c")
FASTPIPO_NOINLINE bool store_avx2(const float* buf, int n, [[maybe_unused]] Out* dp,
                                  [[maybe_unused]] const Quant& q) {
    int i = 0;
    if constexpr (std::is_same_v<Out, std::uint16_t>) {
        for (; i + 8 <= n; i += 8) {
            // imm8 bit 3 (suppress exceptions) is ignored by VCVTPS2PH, and MSVC rejects values
            // above 7.
            const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(buf + i), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i), h);
        }
        for (; i < n; ++i) dp[i] = float_to_half(buf[i]);
        return true;
    } else if constexpr (std::is_integral_v<Out>) {
        if (!q.on) return false;
        const __m256 scale = _mm256_set1_ps(q.scale), zp = _mm256_set1_ps(q.zero_point);
        const __m256 lo = _mm256_set1_ps(q.lo), hi = _mm256_set1_ps(q.hi);
        for (; i + 8 <= n; i += 8) {
            __m256 t = _mm256_div_ps(_mm256_loadu_ps(buf + i), scale);
            t = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            t = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(t, zp), lo), hi);
            const __m256i x = _mm256_cvtps_epi32(t);
            const __m128i w =
                _mm_packs_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
            const __m128i b =
                std::is_signed_v<Out> ? _mm_packs_epi16(w, w) : _mm_packus_epi16(w, w);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dp + i), b);
        }
        for (; i < n; ++i) dp[i] = convert<Out>(buf[i], q);
        return true;
    } else {
        return false;
    }
}
#endif

// Some instantiations return early from an `if constexpr` branch, so the code after it is
// unreachable there. MSVC reports that (C4702) once per instantiation; it is intended.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4702)
#endif

// One chunk of one row of one output channel: y = (float(x) / d - m) / s, converted to Out.
// SC is the source element stride when it is known at compile time (1, 3 or 4: gray, RGB and RGBA
// pixels), so the strided loads can be vectorized; 0 means "use the runtime stride".
template <class In, class Out, int SC, bool Avx>
FASTPIPO_ALWAYS_INLINE void chunk_impl(const In* FASTPIPO_RESTRICT sp, std::ptrdiff_t s_col, int n,
                                       Out* FASTPIPO_RESTRICT dp, std::ptrdiff_t step, float d,
                                       float m, float s, const Quant q,
                                       float* FASTPIPO_RESTRICT buf) {
    const std::ptrdiff_t sc = SC ? SC : s_col;
    // The destination step is 1 for NCHW and the channel count for NHWC. Only the contiguous case
    // is vectorized as a store, so it gets its own loop.
    const bool contig = step == 1;
    if constexpr (std::is_same_v<In, float>) {
        // one loop: the strided float loads vectorize together with the arithmetic
        if constexpr (std::is_same_v<Out, float>) {
            if (contig) {
                for (int i = 0; i < n; ++i) dp[i] = (sp[i * sc] / d - m) / s;
            } else {
                for (int i = 0; i < n; ++i)
                    dp[static_cast<std::ptrdiff_t>(i) * step] = (sp[i * sc] / d - m) / s;
            }
            return;
        } else {
            for (int i = 0; i < n; ++i) buf[i] = (sp[i * sc] / d - m) / s;
        }
    } else {
        // integer input: widen into a float buffer first; fusing the widening with the division
        // vectorizes badly
        for (int i = 0; i < n; ++i) buf[i] = static_cast<float>(sp[i * sc]);
        if constexpr (std::is_same_v<Out, float>) {
            if (contig) {
                for (int i = 0; i < n; ++i) dp[i] = (buf[i] / d - m) / s;
            } else {
                for (int i = 0; i < n; ++i)
                    dp[static_cast<std::ptrdiff_t>(i) * step] = (buf[i] / d - m) / s;
            }
            return;
        } else {
            for (int i = 0; i < n; ++i) buf[i] = (buf[i] / d - m) / s;
        }
    }
    if (contig) {
#ifdef FASTPIPO_X86_DISPATCH
        if constexpr (Avx) {
            if (store_avx2<Out>(buf, n, dp, q)) return;
        }
#endif
        for (int i = 0; i < n; ++i) dp[i] = convert<Out>(buf[i], q);
    } else {
#ifdef FASTPIPO_X86_DISPATCH
        if constexpr (Avx) {
            // convert a whole chunk with the vector code, then scatter it to the interleaved output
            Out tmp[kChunk];
            if (store_avx2<Out>(buf, n, tmp, q)) {
                for (int i = 0; i < n; ++i) dp[static_cast<std::ptrdiff_t>(i) * step] = tmp[i];
                return;
            }
        }
#endif
        for (int i = 0; i < n; ++i)
            dp[static_cast<std::ptrdiff_t>(i) * step] = convert<Out>(buf[i], q);
    }
}

template <class In, class Out, int SC>
void chunk_base(const In* sp, std::ptrdiff_t s_col, int n, Out* dp, std::ptrdiff_t step, float d,
                float m, float s, const Quant q, float* buf) {
    chunk_impl<In, Out, SC, false>(sp, s_col, n, dp, step, d, m, s, q, buf);
}

#ifdef FASTPIPO_X86_DISPATCH
template <class In, class Out, int SC>
FASTPIPO_TARGET("avx2,f16c")
FASTPIPO_NOINLINE
    void chunk_avx2(const In* sp, std::ptrdiff_t s_col, int n, Out* dp, std::ptrdiff_t step,
                    float d, float m, float s, const Quant q, float* buf) {
    chunk_impl<In, Out, SC, true>(sp, s_col, n, dp, step, d, m, s, q, buf);
}

inline bool has_avx2() {
    const auto& f = ::fastpipo::detail::cpu_features();
    return f.avx2 && f.f16c && simd_enabled().load(std::memory_order_relaxed);
}
#endif

// True when the AVX2 pack loops are compiled in, usable on this CPU and not switched off.
inline bool pack_avx2_active() {
#ifdef FASTPIPO_X86_DISPATCH
    return has_avx2();
#else
    return false;
#endif
}

template <class In, class Out, int SC>
inline void chunk_sc(const In* sp, std::ptrdiff_t s_col, int n, Out* dp, std::ptrdiff_t step,
                     float d, float m, float s, const Quant q, float* buf) {
#ifdef FASTPIPO_X86_DISPATCH
    if (has_avx2()) {
        chunk_avx2<In, Out, SC>(sp, s_col, n, dp, step, d, m, s, q, buf);
        return;
    }
#endif
    chunk_base<In, Out, SC>(sp, s_col, n, dp, step, d, m, s, q, buf);
}

template <class In, class Out>
inline void chunk(const In* sp, std::ptrdiff_t s_col, int n, Out* dp, std::ptrdiff_t step, float d,
                  float m, float s, const Quant q, float* buf) {
    switch (s_col) {
        case 1:
            return chunk_sc<In, Out, 1>(sp, s_col, n, dp, step, d, m, s, q, buf);
        case 3:
            return chunk_sc<In, Out, 3>(sp, s_col, n, dp, step, d, m, s, q, buf);
        case 4:
            return chunk_sc<In, Out, 4>(sp, s_col, n, dp, step, d, m, s, q, buf);
        default:
            return chunk_sc<In, Out, 0>(sp, s_col, n, dp, step, d, m, s, q, buf);
    }
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

// Rows per chunk of the pack loops (v0.21): about 2^20 output values per chunk, so a 640 x 640
// image stays on one thread.
inline std::size_t pack_rows(int w, int channels) {
    const std::size_t per_row = static_cast<std::size_t>(w > 0 ? w : 1) *
                                static_cast<std::size_t>(channels > 0 ? channels : 1);
    return std::max<std::size_t>(1, (std::size_t{1} << 20) / per_row);
}

}  // namespace detail

// Writes the h x w image `src` (any element strides) into the out_h x out_w output `dst` at
// (off_y, off_x); every other cell holds `pad[k]` (already in output units).
// dst is (C, out_h, out_w) when p.nchw, else (out_h, out_w, C). float16 output is passed as uint16
// bits.
//
// uint8 input goes through a 256-entry table per output channel, built with the same float32
// expression as the other path, so the results are bit for bit the same and the per-pixel work is
// one lookup. uint16 and float32 input run the formula over chunks of a row (vectorized, AVX2 when
// the CPU has it). Only the cells outside the image are filled with the pad value; image cells are
// written once.
template <class In, class Out>
void pack(const In* src, std::ptrdiff_t s_row, std::ptrdiff_t s_col, std::ptrdiff_t s_ch, int h,
          int w, Out* dst, int out_h, int out_w, int off_y, int off_x, const Out* pad,
          const PackParams& p) {
    if (p.f64_arith && !(std::is_same_v<In, std::uint8_t> && std::is_same_v<Out, float>))
        throw std::invalid_argument("float64 arithmetic needs uint8 input and float32 output");
    const int C = p.out_channels;
    const std::ptrdiff_t plane = static_cast<std::ptrdiff_t>(out_h) * out_w;
    const std::ptrdiff_t px_step = p.nchw ? 1 : C;
    const std::ptrdiff_t row_step = static_cast<std::ptrdiff_t>(out_w) * px_step;

    // Pad: rows above and below the image in full, left and right margins of the image rows.
    auto fill = [&](int k, int y0, int y1, int x0, int x1) {
        Out* base =
            (p.nchw ? dst + k * plane : dst + k) + static_cast<std::ptrdiff_t>(y0) * row_step;
        for (int y = y0; y < y1; ++y, base += row_step)
            for (int x = x0; x < x1; ++x) base[static_cast<std::ptrdiff_t>(x) * px_step] = pad[k];
    };
    const int y_end = off_y + h, x_end = off_x + w;
    for (int k = 0; k < C; ++k) {
        fill(k, 0, off_y, 0, out_w);
        fill(k, y_end, out_h, 0, out_w);
        fill(k, off_y, y_end, 0, off_x);
        fill(k, off_y, y_end, x_end, out_w);
    }

    const detail::Quant quant = detail::make_quant<Out>(p);
    if constexpr (std::is_same_v<In, std::uint8_t>) {
        Out table[4][256];
        for (int k = 0; k < C; ++k) {
            const float d = p.divisor[k], m = p.mean[k], s = p.stdv[k];
            const double d64 = p.divisor64[k], m64 = p.mean64[k], s64 = p.stdv64[k];
            for (int v = 0; v < 256; ++v)
                table[k][v] = detail::convert<Out>(
                    p.f64_arith ? static_cast<float>((static_cast<double>(v) / d64 - m64) / s64)
                                : (static_cast<float>(v) / d - m) / s,
                    quant);
        }
        // Rows outermost, so one source row stays in cache while every output channel reads it.
        // v0.21: rows are independent and run on the pool in chunks of rows.
        fastpipo::detail::parallel_for(
            static_cast<std::size_t>(h), detail::pack_rows(w, C),
            [&](std::size_t y_lo, std::size_t y_hi) {
                for (int y = static_cast<int>(y_lo); y < static_cast<int>(y_hi); ++y) {
                    const In* srow = src + static_cast<std::ptrdiff_t>(y) * s_row;
                    Out* drow =
                        dst + static_cast<std::ptrdiff_t>(y + off_y) * row_step + off_x * px_step;
                    for (int k = 0; k < C; ++k) {
                        const In* sp = srow + static_cast<std::ptrdiff_t>(p.src_channel[k]) * s_ch;
                        Out* dp = (p.nchw ? drow + k * plane : drow + k);
                        const Out* t = table[k];
                        for (int x = 0; x < w; ++x)
                            dp[static_cast<std::ptrdiff_t>(x) * px_step] =
                                t[sp[static_cast<std::ptrdiff_t>(x) * s_col]];
                    }
                }
            });
    } else {
        fastpipo::detail::parallel_for(
            static_cast<std::size_t>(h), detail::pack_rows(w, C),
            [&](std::size_t y_lo, std::size_t y_hi) {
                float buf[detail::kChunk];
                for (int y = static_cast<int>(y_lo); y < static_cast<int>(y_hi); ++y) {
                    const In* srow = src + static_cast<std::ptrdiff_t>(y) * s_row;
                    Out* drow =
                        dst + static_cast<std::ptrdiff_t>(y + off_y) * row_step + off_x * px_step;
                    for (int k = 0; k < C; ++k) {
                        const In* sp = srow + static_cast<std::ptrdiff_t>(p.src_channel[k]) * s_ch;
                        Out* dp = (p.nchw ? drow + k * plane : drow + k);
                        for (int x0 = 0; x0 < w; x0 += detail::kChunk) {
                            const int n = std::min(detail::kChunk, w - x0);
                            detail::chunk<In, Out>(
                                sp + static_cast<std::ptrdiff_t>(x0) * s_col, s_col, n,
                                dp + static_cast<std::ptrdiff_t>(x0) * px_step, px_step,
                                p.divisor[k], p.mean[k], p.stdv[k], quant, buf);
                        }
                    }
                }
            });
    }
}

// The twelve instantiations live in src/core/pack.cpp, which is compiled with the library's own
// flags (-O3). The Python module is built with -Os by nanobind, which would switch the vectorizer
// off.
#define FASTPIPO_PACK_EXTERN(IN, OUT)                                                             \
    extern template void pack<IN, OUT>(const IN*, std::ptrdiff_t, std::ptrdiff_t, std::ptrdiff_t, \
                                       int, int, OUT*, int, int, int, int, const OUT*,            \
                                       const PackParams&)
#define FASTPIPO_PACK_EXTERN_ALL(IN)         \
    FASTPIPO_PACK_EXTERN(IN, float);         \
    FASTPIPO_PACK_EXTERN(IN, std::uint16_t); \
    FASTPIPO_PACK_EXTERN(IN, std::uint8_t);  \
    FASTPIPO_PACK_EXTERN(IN, std::int8_t)
FASTPIPO_PACK_EXTERN_ALL(std::uint8_t);
FASTPIPO_PACK_EXTERN_ALL(std::uint16_t);
FASTPIPO_PACK_EXTERN_ALL(float);

}  // namespace fastpipo::preprocess
