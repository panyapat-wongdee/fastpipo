#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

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
};

// float32 -> IEEE 754 binary16 bits, round to nearest even; overflow gives inf, NaN stays NaN.
inline std::uint16_t float_to_half(float v) {
    std::uint32_t f;
    std::memcpy(&f, &v, sizeof f);
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    const std::uint32_t abs = f & 0x7fffffffu;
    if (abs >= 0x7f800000u) {  // inf or NaN
        if (abs == 0x7f800000u) return static_cast<std::uint16_t>(sign | 0x7c00u);
        return static_cast<std::uint16_t>(sign | 0x7e00u | ((abs >> 13) & 0x3ffu));
    }
    if (abs >= 0x477ff000u) return static_cast<std::uint16_t>(sign | 0x7c00u);  // >= 65520
    if (abs < 0x38800000u) {                                                   // < 2^-14: subnormal or 0
        if (abs < 0x33000000u) return static_cast<std::uint16_t>(sign);       // < 2^-25 rounds to 0
        const int e = static_cast<int>(abs >> 23);                             // 102..112
        const std::uint32_t m = (abs & 0x7fffffu) | 0x800000u;
        const int shift = 126 - e;  // 14..24
        std::uint32_t h = m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<std::uint16_t>(sign | h);
    }
    std::uint32_t h = ((abs >> 23) - 112u) << 10 | ((abs >> 13) & 0x3ffu);
    const std::uint32_t rem = abs & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // may carry into the exponent
    return static_cast<std::uint16_t>(sign | h);
}

namespace detail {

template <class Out>
inline Out convert(float y, const PackParams& p) {
    if constexpr (std::is_same_v<Out, float>) {
        return y;
    } else if constexpr (std::is_same_v<Out, std::uint16_t>) {
        return float_to_half(y);
    } else {
        if (p.quantize) {
            const float q = std::nearbyintf(y / p.q_scale) + static_cast<float>(p.q_zero_point);
            const float lo = static_cast<float>(std::numeric_limits<Out>::min());
            const float hi = static_cast<float>(std::numeric_limits<Out>::max());
            return static_cast<Out>(std::min(std::max(q, lo), hi));
        }
        return static_cast<Out>(y);
    }
}

}  // namespace detail

// Writes the h x w image `src` (any element strides) into the out_h x out_w output `dst` at
// (off_y, off_x); every other cell holds `pad[k]` (already in output units).
// dst is (C, out_h, out_w) when p.nchw, else (out_h, out_w, C). float16 output is passed as uint16 bits.
template <class In, class Out>
void pack(const In* src, std::ptrdiff_t s_row, std::ptrdiff_t s_col, std::ptrdiff_t s_ch, int h,
          int w, Out* dst, int out_h, int out_w, int off_y, int off_x, const Out* pad,
          const PackParams& p) {
    const int C = p.out_channels;
    const std::ptrdiff_t plane = static_cast<std::ptrdiff_t>(out_h) * out_w;
    const std::ptrdiff_t px_step = p.nchw ? 1 : C;
    const std::ptrdiff_t row_step = static_cast<std::ptrdiff_t>(out_w) * px_step;
    for (int k = 0; k < C; ++k) {
        Out* base = p.nchw ? dst + k * plane : dst + k;
        const std::ptrdiff_t n = plane;
        for (std::ptrdiff_t i = 0; i < n; ++i) base[i * px_step] = pad[k];
        const In* sp = src + static_cast<std::ptrdiff_t>(p.src_channel[k]) * s_ch;
        const float d = p.divisor[k], m = p.mean[k], s = p.stdv[k];
        for (int y = 0; y < h; ++y) {
            const In* srow = sp + static_cast<std::ptrdiff_t>(y) * s_row;
            Out* drow = base + (static_cast<std::ptrdiff_t>(y + off_y) * row_step) + off_x * px_step;
            for (int x = 0; x < w; ++x) {
                const float v = static_cast<float>(srow[static_cast<std::ptrdiff_t>(x) * s_col]);
                const float yv = (v / d - m) / s;
                drow[static_cast<std::ptrdiff_t>(x) * px_step] = detail::convert<Out>(yv, p);
            }
        }
    }
}

}  // namespace fastpipo::preprocess
