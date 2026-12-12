#include "fastpipo/decode/heatmaps.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "fastpipo/detail/parallel.hpp"

namespace fastpipo {
namespace {

struct Axis {
    std::vector<std::int64_t> taps;  // 4 per output position
    std::vector<float> weights;      // 4 per output position
};

// torch `HelperInterpCubic::compute_indices_weights` for float32, align_corners = false.
Axis make_axis(std::int64_t in, std::int64_t out) {
    Axis ax;
    ax.taps.resize(static_cast<std::size_t>(out) * 4);
    ax.weights.resize(static_cast<std::size_t>(out) * 4);
    const float scale = static_cast<float>(in) / static_cast<float>(out);
    const float a = -0.75f;
    const float a2 = a + 2.0f, a3 = a + 3.0f, a5 = 5.0f * a, a8 = 8.0f * a, a4 = 4.0f * a;
    auto c1 = [&](float x) {  // cubic_convolution1: ((A + 2) x - (A + 3)) x x + 1
        const float u = std::fma(a2, x, -a3);
        return (u * x) * x + 1.0f;
    };
    auto c2 = [&](float x) {  // cubic_convolution2: ((A x - 5A) x + 8A) x - 4A
        const float u = std::fma(a, x, -a5);
        const float v = std::fma(u, x, a8);
        return v * x + (-a4);
    };
    for (std::int64_t i = 0; i < out; ++i) {
        const float src = std::fma(scale, static_cast<float>(i) + 0.5f, -0.5f);
        const std::int64_t idx = std::min(static_cast<std::int64_t>(std::floor(src)), in - 1);
        const float lam = std::min(std::max(src - static_cast<float>(idx), 0.0f), 1.0f);
        const float x1 = lam, x2 = 1.0f - lam;
        float* w = &ax.weights[static_cast<std::size_t>(i) * 4];
        w[0] = c2(x1 + 1.0f);
        w[1] = c1(x1);
        w[2] = c1(x2);
        w[3] = c2(x2 + 1.0f);
        for (int j = 0; j < 4; ++j)
            ax.taps[static_cast<std::size_t>(i) * 4 + j] =
                std::max<std::int64_t>(std::min<std::int64_t>(idx - 1 + j, in - 1), 0);
    }
    return ax;
}

// The four-tap sum of torch's generic kernel: fma(t0, w0, t1 * w1), then fma(t2, w2, .), fma(t3,
// w3, .).
inline float four_taps(float t0, float t1, float t2, float t3, const float* w) {
    float acc = std::fma(t0, w[0], t1 * w[1]);
    acc = std::fma(t2, w[2], acc);
    return std::fma(t3, w[3], acc);
}

}  // namespace

void heatmap_argmax(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                    std::int64_t out_h, std::int64_t out_w, std::int64_t* pos, float* value) {
    const Axis ay = make_axis(h, out_h);
    const Axis ax = make_axis(w, out_w);
    // v0.21: maps are independent; each chunk keeps its own width-pass buffer.
    const std::size_t px = static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
    const std::size_t maps_per_chunk =
        std::max<std::size_t>(1, (std::size_t{1} << 18) / std::max<std::size_t>(1, px));
    detail::parallel_for(
        static_cast<std::size_t>(nk), maps_per_chunk, [&](std::size_t k_lo, std::size_t k_hi) {
            std::vector<float> wide(static_cast<std::size_t>(h) * static_cast<std::size_t>(out_w));
            for (auto k = static_cast<std::int64_t>(k_lo); k < static_cast<std::int64_t>(k_hi);
                 ++k) {
                const float* map =
                    maps + static_cast<std::size_t>(k) * static_cast<std::size_t>(h * w);
                for (std::int64_t y = 0; y < h; ++y) {  // width pass
                    const float* row = map + y * w;
                    float* dst = &wide[static_cast<std::size_t>(y * out_w)];
                    for (std::int64_t x = 0; x < out_w; ++x) {
                        const std::int64_t* t = &ax.taps[static_cast<std::size_t>(x) * 4];
                        dst[x] = four_taps(row[t[0]], row[t[1]], row[t[2]], row[t[3]],
                                           &ax.weights[static_cast<std::size_t>(x) * 4]);
                    }
                }
                std::int64_t best_pos = 0;
                float best = 0.0f;
                bool first = true;
                for (std::int64_t y = 0; y < out_h; ++y) {  // height pass fused with the argmax
                    const std::int64_t* t = &ay.taps[static_cast<std::size_t>(y) * 4];
                    const float* w4 = &ay.weights[static_cast<std::size_t>(y) * 4];
                    const float* r0 = &wide[static_cast<std::size_t>(t[0] * out_w)];
                    const float* r1 = &wide[static_cast<std::size_t>(t[1] * out_w)];
                    const float* r2 = &wide[static_cast<std::size_t>(t[2] * out_w)];
                    const float* r3 = &wide[static_cast<std::size_t>(t[3] * out_w)];
                    for (std::int64_t x = 0; x < out_w; ++x) {
                        const float v = four_taps(r0[x], r1[x], r2[x], r3[x], w4);
                        if (first || v > best) {
                            best = v;
                            best_pos = y * out_w + x;
                            first = false;
                        }
                    }
                }
                pos[k] = best_pos;
                value[k] = best;
            }
        });
}

}  // namespace fastpipo
