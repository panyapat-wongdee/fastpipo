#include "fastpipo/decode/heatmaps.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "fastpipo/detail/cpu.hpp"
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

// One upsampled row from four rows of the width pass.
void taps_of_rows(const float* const* r, const float* w, std::int64_t n, float* out) {
    for (std::int64_t x = 0; x < n; ++x) out[x] = four_taps(r[0][x], r[1][x], r[2][x], r[3][x], w);
}

// The width pass of one input row.
void taps_in_row(const float* row, const Axis& ax, std::int64_t n, float* out) {
    for (std::int64_t x = 0; x < n; ++x) {
        const std::int64_t* t = &ax.taps[static_cast<std::size_t>(x) * 4];
        out[x] = four_taps(row[t[0]], row[t[1]], row[t[2]], row[t[3]],
                           &ax.weights[static_cast<std::size_t>(x) * 4]);
    }
}

// The largest of `m` and the row, ignoring NaN in the row.
float row_max(const float* v, std::int64_t n, float m) {
    for (std::int64_t x = 0; x < n; ++x) m = v[x] > m ? v[x] : m;
    return m;
}

#ifdef FASTPIPO_X86_DISPATCH
// The same sums with the fused multiply-add of the CPU (std::fma is a library call without it), and
// eight columns at once: the bits are those of the loops above.
FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE void taps_of_rows_avx2(const float* const* r, const float* w, std::int64_t n,
                                         float* out) {
    const __m256 w0 = _mm256_set1_ps(w[0]), w1 = _mm256_set1_ps(w[1]);
    const __m256 w2 = _mm256_set1_ps(w[2]), w3 = _mm256_set1_ps(w[3]);
    std::int64_t x = 0;
    for (; x + 8 <= n; x += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(r[1] + x), w1);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r[0] + x), w0, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r[2] + x), w2, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r[3] + x), w3, acc);
        _mm256_storeu_ps(out + x, acc);
    }
    for (; x < n; ++x) {
        __m128 acc = _mm_mul_ss(_mm_load_ss(r[1] + x), _mm_load_ss(w + 1));
        acc = _mm_fmadd_ss(_mm_load_ss(r[0] + x), _mm_load_ss(w), acc);
        acc = _mm_fmadd_ss(_mm_load_ss(r[2] + x), _mm_load_ss(w + 2), acc);
        acc = _mm_fmadd_ss(_mm_load_ss(r[3] + x), _mm_load_ss(w + 3), acc);
        _mm_store_ss(out + x, acc);
    }
}

FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE void taps_in_row_avx2(const float* row, const Axis& ax, std::int64_t n,
                                        float* out) {
    const std::int64_t* t = ax.taps.data();
    const float* w = ax.weights.data();
    for (std::int64_t x = 0; x < n; ++x, t += 4, w += 4) {
        __m128 acc = _mm_mul_ss(_mm_load_ss(row + t[1]), _mm_load_ss(w + 1));
        acc = _mm_fmadd_ss(_mm_load_ss(row + t[0]), _mm_load_ss(w), acc);
        acc = _mm_fmadd_ss(_mm_load_ss(row + t[2]), _mm_load_ss(w + 2), acc);
        acc = _mm_fmadd_ss(_mm_load_ss(row + t[3]), _mm_load_ss(w + 3), acc);
        _mm_store_ss(out + x, acc);
    }
}

FASTPIPO_TARGET("avx2,fma")
FASTPIPO_NOINLINE float row_max_avx2(const float* v, std::int64_t n, float m) {
    std::int64_t x = 0;
    if (n >= 8) {
        __m256 best = _mm256_set1_ps(m);
        // max_ps(a, b) is a > b ? a : b, so NaN in the row leaves `best`.
        for (; x + 8 <= n; x += 8) best = _mm256_max_ps(_mm256_loadu_ps(v + x), best);
        float lane[8];
        _mm256_storeu_ps(lane, best);
        for (float l : lane) m = l > m ? l : m;
    }
    for (; x < n; ++x) m = v[x] > m ? v[x] : m;
    return m;
}
#endif

struct Loops {
    decltype(&taps_in_row) width;
    decltype(&taps_of_rows) height;
    decltype(&row_max) max;
};

void argmax_maps(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                 std::int64_t out_h, std::int64_t out_w, std::int64_t* pos, float* value,
                 const Loops& loops) {
    const Axis ay = make_axis(h, out_h);
    const Axis ax = make_axis(w, out_w);
    // v0.21: maps are independent; each chunk keeps its own width-pass buffer.
    const std::size_t px = static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
    const std::size_t maps_per_chunk =
        std::max<std::size_t>(1, (std::size_t{1} << 18) / std::max<std::size_t>(1, px));
    detail::parallel_for(
        static_cast<std::size_t>(nk), maps_per_chunk, [&](std::size_t k_lo, std::size_t k_hi) {
            const std::size_t cols = static_cast<std::size_t>(out_w);
            std::vector<float> wide(static_cast<std::size_t>(h) * cols), up(cols);
            for (std::size_t k = k_lo; k < k_hi; ++k) {
                const float* map = maps + k * static_cast<std::size_t>(h * w);
                for (std::int64_t y = 0; y < h; ++y)
                    loops.width(map + y * w, ax, out_w, &wide[static_cast<std::size_t>(y) * cols]);
                std::int64_t best_pos = 0;
                float best = 0.0f;
                for (std::int64_t y = 0; y < out_h; ++y) {  // height pass fused with the argmax
                    const std::int64_t* t = &ay.taps[static_cast<std::size_t>(y) * 4];
                    const float* rows[4];
                    for (int j = 0; j < 4; ++j)
                        rows[j] = &wide[static_cast<std::size_t>(t[j]) * cols];
                    loops.height(rows, &ay.weights[static_cast<std::size_t>(y) * 4], out_w,
                                 up.data());
                    if (y == 0) best = up[0];  // also a NaN, which nothing replaces
                    const float m = loops.max(up.data(), out_w, best);
                    if (m > best) {
                        const auto at = std::find(up.begin(), up.end(), m);  // the first maximum
                        best = *at;
                        best_pos = y * out_w + (at - up.begin());
                    }
                }
                pos[k] = best_pos;
                value[k] = best;
            }
        });
}

constexpr Loops kPortable{taps_in_row, taps_of_rows, row_max};

}  // namespace

void heatmap_argmax(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                    std::int64_t out_h, std::int64_t out_w, std::int64_t* pos, float* value) {
#ifdef FASTPIPO_X86_DISPATCH
    if (detail::cpu_features().avx2 && detail::cpu_features().fma) {
        argmax_maps(maps, nk, h, w, out_h, out_w, pos, value,
                    Loops{taps_in_row_avx2, taps_of_rows_avx2, row_max_avx2});
        return;
    }
#endif
    argmax_maps(maps, nk, h, w, out_h, out_w, pos, value, kPortable);
}

namespace detail {
void heatmap_argmax_baseline(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                             std::int64_t out_h, std::int64_t out_w, std::int64_t* pos,
                             float* value) {
    argmax_maps(maps, nk, h, w, out_h, out_w, pos, value, kPortable);
}
}  // namespace detail

}  // namespace fastpipo
