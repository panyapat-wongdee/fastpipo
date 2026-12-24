#include "fastpipo/decode/heatmaps.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

// Lowers `lo` and raises `hi` to the range of the row; false when a value is NaN or its magnitude
// is not below kHuge.
constexpr float kHuge = 1e30f;
bool row_range(const float* v, std::int64_t n, float& lo, float& hi) {
    bool plain = true;
    for (std::int64_t x = 0; x < n; ++x) {
        lo = v[x] < lo ? v[x] : lo;
        hi = v[x] > hi ? v[x] : hi;
        plain = plain && std::fabs(v[x]) < kHuge;
    }
    return plain;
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

FASTPIPO_TARGET("avx2")
FASTPIPO_NOINLINE bool row_range_avx2(const float* v, std::int64_t n, float& lo, float& hi) {
    if (n < 8) return row_range(v, n, lo, hi);
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 huge = _mm256_set1_ps(kHuge);
    __m256 low = _mm256_set1_ps(lo), high = _mm256_set1_ps(hi);
    __m256 plain = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for (std::int64_t x = 0; x < n; x += 8) {
        const __m256 a = _mm256_loadu_ps(v + std::min(x, n - 8));  // the last block may overlap
        low = _mm256_min_ps(a, low);
        high = _mm256_max_ps(a, high);
        plain = _mm256_and_ps(plain, _mm256_cmp_ps(_mm256_and_ps(a, magnitude), huge, _CMP_LT_OQ));
    }
    // max(high) and max(-low) over the lanes, together
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 minus_low = _mm256_xor_ps(low, sign);
    __m256 both =
        _mm256_max_ps(_mm256_unpacklo_ps(high, minus_low), _mm256_unpackhi_ps(high, minus_low));
    both = _mm256_max_ps(both, _mm256_permute_ps(both, 0x4E));
    const __m128 ends = _mm_max_ps(_mm256_castps256_ps128(both), _mm256_extractf128_ps(both, 1));
    hi = _mm_cvtss_f32(ends);
    lo = -_mm_cvtss_f32(_mm_movehdup_ps(ends));
    return _mm256_movemask_ps(plain) == 0xff;
}
#endif

struct Loops {
    decltype(&taps_in_row) width;
    decltype(&taps_of_rows) height;
    decltype(&row_max) max;
    decltype(&row_range) range;
};

// Upper bounds of the upsampled rows, to leave out rows that cannot hold the maximum.
//
// The cubic weights of one position sum to 1 and its negative ones to at least -0.1875 (A = -0.75,
// lowest halfway between two pixels), so a value of the width pass lies within 0.1875 (hi - lo) of
// the range [lo, hi] of its input row; `kOvershoot` rounds that up. An upsampled row is a sum of
// four such rows, each at most its upper end times a positive weight or its lower end times a
// negative one. The weights and the sums are float32: their relative errors add up to less than 100
// units of 2^-24 of the largest magnitude, which `kRounding` covers (and 1e-40 covers subnormal
// results). The bounds are computed in double, whose own errors are far smaller.
constexpr double kOvershoot = 0.19, kRounding = 1e-5;

struct RowBounds {
    std::vector<double> low, high;  // of the width pass, per input row
    std::vector<double> upper;      // per output row

    RowBounds(std::int64_t h, std::int64_t out_h)
        : low(static_cast<std::size_t>(h)),
          high(static_cast<std::size_t>(h)),
          upper(static_cast<std::size_t>(out_h)) {}

    // False when the map has NaN, infinite or huge values, for which the bounds do not hold.
    bool compute(const float* map, std::int64_t w, const Axis& ay, const Loops& loops) {
        double largest = 0.0;
        for (std::size_t y = 0; y < low.size(); ++y) {
            const float* row = map + static_cast<std::int64_t>(y) * w;
            float lo = row[0], hi = row[0];
            if (!loops.range(row, w, lo, hi)) return false;
            const double over = kOvershoot * (static_cast<double>(hi) - lo);
            low[y] = lo - over;
            high[y] = hi + over;
            largest = std::max({largest, std::fabs(low[y]), std::fabs(high[y])});
        }
        for (std::size_t y = 0; y < upper.size(); ++y) {
            double sum = kRounding * largest + 1e-40;
            for (std::size_t j = 4 * y; j < 4 * y + 4; ++j) {
                const auto tap = static_cast<std::size_t>(ay.taps[j]);
                const double q = ay.weights[j];
                sum += q * (q > 0.0 ? high[tap] : low[tap]);
            }
            upper[y] = sum;
        }
        return true;
    }
};

void argmax_maps(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                 std::int64_t out_h, std::int64_t out_w, std::int64_t* pos, float* value,
                 const Loops& loops, bool skip_rows) {
    const Axis ay = make_axis(h, out_h);
    const Axis ax = make_axis(w, out_w);
    // The bounds cost about as much as a few output rows: not worth it when there are few of them.
    const bool try_skip = skip_rows && out_h >= h;
    // v0.21: maps are independent; each chunk keeps its own width-pass buffer.
    const std::size_t px = static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
    const std::size_t maps_per_chunk =
        std::max<std::size_t>(1, (std::size_t{1} << 18) / std::max<std::size_t>(1, px));
    detail::parallel_for(
        static_cast<std::size_t>(nk), maps_per_chunk, [&](std::size_t k_lo, std::size_t k_hi) {
            const std::size_t cols = static_cast<std::size_t>(out_w);
            std::vector<float> wide(static_cast<std::size_t>(h) * cols), up(cols);
            std::vector<std::size_t> widened(static_cast<std::size_t>(h),
                                             static_cast<std::size_t>(-1));
            RowBounds bounds(h, out_h);
            // After a map without a clear peak, where the bounds saved little, the next few maps
            // are upsampled in full before the bounds are tried again.
            std::size_t next_try = k_lo;
            for (std::size_t k = k_lo; k < k_hi; ++k) {
                const float* map = maps + k * static_cast<std::size_t>(h * w);
                const auto upsample_row = [&](std::int64_t y) {  // to `up`
                    const std::int64_t* t = &ay.taps[static_cast<std::size_t>(y) * 4];
                    const float* rows[4];
                    for (int j = 0; j < 4; ++j) {
                        const auto r = static_cast<std::size_t>(t[j]);
                        rows[j] = &wide[r * cols];
                        if (widened[r] == k) continue;
                        widened[r] = k;
                        loops.width(map + t[j] * w, ax, out_w, &wide[r * cols]);
                    }
                    loops.height(rows, &ay.weights[static_cast<std::size_t>(y) * 4], out_w,
                                 up.data());
                };
                // A value the map reaches: the maximum of the row with the largest bound.
                const float lowest = -std::numeric_limits<float>::infinity();
                float reached = lowest;
                const bool skip = try_skip && k >= next_try && bounds.compute(map, w, ay, loops);
                std::int64_t skipped = 0;
                if (skip) {
                    const auto top = std::max_element(bounds.upper.begin(), bounds.upper.end());
                    upsample_row(top - bounds.upper.begin());
                    reached = loops.max(up.data(), out_w, lowest);
                }
                std::int64_t best_pos = 0;
                float best = lowest;
                for (std::int64_t y = 0; y < out_h; ++y) {  // height pass fused with the argmax
                    if (skip && bounds.upper[static_cast<std::size_t>(y)] < reached) {
                        ++skipped;
                        continue;
                    }
                    upsample_row(y);
                    if (y == 0) best = up[0];  // also a NaN, which nothing replaces
                    const float m = loops.max(up.data(), out_w, best);
                    if (m > best) {
                        const auto at = std::find(up.begin(), up.end(), m);  // the first maximum
                        best = *at;
                        best_pos = y * out_w + (at - up.begin());
                    }
                }
                if (skip && 4 * skipped < out_h) next_try = k + 16;
                pos[k] = best_pos;
                value[k] = best;
            }
        });
}

constexpr Loops kPortable{taps_in_row, taps_of_rows, row_max, row_range};

}  // namespace

void heatmap_argmax(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                    std::int64_t out_h, std::int64_t out_w, std::int64_t* pos, float* value) {
#ifdef FASTPIPO_X86_DISPATCH
    if (detail::cpu_features().avx2 && detail::cpu_features().fma) {
        argmax_maps(maps, nk, h, w, out_h, out_w, pos, value,
                    Loops{taps_in_row_avx2, taps_of_rows_avx2, row_max_avx2, row_range_avx2}, true);
        return;
    }
#endif
    argmax_maps(maps, nk, h, w, out_h, out_w, pos, value, kPortable, true);
}

namespace detail {
void heatmap_argmax_baseline(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                             std::int64_t out_h, std::int64_t out_w, std::int64_t* pos,
                             float* value) {
    argmax_maps(maps, nk, h, w, out_h, out_w, pos, value, kPortable, false);
}
}  // namespace detail

}  // namespace fastpipo
