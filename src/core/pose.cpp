#include "fastpipo/decode/pose.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "fastpipo/detail/cpu.hpp"
#include "fastpipo/detail/parallel.hpp"

namespace fastpipo {
namespace {

#if defined(FASTPIPO_X86_DISPATCH) && !defined(_MSC_VER)
#define FASTPIPO_POSE_AVX2 1
#define FASTPIPO_POSE_INLINE __attribute__((always_inline)) inline
#else
#define FASTPIPO_POSE_INLINE inline
#endif

// First maximum of each row in two vectorizable passes: the maximum value (independent lane
// maxima, merged at the end), then the first column holding it (chunks of kLanes compared at once,
// the first chunk with a hit is searched element by element). Equal to the plain `>` scan: the
// maximum is a value, and the first column equal to it is the first maximum. Values are not NaN.
template <typename T, std::size_t kLanes>
FASTPIPO_POSE_INLINE void row_argmax_impl(const T* a, std::size_t rows, std::size_t cols,
                                          std::int64_t* index, T* value) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* row = a + r * cols;
        const std::size_t full = cols / kLanes * kLanes;
        T m = row[0];
        if (full > 0) {
            T lane[kLanes];
            for (std::size_t l = 0; l < kLanes; ++l) lane[l] = row[l];
            for (std::size_t c = kLanes; c < full; c += kLanes)
                for (std::size_t l = 0; l < kLanes; ++l)
                    lane[l] = row[c + l] > lane[l] ? row[c + l] : lane[l];
            m = lane[0];
            for (std::size_t l = 1; l < kLanes; ++l) m = lane[l] > m ? lane[l] : m;
        }
        for (std::size_t c = full; c < cols; ++c) m = row[c] > m ? row[c] : m;
        std::size_t at = 0;
        std::size_t c = 0;
        for (; c < full; c += kLanes) {
            int hit = 0;
            for (std::size_t l = 0; l < kLanes; ++l) hit |= row[c + l] == m;
            if (hit) break;
        }
        while (row[c] != m) ++c;  // the maximum exists in the row, so this stops
        at = c;
        index[r] = static_cast<std::int64_t>(at);
        value[r] = m;
    }
}

// row_argmax_finite: per row, the maximum and the NaN / inf check in one read (independent lane
// maxima; a value is bad when |v| > max or v is NaN), then the first column equal to the maximum,
// searched in the row that pass 1 just brought into L1. Equal to the plain `>` scan: the maximum is
// a value, and the first column equal to it (`-0.0 == 0.0`) is the first maximum. The value
// written is the element at that column.
template <typename T, std::size_t kLanes>
bool row_argmax_finite_impl(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                            T* value) {
    constexpr T kMax = std::numeric_limits<T>::max();
    const std::size_t full = cols / kLanes * kLanes;
    for (std::size_t r = 0; r < rows; ++r) {
        const T* row = a + r * cols;
        T m = row[0];
        bool bad = false;
        if (full > 0) {
            T lane[kLanes];
            bool lane_bad[kLanes];
            for (std::size_t l = 0; l < kLanes; ++l) {
                lane[l] = row[l];
                lane_bad[l] = !(std::fabs(row[l]) <= kMax);
            }
            for (std::size_t c = kLanes; c < full; c += kLanes)
                for (std::size_t l = 0; l < kLanes; ++l) {
                    const T v = row[c + l];
                    lane[l] = v > lane[l] ? v : lane[l];
                    lane_bad[l] = lane_bad[l] | !(std::fabs(v) <= kMax);
                }
            m = lane[0];
            for (std::size_t l = 0; l < kLanes; ++l) {
                m = lane[l] > m ? lane[l] : m;
                bad = bad || lane_bad[l];
            }
        }
        for (std::size_t c = full; c < cols; ++c) {
            const T v = row[c];
            m = v > m ? v : m;
            bad = bad || !(std::fabs(v) <= kMax);
        }
        if (bad || !(std::fabs(m) <= kMax)) return false;
        std::size_t c = 0;
        for (; c < full; c += kLanes) {
            int hit = 0;
            for (std::size_t l = 0; l < kLanes; ++l) hit |= row[c + l] == m;
            if (hit) break;
        }
        while (row[c] != m) ++c;  // the maximum exists in the row, so this stops
        index[r] = static_cast<std::int64_t>(c);
        value[r] = row[c];
    }
    return true;
}

#ifdef FASTPIPO_X86_DISPATCH
inline unsigned first_bit(unsigned mask) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long at;
    _BitScanForward(&at, mask);
    return static_cast<unsigned>(at);
#else
    return static_cast<unsigned>(__builtin_ctz(mask));
#endif
}

// AVX2 intrinsics of the same two steps (comparisons and max only, so the result is the
// baseline's). Four accumulators hide the latency of vmaxps; `_CMP_NLE_UQ` is true for NaN and
// for |v| > max, which is the bad test of the baseline.
template <bool kCheck>
FASTPIPO_TARGET("avx2")
FASTPIPO_NOINLINE bool row_argmax_finite_avx2(const float* a, std::size_t rows, std::size_t cols,
                                              std::int64_t* index, float* value) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vmax = _mm256_set1_ps(std::numeric_limits<float>::max());
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row = a + r * cols;
        float m = row[0];
        __m256 bad = _mm256_setzero_ps();
        std::size_t c = 0;
        if (cols >= 32) {
            __m256 m0 = _mm256_loadu_ps(row), m1 = _mm256_loadu_ps(row + 8);
            __m256 m2 = _mm256_loadu_ps(row + 16), m3 = _mm256_loadu_ps(row + 24);
            bad = _mm256_or_ps(
                _mm256_or_ps(_mm256_cmp_ps(_mm256_and_ps(m0, absmask), vmax, _CMP_NLE_UQ),
                             _mm256_cmp_ps(_mm256_and_ps(m1, absmask), vmax, _CMP_NLE_UQ)),
                _mm256_or_ps(_mm256_cmp_ps(_mm256_and_ps(m2, absmask), vmax, _CMP_NLE_UQ),
                             _mm256_cmp_ps(_mm256_and_ps(m3, absmask), vmax, _CMP_NLE_UQ)));
            for (c = 32; c + 32 <= cols; c += 32) {
                const __m256 x0 = _mm256_loadu_ps(row + c), x1 = _mm256_loadu_ps(row + c + 8);
                const __m256 x2 = _mm256_loadu_ps(row + c + 16), x3 = _mm256_loadu_ps(row + c + 24);
                m0 = _mm256_max_ps(m0, x0);
                m1 = _mm256_max_ps(m1, x1);
                m2 = _mm256_max_ps(m2, x2);
                m3 = _mm256_max_ps(m3, x3);
                bad = _mm256_or_ps(
                    bad,
                    _mm256_or_ps(
                        _mm256_or_ps(_mm256_cmp_ps(_mm256_and_ps(x0, absmask), vmax, _CMP_NLE_UQ),
                                     _mm256_cmp_ps(_mm256_and_ps(x1, absmask), vmax, _CMP_NLE_UQ)),
                        _mm256_or_ps(
                            _mm256_cmp_ps(_mm256_and_ps(x2, absmask), vmax, _CMP_NLE_UQ),
                            _mm256_cmp_ps(_mm256_and_ps(x3, absmask), vmax, _CMP_NLE_UQ))));
            }
            for (; c + 8 <= cols; c += 8) {
                const __m256 x = _mm256_loadu_ps(row + c);
                m0 = _mm256_max_ps(m0, x);
                bad =
                    _mm256_or_ps(bad, _mm256_cmp_ps(_mm256_and_ps(x, absmask), vmax, _CMP_NLE_UQ));
            }
            const __m256 mm = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            __m128 h = _mm_max_ps(_mm256_castps256_ps128(mm), _mm256_extractf128_ps(mm, 1));
            h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
            m = _mm_cvtss_f32(h);
        }
        bool scalar_bad = _mm256_movemask_ps(bad) != 0;
        for (; c < cols; ++c) {
            const float v = row[c];
            m = v > m ? v : m;
            scalar_bad = scalar_bad || !(std::fabs(v) <= std::numeric_limits<float>::max());
        }
        if constexpr (kCheck) {
            if (scalar_bad || !(std::fabs(m) <= std::numeric_limits<float>::max())) return false;
        }
        const __m256 vm = _mm256_set1_ps(m);
        std::size_t at = 0;
        for (; at + 8 <= cols; at += 8) {
            const unsigned mask = static_cast<unsigned>(
                _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + at), vm, _CMP_EQ_OQ)));
            if (mask) {
                at += first_bit(mask);
                break;
            }
        }
        while (row[at] != m) ++at;  // the maximum exists in the row, so this stops
        index[r] = static_cast<std::int64_t>(at);
        value[r] = row[at];
    }
    return true;
}

template <bool kCheck>
FASTPIPO_TARGET("avx2")
FASTPIPO_NOINLINE bool row_argmax_finite_avx2(const double* a, std::size_t rows, std::size_t cols,
                                              std::int64_t* index, double* value) {
    const __m256d absmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256d vmax = _mm256_set1_pd(std::numeric_limits<double>::max());
    for (std::size_t r = 0; r < rows; ++r) {
        const double* row = a + r * cols;
        double m = row[0];
        __m256d bad = _mm256_setzero_pd();
        std::size_t c = 0;
        if (cols >= 16) {
            __m256d m0 = _mm256_loadu_pd(row), m1 = _mm256_loadu_pd(row + 4);
            __m256d m2 = _mm256_loadu_pd(row + 8), m3 = _mm256_loadu_pd(row + 12);
            bad = _mm256_or_pd(
                _mm256_or_pd(_mm256_cmp_pd(_mm256_and_pd(m0, absmask), vmax, _CMP_NLE_UQ),
                             _mm256_cmp_pd(_mm256_and_pd(m1, absmask), vmax, _CMP_NLE_UQ)),
                _mm256_or_pd(_mm256_cmp_pd(_mm256_and_pd(m2, absmask), vmax, _CMP_NLE_UQ),
                             _mm256_cmp_pd(_mm256_and_pd(m3, absmask), vmax, _CMP_NLE_UQ)));
            for (c = 16; c + 16 <= cols; c += 16) {
                const __m256d x0 = _mm256_loadu_pd(row + c), x1 = _mm256_loadu_pd(row + c + 4);
                const __m256d x2 = _mm256_loadu_pd(row + c + 8), x3 = _mm256_loadu_pd(row + c + 12);
                m0 = _mm256_max_pd(m0, x0);
                m1 = _mm256_max_pd(m1, x1);
                m2 = _mm256_max_pd(m2, x2);
                m3 = _mm256_max_pd(m3, x3);
                bad = _mm256_or_pd(
                    bad,
                    _mm256_or_pd(
                        _mm256_or_pd(_mm256_cmp_pd(_mm256_and_pd(x0, absmask), vmax, _CMP_NLE_UQ),
                                     _mm256_cmp_pd(_mm256_and_pd(x1, absmask), vmax, _CMP_NLE_UQ)),
                        _mm256_or_pd(
                            _mm256_cmp_pd(_mm256_and_pd(x2, absmask), vmax, _CMP_NLE_UQ),
                            _mm256_cmp_pd(_mm256_and_pd(x3, absmask), vmax, _CMP_NLE_UQ))));
            }
            for (; c + 4 <= cols; c += 4) {
                const __m256d x = _mm256_loadu_pd(row + c);
                m0 = _mm256_max_pd(m0, x);
                bad =
                    _mm256_or_pd(bad, _mm256_cmp_pd(_mm256_and_pd(x, absmask), vmax, _CMP_NLE_UQ));
            }
            const __m256d mm = _mm256_max_pd(_mm256_max_pd(m0, m1), _mm256_max_pd(m2, m3));
            __m128d h = _mm_max_pd(_mm256_castpd256_pd128(mm), _mm256_extractf128_pd(mm, 1));
            h = _mm_max_sd(h, _mm_unpackhi_pd(h, h));
            m = _mm_cvtsd_f64(h);
        }
        bool scalar_bad = _mm256_movemask_pd(bad) != 0;
        for (; c < cols; ++c) {
            const double v = row[c];
            m = v > m ? v : m;
            scalar_bad = scalar_bad || !(std::fabs(v) <= std::numeric_limits<double>::max());
        }
        if constexpr (kCheck) {
            if (scalar_bad || !(std::fabs(m) <= std::numeric_limits<double>::max())) return false;
        }
        const __m256d vm = _mm256_set1_pd(m);
        std::size_t at = 0;
        for (; at + 4 <= cols; at += 4) {
            const unsigned mask = static_cast<unsigned>(
                _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(row + at), vm, _CMP_EQ_OQ)));
            if (mask) {
                at += first_bit(mask);
                break;
            }
        }
        while (row[at] != m) ++at;  // the maximum exists in the row, so this stops
        index[r] = static_cast<std::int64_t>(at);
        value[r] = row[at];
    }
    return true;
}
#endif

// row_argmax: the AVX2 kernel above without the check (inf is allowed there, NaN is excluded by the
// callers), else the portable two-pass loop.
template <typename T, std::size_t kLanes>
void row_argmax_fast_dispatch(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                              T* value) {
#ifdef FASTPIPO_X86_DISPATCH
    if (cols > 0 && detail::cpu_features().avx2) {
        row_argmax_finite_avx2<false>(a, rows, cols, index, value);
        return;
    }
#endif
    row_argmax_impl<T, kLanes>(a, rows, cols, index, value);
}

template <typename T, std::size_t kLanes>
bool row_argmax_finite_dispatch(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                                T* value) {
    if (cols == 0) return true;
#ifdef FASTPIPO_X86_DISPATCH
    if (detail::cpu_features().avx2)
        return row_argmax_finite_avx2<true>(a, rows, cols, index, value);
#endif
    return row_argmax_finite_impl<T, kLanes>(a, rows, cols, index, value);
}

// Index of position `i` (any integer) in a line of n samples extended by scipy's "reflect" mode.
inline std::size_t fold(std::int64_t i, std::int64_t n) {
    const std::int64_t period = 2 * n;
    std::int64_t t = i % period;
    if (t < 0) t += period;
    return static_cast<std::size_t>(t >= n ? period - 1 - t : t);
}

// Along the rows: out[y] = in[y] * w0, then the pairs (row y - j, row y + j) from the outermost j
// to the nearest, per x in scipy's order. `lines[i]` is the reflect index of extended row i -
// radius.
FASTPIPO_POSE_INLINE void blur_rows(const float* in, float* out, std::size_t h, std::size_t w,
                                    const double* weights, std::size_t radius,
                                    const std::vector<std::size_t>& lines,
                                    std::vector<double>& acc) {
    acc.resize(w);
    for (std::size_t y = 0; y < h; ++y) {
        const float* centre = in + y * w;
        for (std::size_t x = 0; x < w; ++x) acc[x] = static_cast<double>(centre[x]) * weights[0];
        for (std::size_t j = radius; j >= 1; --j) {
            const float* up = in + lines[y + radius - j] * w;
            const float* down = in + lines[y + radius + j] * w;
            const double wj = weights[j];
            for (std::size_t x = 0; x < w; ++x)
                acc[x] += (static_cast<double>(up[x]) + static_cast<double>(down[x])) * wj;
        }
        float* dst = out + y * w;
        for (std::size_t x = 0; x < w; ++x) dst[x] = static_cast<float>(acc[x]);
    }
}

// The same along the rows of a line: the line is extended once into `line` (doubles), then the taps
// run in the same order as above.
FASTPIPO_POSE_INLINE void blur_columns(const float* in, float* out, std::size_t h, std::size_t w,
                                       const double* weights, std::size_t radius,
                                       const std::vector<std::size_t>& columns,
                                       std::vector<double>& line, std::vector<double>& acc) {
    line.resize(w + 2 * radius);
    acc.resize(w);
    for (std::size_t y = 0; y < h; ++y) {
        const float* row = in + y * w;
        for (std::size_t i = 0; i < w + 2 * radius; ++i)
            line[i] = static_cast<double>(row[columns[i]]);
        for (std::size_t x = 0; x < w; ++x) acc[x] = line[x + radius] * weights[0];
        for (std::size_t j = radius; j >= 1; --j) {
            const double wj = weights[j];
            const double* left = line.data() + (radius - j);
            const double* right = line.data() + (radius + j);
            for (std::size_t x = 0; x < w; ++x) acc[x] += (left[x] + right[x]) * wj;
        }
        float* dst = out + y * w;
        for (std::size_t x = 0; x < w; ++x) dst[x] = static_cast<float>(acc[x]);
    }
}

// The index inside [0, n) of every row or column of an axis extended by `radius` on both sides.
std::vector<std::size_t> reflected(std::size_t n, std::size_t radius) {
    std::vector<std::size_t> at(n + 2 * radius);
    for (std::size_t i = 0; i < at.size(); ++i)
        at[i] = fold(static_cast<std::int64_t>(i) - static_cast<std::int64_t>(radius),
                     static_cast<std::int64_t>(n));
    return at;
}

FASTPIPO_POSE_INLINE void gaussian_impl(const float* in, float* out, std::size_t maps,
                                        std::size_t h, std::size_t w, const double* weights,
                                        std::size_t radius) {
    std::vector<float> mid(h * w);
    std::vector<double> line, acc;
    const std::vector<std::size_t> lines = reflected(h, radius), columns = reflected(w, radius);
    for (std::size_t m = 0; m < maps; ++m) {
        const float* src = in + m * h * w;
        float* dst = out + m * h * w;
        if (radius == 0) {
            for (std::size_t i = 0; i < h * w; ++i) {
                const double v = static_cast<double>(src[i]) * weights[0];
                mid[i] = static_cast<float>(v);
            }
            for (std::size_t i = 0; i < h * w; ++i)
                dst[i] = static_cast<float>(static_cast<double>(mid[i]) * weights[0]);
            continue;
        }
        blur_rows(src, mid.data(), h, w, weights, radius, lines, acc);
        blur_columns(mid.data(), dst, h, w, weights, radius, columns, line, acc);
    }
}

#ifdef FASTPIPO_POSE_AVX2
// One output row: centre * w0, then (up[j] + down[j]) * wj from j = radius to 1, per column. The
// sums of 16 columns stay in registers over every tap. The operations and their order are those of
// blur_rows, without FMA, so the bits are the same.
FASTPIPO_TARGET("avx2")
void blur_row_avx2(const double* centre, const double* const* up, const double* const* down,
                   const double* weights, std::size_t radius, std::size_t w, float* dst) {
    std::size_t x = 0;
    for (; x + 16 <= w; x += 16) {
        const __m256d w0 = _mm256_set1_pd(weights[0]);
        __m256d acc[4];
        for (int b = 0; b < 4; ++b) acc[b] = _mm256_mul_pd(_mm256_loadu_pd(centre + x + 4 * b), w0);
        for (std::size_t j = radius; j >= 1; --j) {
            const __m256d wj = _mm256_set1_pd(weights[j]);
            const double* u = up[j] + x;
            const double* d = down[j] + x;
            for (int b = 0; b < 4; ++b)
                acc[b] = _mm256_add_pd(
                    acc[b],
                    _mm256_mul_pd(
                        _mm256_add_pd(_mm256_loadu_pd(u + 4 * b), _mm256_loadu_pd(d + 4 * b)), wj));
        }
        for (int b = 0; b < 4; ++b) _mm_storeu_ps(dst + x + 4 * b, _mm256_cvtpd_ps(acc[b]));
    }
    for (; x < w; ++x) {
        double acc = centre[x] * weights[0];
        for (std::size_t j = radius; j >= 1; --j) acc += (up[j][x] + down[j][x]) * weights[j];
        dst[x] = static_cast<float>(acc);
    }
}

// gaussian_impl for radius >= 1 with the rows converted to double once per map and per axis.
FASTPIPO_TARGET("avx2")
void gaussian_avx2(const float* in, float* out, std::size_t maps, std::size_t h, std::size_t w,
                   const double* weights, std::size_t radius) {
    const std::vector<std::size_t> lines = reflected(h, radius), columns = reflected(w, radius);
    std::vector<double> image(h * w), line(w + 2 * radius);
    std::vector<float> mid(w * h);
    std::vector<const double*> up(radius + 1), down(radius + 1);
    for (std::size_t m = 0; m < maps; ++m) {
        const float* src = in + m * h * w;
        for (std::size_t i = 0; i < h * w; ++i) image[i] = static_cast<double>(src[i]);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t j = 1; j <= radius; ++j) {
                up[j] = &image[lines[y + radius - j] * w];
                down[j] = &image[lines[y + radius + j] * w];
            }
            blur_row_avx2(&image[y * w], up.data(), down.data(), weights, radius, w, &mid[y * w]);
        }
        for (std::size_t j = 1; j <= radius; ++j) {
            up[j] = &line[radius - j];
            down[j] = &line[radius + j];
        }
        for (std::size_t y = 0; y < h; ++y) {
            const float* row = &mid[y * w];
            for (std::size_t i = 0; i < line.size(); ++i)
                line[i] = static_cast<double>(row[columns[i]]);
            blur_row_avx2(&line[radius], up.data(), down.data(), weights, radius, w,
                          out + (m * h + y) * w);
        }
    }
}
#endif

}  // namespace

void gaussian_reflect(const float* in, float* out, std::size_t maps, std::size_t h, std::size_t w,
                      const double* weights, std::size_t radius) {
    // v0.21: maps are independent; chunks of maps run on the pool, the CPU dispatch is decided
    // once before.
#ifdef FASTPIPO_POSE_AVX2
    const bool avx2 = radius >= 1 && detail::cpu_features().avx2;
#endif
    const std::size_t plane = h * w;
    const std::size_t per_chunk =
        std::max<std::size_t>(1, (std::size_t{1} << 15) / std::max<std::size_t>(1, plane));
    detail::parallel_for(maps, per_chunk, [&](std::size_t lo, std::size_t hi) {
        const float* src = in + lo * plane;
        float* dst = out + lo * plane;
#ifdef FASTPIPO_POSE_AVX2
        if (avx2) {
            gaussian_avx2(src, dst, hi - lo, h, w, weights, radius);
            return;
        }
#endif
        gaussian_impl(src, dst, hi - lo, h, w, weights, radius);
    });
}

void gaussian_reflect_at(const float* in, std::size_t h, std::size_t w, const double* weights,
                         std::size_t radius, const std::int64_t* at, std::size_t count,
                         float* out) {
    const std::vector<std::size_t> lines = reflected(h, radius), columns = reflected(w, radius);
    // The first pass of a pixel (y, x) is needed at the columns x - radius to x + radius of row y.
    // It is kept for the last kRows rows of the current map: line r of `mid` belongs to row_of[r],
    // and an entry is valid when its stamp is the line's current one.
    constexpr std::size_t kRows = 3;  // the pixels around one keypoint lie on three rows
    const std::size_t length = w + 2 * radius;
    std::vector<double> mid(kRows * length);
    std::vector<std::size_t> stamp(kRows * length, 0);
    std::size_t row_of[kRows] = {}, line_stamp[kRows] = {}, last_stamp = 0, next = 0;
    std::int64_t map = -1;
    for (std::size_t q = 0; q < count; ++q) {
        const auto y = static_cast<std::size_t>(at[3 * q + 1]);
        const auto x = static_cast<std::size_t>(at[3 * q + 2]);
        if (at[3 * q] != map) {
            map = at[3 * q];
            std::fill(line_stamp, line_stamp + kRows, std::size_t{0});
        }
        std::size_t r = 0;
        while (r < kRows && !(line_stamp[r] != 0 && row_of[r] == y)) ++r;
        if (r == kRows) {
            r = next;
            next = (next + 1) % kRows;
            row_of[r] = y;
            line_stamp[r] = ++last_stamp;
        }
        const float* src = in + static_cast<std::size_t>(map) * h * w;
        double* line = &mid[r * length];
        std::size_t* valid = &stamp[r * length];
        for (std::size_t c = x; c <= x + 2 * radius; ++c) {
            if (valid[c] == line_stamp[r]) continue;
            valid[c] = line_stamp[r];
            const auto tap = [&](std::size_t row) {
                return static_cast<double>(src[lines[row] * w + columns[c]]);
            };
            double acc = tap(y + radius) * weights[0];
            for (std::size_t j = radius; j >= 1; --j)
                acc += (tap(y + radius - j) + tap(y + radius + j)) * weights[j];
            line[c] = static_cast<double>(static_cast<float>(acc));
        }
        const double* centre = line + x + radius;
        double acc = centre[0] * weights[0];
        for (std::size_t j = radius; j >= 1; --j)
            acc += (*(centre - j) + *(centre + j)) * weights[j];
        out[q] = static_cast<float>(acc);
    }
}

bool row_argmax_finite(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                       float* value) {
    return row_argmax_finite_dispatch<float, 16>(a, rows, cols, index, value);
}

bool row_argmax_finite(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                       double* value) {
    return row_argmax_finite_dispatch<double, 8>(a, rows, cols, index, value);
}

namespace detail {
void gaussian_reflect_baseline(const float* in, float* out, std::size_t maps, std::size_t h,
                               std::size_t w, const double* weights, std::size_t radius) {
    gaussian_impl(in, out, maps, h, w, weights, radius);
}

bool row_argmax_finite_baseline(const float* a, std::size_t rows, std::size_t cols,
                                std::int64_t* index, float* value) {
    return cols == 0 || row_argmax_finite_impl<float, 16>(a, rows, cols, index, value);
}

bool row_argmax_finite_baseline(const double* a, std::size_t rows, std::size_t cols,
                                std::int64_t* index, double* value) {
    return cols == 0 || row_argmax_finite_impl<double, 8>(a, rows, cols, index, value);
}
void row_argmax_baseline(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                         float* value) {
    row_argmax_impl<float, 16>(a, rows, cols, index, value);
}

void row_argmax_baseline(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                         double* value) {
    row_argmax_impl<double, 8>(a, rows, cols, index, value);
}
}  // namespace detail

void row_argmax(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                float* value) {
    row_argmax_fast_dispatch<float, 16>(a, rows, cols, index, value);
}

void row_argmax(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                double* value) {
    row_argmax_fast_dispatch<double, 8>(a, rows, cols, index, value);
}

namespace {

// 1 when the value is NaN or infinite, in the unsigned type of T's size, so that the loop
// vectorizes.
inline std::uint32_t not_finite(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return static_cast<std::uint32_t>((bits & 0x7f800000u) == 0x7f800000u);
}
inline std::uint64_t not_finite(double v) {
    std::uint64_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return static_cast<std::uint64_t>((bits & 0x7ff0000000000000ull) == 0x7ff0000000000000ull);
}

template <typename T>
bool flip_average_impl(const T* maps, const T* flipped, const FlipShape& s,
                       const std::int64_t* partner, bool mirror, bool shift, T* out) {
    const std::size_t cols = s.cols, plane = s.rows * cols;
    for (std::size_t n = 0; n < s.people; ++n)
        for (std::size_t k = 0; k < s.joints; ++k) {
            decltype(not_finite(T{})) bad = 0;
            for (std::size_t r = 0; r < s.rows; ++r) {
                const std::size_t row = r * cols;
                const T* a = maps + (n * s.joints + k) * plane + row;
                const T* b =
                    flipped + (n * s.joints + static_cast<std::size_t>(partner[k])) * plane + row;
                T* o = out + (n * s.joints + k) * plane + row;
                for (std::size_t c = 0; c < cols; ++c) bad |= not_finite(a[c]) | not_finite(b[c]);
                if (!mirror) {
                    for (std::size_t c = 0; c < cols; ++c) o[c] = (a[c] + b[c]) * T(0.5);
                } else if (!shift) {
                    const T* last = b + cols - 1;
                    for (std::size_t c = 0; c < cols; ++c) o[c] = (a[c] + *(last - c)) * T(0.5);
                } else {
                    const T* last = b + cols;
                    o[0] = (a[0] + b[cols - 1]) * T(0.5);
                    for (std::size_t c = 1; c < cols; ++c) o[c] = (a[c] + *(last - c)) * T(0.5);
                }
            }
            if (bad) return false;
        }
    return true;
}

}  // namespace

bool flip_average(const float* maps, const float* flipped, FlipShape shape,
                  const std::int64_t* partner, bool mirror, bool shift, float* out) {
    return flip_average_impl(maps, flipped, shape, partner, mirror, shift, out);
}
bool flip_average(const double* maps, const double* flipped, FlipShape shape,
                  const std::int64_t* partner, bool mirror, bool shift, double* out) {
    return flip_average_impl(maps, flipped, shape, partner, mirror, shift, out);
}

}  // namespace fastpipo
