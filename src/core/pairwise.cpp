#include "fastpipo/algorithms/pairwise.hpp"

#include <algorithm>
#include <vector>

#include "fastpipo/detail/cpu.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/geometry/hbb.hpp"
#include "overlap_avx2.hpp"

namespace fastpipo {

namespace {
constexpr std::size_t kChunkPairs = std::size_t{1} << 16;  // pairs per chunk of rows

std::size_t rows_per_chunk(std::size_t m) {
    return std::max<std::size_t>(1, kChunkPairs / std::max<std::size_t>(1, m));
}

#ifdef FASTPIPO_X86_DISPATCH
// The boxes of `b` as columns of doubles (every T converts exactly) with their clamped areas,
// padded with empty boxes to a multiple of four.
struct Columns {
    std::size_t size;  // padded
    std::vector<double> v;

    template <typename T>
    Columns(const T* b, std::size_t m) : size((m + 3) / 4 * 4), v(5 * size, 0.0) {
        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t c = 0; c < 4; ++c) v[c * size + j] = b[4 * j + c];
            v[4 * size + j] = std::max(0.0, v[2 * size + j] - v[j]) *
                              std::max(0.0, v[3 * size + j] - v[size + j]);
        }
    }
};

// metric_sv of box `a` against the first m boxes of `b`.
FASTPIPO_TARGET("avx2")
FASTPIPO_NOINLINE void overlap_row_avx2(const double* a, const Columns& b, std::size_t m, bool iou,
                                        float* out) {
    const double area = std::max(0.0, a[2] - a[0]) * std::max(0.0, a[3] - a[1]);
    const detail::Boxes4 one{_mm256_set1_pd(a[0]), _mm256_set1_pd(a[1]), _mm256_set1_pd(a[2]),
                             _mm256_set1_pd(a[3]), _mm256_set1_pd(area)};
    const double* p = b.v.data();
    const std::size_t s = b.size;
    for (std::size_t j = 0; j < m; j += 4) {
        const detail::Boxes4 four{_mm256_loadu_pd(p + j), _mm256_loadu_pd(p + s + j),
                                  _mm256_loadu_pd(p + 2 * s + j), _mm256_loadu_pd(p + 3 * s + j),
                                  _mm256_loadu_pd(p + 4 * s + j)};
        const __m128 v = _mm256_cvtpd_ps(detail::overlap4(one, four, iou));
        if (j + 4 <= m) {
            _mm_storeu_ps(out + j, v);
        } else {
            float tail[4];
            _mm_storeu_ps(tail, v);
            std::copy(tail, tail + (m - j), out + j);
        }
    }
}
#endif

}  // namespace

template <typename T>
void box_iou_matrix(const T* a, std::size_t n, const T* b, std::size_t m, Metric metric,
                    float* out) {
#ifdef FASTPIPO_X86_DISPATCH
    if (detail::cpu_features().avx2) {
        const Columns columns(b, m);
        detail::parallel_for(n, rows_per_chunk(m), [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i) {
                const T* p = a + 4 * i;
                const double row[4] = {static_cast<double>(p[0]), static_cast<double>(p[1]),
                                       static_cast<double>(p[2]), static_cast<double>(p[3])};
                overlap_row_avx2(row, columns, m, metric == Metric::IoU, out + i * m);
            }
        });
        return;
    }
#endif
    detail::box_iou_matrix_baseline(a, n, b, m, metric, out);
}

namespace detail {
template <typename T>
void box_iou_matrix_baseline(const T* a, std::size_t n, const T* b, std::size_t m, Metric metric,
                             float* out) {
    // One geometry over the rows of a followed by the rows of b.
    std::vector<T> all(4 * (n + m));
    std::copy(a, a + 4 * n, all.begin());
    std::copy(b, b + 4 * m, all.begin() + static_cast<std::ptrdiff_t>(4 * n));
    const HbbGeometry<T> g(all.data(), n + m);
    parallel_for(n, rows_per_chunk(m), [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
            for (std::size_t j = 0; j < m; ++j) out[i * m + j] = g.metric_sv(i, n + j, metric);
    });
}

template void box_iou_matrix_baseline<float>(const float*, std::size_t, const float*, std::size_t,
                                             Metric, float*);
template void box_iou_matrix_baseline<double>(const double*, std::size_t, const double*,
                                              std::size_t, Metric, float*);
}  // namespace detail

template void box_iou_matrix<float>(const float*, std::size_t, const float*, std::size_t, Metric,
                                    float*);
template void box_iou_matrix<double>(const double*, std::size_t, const double*, std::size_t, Metric,
                                     float*);

}  // namespace fastpipo
