#include "fastpipo/algorithms/pairwise.hpp"

#include <algorithm>
#include <vector>

#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/geometry/hbb.hpp"

namespace fastpipo {

namespace {
constexpr std::size_t kChunkPairs = std::size_t{1} << 16;  // pairs per chunk of rows
}  // namespace

template <typename T>
void box_iou_matrix(const T* a, std::size_t n, const T* b, std::size_t m, Metric metric,
                    float* out) {
    // One geometry over the rows of a followed by the rows of b.
    std::vector<T> all(4 * (n + m));
    std::copy(a, a + 4 * n, all.begin());
    std::copy(b, b + 4 * m, all.begin() + static_cast<std::ptrdiff_t>(4 * n));
    const HbbGeometry<T> g(all.data(), n + m);
    const std::size_t rows = std::max<std::size_t>(1, kChunkPairs / std::max<std::size_t>(1, m));
    detail::parallel_for(n, rows, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
            for (std::size_t j = 0; j < m; ++j) out[i * m + j] = g.metric_sv(i, n + j, metric);
    });
}

template void box_iou_matrix<float>(const float*, std::size_t, const float*, std::size_t, Metric,
                                    float*);
template void box_iou_matrix<double>(const double*, std::size_t, const double*, std::size_t, Metric,
                                     float*);

}  // namespace fastpipo
