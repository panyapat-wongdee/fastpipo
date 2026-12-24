#include "fastpipo/algorithms/rtmlib_nms.hpp"

#include <algorithm>
#include <cmath>

#include "checks.hpp"
#include "fastpipo/spatial/grid.hpp"

namespace fastpipo {
namespace {

constexpr std::size_t kGridMinRows = 256;  // measured on the benchmark machine

// The boxes grown by one pixel on every side, for the grid; empty when some box cannot be indexed.
// The overlap width is above 0 only when x2 > x1' - 1, so such a pair always touches after growing.
// A box without a finite positive area could suppress a distant one through a NaN overlap, and one
// that is not wider after growing (large float32 coordinates) is not in the grid.
template <typename T>
std::vector<T> grown_boxes(const std::vector<T>& x1, const std::vector<T>& y1,
                           const std::vector<T>& x2, const std::vector<T>& y2,
                           const std::vector<T>& area) {
    const std::size_t n = x1.size();
    std::vector<T> grown(4 * n);
    for (std::size_t p = 0; p < n; ++p) {
        T* g = &grown[4 * p];
        g[0] = x1[p] - 1;
        g[1] = y1[p] - 1;
        g[2] = x2[p] + 1;
        g[3] = y2[p] + 1;
        if (!(x2[p] >= x1[p] && y2[p] >= y1[p] && area[p] > T(0) && std::isfinite(area[p]) &&
              g[2] > g[0] && g[3] > g[1]))
            return {};
    }
    return grown;
}

}  // namespace

template <typename T>
std::vector<std::int64_t> rtmlib_nms(const T* boxes, const std::int64_t* order, std::size_t n,
                                     T threshold, PairSearch search) {
    detail::require_permutation(order, n, "order");
    std::vector<std::int64_t> keep;
    if (n == 0) return keep;
    std::vector<T> x1(n), y1(n), x2(n), y2(n), area(n);
    for (std::size_t p = 0; p < n; ++p) {
        const T* b = boxes + 4 * static_cast<std::size_t>(order[p]);
        x1[p] = b[0];
        y1[p] = b[1];
        x2[p] = b[2];
        y2[p] = b[3];
        area[p] = (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
    }
    std::vector<unsigned char> suppressed(n, 0);
    const auto visit = [&](std::size_t p, std::size_t q) {
        if (suppressed[q]) return;
        const T xx1 = std::max(x1[p], x1[q]);
        const T yy1 = std::max(y1[p], y1[q]);
        const T xx2 = std::min(x2[p], x2[q]);
        const T yy2 = std::min(y2[p], y2[q]);
        const T w = std::max(T(0), xx2 - xx1 + 1);
        const T h = std::max(T(0), yy2 - yy1 + 1);
        const T inter = w * h;
        const T ovr = inter / (area[p] + area[q] - inter);
        if (!(ovr <= threshold)) suppressed[q] = 1;
    };
    std::vector<T> grown;
    if (threshold >= T(0) &&
        (search == PairSearch::Grid || (search == PairSearch::Auto && n >= kGridMinRows)))
        grown = grown_boxes(x1, y1, x2, y2, area);
    if (!grown.empty()) {
        UniformGrid<T> grid(grown.data(), n);
        for (std::size_t p = 0; p < n; ++p) {
            if (suppressed[p]) continue;
            keep.push_back(order[p]);
            grid.for_each_candidate(p, [&](std::size_t q) { visit(p, q); });
        }
        return keep;
    }
    for (std::size_t p = 0; p < n; ++p) {
        if (suppressed[p]) continue;
        keep.push_back(order[p]);
        for (std::size_t q = p + 1; q < n; ++q) visit(p, q);
    }
    return keep;
}

template std::vector<std::int64_t> rtmlib_nms<float>(const float*, const std::int64_t*, std::size_t,
                                                     float, PairSearch);
template std::vector<std::int64_t> rtmlib_nms<double>(const double*, const std::int64_t*,
                                                      std::size_t, double, PairSearch);

}  // namespace fastpipo
