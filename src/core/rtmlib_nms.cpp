#include "fastpipo/algorithms/rtmlib_nms.hpp"

#include <algorithm>

#include "checks.hpp"

namespace fastpipo {

template <typename T>
std::vector<std::int64_t> rtmlib_nms(const T* boxes, const std::int64_t* order, std::size_t n,
                                     T threshold) {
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
    for (std::size_t p = 0; p < n; ++p) {
        if (suppressed[p]) continue;
        keep.push_back(order[p]);
        for (std::size_t q = p + 1; q < n; ++q) {
            if (suppressed[q]) continue;
            const T xx1 = std::max(x1[p], x1[q]);
            const T yy1 = std::max(y1[p], y1[q]);
            const T xx2 = std::min(x2[p], x2[q]);
            const T yy2 = std::min(y2[p], y2[q]);
            const T w = std::max(T(0), xx2 - xx1 + 1);
            const T h = std::max(T(0), yy2 - yy1 + 1);
            const T inter = w * h;
            const T ovr = inter / (area[p] + area[q] - inter);
            if (!(ovr <= threshold)) suppressed[q] = 1;
        }
    }
    return keep;
}

template std::vector<std::int64_t> rtmlib_nms<float>(const float*, const std::int64_t*, std::size_t,
                                                     float);
template std::vector<std::int64_t> rtmlib_nms<double>(const double*, const std::int64_t*,
                                                      std::size_t, double);

}  // namespace fastpipo
