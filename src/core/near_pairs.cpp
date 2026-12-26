#include "fastpipo/algorithms/near_pairs.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fastpipo {
namespace {

constexpr std::size_t kBinnedMin = 256;  // fewer points: the bins cost more than they save

// The points [0, n) in bins of equal width along x, ascending in every bin. The class offset of the
// decoders puts every class in its own range of x, so that a point has few others within its reach
// along x.
struct Bins {
    std::size_t count = 0;  // 0: no bins, every point has to be tested
    double low = 0.0, scale = 0.0;
    std::vector<std::size_t> start;
    std::vector<std::int64_t> points;

    Bins(const double* x, std::size_t n) {
        if (n < kBinnedMin) return;
        const auto [least, most] = std::minmax_element(x, x + n);
        const std::size_t bins = n / 4;
        low = *least;
        scale = static_cast<double>(bins) / (*most - low);
        if (!std::isfinite(scale)) return;  // one x, or a value that is not finite
        count = bins;
        start.assign(count + 1, 0);
        for (std::size_t i = 0; i < n; ++i) ++start[of(x[i]) + 1];
        for (std::size_t b = 0; b < count; ++b) start[b + 1] += start[b];
        std::vector<std::size_t> fill(start.begin(), start.end() - 1);
        points.resize(n);
        for (std::size_t i = 0; i < n; ++i) points[fill[of(x[i])]++] = static_cast<std::int64_t>(i);
    }

    // Never decreases with v, so that the points of [a, b] are in the bins of(a) to of(b).
    std::size_t of(double v) const {
        const double at = (v - low) * scale;
        if (!(at > 0.0)) return 0;
        return at >= static_cast<double>(count) ? count - 1 : static_cast<std::size_t>(at);
    }
};

}  // namespace

NearPairs near_pairs(const double* x, const double* y, const double* size, std::size_t first,
                     std::size_t last, double reach, std::size_t max_pairs) {
    if (first > last) throw std::invalid_argument("near_pairs: first is above last");
    NearPairs out;
    if (first == last) return out;
    std::vector<std::int64_t> hit(last);
    const Bins bins(x, last);
    const double largest = *std::max_element(size, size + last);
    for (std::size_t j = first; j < last; ++j) {
        const double xj = x[j], yj = y[j], sj = size[j];
        std::size_t count = 0;
        const auto test = [&](std::size_t i) {
            const double dx = x[i] - xj, dy = y[i] - yj;
            hit[count] = static_cast<std::int64_t>(i);
            count += static_cast<std::size_t>(dx * dx + dy * dy <= reach * (size[i] + sj));
        };
        // no point is near j from further along x than this (the margin is far above the rounding)
        const double span = std::sqrt(reach * (largest + sj)) * (1.0 + 1e-9);
        std::size_t from = 0, to = last;
        if (bins.count > 0 && std::isfinite(span)) {
            const double margin = 1e-9 * (std::abs(xj) + span);
            from = bins.start[bins.of(xj - span - margin)];
            to = bins.start[bins.of(xj + span + margin) + 1];
        }
        if (to - from < j / 4) {
            for (std::size_t at = from; at < to; ++at) {
                const auto i = static_cast<std::size_t>(bins.points[at]);
                if (i < j) test(i);
            }
            std::sort(hit.begin(), hit.begin() + static_cast<std::ptrdiff_t>(count));
        } else {
            for (std::size_t i = 0; i < j; ++i) test(i);
        }
        out.i.insert(out.i.end(), hit.begin(), hit.begin() + static_cast<std::ptrdiff_t>(count));
        out.j.insert(out.j.end(), count, static_cast<std::int64_t>(j));
        if (out.i.size() > max_pairs) {
            out.complete = false;
            return out;
        }
    }
    return out;
}

}  // namespace fastpipo
