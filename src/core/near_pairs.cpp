#include "fastpipo/algorithms/near_pairs.hpp"

#include <stdexcept>

namespace fastpipo {

NearPairs near_pairs(const double* x, const double* y, const double* size, std::size_t first,
                     std::size_t last, double reach, std::size_t max_pairs) {
    if (first > last) throw std::invalid_argument("near_pairs: first is above last");
    NearPairs out;
    std::vector<std::int64_t> hit(last);
    for (std::size_t j = first; j < last; ++j) {
        const double xj = x[j], yj = y[j], sj = size[j];
        std::size_t count = 0;
        for (std::size_t i = 0; i < j; ++i) {
            const double dx = x[i] - xj, dy = y[i] - yj;
            hit[count] = static_cast<std::int64_t>(i);
            count += static_cast<std::size_t>(dx * dx + dy * dy <= reach * (size[i] + sj));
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
