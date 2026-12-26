#include "fastpipo/algorithms/row_tools.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "score_order.hpp"

namespace fastpipo {

bool rows_in_unit_range(const double* boxes, const double* scores, std::size_t n,
                        std::size_t axes) {
    bool ok = true;
    for (std::size_t i = 0; i < n; ++i) {
        const double* lo = boxes + 2 * axes * i;
        const double* hi = lo + axes;
        double size = 1.0;
        for (std::size_t a = 0; a < axes; ++a) {
            ok = ok && lo[a] >= 0.0 && hi[a] <= 1.0 && hi[a] > lo[a];
            size = a == 0
                       ? hi[a] - lo[a]
                       : size * (hi[a] - lo[a]);  // in the reference's order: it may underflow to 0
        }
        ok = ok && size > 0.0 && std::isfinite(scores[i]);
    }
    return ok;
}

ClassCodes first_seen_codes(const std::int64_t* class_ids, std::size_t n) {
    ClassCodes out;
    out.codes.resize(n);
    std::size_t capacity = 16;
    while (capacity < 2 * n) capacity *= 2;
    int shift = 64;
    for (std::size_t c = capacity; c > 1; c /= 2) --shift;
    std::vector<std::int64_t> slot(capacity,
                                   -1);  // open addressing; the code of the class kept there
    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t id = class_ids[i];
        std::size_t at = static_cast<std::size_t>(
            (static_cast<std::uint64_t>(id) * 0x9E3779B97F4A7C15ULL) >> shift);
        while (slot[at] >= 0 && out.classes[static_cast<std::size_t>(slot[at])] != id)
            at = (at + 1) & (capacity - 1);
        if (slot[at] < 0) {
            slot[at] = static_cast<std::int64_t>(out.classes.size());
            out.classes.push_back(id);
        }
        out.codes[i] = slot[at];
    }
    return out;
}

std::vector<std::int64_t> largest_first(const float* scores, std::size_t n, std::size_t k) {
    if (n > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("largest_first: too many scores");
    const auto order =
        detail::stable_score_order<float>(n, [scores](std::size_t i) { return scores[i]; });
    return {order.begin(), order.begin() + static_cast<std::ptrdiff_t>(std::min(n, k))};
}

RowGroups take_groups(const std::int64_t* indptr, std::size_t groups, const std::int64_t* indices,
                      std::size_t total, const std::int64_t* order, std::size_t count) {
    RowGroups out;
    out.indptr.reserve(count + 1);
    out.indptr.push_back(0);
    out.indices.reserve(total);
    for (std::size_t k = 0; k < count; ++k) {
        if (order[k] < 0 || static_cast<std::size_t>(order[k]) >= groups)
            throw std::invalid_argument("take_groups: a group is out of range");
        const std::int64_t lo = indptr[order[k]], hi = indptr[order[k] + 1];
        if (lo < 0 || hi < lo || static_cast<std::size_t>(hi) > total)
            throw std::invalid_argument("take_groups: indptr does not match the indices");
        out.indices.insert(out.indices.end(), indices + lo, indices + hi);
        out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
    }
    return out;
}

}  // namespace fastpipo
