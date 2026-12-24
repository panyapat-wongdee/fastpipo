#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastpipo {

struct NearPairs {
    std::vector<std::int64_t> i, j;
    bool complete = true;  // false: more than max_pairs pairs, and i and j hold only some of them
};

// The pairs i < j, j in [first, last), with (x_i - x_j)^2 + (y_i - y_j)^2 <= reach * (size_i +
// size_j), ordered by j, then i. An infinite size is near everything. x, y and size hold at least
// `last` values. The search stops once it has more than `max_pairs` pairs. The rotated NMS computes
// the overlap (in NumPy) of these pairs only.
NearPairs near_pairs(const double* x, const double* y, const double* size, std::size_t first,
                     std::size_t last, double reach,
                     std::size_t max_pairs = static_cast<std::size_t>(-1));

}  // namespace fastpipo
