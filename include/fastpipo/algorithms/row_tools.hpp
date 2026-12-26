// Small steps on the rows of a fusion call that take NumPy a dozen calls each.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastpipo {

// True when every box (`2 * axes` columns: the lower corner, then the upper one) lies in [0, 1],
// has its corners in order and a size above 0, and every score is finite. False for NaN.
bool rows_in_unit_range(const double* boxes, const double* scores, std::size_t n, std::size_t axes);

struct ClassCodes {
    std::vector<std::int64_t> codes;    // n: 0, 1, ... in the order the classes first appear
    std::vector<std::int64_t> classes;  // the class id of each code
};
ClassCodes first_seen_codes(const std::int64_t* class_ids, std::size_t n);

// The rows of the `k` largest scores (all when k >= n), largest first, equal scores by ascending
// row: the head of a stable descending sort. No score may be NaN; n is below 2^32.
std::vector<std::int64_t> largest_first(const float* scores, std::size_t n, std::size_t k);

struct RowGroups {
    std::vector<std::int64_t> indptr, indices;
};
// The groups `order` (`count` of them) of a CSR with `groups` groups, in that order.
RowGroups take_groups(const std::int64_t* indptr, std::size_t groups, const std::int64_t* indices,
                      std::size_t total, const std::int64_t* order, std::size_t count);

}  // namespace fastpipo
