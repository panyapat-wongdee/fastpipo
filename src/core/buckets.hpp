#pragma once

// Internal helper shared by the soft-NMS and fusion drivers: input indices grouped by class id.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace fastpipo {
namespace detail {

// Input indices grouped by class id (ascending), each group in input order.
struct Buckets {
    std::vector<std::int64_t> idx;
    std::vector<std::size_t> start;  // bucket b is idx[start[b] .. start[b+1])
};

inline Buckets make_buckets(const std::int64_t* class_ids, std::size_t n) {
    Buckets b;
    b.idx.resize(n);
    std::iota(b.idx.begin(), b.idx.end(), std::int64_t{0});
    if (class_ids != nullptr)
        std::stable_sort(b.idx.begin(), b.idx.end(), [&](std::int64_t x, std::int64_t y) {
            return class_ids[x] < class_ids[y];
        });
    b.start.push_back(0);
    for (std::size_t k = 1; k <= n; ++k)
        if (k == n || (class_ids != nullptr && class_ids[b.idx[k]] != class_ids[b.idx[k - 1]]))
            b.start.push_back(k);
    if (n == 0) b.start = {0};
    return b;
}

}  // namespace detail
}  // namespace fastpipo
