#pragma once

// Internal helper shared by the merge, soft-NMS and fusion drivers: input indices grouped by class
// id.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace fastpipo {
namespace detail {

// The indices 0..n-1 by ascending class id, equal ids in input order. Class ids are mostly small
// numbers, so they are counted; ids that spread over a wide range are sorted (v0.24).
inline std::vector<std::int64_t> group_by_class(const std::int64_t* class_ids, std::size_t n) {
    std::vector<std::int64_t> idx(n);
    if (n == 0) return idx;
    const auto [lo, hi] = std::minmax_element(class_ids, class_ids + n);
    // unsigned: the difference of two int64 may not fit in one
    const auto base = static_cast<std::uint64_t>(*lo);
    const std::uint64_t span = static_cast<std::uint64_t>(*hi) - base;
    if (span <= std::max<std::uint64_t>(n, 256)) {
        std::vector<std::size_t> next(static_cast<std::size_t>(span) + 2, 0);
        const auto code = [&](std::size_t i) {
            return static_cast<std::size_t>(static_cast<std::uint64_t>(class_ids[i]) - base);
        };
        for (std::size_t i = 0; i < n; ++i) ++next[code(i) + 1];
        std::partial_sum(next.begin(), next.end(), next.begin());
        for (std::size_t i = 0; i < n; ++i) idx[next[code(i)]++] = static_cast<std::int64_t>(i);
        return idx;
    }
    std::iota(idx.begin(), idx.end(), std::int64_t{0});
    std::stable_sort(idx.begin(), idx.end(),
                     [&](std::int64_t x, std::int64_t y) { return class_ids[x] < class_ids[y]; });
    return idx;
}

// Input indices grouped by class id (ascending), each group in input order.
struct Buckets {
    std::vector<std::int64_t> idx;
    std::vector<std::size_t> start;  // bucket b is idx[start[b] .. start[b+1])
};

inline Buckets make_buckets(const std::int64_t* class_ids, std::size_t n) {
    Buckets b;
    if (class_ids != nullptr) {
        b.idx = group_by_class(class_ids, n);
    } else {
        b.idx.resize(n);
        std::iota(b.idx.begin(), b.idx.end(), std::int64_t{0});
    }
    b.start.push_back(0);
    for (std::size_t k = 1; k <= n; ++k)
        if (k == n || (class_ids != nullptr && class_ids[b.idx[k]] != class_ids[b.idx[k - 1]]))
            b.start.push_back(k);
    if (n == 0) b.start = {0};
    return b;
}

}  // namespace detail
}  // namespace fastpipo
