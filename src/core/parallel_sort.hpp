#pragma once

// Internal: a parallel sort for comparators that are strict total orders (v0.21).
//
// Chunks are sorted in parallel with std::sort, then merged pairwise, round by round; each merge is
// split into pieces at merge-path diagonals so the last rounds also use every thread. With a total
// order (two distinct elements never compare equal) the sorted sequence is unique, so the result
// equals std::sort's at every thread count. Comparators with ties between distinct elements must
// not use it.

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "fastpipo/detail/parallel.hpp"

namespace fastpipo::detail {

namespace sort_detail {

// The number of elements of a[0, na) among the `diag` smallest of a and b.
template <class T, class Compare>
std::size_t merge_split(const T* a, std::size_t na, const T* b, std::size_t nb, std::size_t diag,
                        Compare& comp) {
    std::size_t lo = diag > nb ? diag - nb : 0;
    std::size_t hi = std::min(diag, na);
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (comp(a[mid], b[diag - mid - 1]))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

}  // namespace sort_detail

template <class T, class Compare>
void parallel_sort_total(std::vector<T>& v, Compare comp, std::size_t min_items) {
    const std::size_t n = v.size();
    std::vector<std::size_t> runs;  // run boundaries, runs.back() == n
    parallel_chunks(
        n, min_items, [&](std::size_t chunks) { runs.assign(chunks + 1, n); },
        [&](std::size_t c, std::size_t lo, std::size_t hi) {
            runs[c] = lo;
            std::sort(v.begin() + static_cast<std::ptrdiff_t>(lo),
                      v.begin() + static_cast<std::ptrdiff_t>(hi), comp);
        });
    if (runs.size() <= 2) return;
    const std::size_t pieces_total = runs.size() - 1;  // as many pieces per round as chunks
    std::vector<T> buffer(n);
    T* src = v.data();
    T* dst = buffer.data();
    while (runs.size() > 2) {
        const std::size_t count = runs.size() - 1;
        const std::size_t pairs = (count + 1) / 2;
        const std::size_t per_pair = std::max<std::size_t>(1, pieces_total / pairs);
        parallel_for(pairs * per_pair, 1, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t task = lo; task < hi; ++task) {
                const std::size_t k = task / per_pair, piece = task % per_pair;
                const std::size_t a = runs[2 * k];
                const std::size_t mid = runs[std::min(2 * k + 1, count)];
                const std::size_t b = runs[std::min(2 * k + 2, count)];
                const std::size_t na = mid - a, nb = b - mid, len = na + nb;
                const std::size_t d0 = len * piece / per_pair, d1 = len * (piece + 1) / per_pair;
                const std::size_t a0 =
                    sort_detail::merge_split(src + a, na, src + mid, nb, d0, comp);
                const std::size_t a1 =
                    sort_detail::merge_split(src + a, na, src + mid, nb, d1, comp);
                std::merge(src + a + a0, src + a + a1, src + mid + (d0 - a0), src + mid + (d1 - a1),
                           dst + a + d0, comp);
            }
        });
        std::vector<std::size_t> next;
        next.reserve(pairs + 1);
        for (std::size_t k = 0; k < pairs; ++k) next.push_back(runs[2 * k]);
        next.push_back(n);
        runs.swap(next);
        std::swap(src, dst);
    }
    if (src != v.data()) v.swap(buffer);
}

}  // namespace fastpipo::detail
