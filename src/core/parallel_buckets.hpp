#pragma once

// Internal (v0.21): independent buckets (class buckets, connected components) on the thread pool.
//
// run(b) must write only to storage of bucket b (a per-bucket result the caller concatenates in
// bucket order afterwards), so the result does not depend on which thread ran which bucket.

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

#include "fastpipo/detail/parallel.hpp"

namespace fastpipo::detail {

// prepare(count) runs first on the calling thread (to size the per-bucket storage). Then, when the
// buckets hold at least `min_total` items and the pool has more than one thread, a bucket holding
// at least half of the items runs alone on the calling thread (its own parallel sections may use
// the pool), and the other buckets run several at once, largest first, each on one thread. Below
// `min_total`, every bucket runs in order on the calling thread.
template <class Prepare, class Run>
void for_each_bucket(const std::vector<std::size_t>& sizes, std::size_t min_total,
                     Prepare&& prepare, Run&& run) {
    const std::size_t count = sizes.size();
    prepare(count);
    const std::size_t total = std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});
    const std::size_t threads = count > 1 ? planned_threads(total, min_total / 2) : 1;
    if (threads <= 1) {
        for (std::size_t b = 0; b < count; ++b) run(b);
        return;
    }
    std::vector<std::size_t> rest;
    rest.reserve(count);
    for (std::size_t b = 0; b < count; ++b) {
        // A bucket of half the items or more runs here; empty buckets have nothing to wait for.
        if (sizes[b] > 0 && 2 * sizes[b] < total)
            rest.push_back(b);
        else
            run(b);
    }
    std::stable_sort(rest.begin(), rest.end(),
                     [&](std::size_t a, std::size_t b) { return sizes[a] > sizes[b]; });
    parallel_for(rest.size(), 1, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) run(rest[i]);
    });
}

}  // namespace fastpipo::detail
