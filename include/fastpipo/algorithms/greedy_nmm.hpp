#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// Phase 1 output on rank positions of one bucket: keeper positions in rank order and,
// for keeper k, its members `members[mptr[k] .. mptr[k + 1])` in ascending rank order.
struct Phase1 {
    std::vector<std::size_t> keepers;
    std::vector<std::size_t> mptr{0};
    std::vector<std::size_t> members;
};

// Greedy NMM phase 1 (semantics="sahi"): each unsuppressed box in rank order takes every later
// unsuppressed box whose metric against the keeper's original box is >= threshold. No chaining.
//
// `for_each_candidate(p, visit)` must call `visit(q)` for every q > p that can match p (a superset
// is fine, order is free); `matches(p, q)` is the final decision.
template <class CandidateFn, class MatchFn>
Phase1 greedy_nmm_phase1(std::size_t m, CandidateFn&& for_each_candidate, MatchFn&& matches,
                         bool candidates_sorted) {
    Phase1 out;
    std::vector<std::uint8_t> suppressed(m, 0);
    for (std::size_t p = 0; p < m; ++p) {
        if (suppressed[p]) continue;
        const std::size_t first = out.members.size();
        for_each_candidate(p, [&](std::size_t q) {
            if (!suppressed[q] && matches(p, q)) out.members.push_back(q);
        });
        if (!candidates_sorted)
            std::sort(out.members.begin() + static_cast<std::ptrdiff_t>(first), out.members.end());
        for (std::size_t i = first; i < out.members.size(); ++i) suppressed[out.members[i]] = 1;
        out.keepers.push_back(p);
        out.mptr.push_back(out.members.size());
    }
    return out;
}

}  // namespace fastpipo
