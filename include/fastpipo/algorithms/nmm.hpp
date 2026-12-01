#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "fastpipo/algorithms/greedy_nmm.hpp"

namespace fastpipo {

// Transitive NMM phase 1 (semantics="sahi", SAHI's NMMPostprocess).
//
// Boxes are visited in rank order. A box that is not yet assigned becomes a keeper; an assigned box
// extends its keeper's group. The visited box c claims every unassigned later box q for which
// `claims(c, q)` holds (match and dominance). Claims of one visit are appended to the group in
// ascending `input_index` order. Every box before c is already assigned when c is visited, so
// candidates q > c are enough.
//
// `for_each_candidate(c, visit)` must call `visit(q)` for every q > c that can match c.
template <class CandidateFn, class ClaimFn, class InputIndexFn>
Phase1 nmm_phase1(std::size_t m, CandidateFn&& for_each_candidate, ClaimFn&& claims,
                  InputIndexFn&& input_index) {
    constexpr std::size_t kNone = static_cast<std::size_t>(-1);
    std::vector<std::size_t> owner(m, kNone);
    std::vector<std::size_t> keeper_slot(m, kNone);
    Phase1 out;
    std::vector<std::pair<std::size_t, std::size_t>> claimed;  // (keeper slot, member), claim order
    std::vector<std::size_t> batch;

    for (std::size_t c = 0; c < m; ++c) {
        if (owner[c] == kNone) {
            owner[c] = c;
            keeper_slot[c] = out.keepers.size();
            out.keepers.push_back(c);
        }
        const std::size_t slot = keeper_slot[owner[c]];
        batch.clear();
        for_each_candidate(c, [&](std::size_t q) {
            if (owner[q] == kNone && claims(c, q)) batch.push_back(q);
        });
        std::sort(batch.begin(), batch.end(),
                  [&](std::size_t a, std::size_t b) { return input_index(a) < input_index(b); });
        for (std::size_t q : batch) {
            owner[q] = owner[c];
            claimed.emplace_back(slot, q);
        }
    }

    // Group the claims by keeper with a stable counting sort (keeps claim order per keeper).
    const std::size_t k = out.keepers.size();
    out.mptr.assign(k + 1, 0);
    for (const auto& pr : claimed) ++out.mptr[pr.first + 1];
    for (std::size_t i = 0; i < k; ++i) out.mptr[i + 1] += out.mptr[i];
    out.members.resize(claimed.size());
    std::vector<std::size_t> fill(out.mptr.begin(), out.mptr.end() - 1);
    for (const auto& pr : claimed) out.members[fill[pr.first]++] = pr.second;
    return out;
}

}  // namespace fastpipo
