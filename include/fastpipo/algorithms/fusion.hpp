#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// Weighted box fusion with the rule of supervision 0.32.3 (`box_weighted_box_fusion`), all in
// float64. The caller validates the input (finite boxes with x1 <= x2, y1 <= y2, finite
// non-negative scores) and runs the exact `Fraction` path where supervision does
// (python/fastpipo/_fusion_exact.py). See docs/semantics.md, "supervision WBF".
//
// Buckets (class ids, ascending; one bucket when `class_ids` is null) are fused independently.
// A bucket visits its boxes by descending score, input order on ties, and joins each box to the
// cluster with the largest overlap (lowest cluster index on ties) when that overlap is > thr.
// Clusters come back per bucket in creation order.
struct SvFusion {
    std::vector<double> boxes;            // K * 4, fused boxes
    std::vector<double> weight_sums;      // K, sum of ldexp(score, -exponent)
    std::vector<std::int64_t> sizes;      // K, members per cluster
    std::vector<std::int32_t> exponents;  // K, frexp exponent of the first (highest) score
    std::vector<std::int64_t> class_ids;  // K
    std::vector<std::int64_t> indptr;     // K + 1
    std::vector<std::int64_t> indices;    // members (input indices), in visit order per cluster
};

// `search`: Auto uses the envelope index for buckets of at least 64 boxes, Grid forces it,
// BruteForce never uses it. The three give identical results.
SvFusion sv_wbf(const double* boxes, const double* scores, const std::int64_t* class_ids,
                std::size_t n, Metric metric, double thr, PairSearch search = PairSearch::Auto);

}  // namespace fastpipo
