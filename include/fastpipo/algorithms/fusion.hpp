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

// ---- ensemble-boxes 1.0.11 rules (docs/semantics.md, "ensemble-boxes WBF" and "NMW") ----

enum class EbMode { Wbf, Nmw };

// Clusters per bucket in creation order. For Wbf a singleton keeps its float64 row (box, score,
// weight); a joined cluster holds the float32-rounded row of `get_weighted_box`. For Nmw every
// cluster (singletons too) holds the float32 row of its `get_weighted_box`, `scores` is the first
// box's score rounded to float32 and `weights` is 0.
struct EbFusion {
    std::vector<double> boxes;            // K * 4
    std::vector<double> scores;           // K
    std::vector<double> weights;          // K
    std::vector<std::int64_t> class_ids;  // K
    std::vector<std::int64_t> indptr;     // K + 1
    std::vector<std::int64_t> indices;    // members (input indices) in join order
};

// `boxes` (n * 4), `scores` (n, the reference's `score * weight`) and `weights` (n) are float64
// rows that the caller has already filtered, clamped and swapped as the reference does. `order`
// lists every input index once: buckets contiguous in the order they should come out, each bucket
// in visit order (descending score). `class_ids` identify the bucket of an input index. `conf_max`:
// the fused score is the maximum member score instead of the mean (Wbf only).
// `f32_scalar_division`: `float32_array /= float64_scalar` divides in float32 (NumPy < 2).
// `search`: Auto uses the envelope index for buckets of at least 64 boxes when thr >= 0 and every
// fused coordinate is finite; BruteForce never does; all give identical results.
// `float32_labels` (Wbf only): `class_ids` are the labels themselves, and a joined cluster stores
// its label in float32 as the reference does, so a label that float32 cannot hold gets the IoU -1
// against a new box (it still takes part in the argmax). The drop-in sets it; the native API groups
// by the exact label.
EbFusion eb_fuse(const double* boxes, const double* scores, const double* weights,
                 const std::int64_t* class_ids, const std::int64_t* order, std::size_t n,
                 double thr, EbMode mode, bool conf_max, bool f32_scalar_division,
                 PairSearch search = PairSearch::Auto, bool float32_labels = false);

struct Csr {
    std::vector<std::int64_t> indptr;   // n + 1
    std::vector<std::int64_t> indices;  // ascending within a row
};

// Experimental WBF: for each row, the rows of the same class id whose IoU (the `get_iou_matrix`
// operation order, no zero guard) is > thr, itself included when its own IoU is. Rows of a class
// are expected in the reference's sorted order; indices are input indices.
Csr seed_neighbors(const double* boxes, const std::int64_t* class_ids, std::size_t n, double thr,
                   PairSearch search = PairSearch::Auto);

}  // namespace fastpipo
