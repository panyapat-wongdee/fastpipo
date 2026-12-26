#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/masks/crops.hpp"
#include "fastpipo/types.hpp"

namespace fastpipo {

// ---- the rule of supervision (docs/semantics.md, "supervision WBF" and "supervision fusion") ----
//
// Weighted box fusion as `box_weighted_box_fusion` and `Detections.with_fusion` do it, all in
// float64. The caller validates the input (finite ordered boxes, finite non-negative scores) and
// handles what supervision computes with exact fractions (python/fastpipo/_fusion_exact.py).
//
// Buckets (class ids, ascending; one bucket when `class_ids` is null) are fused independently.
// A bucket visits its rows by descending score, input order on ties, and joins each row to the
// cluster with the largest overlap (lowest cluster index on ties) when that overlap is > thr. The
// overlap is measured against the current fused geometry of the cluster. Clusters come back per
// bucket in creation order.
struct SvFusion {
    std::vector<double> boxes;            // K * 4, fused boxes (K * 8 corners for sv_wbf_oriented)
    std::vector<double> weight_sums;      // K, sum of ldexp(score, -exponent)
    std::vector<std::int64_t> sizes;      // K, members per cluster
    std::vector<std::int32_t> exponents;  // K, frexp exponent of the first (highest) score
    std::vector<std::int64_t> class_ids;  // K
    std::vector<std::int64_t> indptr;     // K + 1
    std::vector<std::int64_t> indices;    // members (input indices), in visit order per cluster
};

// Null pointers mean the option is not used. A row that joins nothing and may not seed is in no
// cluster.
struct SvFusionOptions {
    Metric metric = Metric::IoU;
    double thr = 0.5;
    const std::int64_t* sources = nullptr;   // n: a cluster holds at most one row per source
    const double* factors = nullptr;         // n: weight in (0, 1] of the row's source
    const std::uint8_t* can_seed = nullptr;  // n: whether the row may start a cluster
    bool uniform = false;                    // members count equally in the fused geometry
    // Auto uses the envelope index for buckets of at least 64 rows, Grid forces it, BruteForce
    // never uses it. The three give identical results.
    PairSearch search = PairSearch::Auto;
};

SvFusion sv_wbf(const double* boxes, const double* scores, const std::int64_t* class_ids,
                std::size_t n, const SvFusionOptions& options);
SvFusion sv_wbf(const double* boxes, const double* scores, const std::int64_t* class_ids,
                std::size_t n, Metric metric, double thr, PairSearch search = PairSearch::Auto);

// (x, y) times a 2 x 2 matrix [[m00, m01], [m10, m11]], as the BLAS under NumPy computes it: one
// rounding per operation, or with `fma` the second product and the sum in one rounding.
void sv_frame_product(const double* xy, const double* m, bool fma, double* out);

// Oriented boxes: `corners` (n * 8). `frames` (n * 2) is the cosine and sine of each box's first
// edge, as NumPy computes them. A cluster is fused in the frame of its first member.
SvFusion sv_wbf_oriented(const double* corners, const double* frames, bool fma,
                         const double* scores, const std::int64_t* class_ids, std::size_t n,
                         const SvFusionOptions& options);

struct SvMaskFusion {
    SvFusion rows;            // `boxes` holds the mean of the members' boxes
    masks::OwnedCrops fused;  // per cluster; a cluster of one mask has an empty crop
    bool complete = true;     // false: the votes need more than 126 bits, and nothing else is set
};

// Masks: the overlap counts pixels, and a pixel is in the fused mask when its members hold at least
// half of the votes (exact integers). `source_weights` (n) are the unscaled weights behind
// `options.factors`.
SvMaskFusion sv_wbf_masks(const masks::CropSet& crops, const double* boxes, const double* scores,
                          const std::int64_t* class_ids, const double* source_weights,
                          const SvFusionOptions& options);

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

// Experimental WBF: the fused rows of clusters given as CSR (`get_weighted_box`). `rows` is the (n,
// 8) table of the reference: label, score, weight, model, x1, y1, x2, y2. Writes (clusters, 8)
// float32 in the same layout (model -1). The member order is the caller's and decides the rounding
// of the sums. Returns false when a value is not finite or the scores of a cluster add up to 0:
// NumPy warns there.
bool seed_fuse(const double* rows, std::size_t n, const std::int64_t* indptr,
               const std::int64_t* indices, std::size_t clusters, bool conf_max,
               bool f32_scalar_division, float* out);

}  // namespace fastpipo
