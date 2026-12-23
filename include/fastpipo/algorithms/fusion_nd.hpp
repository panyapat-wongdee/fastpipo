#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// Weighted box fusion of line segments (D = 1, rows `x1, x2`) and 3D boxes (D = 3, rows
// `x1, y1, z1, x2, y2, z2`) with the rules of ensemble-boxes 1.0.11 `weighted_boxes_fusion_1d` and
// `weighted_boxes_fusion_3d` (docs/semantics.md, "v0.6 reference rules"). The caller has already
// filtered, clamped and swapped the rows as the reference does; this core clusters and computes the
// fused rows in the reference's storage dtype. The confidence rescale and the warnings stay in
// Python.
//
// Clusters come back per bucket in creation order, buckets in the order of `order`.
struct EbFusionNd {
    std::vector<double> boxes;   // K * 2 * D: a singleton keeps its float64 row, a joined cluster
                                 // holds the float32-rounded row of `get_weighted_box`
    std::vector<double> scores;  // K: the row's score before the rescale, in its storage dtype
    std::vector<double>
        weights;  // K: the weight sum of a joined cluster, the row weight otherwise (1D); 0 for 3D
    std::vector<std::uint8_t> joined;  // K: 1 if the row is a float32 `get_weighted_box` row
    // One entry per join the reference does not compute with plain finite arithmetic: a total score
    // of 0 or a non-finite sum, score, weight or coordinate (a division by 0, an overflow of a
    // float32 sum). Python replays the reference's `get_weighted_box` on the first `replay_size`
    // members of `replay_cluster` so that the `RuntimeWarning`s have the reference's text and
    // count.
    std::vector<std::int64_t> replay_cluster;  // J, cluster index in the result
    std::vector<std::int64_t> replay_size;     // J, members of the cluster at that join
    std::vector<std::int64_t> class_ids;       // K
    std::vector<std::int64_t> indptr;          // K + 1
    std::vector<std::int64_t> indices;         // members (input indices) in join order
};

// `boxes` (n * 2), `scores` (n, the reference's `score * weight`) and `weights` (n) are float64
// rows. `order` lists every input index once: buckets (equal `class_ids`) contiguous in the order
// they should come out, each bucket in visit order; an `order` that is not a permutation throws
// std::invalid_argument. Null `class_ids` mean one class. `conf_max`: the fused score is the
// maximum member score. `f32_division`: `float32_array /= float64_scalar` divides in float32 (NumPy
// < 2). `search`: Auto uses the interval index for buckets of at least 64 segments when thr >= 0
// and every segment has positive length and every fused row stays finite and ordered; all settings
// give identical results.
//
// `float32_labels`: a joined cluster stores its label in float32 as the references do, so a label
// that float32 cannot hold no longer matches a new box (the reference behavior; the drop-in sets
// it). Without it every box of a label can join (the native API groups by the exact integer label).
EbFusionNd eb_fuse_1d(const double* boxes, const double* scores, const double* weights,
                      const std::int64_t* class_ids, const std::int64_t* order, std::size_t n,
                      double thr, bool conf_max, bool f32_division,
                      PairSearch search = PairSearch::Auto, bool float32_labels = true);

// 3D: `boxes` has n * 6 values (`x1, y1, z1, x2, y2, z2`); there are no weights (the reference's 3D
// row has no weight column, and the weight sum of the result is 0). The IoU is the numba kernel of
// the reference: a joined cluster (float32 row) has a float32 volume, a NaN in the cluster gives
// IoU 0.0, a NaN in the new box gives NaN (which never wins), and a cluster whose stored label
// differs from the new box's is skipped. The match is the first cluster with the largest IoU
// strictly above `thr`. Search `Auto` uses the x-y envelope index for buckets of at least 64 boxes
// when thr >= 0, every box has a positive x and y extent and every fused row stays finite.
EbFusionNd eb_fuse_3d(const double* boxes, const double* scores, const std::int64_t* class_ids,
                      const std::int64_t* order, std::size_t n, double thr, bool conf_max,
                      bool f32_division, PairSearch search = PairSearch::Auto,
                      bool float32_labels = true);

}  // namespace fastpipo
