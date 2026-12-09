#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// Soft-NMS building blocks for HBB. Transcendental functions (exp) are not computed here: the
// Python layer runs them in NumPy on the pair values, so results stay bit-identical to the
// references (docs/semantics.md, "v0.4 reference rules").

// Every same-bucket pair i < j (input indices) with a positive overlap. Pairs without overlap have
// weight exactly 1 in both references, so they are not listed.
template <typename W>
struct PairList {
    std::vector<std::int64_t> i, j;
    std::vector<W> value;
};

template <typename S>
struct SelectResult {
    std::vector<S> scores;             // decayed, input order
    std::vector<std::int64_t> layout;  // final per-bucket order, buckets by ascending class id
};

// Heap is exact unless a NaN appears; Auto uses the heap for buckets of at least 32 boxes and falls
// back to the scan when a NaN score or weight shows up. Scan is the reference loop, O(m^2).
enum class SelectMode { Auto, Heap, Scan };

// supervision: IoU or IoS of `HbbGeometry<T>::metric_sv`, rounded to float32 (box_iou_batch).
// `class_ids` may be null (one bucket). The pair list holds only pairs with a metric above 0.
template <typename T>
PairList<float> sv_overlap_pairs(const T* boxes, const std::int64_t* class_ids, std::size_t n,
                                 Metric metric, PairSearch search = PairSearch::Auto);

// ensemble-boxes soft-NMS: IoU in float64 whatever T is (the reference concatenates an index
// column, which makes its working array float64), with the reference's operation order.
template <typename T>
PairList<double> eb_overlap_pairs(const T* boxes, const std::int64_t* class_ids, std::size_t n,
                                  PairSearch search = PairSearch::Auto);

// supervision decay exponent S_j = sum over same-bucket i ranked before j of value^2, in float32,
// adding the terms in ascending rank of i. `rank[x]` is the position of input x in the score-sorted
// order.
// The same sum in float64 for oriented boxes (supervision's OBB IoU matrix is float64, so `value *
// value` and the sum stay float64).
template <typename W>
std::vector<W> sv_decay_sum(const PairList<W>& pairs, const std::int64_t* rank, std::size_t n);

// supervision >= 0.33 soft-NMS selection loop (`_soft_nms_decay_from_iou_matrix`): repeatedly
// select the not yet selected box with the highest current score (the lowest `rank` on a tie, as
// `np.argmax` over the score-sorted rows does) and multiply the current score of every not yet
// selected partner of a pair by `factor[k]`, computed in double and rounded to S (the product NumPy
// computes when the factor has S's or a narrower type). Pairs are undirected and must join boxes of
// one class with an overlap above 0. Returns the decayed scores in input order. Scores must be
// finite (the callers check).
template <typename S>
std::vector<S> sv_reselect(const S* scores, const std::int64_t* rank, std::size_t n,
                           const std::int64_t* i, const std::int64_t* j, const double* factor,
                           std::size_t pairs);

// supervision oriented soft-NMS: overlap of `(n, 4, 2)` corners with `ObbGeometry::metric_sv`, in
// float64 (the OBB path does not round to float32). `rank[x]` is the position of box x in the
// score-sorted order: of each pair, the box ranked first is the subject and the other the clip, as
// `oriented_box_iou_batch(a, a)` computes the upper triangle of the sorted matrix
// (docs/semantics.md, "v0.5 reference rules"). The list holds only pairs with an overlap above 0.
template <typename T>
PairList<double> sv_obb_overlap_pairs(const T* corners, const std::int64_t* class_ids,
                                      std::size_t n, Metric metric, const std::int64_t* rank,
                                      PairSearch search = PairSearch::Auto);

// The selection loop of ensemble-boxes `cpu_soft_nms_float` for all buckets. `weights[k]`
// multiplies the scores of both boxes of pair k when the other one is selected (float64, as in the
// reference). `weights` may be null when there are no pairs.
template <typename S>
SelectResult<S> soft_select(const S* scores, const std::int64_t* class_ids, std::size_t n,
                            const PairList<double>& pairs, const double* weights,
                            SelectMode mode = SelectMode::Auto);

// ensemble-boxes `nms_float_fast` per bucket (typing of T reproduced, see semantics.md). Returns
// the kept input indices: buckets in ascending class id, each in selection (rank) order. Scores are
// float64 (a float32 score converts exactly, so the order is the reference's). Ties in score follow
// the FastPiPo rule (x1, y1, x2, y2 ascending, then input index). With `order` (every input index
// once, buckets in ascending class id, each bucket in visit order) the caller decides the order of
// tied scores.
template <typename T>
std::vector<std::int64_t> eb_nms(const T* boxes, const double* scores,
                                 const std::int64_t* class_ids, std::size_t n, double iou_thr,
                                 PairSearch search = PairSearch::Auto,
                                 const std::int64_t* order = nullptr);

#define FASTPIPO_SOFT_NMS_EXTERN(T)                                                               \
    extern template PairList<float> sv_overlap_pairs<T>(const T*, const std::int64_t*,            \
                                                        std::size_t, Metric, PairSearch);         \
    extern template PairList<double> eb_overlap_pairs<T>(const T*, const std::int64_t*,           \
                                                         std::size_t, PairSearch);                \
    extern template std::vector<std::int64_t> eb_nms<T>(const T*, const double*,                  \
                                                        const std::int64_t*, std::size_t, double, \
                                                        PairSearch, const std::int64_t*);
FASTPIPO_SOFT_NMS_EXTERN(float)
FASTPIPO_SOFT_NMS_EXTERN(double)
#undef FASTPIPO_SOFT_NMS_EXTERN

extern template std::vector<float> sv_decay_sum<float>(const PairList<float>&, const std::int64_t*,
                                                       std::size_t);
extern template std::vector<double> sv_decay_sum<double>(const PairList<double>&,
                                                         const std::int64_t*, std::size_t);
extern template std::vector<float> sv_reselect<float>(const float*, const std::int64_t*,
                                                      std::size_t, const std::int64_t*,
                                                      const std::int64_t*, const double*,
                                                      std::size_t);
extern template std::vector<double> sv_reselect<double>(const double*, const std::int64_t*,
                                                        std::size_t, const std::int64_t*,
                                                        const std::int64_t*, const double*,
                                                        std::size_t);
extern template PairList<double> sv_obb_overlap_pairs<float>(const float*, const std::int64_t*,
                                                             std::size_t, Metric,
                                                             const std::int64_t*, PairSearch);
extern template PairList<double> sv_obb_overlap_pairs<double>(const double*, const std::int64_t*,
                                                              std::size_t, Metric,
                                                              const std::int64_t*, PairSearch);

extern template SelectResult<float> soft_select<float>(const float*, const std::int64_t*,
                                                       std::size_t, const PairList<double>&,
                                                       const double*, SelectMode);
extern template SelectResult<double> soft_select<double>(const double*, const std::int64_t*,
                                                         std::size_t, const PairList<double>&,
                                                         const double*, SelectMode);

}  // namespace fastpipo
