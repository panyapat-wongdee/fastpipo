#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// torchvision's CPU NMS kernel (`torchvision.ops.nms`), reproduced from its observable behavior
// (docs/semantics.md, "v0.13 decoding rules"): rows are visited by score descending with a stable
// sort (equal scores keep input order); areas are (x2 - x1) * (y2 - y1) without clamping; the
// overlap width and height are max(0, .); IoU is inter / (area_i + area_j - inter) in T; a later
// row is suppressed when double(IoU) > threshold. `boxes` is (n, 4) xyxy row-major. Returns the
// kept input indices in kernel order. When `suppressed_by` is given it receives, per input row, the
// input index of the first keeper that suppressed it (-1 for keepers). Scores must be finite.
//
// `search` never changes the result. Auto compares every pair in small inputs and only neighbors in
// larger ones; Grid does the latter at every size; BruteForce compares every pair. Every pair is
// always compared when the threshold is negative or a box has no positive width and height.
template <typename T>
std::vector<std::int64_t> tv_nms(const T* boxes, const T* scores, std::size_t n, double threshold,
                                 std::vector<std::int64_t>* suppressed_by = nullptr,
                                 PairSearch search = PairSearch::Auto);

// tv_nms on the rows of each class id alone, in one call (v0.24). Returns the kept input indices of
// all classes by score descending, equal scores in input order, as torchvision's `batched_nms` does
// above 1,000 boxes. A null `class_ids` is one class.
template <typename T>
std::vector<std::int64_t> tv_nms_by_class(const T* boxes, const T* scores,
                                          const std::int64_t* class_ids, std::size_t n,
                                          double threshold,
                                          std::vector<std::int64_t>* suppressed_by = nullptr,
                                          PairSearch search = PairSearch::Auto);

// tv_nms on `count` independent inputs (the images of a batch, v0.21): input b is boxes[b] (n[b]
// rows) and scores[b]. The inputs run several at once when they hold at least 4,096 rows in all;
// each one is the serial kernel, so result b equals tv_nms on input b alone.
template <typename T>
std::vector<std::vector<std::int64_t>> tv_nms_many(const T* const* boxes, const T* const* scores,
                                                   const std::size_t* n, std::size_t count,
                                                   double threshold);

// Defined and instantiated in src/core/tv_nms.cpp, which is compiled for speed: the Python
// extension is built with -Os, and the size-optimized copy of the pair loop is not vectorized
// (about 2.5x slower).
extern template std::vector<std::int64_t> tv_nms<float>(const float*, const float*, std::size_t,
                                                        double, std::vector<std::int64_t>*,
                                                        PairSearch);
extern template std::vector<std::int64_t> tv_nms<double>(const double*, const double*, std::size_t,
                                                         double, std::vector<std::int64_t>*,
                                                         PairSearch);
extern template std::vector<std::int64_t> tv_nms_by_class<float>(const float*, const float*,
                                                                 const std::int64_t*, std::size_t,
                                                                 double, std::vector<std::int64_t>*,
                                                                 PairSearch);
extern template std::vector<std::int64_t> tv_nms_by_class<double>(const double*, const double*,
                                                                  const std::int64_t*, std::size_t,
                                                                  double,
                                                                  std::vector<std::int64_t>*,
                                                                  PairSearch);
extern template std::vector<std::vector<std::int64_t>> tv_nms_many<float>(const float* const*,
                                                                          const float* const*,
                                                                          const std::size_t*,
                                                                          std::size_t, double);
extern template std::vector<std::vector<std::int64_t>> tv_nms_many<double>(const double* const*,
                                                                           const double* const*,
                                                                           const std::size_t*,
                                                                           std::size_t, double);

}  // namespace fastpipo
