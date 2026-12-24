#pragma once

#include <cstddef>

#include "fastpipo/types.hpp"

namespace fastpipo {

// supervision's `box_iou_batch` matrix (v0.12): out[i * m + j] = HbbGeometry<T>::metric_sv of row i
// of `a` (n x 4 xyxy) against row j of `b` (m x 4), rounded to float32. Rows of the output run on
// the thread pool (v0.21); every entry is computed alone, so the bits do not depend on the count.
template <typename T>
void box_iou_matrix(const T* a, std::size_t n, const T* b, std::size_t m, Metric metric,
                    float* out);

namespace detail {
// The portable loop, for the tests; box_iou_matrix uses AVX2 where the CPU has it (the same bits).
template <typename T>
void box_iou_matrix_baseline(const T* a, std::size_t n, const T* b, std::size_t m, Metric metric,
                             float* out);
extern template void box_iou_matrix_baseline<float>(const float*, std::size_t, const float*,
                                                    std::size_t, Metric, float*);
extern template void box_iou_matrix_baseline<double>(const double*, std::size_t, const double*,
                                                     std::size_t, Metric, float*);
}  // namespace detail

extern template void box_iou_matrix<float>(const float*, std::size_t, const float*, std::size_t,
                                           Metric, float*);
extern template void box_iou_matrix<double>(const double*, std::size_t, const double*, std::size_t,
                                            Metric, float*);

}  // namespace fastpipo
