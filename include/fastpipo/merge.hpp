#pragma once

#include <cstddef>
#include <cstdint>

#include "fastpipo/geometry/hbb.hpp"
#include "fastpipo/types.hpp"

namespace fastpipo {

// Merges `n` boxes (n * Geometry::kStride values). `class_ids` may be null (one class).
// Instantiated in src/core/merge.cpp for HbbGeometry<float> and HbbGeometry<double>.
// Throws std::invalid_argument for a (method, semantics) pair that is not implemented, and for
// phase 2 inputs with semantics other than sahi (or only one of the two pointers set).
//
// Preconditions (checked by the caller): finite boxes and scores.
template <class Geometry, typename T>
MergeResult<T> merge(const T* boxes, const T* scores, const std::int64_t* class_ids, std::size_t n,
                     const MergeOptions& options, const Phase2Input& phase2 = {});

extern template MergeResult<float> merge<HbbGeometry<float>, float>(const float*, const float*,
                                                                    const std::int64_t*,
                                                                    std::size_t,
                                                                    const MergeOptions&,
                                                                    const Phase2Input&);
extern template MergeResult<double> merge<HbbGeometry<double>, double>(const double*, const double*,
                                                                       const std::int64_t*,
                                                                       std::size_t,
                                                                       const MergeOptions&,
                                                                       const Phase2Input&);

}  // namespace fastpipo
