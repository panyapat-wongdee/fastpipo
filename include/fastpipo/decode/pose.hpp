#pragma once

#include <cstddef>
#include <cstdint>

namespace fastpipo {

// Pose decoding kernels (docs/semantics.md, "v0.15 top-down rules"). Exact: comparisons only.

// First maximum of each row of the row-major `rows x cols` matrix `a` (`cols >= 1`; the first
// index on ties, as numpy.argmax). `index[r]` receives the column and `value[r]` the value there.
// Values must not be NaN (the callers check). Used for the SimCC axes and for flattened heatmaps.
void row_argmax(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                float* value);
void row_argmax(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                double* value);

}  // namespace fastpipo
