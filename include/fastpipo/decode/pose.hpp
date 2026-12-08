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

// scipy.ndimage.gaussian_filter(sigma, radius=(r, r), axes=(0, 1)) on `maps` float32 maps of
// `h x w` (mode "reflect": d c b a | a b c d | d c b a, periodic for sides shorter than the
// radius). `weights[j]` is the symmetric kernel weight at distance j, j = 0..radius (the caller
// computes it with NumPy as scipy's `_gaussian_kernel1d` does). Each axis follows scipy's
// `correlate1d` for a symmetric kernel: the line is read as float64, the centre tap comes first and
// the pairs
// `(in[i - j] + in[i + j]) * weights[j]` follow from the outermost j = radius to j = 1, all in
// float64, and the result is rounded to float32 before the next axis (rows first, then columns).
// `in` and `out` must not overlap.
void gaussian_reflect(const float* in, float* out, std::size_t maps, std::size_t h, std::size_t w,
                      const double* weights, std::size_t radius);

}  // namespace fastpipo
