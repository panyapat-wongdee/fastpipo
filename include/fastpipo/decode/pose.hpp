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

// row_argmax and the NaN / inf check of the same values in one pass (v0.20): returns false when any
// value is NaN or infinite (`index` and `value` are then unspecified), else true with the first
// maximum of each row as numpy.argmax gives it. `value[r]` is the element at `index[r]`, bit for
// bit.
bool row_argmax_finite(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                       float* value);
bool row_argmax_finite(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                       double* value);

namespace detail {
// The portable loop row_argmax_finite dispatches to without AVX2 (for the tests that compare the
// two).
bool row_argmax_finite_baseline(const float* a, std::size_t rows, std::size_t cols,
                                std::int64_t* index, float* value);
bool row_argmax_finite_baseline(const double* a, std::size_t rows, std::size_t cols,
                                std::int64_t* index, double* value);
void row_argmax_baseline(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                         float* value);
void row_argmax_baseline(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                         double* value);
}  // namespace detail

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

// `count` pixels of what gaussian_reflect writes, without the rest of the maps: at[3 q] is the map,
// at[3 q + 1] the row and at[3 q + 2] the column of pixel q (all inside the input). Neighbouring
// pixels of one map share their column sums when they follow each other in `at`.
void gaussian_reflect_at(const float* in, std::size_t h, std::size_t w, const double* weights,
                         std::size_t radius, const std::int64_t* at, std::size_t count, float* out);

namespace detail {
// The portable loop gaussian_reflect dispatches to without AVX2 (for the tests).
void gaussian_reflect_baseline(const float* in, float* out, std::size_t maps, std::size_t h,
                               std::size_t w, const double* weights, std::size_t radius);
}  // namespace detail

// Flip testing: the mean of `maps`, (people, joints, rows, cols), and of the output for the
// mirrored image,
// `(a + b) * 0.5` in T. Joint k is averaged with joint `partner[k]` of `flipped`. With `mirror`
// each row of `flipped` is read backwards; `shift` then moves it one column to the right (column 0
// stays). Returns false when a value is NaN or infinite; `out` is then unspecified.
struct FlipShape {
    std::size_t people, joints, rows, cols;
};
bool flip_average(const float* maps, const float* flipped, FlipShape shape,
                  const std::int64_t* partner, bool mirror, bool shift, float* out);
bool flip_average(const double* maps, const double* flipped, FlipShape shape,
                  const std::int64_t* partner, bool mirror, bool shift, double* out);

}  // namespace fastpipo
