#include "fastpipo/decode/pose.hpp"

#include <vector>

namespace fastpipo {
namespace {

template <typename T>
void row_argmax_impl(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                     T* value) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* row = a + r * cols;
        T best = row[0];
        std::size_t at = 0;
        for (std::size_t c = 1; c < cols; ++c) {
            if (row[c] > best) {
                best = row[c];
                at = c;
            }
        }
        index[r] = static_cast<std::int64_t>(at);
        value[r] = best;
    }
}

// Index of position `i` (any integer) in a line of n samples extended by scipy's "reflect" mode.
inline std::size_t fold(std::int64_t i, std::int64_t n) {
    const std::int64_t period = 2 * n;
    std::int64_t t = i % period;
    if (t < 0) t += period;
    return static_cast<std::size_t>(t >= n ? period - 1 - t : t);
}

// One output row of the symmetric correlation: acc[x] = a[x] * w0, then the pairs outermost first.
// `rows` returns, for tap distance j, the two source lines (the row above and below, or the
// extended line shifted left and right); the per-x order of operations is scipy's.
void blur_rows(const float* in, float* out, std::size_t h, std::size_t w, const double* weights,
               std::size_t radius) {
    std::vector<double> acc(w);
    for (std::size_t y = 0; y < h; ++y) {
        const float* centre = in + y * w;
        for (std::size_t x = 0; x < w; ++x) acc[x] = static_cast<double>(centre[x]) * weights[0];
        for (std::size_t j = radius; j >= 1; --j) {
            const float* up = in + fold(static_cast<std::int64_t>(y) - static_cast<std::int64_t>(j),
                                        static_cast<std::int64_t>(h)) *
                                       w;
            const float* down =
                in + fold(static_cast<std::int64_t>(y + j), static_cast<std::int64_t>(h)) * w;
            const double wj = weights[j];
            for (std::size_t x = 0; x < w; ++x)
                acc[x] += (static_cast<double>(up[x]) + static_cast<double>(down[x])) * wj;
        }
        float* dst = out + y * w;
        for (std::size_t x = 0; x < w; ++x) dst[x] = static_cast<float>(acc[x]);
    }
}

// The same along the rows of a line: the line is extended once into `line` (doubles), then the taps
// run in the same order as above.
void blur_columns(const float* in, float* out, std::size_t h, std::size_t w, const double* weights,
                  std::size_t radius, std::vector<double>& line, std::vector<double>& acc) {
    line.resize(w + 2 * radius);
    acc.resize(w);
    for (std::size_t y = 0; y < h; ++y) {
        const float* row = in + y * w;
        for (std::size_t i = 0; i < w + 2 * radius; ++i)
            line[i] = static_cast<double>(
                row[fold(static_cast<std::int64_t>(i) - static_cast<std::int64_t>(radius),
                         static_cast<std::int64_t>(w))]);
        for (std::size_t x = 0; x < w; ++x) acc[x] = line[x + radius] * weights[0];
        for (std::size_t j = radius; j >= 1; --j) {
            const double wj = weights[j];
            const double* left = line.data() + (radius - j);
            const double* right = line.data() + (radius + j);
            for (std::size_t x = 0; x < w; ++x) acc[x] += (left[x] + right[x]) * wj;
        }
        float* dst = out + y * w;
        for (std::size_t x = 0; x < w; ++x) dst[x] = static_cast<float>(acc[x]);
    }
}

}  // namespace

void gaussian_reflect(const float* in, float* out, std::size_t maps, std::size_t h, std::size_t w,
                      const double* weights, std::size_t radius) {
    std::vector<float> mid(h * w);
    std::vector<double> line, acc;
    for (std::size_t m = 0; m < maps; ++m) {
        const float* src = in + m * h * w;
        float* dst = out + m * h * w;
        if (radius == 0) {
            for (std::size_t i = 0; i < h * w; ++i) {
                const double v = static_cast<double>(src[i]) * weights[0];
                mid[i] = static_cast<float>(v);
            }
            for (std::size_t i = 0; i < h * w; ++i)
                dst[i] = static_cast<float>(static_cast<double>(mid[i]) * weights[0]);
            continue;
        }
        blur_rows(src, mid.data(), h, w, weights, radius);
        blur_columns(mid.data(), dst, h, w, weights, radius, line, acc);
    }
}

void row_argmax(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                float* value) {
    row_argmax_impl(a, rows, cols, index, value);
}

void row_argmax(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                double* value) {
    row_argmax_impl(a, rows, cols, index, value);
}

}  // namespace fastpipo
