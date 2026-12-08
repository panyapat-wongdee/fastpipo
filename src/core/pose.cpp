#include "fastpipo/decode/pose.hpp"

#include <vector>

#include "fastpipo/detail/cpu.hpp"

namespace fastpipo {
namespace {

#if defined(FASTPIPO_X86_DISPATCH) && !defined(_MSC_VER)
#define FASTPIPO_POSE_AVX2 1
#define FASTPIPO_POSE_INLINE __attribute__((always_inline)) inline
#else
#define FASTPIPO_POSE_INLINE inline
#endif

// First maximum of each row in two vectorizable passes: the maximum value (independent lane
// maxima, merged at the end), then the first column holding it (chunks of kLanes compared at once,
// the first chunk with a hit is searched element by element). Equal to the plain `>` scan: the
// maximum is a value, and the first column equal to it is the first maximum. Values are not NaN.
template <typename T, std::size_t kLanes>
FASTPIPO_POSE_INLINE void row_argmax_impl(const T* a, std::size_t rows, std::size_t cols,
                                          std::int64_t* index, T* value) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* row = a + r * cols;
        const std::size_t full = cols / kLanes * kLanes;
        T m = row[0];
        if (full > 0) {
            T lane[kLanes];
            for (std::size_t l = 0; l < kLanes; ++l) lane[l] = row[l];
            for (std::size_t c = kLanes; c < full; c += kLanes)
                for (std::size_t l = 0; l < kLanes; ++l)
                    lane[l] = row[c + l] > lane[l] ? row[c + l] : lane[l];
            m = lane[0];
            for (std::size_t l = 1; l < kLanes; ++l) m = lane[l] > m ? lane[l] : m;
        }
        for (std::size_t c = full; c < cols; ++c) m = row[c] > m ? row[c] : m;
        std::size_t at = 0;
        std::size_t c = 0;
        for (; c < full; c += kLanes) {
            int hit = 0;
            for (std::size_t l = 0; l < kLanes; ++l) hit |= row[c + l] == m;
            if (hit) break;
        }
        while (row[c] != m) ++c;  // the maximum exists in the row, so this stops
        at = c;
        index[r] = static_cast<std::int64_t>(at);
        value[r] = m;
    }
}

#ifdef FASTPIPO_POSE_AVX2
// The same code compiled for AVX2 (comparisons only, so the result is the same); chosen at run
// time.
template <typename T, std::size_t kLanes>
FASTPIPO_TARGET("avx2")
void row_argmax_avx2(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                     T* value) {
    row_argmax_impl<T, kLanes>(a, rows, cols, index, value);
}
#endif

template <typename T, std::size_t kLanes>
void row_argmax_dispatch(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                         T* value) {
#ifdef FASTPIPO_POSE_AVX2
    if (detail::cpu_features().avx2) {
        row_argmax_avx2<T, kLanes>(a, rows, cols, index, value);
        return;
    }
#endif
    row_argmax_impl<T, kLanes>(a, rows, cols, index, value);
}

// Index of position `i` (any integer) in a line of n samples extended by scipy's "reflect" mode.
inline std::size_t fold(std::int64_t i, std::int64_t n) {
    const std::int64_t period = 2 * n;
    std::int64_t t = i % period;
    if (t < 0) t += period;
    return static_cast<std::size_t>(t >= n ? period - 1 - t : t);
}

// Along the rows: out[y] = in[y] * w0, then the pairs (row y - j, row y + j) from the outermost j
// to the nearest, per x in scipy's order. `lines[i]` is the reflect index of extended row i -
// radius.
FASTPIPO_POSE_INLINE void blur_rows(const float* in, float* out, std::size_t h, std::size_t w,
                                    const double* weights, std::size_t radius,
                                    const std::vector<std::size_t>& lines,
                                    std::vector<double>& acc) {
    acc.resize(w);
    for (std::size_t y = 0; y < h; ++y) {
        const float* centre = in + y * w;
        for (std::size_t x = 0; x < w; ++x) acc[x] = static_cast<double>(centre[x]) * weights[0];
        for (std::size_t j = radius; j >= 1; --j) {
            const float* up = in + lines[y + radius - j] * w;
            const float* down = in + lines[y + radius + j] * w;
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
FASTPIPO_POSE_INLINE void blur_columns(const float* in, float* out, std::size_t h, std::size_t w,
                                       const double* weights, std::size_t radius,
                                       const std::vector<std::size_t>& columns,
                                       std::vector<double>& line, std::vector<double>& acc) {
    line.resize(w + 2 * radius);
    acc.resize(w);
    for (std::size_t y = 0; y < h; ++y) {
        const float* row = in + y * w;
        for (std::size_t i = 0; i < w + 2 * radius; ++i)
            line[i] = static_cast<double>(row[columns[i]]);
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

FASTPIPO_POSE_INLINE void gaussian_impl(const float* in, float* out, std::size_t maps,
                                        std::size_t h, std::size_t w, const double* weights,
                                        std::size_t radius) {
    std::vector<float> mid(h * w);
    std::vector<double> line, acc;
    std::vector<std::size_t> lines(h + 2 * radius);  // reflect index of every extended row
    for (std::size_t i = 0; i < lines.size(); ++i)
        lines[i] = fold(static_cast<std::int64_t>(i) - static_cast<std::int64_t>(radius),
                        static_cast<std::int64_t>(h));
    std::vector<std::size_t> columns(w + 2 * radius);  // and of every extended column
    for (std::size_t i = 0; i < columns.size(); ++i)
        columns[i] = fold(static_cast<std::int64_t>(i) - static_cast<std::int64_t>(radius),
                          static_cast<std::int64_t>(w));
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
        blur_rows(src, mid.data(), h, w, weights, radius, lines, acc);
        blur_columns(mid.data(), dst, h, w, weights, radius, columns, line, acc);
    }
}

#ifdef FASTPIPO_POSE_AVX2
// The same loops compiled for AVX2 without FMA (-ffp-contract=off holds), so the bits are the
// same as the baseline build's; chosen at run time.
FASTPIPO_TARGET("avx2")
void gaussian_avx2(const float* in, float* out, std::size_t maps, std::size_t h, std::size_t w,
                   const double* weights, std::size_t radius) {
    gaussian_impl(in, out, maps, h, w, weights, radius);
}
#endif

}  // namespace

void gaussian_reflect(const float* in, float* out, std::size_t maps, std::size_t h, std::size_t w,
                      const double* weights, std::size_t radius) {
#ifdef FASTPIPO_POSE_AVX2
    if (detail::cpu_features().avx2) {
        gaussian_avx2(in, out, maps, h, w, weights, radius);
        return;
    }
#endif
    gaussian_impl(in, out, maps, h, w, weights, radius);
}

void row_argmax(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                float* value) {
    row_argmax_dispatch<float, 16>(a, rows, cols, index, value);
}

void row_argmax(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                double* value) {
    row_argmax_dispatch<double, 8>(a, rows, cols, index, value);
}

}  // namespace fastpipo
