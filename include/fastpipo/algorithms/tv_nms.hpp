#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define FASTPIPO_TV_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define FASTPIPO_TV_RESTRICT __restrict
#else
#define FASTPIPO_TV_RESTRICT
#endif

namespace fastpipo {

namespace detail {

// over[q] = double(IoU(i, q)) > threshold for q in [first, n), the arithmetic of torchvision's
// kernel. A free function with restrict pointers: the byte stores would otherwise be assumed to
// alias the coordinates and the loop would stay scalar.
template <typename T>
void tv_overlaps(const T* FASTPIPO_TV_RESTRICT x1, const T* FASTPIPO_TV_RESTRICT y1,
                 const T* FASTPIPO_TV_RESTRICT x2, const T* FASTPIPO_TV_RESTRICT y2,
                 const T* FASTPIPO_TV_RESTRICT area, unsigned char* FASTPIPO_TV_RESTRICT over,
                 std::size_t first, std::size_t n, T ix1, T iy1, T ix2, T iy2, T iarea, T limit) {
    for (std::size_t q = first; q < n; ++q) {
        const T xx1 = std::max(ix1, x1[q]);
        const T yy1 = std::max(iy1, y1[q]);
        const T xx2 = std::min(ix2, x2[q]);
        const T yy2 = std::min(iy2, y2[q]);
        const T w = std::max(T(0), xx2 - xx1);
        const T h = std::max(T(0), yy2 - yy1);
        const T inter = w * h;
        over[q] = static_cast<unsigned char>((inter / (iarea + area[q] - inter)) > limit);
    }
}

}  // namespace detail

// torchvision's CPU NMS kernel (`torchvision.ops.nms`), reproduced from its observable behavior
// (docs/semantics.md, "v0.13 decoding rules"): rows are visited by score descending with a stable
// sort (equal scores keep input order); areas are (x2 - x1) * (y2 - y1) without clamping; the
// overlap width and height are max(0, .); IoU is inter / (area_i + area_j - inter) in T; a later
// row is suppressed when double(IoU) > threshold. `boxes` is (n, 4) xyxy row-major. Returns the
// kept input indices in kernel order. When `suppressed_by` is given it receives, per input row, the
// input index of the first keeper that suppressed it (-1 for keepers). Scores must be finite.
template <typename T>
std::vector<std::int64_t> tv_nms(const T* boxes, const T* scores, std::size_t n, double threshold,
                                 std::vector<std::int64_t>* suppressed_by = nullptr) {
    std::vector<std::int64_t> keep;
    if (suppressed_by) suppressed_by->assign(n, -1);
    if (n == 0) return keep;
    std::vector<std::int64_t> order(n);
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [scores](std::int64_t a, std::int64_t b) { return scores[a] > scores[b]; });
    // Coordinates in rank order, one array per field: the inner loop then runs over contiguous
    // memory.
    std::vector<T> x1(n), y1(n), x2(n), y2(n), area(n);
    for (std::size_t p = 0; p < n; ++p) {
        const T* b = boxes + 4 * static_cast<std::size_t>(order[p]);
        x1[p] = b[0];
        y1[p] = b[1];
        x2[p] = b[2];
        y2[p] = b[3];
        area[p] = (b[2] - b[0]) * (b[3] - b[1]);
    }
    // double(ovr) > threshold for a T-valued ovr is the same as ovr > the largest T not above the
    // threshold.
    T limit = static_cast<T>(threshold);
    if (static_cast<double>(limit) > threshold)
        limit = std::nextafter(limit, -std::numeric_limits<T>::infinity());
    std::vector<unsigned char> suppressed(n, 0), over(n, 0);
    std::vector<std::int64_t> by(n, -1);
    for (std::size_t p = 0; p < n; ++p) {
        if (suppressed[p]) continue;
        keep.push_back(order[p]);
        const T ix1 = x1[p], iy1 = y1[p], ix2 = x2[p], iy2 = y2[p], iarea = area[p];
        detail::tv_overlaps<T>(x1.data(), y1.data(), x2.data(), y2.data(), area.data(), over.data(),
                               p + 1, n, ix1, iy1, ix2, iy2, iarea, limit);
        const std::int64_t me = order[p];
        for (std::size_t q = p + 1; q < n; ++q) {
            if (over[q] && !suppressed[q]) {
                suppressed[q] = 1;
                by[q] = me;
            }
        }
    }
    if (suppressed_by)
        for (std::size_t p = 0; p < n; ++p)
            (*suppressed_by)[static_cast<std::size_t>(order[p])] = by[p];
    return keep;
}

// tv_nms on `count` independent inputs (the images of a batch, v0.21): input b is boxes[b] (n[b]
// rows) and scores[b]. The inputs run several at once when they hold at least 4,096 rows in all;
// each one is the serial kernel, so result b equals tv_nms on input b alone.
template <typename T>
std::vector<std::vector<std::int64_t>> tv_nms_many(const T* const* boxes, const T* const* scores,
                                                   const std::size_t* n, std::size_t count,
                                                   double threshold);

// Instantiated in src/core/tv_nms.cpp, which is compiled for speed: the Python extension is built
// with -Os, and the size-optimized copy of this loop is not vectorized (about 2.5x slower).
extern template std::vector<std::int64_t> tv_nms<float>(const float*, const float*, std::size_t,
                                                        double, std::vector<std::int64_t>*);
extern template std::vector<std::int64_t> tv_nms<double>(const double*, const double*, std::size_t,
                                                         double, std::vector<std::int64_t>*);
extern template std::vector<std::vector<std::int64_t>> tv_nms_many<float>(const float* const*,
                                                                          const float* const*,
                                                                          const std::size_t*,
                                                                          std::size_t, double);
extern template std::vector<std::vector<std::int64_t>> tv_nms_many<double>(const double* const*,
                                                                           const double* const*,
                                                                           const std::size_t*,
                                                                           std::size_t, double);

}  // namespace fastpipo
