#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace fastpipo {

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
    std::vector<T> area(n);
    for (std::size_t i = 0; i < n; ++i) {
        const T* b = boxes + 4 * i;
        area[i] = (b[2] - b[0]) * (b[3] - b[1]);
    }
    std::vector<unsigned char> suppressed(n, 0);
    for (std::size_t p = 0; p < n; ++p) {
        const std::int64_t i = order[p];
        if (suppressed[static_cast<std::size_t>(i)]) continue;
        keep.push_back(i);
        const T* bi = boxes + 4 * static_cast<std::size_t>(i);
        const T iarea = area[static_cast<std::size_t>(i)];
        for (std::size_t q = p + 1; q < n; ++q) {
            const auto j = static_cast<std::size_t>(order[q]);
            if (suppressed[j]) continue;
            const T* bj = boxes + 4 * j;
            const T xx1 = std::max(bi[0], bj[0]);
            const T yy1 = std::max(bi[1], bj[1]);
            const T xx2 = std::min(bi[2], bj[2]);
            const T yy2 = std::min(bi[3], bj[3]);
            const T w = std::max(T(0), xx2 - xx1);
            const T h = std::max(T(0), yy2 - yy1);
            const T inter = w * h;
            const T ovr = inter / (iarea + area[j] - inter);
            if (static_cast<double>(ovr) > threshold) {
                suppressed[j] = 1;
                if (suppressed_by) (*suppressed_by)[j] = i;
            }
        }
    }
    return keep;
}

}  // namespace fastpipo
