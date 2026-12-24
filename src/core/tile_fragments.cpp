#include "fastpipo/algorithms/tile_fragments.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "checks.hpp"

namespace fastpipo {

namespace {

// torch.min / torch.max / clamp propagate NaN; std::min / std::max do not.
inline float min_nan(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    return a < b ? a : b;
}
inline float max_nan(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    return a > b ? a : b;
}

constexpr std::size_t kSortMinFragments = 32;

// The kept boxes as columns, sorted by their top edge when `sorted`.
struct KeptBoxes {
    std::size_t k;
    std::vector<float> v;       // x1, y1, x2, y2, k values each
    std::vector<float> bottom;  // the largest y2 among the first j + 1 boxes (sorted only)

    KeptBoxes(const float* extents, const float* offsets, const std::int64_t* kept, std::size_t k_,
              bool sorted)
        : k(k_), v(4 * k_) {
        std::vector<std::pair<float, std::size_t>> order(k);
        for (std::size_t j = 0; j < k; ++j) {
            const auto b = static_cast<std::size_t>(kept[j]);
            order[j] = {extents[4 * b + 1] + offsets[b], b};
        }
        if (sorted) std::sort(order.begin(), order.end());
        for (std::size_t j = 0; j < k; ++j)
            for (std::size_t c = 0; c < 4; ++c)
                v[c * k + j] = extents[4 * order[j].second + c] + offsets[order[j].second];
        if (!sorted) return;
        bottom.assign(v.begin() + static_cast<std::ptrdiff_t>(3 * k), v.end());
        for (std::size_t j = 1; j < k; ++j) bottom[j] = std::max(bottom[j], bottom[j - 1]);
    }

    // True when one of the boxes [lo, hi) overlaps the finite box p by more than `half`. No value
    // is NaN: with p finite, both min(p2, b2) - max(p1, b1) are a number or -inf.
    bool cover(const float* p, float half, std::size_t lo, std::size_t hi) const {
        constexpr std::size_t kBlock = 64;  // tested together, then an early exit
        const float *x1 = v.data(), *y1 = x1 + k, *x2 = y1 + k, *y2 = x2 + k;
        const float px1 = p[0], py1 = p[1], px2 = p[2], py2 = p[3];
        for (std::size_t first = lo; first < hi; first += kBlock) {
            const std::size_t last = std::min(hi, first + kBlock);
            std::int32_t hit = 0;
            for (std::size_t j = first; j < last; ++j) {
                const float w = (px2 < x2[j] ? px2 : x2[j]) - (px1 > x1[j] ? px1 : x1[j]);
                const float h = (py2 < y2[j] ? py2 : y2[j]) - (py1 > y1[j] ? py1 : y1[j]);
                const float area = (w > 0.0f ? w : 0.0f) * (h > 0.0f ? h : 0.0f);
                hit |= static_cast<std::int32_t>(area > half);
            }
            if (hit) return true;
        }
        return false;
    }
};

}  // namespace

void tile_fragments(const float* extents, const std::int64_t* window_of_row, std::size_t n,
                    const float* windows, std::size_t t, float width, float height,
                    std::uint8_t* fragment) {
    detail::require_finite(extents, n * 4, "extents");
    detail::require_finite(windows, t * 4, "windows");
    detail::require_indices(window_of_row, n, t, "window_of_row");
    for (std::size_t i = 0; i < n; ++i) {
        const float* e = extents + 4 * i;
        const float* o = windows + 4 * static_cast<std::size_t>(window_of_row[i]);
        const float lo_x = o[0] + 2.0f, lo_y = o[1] + 2.0f;
        const float hi_x = o[2] - 2.0f, hi_y = o[3] - 2.0f;
        const bool candidate = (e[0] <= lo_x && o[0] != 0.0f) || (e[1] <= lo_y && o[1] != 0.0f) ||
                               (e[2] >= hi_x && o[2] != width) || (e[3] >= hi_y && o[3] != height);
        std::uint8_t result = 0;
        if (candidate) {
            for (std::size_t w = 0; w < t && !result; ++w) {
                const float* r = windows + 4 * w;
                const float rx1 = r[0] + 2.0f, ry1 = r[1] + 2.0f;
                const float rx2 = r[2] - 2.0f, ry2 = r[3] - 2.0f;
                result = (rx1 < e[0] || r[0] == 0.0f) && (ry1 < e[1] || r[1] == 0.0f) &&
                         (rx2 > e[2] || r[2] == width) && (ry2 > e[3] || r[3] == height);
            }
        }
        fragment[i] = result;
    }
}

void lone_fragments(const float* extents, const float* offsets, std::size_t n,
                    const std::int64_t* lone, std::size_t f, const std::int64_t* kept,
                    std::size_t k, std::uint8_t* restore) {
    detail::require_finite(extents, n * 4, "extents");
    if (n > 0 && offsets == nullptr) detail::fail("offsets", "must not be null");
    for (std::size_t i = 0; i < n; ++i)
        if (std::isnan(offsets[i])) detail::fail("offsets", "contains NaN");
    detail::require_indices(lone, f, n, "lone");
    detail::require_indices(kept, k, n, "kept");
    if (f == 0) return;
    // Sorting pays from a few dozen fragments (measured on the benchmark machine).
    const bool sorted = f >= kSortMinFragments;
    const KeptBoxes boxes(extents, offsets, kept, k, sorted);
    const float* top = boxes.v.data() + k;
    for (std::size_t i = 0; i < f; ++i) {
        const std::size_t a = static_cast<std::size_t>(lone[i]);
        float p[4];
        for (std::size_t c = 0; c < 4; ++c) p[c] = extents[4 * a + c] + offsets[a];
        const float half = ((p[2] - p[0]) * (p[3] - p[1])) / 2.0f;
        bool covered = false;
        // NaN (an infinite coordinate) and inf: no overlap is greater
        if (half < 0.0f) {
            // An inverted fragment: any overlap that is a number is greater, also 0. The fragment
            // can have infinite coordinates here, so the reference's NaN rule is followed.
            for (std::size_t j = 0; j < k && !covered; ++j) {
                float q[4];
                for (std::size_t c = 0; c < 4; ++c) q[c] = boxes.v[c * k + j];
                const float w = max_nan(min_nan(p[2], q[2]) - max_nan(p[0], q[0]), 0.0f);
                const float h = max_nan(min_nan(p[3], q[3]) - max_nan(p[1], q[1]), 0.0f);
                covered = w * h > half;
            }
        } else if (half < std::numeric_limits<float>::infinity()) {
            // The overlap is above half >= 0 only when it is positive, which needs a kept box with
            // y1 < p.y2 and y2 > p.y1 (a float32 difference is positive exactly when its operands
            // differ that way). Tops ascend, and the running largest bottom ascends too, so the
            // boxes that can pass are the range [lo, hi).
            std::size_t lo = 0, hi = k;
            if (sorted) {
                hi = static_cast<std::size_t>(std::lower_bound(top, top + k, p[3]) - top);
                lo = static_cast<std::size_t>(
                    std::upper_bound(boxes.bottom.begin(), boxes.bottom.end(), p[1]) -
                    boxes.bottom.begin());
            }
            covered = boxes.cover(p, half, lo, hi);
        }
        restore[i] = covered ? 0 : 1;
    }
}

}  // namespace fastpipo
