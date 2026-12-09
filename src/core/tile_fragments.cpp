#include "fastpipo/algorithms/tile_fragments.hpp"

#include <cmath>
#include <limits>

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
    for (std::size_t i = 0; i < f; ++i) {
        const std::size_t a = static_cast<std::size_t>(lone[i]);
        const float oa = offsets[a];
        const float ax1 = extents[4 * a] + oa, ay1 = extents[4 * a + 1] + oa;
        const float ax2 = extents[4 * a + 2] + oa, ay2 = extents[4 * a + 3] + oa;
        const float half = ((ax2 - ax1) * (ay2 - ay1)) / 2.0f;
        std::uint8_t covered = 0;
        for (std::size_t j = 0; j < k && !covered; ++j) {
            const std::size_t b = static_cast<std::size_t>(kept[j]);
            const float ob = offsets[b];
            const float bx1 = extents[4 * b] + ob, by1 = extents[4 * b + 1] + ob;
            const float bx2 = extents[4 * b + 2] + ob, by2 = extents[4 * b + 3] + ob;
            const float w = max_nan(min_nan(ax2, bx2) - max_nan(ax1, bx1), 0.0f);
            const float h = max_nan(min_nan(ay2, by2) - max_nan(ay1, by1), 0.0f);
            covered = (w * h) > half;
        }
        restore[i] = covered ? 0 : 1;
    }
}

}  // namespace fastpipo
