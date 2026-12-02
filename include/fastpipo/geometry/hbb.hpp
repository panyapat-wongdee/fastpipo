#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>

#include "fastpipo/types.hpp"

namespace fastpipo {

// Horizontal boxes, xyxy layout, N x 4 contiguous. The operation order of every
// formula below is part of the contract: it mirrors SAHI 0.14.1 so that results
// are bit-identical (see docs/semantics.md).
template <typename T>
class HbbGeometry {
public:
    static constexpr std::size_t kStride = 4;
    using Scalar = T;
    using SvMetric = float;

    static constexpr bool kOriented = false;
    // The count is unused; it keeps the constructor shape of ObbGeometry.
    explicit HbbGeometry(const T* boxes, std::size_t = 0) : b_(boxes) {}

    // The boxes themselves are the grid input.
    const T* grid_boxes() const { return b_; }

    // Key for the deterministic tie-break: the box itself.
    static void tie_key(const T* box, T out[4]) {
        out[0] = box[0];
        out[1] = box[1];
        out[2] = box[2];
        out[3] = box[3];
    }

    T area(std::size_t i) const {
        const T* p = b_ + kStride * i;
        return std::max(T(0), p[2] - p[0]) * std::max(T(0), p[3] - p[1]);
    }

    // True when the two rectangles share positive area.
    bool overlaps(std::size_t i, std::size_t j) const {
        const T* a = b_ + kStride * i;
        const T* c = b_ + kStride * j;
        return std::min(a[2], c[2]) > std::max(a[0], c[0]) &&
               std::min(a[3], c[3]) > std::max(a[1], c[1]);
    }

    // Phase 1 metric in T. Returns 0 when the denominator is <= 0.
    T metric(std::size_t i, std::size_t j, Metric m) const {
        const T* a = b_ + kStride * i;
        const T* c = b_ + kStride * j;
        const T iw = std::max(T(0), std::min(a[2], c[2]) - std::max(a[0], c[0]));
        const T ih = std::max(T(0), std::min(a[3], c[3]) - std::max(a[1], c[1]));
        const T inter = iw * ih;
        const T ai = area(i);
        const T aj = area(j);
        const T den = (m == Metric::IoU) ? ((ai + aj) - inter) : std::min(ai, aj);
        return den > T(0) ? inter / den : T(0);
    }

    // supervision metric: evaluated in double from the T values, then rounded to float. Returns 0
    // when the denominator is <= 0. Areas are clamped at 0 (supervision does not clamp; inverted
    // boxes are a documented difference).
    float metric_sv(std::size_t i, std::size_t j, Metric m) const {
        const T* a = b_ + kStride * i;
        const T* c = b_ + kStride * j;
        const double iw =
            std::max(0.0, std::min<double>(a[2], c[2]) - std::max<double>(a[0], c[0]));
        const double ih =
            std::max(0.0, std::min<double>(a[3], c[3]) - std::max<double>(a[1], c[1]));
        const double inter = iw * ih;
        const double ai = std::max(0.0, static_cast<double>(a[2]) - a[0]) *
                          std::max(0.0, static_cast<double>(a[3]) - a[1]);
        const double aj = std::max(0.0, static_cast<double>(c[2]) - c[0]) *
                          std::max(0.0, static_cast<double>(c[3]) - c[1]);
        const double den = (m == Metric::IoU) ? ((ai + aj) - inter) : std::min(ai, aj);
        return den > 0.0 ? static_cast<float>(inter / den) : 0.0f;
    }

    // Phase 2 metric in double on explicit boxes. Returns NaN when the denominator
    // is <= 0, so `>= threshold` is false (SAHI yields NaN there as well).
    static double metric64(const double* a, const double* c, Metric m) {
        const double iw = std::max(0.0, std::min(a[2], c[2]) - std::max(a[0], c[0]));
        const double ih = std::max(0.0, std::min(a[3], c[3]) - std::max(a[1], c[1]));
        const double inter = iw * ih;
        const double ai = std::max(0.0, a[2] - a[0]) * std::max(0.0, a[3] - a[1]);
        const double aj = std::max(0.0, c[2] - c[0]) * std::max(0.0, c[3] - c[1]);
        const double den = (m == Metric::IoU) ? ((ai + aj) - inter) : std::min(ai, aj);
        return den > 0.0 ? inter / den : std::numeric_limits<double>::quiet_NaN();
    }

    // Union of two boxes, accumulated into a.
    static void unite(double* a, const double* c) {
        a[0] = std::min(a[0], c[0]);
        a[1] = std::min(a[1], c[1]);
        a[2] = std::max(a[2], c[2]);
        a[3] = std::max(a[3], c[3]);
    }

private:
    const T* b_;
};

}  // namespace fastpipo
