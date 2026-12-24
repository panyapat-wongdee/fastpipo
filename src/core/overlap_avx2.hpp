#pragma once

#include "fastpipo/detail/cpu.hpp"

#ifdef FASTPIPO_X86_DISPATCH
namespace fastpipo::detail {

// std::min(a, b) and std::max(a, b) of <algorithm>, four doubles at a time. The operands are
// swapped on purpose: like the scalar functions, the instructions then return `a` when the values
// are equal (signed zeros) or unordered.
FASTPIPO_TARGET("avx2")
inline __m256d std_min4(__m256d a, __m256d b) {
    return _mm256_min_pd(b, a);
}
FASTPIPO_TARGET("avx2")
inline __m256d std_max4(__m256d a, __m256d b) {
    return _mm256_max_pd(b, a);
}

// Four corner columns (x1, y1, x2, y2) and the areas of four boxes, or of one box repeated.
struct Boxes4 {
    __m256d x1, y1, x2, y2, area;
};

// The overlap of HbbGeometry::metric_sv before its rounding to float32: the same operations in the
// same order, 0 where the denominator is not above 0.
FASTPIPO_TARGET("avx2")
inline __m256d overlap4(const Boxes4& a, const Boxes4& b, bool iou) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d w = std_max4(zero, _mm256_sub_pd(std_min4(a.x2, b.x2), std_max4(a.x1, b.x1)));
    const __m256d h = std_max4(zero, _mm256_sub_pd(std_min4(a.y2, b.y2), std_max4(a.y1, b.y1)));
    const __m256d inter = _mm256_mul_pd(w, h);
    const __m256d den =
        iou ? _mm256_sub_pd(_mm256_add_pd(a.area, b.area), inter) : std_min4(a.area, b.area);
    return _mm256_and_pd(_mm256_div_pd(inter, den), _mm256_cmp_pd(den, zero, _CMP_GT_OQ));
}

}  // namespace fastpipo::detail
#endif
