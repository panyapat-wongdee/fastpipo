// NumPy's float64 `add.reduce` over one dimension: below 8 elements left to right, up to 128
// eight accumulators combined as ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)) then the tail, above 128 two
// halves split at n/2 rounded down to a multiple of 8 (docs/semantics.md, "Where NumPy stays in
// charge").
#pragma once

#include <cstddef>

namespace fastpipo::detail {

// `stride` in elements, for a column of a table.
inline double pairwise_sum(const double* a, std::size_t n, std::size_t stride = 1) {
    if (n < 8) {
        double res = 0.0;
        for (std::size_t i = 0; i < n; ++i) res += a[i * stride];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (std::size_t k = 0; k < 8; ++k) r[k] = a[k * stride];
        std::size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (std::size_t k = 0; k < 8; ++k) r[k] += a[(i + k) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i * stride];
        return res;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
}

}  // namespace fastpipo::detail
