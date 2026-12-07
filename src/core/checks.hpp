#pragma once

// Internal precondition checks for the core entry points. They run in O(n), throw
// std::invalid_argument (nanobind maps it to ValueError) and name the offending argument.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastpipo {
namespace detail {

[[noreturn]] inline void fail(const char* name, const char* what) {
    throw std::invalid_argument(std::string(name) + " " + what);
}

template <class T>
void require_finite(const T* v, std::size_t n, const char* name) {
    if (n == 0) return;
    if (v == nullptr) fail(name, "must not be null");
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(v[i])) fail(name, "contains NaN or inf");
}

// lo <= v <= hi; NaN fails.
inline void require_in_range(double v, double lo, double hi, const char* name) {
    if (!(v >= lo && v <= hi)) fail(name, "is outside the allowed range");
}

inline void require_not_nan(double v, const char* name) {
    if (std::isnan(v)) fail(name, "must not be NaN");
}

inline void require_indices(const std::int64_t* idx, std::size_t n, std::size_t bound,
                            const char* name) {
    if (n > 0 && idx == nullptr) fail(name, "must not be null");
    for (std::size_t i = 0; i < n; ++i)
        if (idx[i] < 0 || static_cast<std::size_t>(idx[i]) >= bound)
            fail(name, "has an index out of range");
}

inline void require_permutation(const std::int64_t* p, std::size_t n, const char* name) {
    if (n > 0 && p == nullptr) fail(name, "must not be null");
    std::vector<std::uint8_t> seen(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] < 0 || static_cast<std::size_t>(p[i]) >= n || seen[static_cast<std::size_t>(p[i])])
            fail(name, "must be a permutation of range(n)");
        seen[static_cast<std::size_t>(p[i])] = 1;
    }
}

}  // namespace detail
}  // namespace fastpipo
