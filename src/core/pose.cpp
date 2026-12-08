#include "fastpipo/decode/pose.hpp"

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

}  // namespace

void row_argmax(const float* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                float* value) {
    row_argmax_impl(a, rows, cols, index, value);
}

void row_argmax(const double* a, std::size_t rows, std::size_t cols, std::int64_t* index,
                double* value) {
    row_argmax_impl(a, rows, cols, index, value);
}

}  // namespace fastpipo
