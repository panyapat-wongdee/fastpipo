#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastpipo {

// Score scans for the detector decoders (docs/semantics.md, "v0.13 decoding rules"). They read the
// raw tensor in its native layout and return only the candidates, so the caller never builds a
// transposed or activated copy of the full tensor.

// Candidate (anchor, class, score) triples, parallel arrays.
struct Candidates {
    std::vector<std::int64_t> anchor, cls;
    std::vector<float> score;
};

// `block` points at the first class row of a channel-major image: row c of the class block is
// block[c * num_anchors .. (c + 1) * num_anchors). Rows after the class block (mask coefficients,
// keypoints, angle) are never read.
//
// Best class (multi_label = false): per anchor the class with the largest score, the first class on
// ties (as torch.max(dim)); kept when score > threshold; anchors ascending. Multi-label: every
// (anchor, class) with score > threshold, anchor-major then class ascending (the row-major order of
// torch.where on an (anchors, classes) matrix). Scores must be finite.
Candidates scan_channel_major(const float* block, std::int64_t num_classes,
                              std::int64_t num_anchors, float threshold, bool multi_label);

// Activation applied by scan_topk before the threshold and the cut.
//   Identity:           score = x
//   Sigmoid:            score = 1 / (1 + exp(-x))                       (float32)
//   SqrtSigmoidProduct: score = sqrt(sigmoid(x) * sigmoid(aux[row]))    (FCOS: class logit,
//   centerness logit)
enum class Activation : std::int32_t { Identity = 0, Sigmoid = 1, SqrtSigmoidProduct = 2 };

struct TopK {
    std::vector<std::int64_t> flat;  // row * cols + col
    std::vector<float> score;
};

// Activates the (rows, cols) row-major `logits` (never materialized in full), keeps the elements
// with score > threshold when `has_threshold`, and returns the `k` largest in score-descending
// order, ties by ascending flat index (torch.topk's order on ties is not defined;
// docs/semantics.md). `aux` is read only for SqrtSigmoidProduct (one logit per row). With fewer
// than `k` candidates all of them are returned.
TopK scan_topk(const float* logits, const float* aux, std::int64_t rows, std::int64_t cols,
               Activation act, bool has_threshold, float threshold, std::int64_t k);

namespace detail {
// The columns c of row[0, n) with !(row[c] < floor), ascending, written to `out` (room for n);
// returns their number. AVX2 where the CPU has it; the baseline loop gives the same list (tests).
std::size_t columns_from(const float* row, std::size_t n, float floor, std::int32_t* out);
std::size_t columns_from_baseline(const float* row, std::size_t n, float floor, std::int32_t* out);
}  // namespace detail

// True when none of the n values is NaN or infinite (exponent bits all ones). Branch-free inside
// chunks so it vectorizes; stops at the first chunk with a bad value.
bool all_finite(const float* values, std::size_t n);
bool all_finite(const double* values, std::size_t n);

}  // namespace fastpipo
