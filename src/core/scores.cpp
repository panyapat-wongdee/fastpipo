#include "fastpipo/decode/scores.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>

namespace fastpipo {

Candidates scan_channel_major(const float* block, std::int64_t num_classes,
                              std::int64_t num_anchors, float threshold, bool multi_label) {
    Candidates out;
    const auto a_count = static_cast<std::size_t>(num_anchors);
    const auto c_count = static_cast<std::size_t>(num_classes);
    if (a_count == 0 || c_count == 0) return out;

    // Phase 1 finds the anchors whose best class exceeds the threshold with a branch-free running
    // maximum over class rows, in chunks that stay in cache. Phase 2 looks at the few candidates
    // only, class by class.
    constexpr std::size_t kChunk = 2048;
    float best[kChunk];
    for (std::size_t start = 0; start < a_count; start += kChunk) {
        const std::size_t len = std::min(kChunk, a_count - start);
        std::copy(block + start, block + start + len, best);
        for (std::size_t c = 1; c < c_count; ++c) {
            const float* row = block + c * a_count + start;
            for (std::size_t a = 0; a < len; ++a) best[a] = row[a] > best[a] ? row[a] : best[a];
        }
        for (std::size_t a = 0; a < len; ++a) {
            if (!(best[a] > threshold)) continue;
            const std::size_t anchor = start + a;
            if (multi_label) {
                for (std::size_t c = 0; c < c_count; ++c) {
                    const float v = block[c * a_count + anchor];
                    if (v > threshold) {
                        out.anchor.push_back(static_cast<std::int64_t>(anchor));
                        out.cls.push_back(static_cast<std::int64_t>(c));
                        out.score.push_back(v);
                    }
                }
            } else {
                std::size_t arg = 0;
                while (block[arg * a_count + anchor] != best[a]) ++arg;  // the first maximal class
                out.anchor.push_back(static_cast<std::int64_t>(anchor));
                out.cls.push_back(static_cast<std::int64_t>(arg));
                out.score.push_back(best[a]);
            }
        }
    }
    return out;
}

namespace {

float sigmoid32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Lower bound on a logit below which the activated score cannot exceed `threshold` (a margin of
// 0.01 in logit space is far above the few-ulp error of the activation). -inf disables the skip.
float skip_below(Activation act, bool has_threshold, float threshold) {
    if (!has_threshold || act == Activation::Identity || !(threshold > 0.0f) || !(threshold < 1.0f))
        return -std::numeric_limits<float>::infinity();
    const double t =
        act == Activation::Sigmoid ? double(threshold) : double(threshold) * double(threshold);
    if (!(t > 0.0) || !(t < 1.0)) return -std::numeric_limits<float>::infinity();
    return static_cast<float>(std::log(t / (1.0 - t)) - 0.01);
}

}  // namespace

TopK scan_topk(const float* logits, const float* aux, std::int64_t rows, std::int64_t cols,
               Activation act, bool has_threshold, float threshold, std::int64_t k) {
    TopK out;
    if (rows <= 0 || cols <= 0 || k <= 0) return out;
    const float floor_logit = skip_below(act, has_threshold, threshold);
    std::vector<std::int64_t> flat;
    std::vector<float> score;
    for (std::int64_t r = 0; r < rows; ++r) {
        const float* row = logits + r * cols;
        const float aux_sigmoid = act == Activation::SqrtSigmoidProduct ? sigmoid32(aux[r]) : 0.0f;
        for (std::int64_t c = 0; c < cols; ++c) {
            const float x = row[c];
            if (x < floor_logit) continue;
            float s = x;
            if (act == Activation::Sigmoid)
                s = sigmoid32(x);
            else if (act == Activation::SqrtSigmoidProduct)
                s = std::sqrt(sigmoid32(x) * aux_sigmoid);
            if (has_threshold && !(s > threshold)) continue;
            flat.push_back(r * cols + c);
            score.push_back(s);
        }
    }
    std::vector<std::size_t> order(flat.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    // flat indices ascend with position, so ties break on position
    const auto better = [&score](std::size_t a, std::size_t b) {
        return score[a] > score[b] || (score[a] == score[b] && a < b);
    };
    const std::size_t keep = std::min(order.size(), static_cast<std::size_t>(k));
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      better);
    out.flat.reserve(keep);
    out.score.reserve(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        out.flat.push_back(flat[order[i]]);
        out.score.push_back(score[order[i]]);
    }
    return out;
}

bool all_finite(const double* values, std::size_t n) {
    constexpr std::size_t kChunk = 4096;
    for (std::size_t start = 0; start < n; start += kChunk) {
        const std::size_t len = std::min(kChunk, n - start);
        std::uint64_t bad = 0;
        for (std::size_t i = 0; i < len; ++i) {
            std::uint64_t bits;
            std::memcpy(&bits, values + start + i, sizeof bits);
            bad |=
                static_cast<std::uint64_t>((bits & 0x7ff0000000000000ull) == 0x7ff0000000000000ull);
        }
        if (bad) return false;
    }
    return true;
}

bool all_finite(const float* values, std::size_t n) {
    constexpr std::size_t kChunk = 8192;
    for (std::size_t start = 0; start < n; start += kChunk) {
        const std::size_t len = std::min(kChunk, n - start);
        std::uint32_t bad = 0;
        for (std::size_t i = 0; i < len; ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, values + start + i, sizeof bits);
            bad |= static_cast<std::uint32_t>((bits & 0x7f800000u) == 0x7f800000u);
        }
        if (bad) return false;
    }
    return true;
}

}  // namespace fastpipo
