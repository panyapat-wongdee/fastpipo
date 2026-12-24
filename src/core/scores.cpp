#include "fastpipo/decode/scores.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "fastpipo/detail/cpu.hpp"
#include "fastpipo/detail/parallel.hpp"

namespace fastpipo {

Candidates scan_channel_major(const float* block, std::int64_t num_classes,
                              std::int64_t num_anchors, float threshold, bool multi_label) {
    const auto a_count = static_cast<std::size_t>(num_anchors);
    const auto c_count = static_cast<std::size_t>(num_classes);
    if (a_count == 0 || c_count == 0) return Candidates{};

    // Phase 1 finds the anchors whose best class exceeds the threshold with a branch-free running
    // maximum over class rows, in chunks that stay in cache. Phase 2 looks at the few candidates
    // only, class by class.
    // static: MSVC rejects a non-static local constexpr as the array bound inside the lambda below
    // (C2131).
    static constexpr std::size_t kChunk = 2048;
    // v0.21: blocks of kChunk anchors are independent; chunks of whole blocks run on the pool
    // (at least kBlocksPerTask blocks each) and their candidates are joined in anchor order.
    constexpr std::size_t kBlocksPerTask = 2;
    const std::size_t blocks = (a_count + kChunk - 1) / kChunk;
    std::vector<Candidates> parts;
    detail::parallel_chunks(
        blocks, kBlocksPerTask * std::max<std::size_t>(1, 80 / std::max<std::size_t>(1, c_count)),
        [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t part, std::size_t b_lo, std::size_t b_hi) {
            Candidates& out = parts[part];
            float best[kChunk];
            for (std::size_t start = b_lo * kChunk; start < std::min(a_count, b_hi * kChunk);
                 start += kChunk) {
                const std::size_t len = std::min(kChunk, a_count - start);
                std::copy(block + start, block + start + len, best);
                for (std::size_t c = 1; c < c_count; ++c) {
                    const float* row = block + c * a_count + start;
                    for (std::size_t a = 0; a < len; ++a)
                        best[a] = row[a] > best[a] ? row[a] : best[a];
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
                        while (block[arg * a_count + anchor] != best[a])
                            ++arg;  // the first maximal class
                        out.anchor.push_back(static_cast<std::int64_t>(anchor));
                        out.cls.push_back(static_cast<std::int64_t>(arg));
                        out.score.push_back(best[a]);
                    }
                }
            }
        });
    if (parts.size() == 1) return std::move(parts[0]);
    Candidates out;
    for (const Candidates& part : parts) {
        out.anchor.insert(out.anchor.end(), part.anchor.begin(), part.anchor.end());
        out.cls.insert(out.cls.end(), part.cls.begin(), part.cls.end());
        out.score.insert(out.score.end(), part.score.begin(), part.score.end());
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
    if (has_threshold && act == Activation::Identity) return threshold;
    if (!has_threshold || !(threshold > 0.0f) || !(threshold < 1.0f))
        return -std::numeric_limits<float>::infinity();
    const double t =
        act == Activation::Sigmoid ? double(threshold) : double(threshold) * double(threshold);
    if (!(t > 0.0) || !(t < 1.0)) return -std::numeric_limits<float>::infinity();
    return static_cast<float>(std::log(t / (1.0 - t)) - 0.01);
}

struct Hit {
    float score;
    std::int64_t flat;
};

// Descending score, ties by ascending flat index.
bool better(const Hit& a, const Hit& b) {
    return a.score > b.score || (a.score == b.score && a.flat < b.flat);
}

// The k best of the hits added in ascending flat order, plus a few others. Each time the list is
// full it is cut to its k best; from then on a hit has to beat the k-th score, because one with an
// equal score comes later and loses the tie.
struct BestK {
    std::vector<Hit> hits;
    std::size_t k = 0, full = 0;
    bool cut = false;
    float worst = 0.0f;  // the k-th score of the last cut

    BestK() = default;
    explicit BestK(std::size_t count)
        : k(count),
          full(count < (std::size_t{1} << 40) ? std::max<std::size_t>(4 * count, 4096) : count) {}

    void add(float score, std::int64_t flat) {
        if (cut && score <= worst) return;
        hits.push_back({score, flat});
        if (hits.size() < full || k >= full) return;
        const auto last = hits.begin() + static_cast<std::ptrdiff_t>(k - 1);
        std::nth_element(hits.begin(), last, hits.end(), better);
        worst = last->score;
        cut = true;
        hits.resize(k);
    }
};

#ifdef FASTPIPO_X86_DISPATCH
inline unsigned lowest_bit(unsigned mask) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long at;
    _BitScanForward(&at, mask);
    return static_cast<unsigned>(at);
#else
    return static_cast<unsigned>(__builtin_ctz(mask));
#endif
}

FASTPIPO_TARGET("avx2")
FASTPIPO_NOINLINE std::size_t columns_from_avx2(const float* row, std::size_t n, float floor,
                                                std::int32_t* out) {
    const __m256 limit = _mm256_set1_ps(floor);
    std::size_t count = 0, c = 0;
    for (; c + 32 <= n; c += 32) {  // most blocks of a score map have no hit
        unsigned hits = 0;
        for (unsigned k = 0; k < 4; ++k) {
            const __m256 v = _mm256_loadu_ps(row + c + std::size_t{8} * k);
            // not less than, true for NaN, as !(v < floor)
            const int m = _mm256_movemask_ps(_mm256_cmp_ps(v, limit, _CMP_NLT_UQ));
            hits |= static_cast<unsigned>(m) << (8 * k);
        }
        for (; hits != 0; hits &= hits - 1)
            out[count++] = static_cast<std::int32_t>(c + lowest_bit(hits));
    }
    for (; c < n; ++c)
        if (!(row[c] < floor)) out[count++] = static_cast<std::int32_t>(c);
    return count;
}
#endif

}  // namespace

namespace detail {
std::size_t columns_from_baseline(const float* row, std::size_t n, float floor, std::int32_t* out) {
    std::size_t count = 0;
    for (std::size_t c = 0; c < n; ++c)
        if (!(row[c] < floor)) out[count++] = static_cast<std::int32_t>(c);
    return count;
}

std::size_t columns_from(const float* row, std::size_t n, float floor, std::int32_t* out) {
#ifdef FASTPIPO_X86_DISPATCH
    if (cpu_features().avx2) return columns_from_avx2(row, n, floor, out);
#endif
    return columns_from_baseline(row, n, floor, out);
}
}  // namespace detail

TopK scan_topk(const float* logits, const float* aux, std::int64_t rows, std::int64_t cols,
               Activation act, bool has_threshold, float threshold, std::int64_t k) {
    TopK out;
    if (rows <= 0 || cols <= 0 || k <= 0) return out;
    const float floor_logit = skip_below(act, has_threshold, threshold);
    // v0.21: rows are independent; chunks of rows collect their candidates, and the best k of the
    // chunks' best k are the best k of all.
    std::vector<BestK> parts;
    const std::size_t min_rows =
        std::max<std::size_t>(1, (std::size_t{1} << 20) / static_cast<std::size_t>(cols));
    detail::parallel_chunks(
        static_cast<std::size_t>(rows), min_rows, [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t part, std::size_t r_lo, std::size_t r_hi) {
            BestK best(static_cast<std::size_t>(k));
            // a row is looked at in blocks, so that the list of columns stays in the cache and
            // 32-bit column numbers are enough
            constexpr std::int64_t kBlock = 4096;
            std::vector<std::int32_t> columns(static_cast<std::size_t>(std::min(cols, kBlock)));
            for (auto r = static_cast<std::int64_t>(r_lo); r < static_cast<std::int64_t>(r_hi);
                 ++r) {
                const float* row = logits + r * cols;
                const float aux_sigmoid =
                    act == Activation::SqrtSigmoidProduct ? sigmoid32(aux[r]) : 0.0f;
                for (std::int64_t first = 0; first < cols; first += kBlock) {
                    const auto len = static_cast<std::size_t>(std::min(kBlock, cols - first));
                    const std::size_t count =
                        detail::columns_from(row + first, len, floor_logit, columns.data());
                    for (std::size_t i = 0; i < count; ++i) {
                        const std::int64_t c = first + columns[i];
                        const float x = row[c];
                        float s = x;
                        if (act == Activation::Sigmoid)
                            s = sigmoid32(x);
                        else if (act == Activation::SqrtSigmoidProduct)
                            s = std::sqrt(sigmoid32(x) * aux_sigmoid);
                        if (has_threshold && !(s > threshold)) continue;
                        best.add(s, r * cols + c);
                    }
                }
            }
            parts[part] = std::move(best);
        });
    std::vector<Hit> hits = std::move(parts[0].hits);
    for (std::size_t part = 1; part < parts.size(); ++part)
        hits.insert(hits.end(), parts[part].hits.begin(), parts[part].hits.end());
    const std::size_t keep = std::min(hits.size(), static_cast<std::size_t>(k));
    const auto cut = hits.begin() + static_cast<std::ptrdiff_t>(keep);
    if (cut != hits.end()) std::nth_element(hits.begin(), cut, hits.end(), better);
    std::sort(hits.begin(), cut, better);
    out.flat.reserve(keep);
    out.score.reserve(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        out.flat.push_back(hits[i].flat);
        out.score.push_back(hits[i].score);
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
