#include "fastpipo/decode/scores.hpp"

#include <cstddef>

namespace fastpipo {

Candidates scan_channel_major(const float* block, std::int64_t num_classes,
                              std::int64_t num_anchors, float threshold, bool multi_label) {
    Candidates out;
    const auto a_count = static_cast<std::size_t>(num_anchors);
    const auto c_count = static_cast<std::size_t>(num_classes);
    if (a_count == 0 || c_count == 0) return out;

    if (!multi_label) {
        std::vector<float> best(block, block + a_count);
        std::vector<std::int32_t> arg(a_count, 0);
        for (std::size_t c = 1; c < c_count; ++c) {
            const float* row = block + c * a_count;
            for (std::size_t a = 0; a < a_count; ++a) {
                if (row[a] > best[a]) {  // strictly greater: the first class wins a tie
                    best[a] = row[a];
                    arg[a] = static_cast<std::int32_t>(c);
                }
            }
        }
        for (std::size_t a = 0; a < a_count; ++a) {
            if (best[a] > threshold) {
                out.anchor.push_back(static_cast<std::int64_t>(a));
                out.cls.push_back(arg[a]);
                out.score.push_back(best[a]);
            }
        }
        return out;
    }

    // Multi-label: count per anchor, then fill class by class so every anchor lists its classes
    // ascending.
    std::vector<std::int64_t> start(a_count + 1, 0);
    for (std::size_t c = 0; c < c_count; ++c) {
        const float* row = block + c * a_count;
        for (std::size_t a = 0; a < a_count; ++a) start[a + 1] += row[a] > threshold ? 1 : 0;
    }
    for (std::size_t a = 0; a < a_count; ++a) start[a + 1] += start[a];
    const auto total = static_cast<std::size_t>(start[a_count]);
    out.anchor.resize(total);
    out.cls.resize(total);
    out.score.resize(total);
    std::vector<std::int64_t> cursor(start.begin(), start.end() - 1);
    for (std::size_t c = 0; c < c_count; ++c) {
        const float* row = block + c * a_count;
        for (std::size_t a = 0; a < a_count; ++a) {
            if (row[a] > threshold) {
                const auto k = static_cast<std::size_t>(cursor[a]++);
                out.anchor[k] = static_cast<std::int64_t>(a);
                out.cls[k] = static_cast<std::int64_t>(c);
                out.score[k] = row[a];
            }
        }
    }
    return out;
}

}  // namespace fastpipo
