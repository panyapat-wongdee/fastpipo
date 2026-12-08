#pragma once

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

}  // namespace fastpipo
