#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// rtmlib 0.0.16 `object_detection.post_processings.nms` (docs/semantics.md, "v0.15 top-down
// rules"): single-class NMS in which every extent counts one pixel more. Areas are
// (x2 - x1 + 1) * (y2 - y1 + 1), the overlap width and height are max(0, .) of (x2 - x1 + 1), IoU
// is inter / (area_i + area_j - inter) in T, and a later row is kept when ovr <= threshold (so a
// NaN overlap suppresses it). `boxes` is (n, 4) xyxy row-major, `order` the processing order
// (rtmlib: scores.argsort()[::-1]); the rows are visited in that order, and the result lists
// positions into `boxes` in keep order. `threshold` is compared in T. Instantiated for float and
// double. `search` never changes the result: Auto uses the grid from 256 boxes, and every pair is
// compared when the threshold is negative or a box has no ordinary area.
template <typename T>
std::vector<std::int64_t> rtmlib_nms(const T* boxes, const std::int64_t* order, std::size_t n,
                                     T threshold, PairSearch search = PairSearch::Auto);

}  // namespace fastpipo
