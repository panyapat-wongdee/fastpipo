#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// Object keypoint similarity NMS and soft NMS with the rules of mmpose 1.3.2
// (`mmpose/evaluation/functional/nms.py`: `oks_iou`, `oks_nms`, `soft_oks_nms`); see
// docs/semantics.md, "v0.14 keypoint rules". The kernels run the reference's O(N^2) loops in its
// order. Everything NumPy decides by dtype is an explicit parameter here.

struct OksParams {
    const double* vars;   // (2 * sigma)^2 per keypoint, length k
    std::size_t k;        // keypoints per instance
    std::size_t d;        // values per keypoint: 2 (x, y) or 3 (x, y, visibility)
    bool use_visibility;  // keep pairs whose third values are both > visibility_threshold
    double visibility_threshold;
    bool area_f32;  // the areas are float32 in the reference: their sum rounds to float
};

// OKS of instance `x` against `g` (`k * d` values each): mean of exp(-e) over the counted
// keypoints, with e = (dx^2 + dy^2) / vars / ((area_g + area_x) / 2 + eps) / 2, dx and dy and their
// squares in T, the sum in NumPy's pairwise order, 0 when no keypoint counts. The result is stored
// as float32 (the reference fills a float32 array) and returned widened.
template <typename T>
double oks(const T* g, const T* x, double area_g, double area_x, const OksParams& p);

// Greedy OKS NMS. `order` lists the instances in processing order (score descending, decided by the
// caller); each instance not yet suppressed is kept and suppresses every later instance whose OKS,
// as a float32, is above float32(threshold) (rows with OKS <= threshold stay in the queue). Returns
// the kept indices; `suppressed_by` (optional, n entries) holds the keeper that suppressed each
// instance, -1 for kept ones. A pair of poses too far apart to reach the threshold is not computed;
// `search` BruteForce computes every pair, with the same result.
template <typename T>
std::vector<std::int64_t> oks_nms(const T* kpts, const std::int64_t* order, const double* areas,
                                  std::size_t n, double threshold, const OksParams& p,
                                  std::vector<std::int64_t>* suppressed_by,
                                  PairSearch search = PairSearch::Auto);

// Soft OKS NMS (Gaussian). `order` is the initial processing order (the caller sorts by score);
// `scores[i]` are the input scores (exact widenings when `score_f32`). Each step keeps the head of
// the queue, rescores the rest with `score * exp(-oks^2 / float32(sigma))` (float32 `exp`, the
// product rounded to float when `score_f32`) and re-sorts the rest by descending score, ties by
// descending queue position (the reference's `argsort()[::-1]`, stable). Stops after `max_det` kept
// instances (-1 = all). `kept_scores` (optional) receives the head's score at the time it was kept;
// `rest` and `rest_scores` (optional) receive the instances still queued when the loop stopped, in
// queue order, with their current scores. A rescored NaN (an OKS of 0 / 0) sorts first, as NumPy's
// `argsort()[::-1]` puts NaN first.
template <typename T>
std::vector<std::int64_t> soft_oks_nms(const T* kpts, const std::int64_t* order,
                                       const double* scores, bool score_f32, const double* areas,
                                       std::size_t n, double sigma, std::int64_t max_det,
                                       const OksParams& p, std::vector<double>* kept_scores,
                                       std::vector<std::int64_t>* rest = nullptr,
                                       std::vector<double>* rest_scores = nullptr);

}  // namespace fastpipo
