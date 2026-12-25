#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fastpipo/masks/crops.hpp"
#include "fastpipo/types.hpp"

namespace fastpipo::masks {

// supervision counts pixels in float32 while H * W <= 2**24 (exact), else in float64.
enum class CountType { F32, F64 };

inline CountType count_type(std::int64_t image_h, std::int64_t image_w) {
    return image_h * image_w <= (std::int64_t{1} << 24) ? CountType::F32 : CountType::F64;
}

// IoU `inter / (a + (b - inter))` (supervision 0.33: the union is exact; 0.32.3 rounded `a + b` in
// float32) or IoS `inter / min(a, b)` in the count type, 0 on a zero denominator; the float32
// quotient is widened to double.
double overlap_value(std::int64_t inter, std::int64_t area_a, std::int64_t area_b, Metric metric,
                     CountType type);

// Overlap of crops a and b of one set.
double mask_overlap(const CropSet& c, std::size_t a, std::size_t b, Metric metric, CountType type);

// Overlap of every crop of `a` with every crop of `b` (two sets of one image size), row-major
// (a.n, b.n) into `out`. Pairs whose crop rectangles do not intersect have 0 intersecting pixels.
void cross_overlaps(const CropSet& a, const CropSet& b, Metric metric, CountType type, double* out);

// Overlap of pairs (i[k], j[k]); the count type follows the image size of `c`.
std::vector<double> pair_overlaps(const CropSet& c, const std::int64_t* i, const std::int64_t* j,
                                  std::size_t e, Metric metric);

struct NmsClaims {
    std::vector<std::int64_t> keeper,
        member;  // each suppressed mask and the keeper that claimed it
};

// supervision `mask_non_max_suppression`: masks in rank order (`rank[x]`, 0 best); a kept mask
// suppresses every later, not yet suppressed mask of its candidate list with overlap `> threshold`
// (strict). The candidate pairs (i[k], j[k]) must contain every pair of same-bucket masks with
// intersecting crop rectangles; the overlap is computed only for pairs whose earlier mask is kept
// and whose later mask is not suppressed yet. Claims come in keeper rank order, then member rank
// order.
NmsClaims mask_nms_select(const CropSet& c, const std::int64_t* rank, const std::int64_t* i,
                          const std::int64_t* j, std::size_t e, Metric metric, double threshold);

struct MaskGroups {
    std::vector<std::int64_t> indptr, indices;  // members of each group, leader first
    OwnedCrops
        unions;  // OR of each group's masks (a singleton keeps its crop, or has an empty one)
};

// supervision `mask_non_max_merge`: per class in ascending class id (one bucket when `class_ids` is
// null), the best-ranked remaining mask leads a group. Each round tests every remaining mask
// against the OR of the group so far and adds those with `overlap >= thr && overlap > 0`, best rank
// first; rounds repeat until none joins. `rank[x]` is the position of mask x in the tie-rule order
// (0 best). Without `copy_singletons` the crop of a group of one mask is {0, 0} at {0, 0}, for a
// caller that has that mask already.
MaskGroups mask_nmm(const CropSet& c, const std::int64_t* rank, const std::int64_t* class_ids,
                    Metric metric, double threshold, bool copy_singletons = true);

}  // namespace fastpipo::masks
