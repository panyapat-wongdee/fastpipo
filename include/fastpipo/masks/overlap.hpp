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

// IoU `inter / ((a + b) - inter)` or IoS `inter / min(a, b)` in the count type, 0 on a zero
// denominator; the float32 quotient is widened to double.
double overlap_value(std::int64_t inter, std::int64_t area_a, std::int64_t area_b, Metric metric,
                     CountType type);

// Overlap of crops a and b of one set.
double mask_overlap(const CropSet& c, std::size_t a, std::size_t b, Metric metric, CountType type);

// Overlap of pairs (i[k], j[k]); the count type follows the image size of `c`.
std::vector<double> pair_overlaps(const CropSet& c, const std::int64_t* i, const std::int64_t* j,
                                  std::size_t e, Metric metric);

struct MaskGroups {
    std::vector<std::int64_t> indptr, indices;  // members of each group, leader first
    OwnedCrops unions;                          // OR of each group's masks (a singleton keeps its crop)
};

// supervision `mask_non_max_merge`: per class in ascending class id (one bucket when `class_ids` is
// null), the best-ranked remaining mask leads a group. Each round tests every remaining mask against
// the OR of the group so far and adds those with `overlap >= thr && overlap > 0`, best rank first;
// rounds repeat until none joins. `rank[x]` is the position of mask x in the tie-rule order (0 best).
MaskGroups mask_nmm(const CropSet& c, const std::int64_t* rank, const std::int64_t* class_ids,
                    Metric metric, double threshold);

}  // namespace fastpipo::masks
