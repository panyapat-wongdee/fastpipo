#pragma once

#include <cstddef>
#include <cstdint>

namespace fastpipo {

// The merge of dense per-window maps of Ultralytics' tiled predict (docs/semantics.md, "v0.16
// Ultralytics tiling rules"), reproduced from its observable behavior, one output row at a time.
//
// windows: (t, 4) x1, y1, x2, y2, all of one size (w, h), inside the (H, W) output; maps[i] is the
// (h, w) map of window i. The weight of a pixel in its window is float32
// min(y + 1, h - y, x + 1, w - x).

// Class maps: a pixel takes the value of the window where its weight is greatest, the first one on
// ties. Values are copied, never computed with, so only their size (1, 2, 4 or 8 bytes) matters.
// Pixels no window covers are not written.
void tile_maps_center(const void* const* maps, std::size_t item_size, const std::int64_t* windows,
                      std::size_t t, std::int64_t H, std::int64_t W, void* out);

// Depth maps: sum(map * weight) / sum(weight), added in window order, the numerator in T and the
// weights in float32. 0 / 0 (NaN) where no window covers.
template <typename T>
void tile_maps_blend(const T* const* maps, const std::int64_t* windows, std::size_t t,
                     std::int64_t H, std::int64_t W, T* out);

extern template void tile_maps_blend<float>(const float* const*, const std::int64_t*, std::size_t,
                                            std::int64_t, std::int64_t, float*);
extern template void tile_maps_blend<double>(const double* const*, const std::int64_t*, std::size_t,
                                             std::int64_t, std::int64_t, double*);

namespace detail {
// The loops compiled for the baseline target, for the tests (the same bits).
void tile_maps_center_baseline(const void* const* maps, std::size_t item_size,
                               const std::int64_t* windows, std::size_t t, std::int64_t H,
                               std::int64_t W, void* out);
template <typename T>
void tile_maps_blend_baseline(const T* const* maps, const std::int64_t* windows, std::size_t t,
                              std::int64_t H, std::int64_t W, T* out);
extern template void tile_maps_blend_baseline<float>(const float* const*, const std::int64_t*,
                                                     std::size_t, std::int64_t, std::int64_t,
                                                     float*);
extern template void tile_maps_blend_baseline<double>(const double* const*, const std::int64_t*,
                                                      std::size_t, std::int64_t, std::int64_t,
                                                      double*);
}  // namespace detail

}  // namespace fastpipo
