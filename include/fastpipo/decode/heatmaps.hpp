#pragma once

#include <cstdint>

namespace fastpipo {

// Keypoint R-CNN heatmap decoding (torchvision `heatmaps_to_keypoints`): bicubic upsampling of
// each `h x w` map to `out_h x out_w` (`align_corners=False`, A = -0.75, indices clamped to the
// border), fused with the argmax over the flattened upsampled map, so no full upsampled map is
// kept, and rows whose upper bound is below a value already reached are left out (only the
// width-pass intermediate, `h x out_w` floats).
//
// The arithmetic reproduces torch 2.11's CPU kernel bit for bit on x86-64 builds (probe `bicubic`,
// docs/semantics.md, "v0.14 keypoint rules"): source index `fma(scale, i + 0.5f, -0.5f)` with
// `scale = float(in) / float(out)`, the cubic coefficients and the four-tap sums with the fused
// multiply-adds of that build (written with std::fma, so the result does not depend on the
// compiler's contraction or on the CPU), width pass first, then height.
//
// `maps` is `nk` row-major maps. `pos[k]` receives the flat index `y * out_w + x` of the first
// maximum of map k (the first index on ties, as torch's argmax), `value[k]` the upsampled value
// there. Maps must be finite.
void heatmap_argmax(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                    std::int64_t out_h, std::int64_t out_w, std::int64_t* pos, float* value);

namespace detail {
// Every row upsampled with the portable loops: what heatmap_argmax must equal, which uses AVX2 and
// FMA where the CPU has them and leaves out rows that cannot hold the maximum (for the tests).
void heatmap_argmax_baseline(const float* maps, std::int64_t nk, std::int64_t h, std::int64_t w,
                             std::int64_t out_h, std::int64_t out_w, std::int64_t* pos,
                             float* value);
}  // namespace detail

}  // namespace fastpipo
