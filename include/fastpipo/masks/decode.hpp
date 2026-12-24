#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "fastpipo/masks/bilinear.hpp"
#include "fastpipo/masks/crops.hpp"

namespace fastpipo::masks {

// Where a map goes: an optional upsample of each (map_h, map_w) map to (mid_h, mid_w) (skipped when
// the sizes are equal), then the window [top, top + win_h) x [left, left + win_w) of the result is
// resized to (out_h, out_w). All resizing uses `bilinear` with the axes of `mode`; nothing at the
// output size is stored in float.
//
// The decoded (out_h, out_w) result may be placed inside a larger (canvas_h, canvas_w) output at
// (place_top, place_left); every canvas pixel outside it is `fill` (the `outside=` rule of a
// ResizeCrop meta). canvas_h / canvas_w of -1 mean the canvas is (out_h, out_w). out_h or out_w of
// 0 means the placed rectangle is empty and the whole canvas is `fill`.
struct DecodeGeometry {
    std::int32_t map_h, map_w;
    std::int32_t mid_h, mid_w;
    std::int32_t top, left, win_h, win_w;
    std::int32_t out_h, out_w;
    Interp mode = Interp::Bilinear;
    std::int32_t place_top = 0, place_left = 0, canvas_h = -1, canvas_w = -1;
    std::int32_t cvs_h() const { return canvas_h < 0 ? out_h : canvas_h; }
    std::int32_t cvs_w() const { return canvas_w < 0 ? out_w : canvas_w; }
};

// `maps`: n maps, row-major (n, map_h, map_w). Writes the index of the first maximum over the maps
// for every output pixel, `out` (canvas_h * canvas_w) int32; canvas pixels outside the placed
// result are `fill`.
void decode_argmax(const float* maps, std::int32_t n, const DecodeGeometry& g, std::int32_t* out,
                   std::int32_t fill = 0);

// Writes `value > threshold` (0 or 1) for maps [i0, i1), `out` (i1 - i0, canvas_h, canvas_w) uint8,
// every byte of it. With `out_is_zero` the caller passes zeroed memory and, with `bounds`, only the
// bytes inside them are written (the bindings use calloc: the untouched pages cost nothing).
// Canvas pixels outside the placed result are `fill` (0 or 1). `bounds` (nullable, 4 ints per map
// indexed from 0: c0, r0, c1, r1, canvas coordinates already clipped to the canvas) limits map i to
// columns [c0, c1) and rows [r0, r1); everything else is 0 (also where `fill` is 1) and is not
// computed.
void decode_threshold(const float* maps, std::int32_t i0, std::int32_t i1, const DecodeGeometry& g,
                      float threshold, std::uint8_t* out, const std::int32_t* bounds = nullptr,
                      std::uint8_t fill = 0, bool out_is_zero = false);

// A double threshold as the float32 the kernels compare with: round to nearest, and +-infinity from
// the value where that rounding overflows (a plain cast is undefined behavior beyond the float
// range).
inline float float_threshold(double t) {
    constexpr double kOverflow =
        3.4028235677973366e38;  // FLT_MAX plus half an ulp: ties to infinity
    if (t >= kOverflow) return std::numeric_limits<float>::infinity();
    if (t <= -kOverflow) return -std::numeric_limits<float>::infinity();
    return static_cast<float>(t);
}

// Rows [r0, r1) and columns [c0, c1) of the placed (out_h, out_w) result outside which a map cannot
// have `value > threshold` (empty when r1 <= r0 or c1 <= c0). Conservative under the rounding of
// the resize kernel; see `window_of` in masks.cpp for the argument.
struct ThresholdWindow {
    std::int32_t r0, r1, c0, c1;
};
ThresholdWindow decode_threshold_window(const float* map, const DecodeGeometry& g, float threshold);

// The tight crops (as `dense_to_crops`) of the `value > threshold` masks of `n` maps, with the
// canvas of `g` as the image; equal to `dense_to_crops(decode_threshold(...))` field for field.
// Only a conservative window of each mask is decoded: the part of the canvas whose source pixels
// can exceed the threshold (see `window_of` in masks.cpp). With `fill == 1` and a placed
// rectangle smaller than the canvas, the canvas is decoded in full. With `bounds` (see
// `decode_threshold`) mask i is decoded inside bounds i only.
OwnedCrops decode_threshold_crops(const float* maps, std::int32_t n, const DecodeGeometry& g,
                                  float threshold, std::uint8_t fill = 0,
                                  const std::int32_t* bounds = nullptr);

// torchvision `paste_masks_in_image` after the box expansion. `padded` holds n maps of
// (size, size) floats (the probability map with one zero pixel on each side), `boxes` the expanded
// integer boxes (x1, y1, x2, y2, 4 per map). Map i is resized to (max(y2 - y1 + 1, 1),
// max(x2 - x1 + 1, 1)) and the part inside the (H, W) image is written to
// out[(i - i0) * H * W ...] as `value > threshold`; pixels outside the box are 0 (not
// written when `out_is_zero` says the memory is zeroed).
void paste_threshold(const float* padded, std::int32_t size, const std::int64_t* boxes,
                     std::int32_t i0, std::int32_t i1, std::int32_t H, std::int32_t W,
                     float threshold, std::uint8_t* out, bool out_is_zero = false);

// The tight crops of those masks, equal to `dense_to_crops(paste_threshold(...))` field for field.
OwnedCrops paste_threshold_crops(const float* padded, std::int32_t size, const std::int64_t* boxes,
                                 std::int32_t n, std::int32_t H, std::int32_t W, float threshold);

}  // namespace fastpipo::masks
