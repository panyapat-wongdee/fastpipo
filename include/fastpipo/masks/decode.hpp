#pragma once

#include <cstddef>
#include <cstdint>

namespace fastpipo::masks {

// Where a map goes: an optional upsample of each (map_h, map_w) map to (mid_h, mid_w) (skipped when
// the sizes are equal), then the window [top, top + win_h) x [left, left + win_w) of the result is
// resized to (out_h, out_w). All resizing uses `bilinear`; nothing at the output size is stored in
// float.
struct DecodeGeometry {
    std::int32_t map_h, map_w;
    std::int32_t mid_h, mid_w;
    std::int32_t top, left, win_h, win_w;
    std::int32_t out_h, out_w;
};

// `maps`: n maps, row-major (n, map_h, map_w). Writes the index of the first maximum over the maps
// for every output pixel, `out` (out_h * out_w) int32.
void decode_argmax(const float* maps, std::int32_t n, const DecodeGeometry& g, std::int32_t* out);

// Writes `value > threshold` (0 or 1) for maps [i0, i1), `out` (i1 - i0, out_h, out_w) uint8.
// `bounds` (nullable, 4 ints per map indexed from 0: c0, r0, c1, r1, already clipped to the output)
// limits map i to columns [c0, c1) and rows [r0, r1); everything else is 0 and is not computed.
void decode_threshold(const float* maps, std::int32_t i0, std::int32_t i1, const DecodeGeometry& g,
                      float threshold, std::uint8_t* out, const std::int32_t* bounds = nullptr);

}  // namespace fastpipo::masks
