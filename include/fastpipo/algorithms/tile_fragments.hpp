#pragma once

#include <cstddef>
#include <cstdint>

namespace fastpipo {

// The two row tests of the Ultralytics 8.4.222 tile merge (docs/semantics.md, "v0.16 Ultralytics
// tiling rules"), reproduced from its observable behavior. Every comparison and every `+ 2`, `- 2`,
// `/ 2` is a float32 operation, as in the reference's float32 tensors.
//
// extents: (n, 4) float32 x1, y1, x2, y2 in image coordinates. window_of_row: the window each row
// came from. windows: (t, 4) float32 x1, y1, x2, y2. fragment: n bytes (output).
//
// A row is a candidate when a side touches an interior edge of its own window: x1 <= wx1 + 2,
// y1 <= wy1 + 2, x2 >= wx2 - 2 or y2 >= wy2 - 2, each counted only where that window coordinate is
// not the image border (0, 0, width, height). A candidate is a fragment when some window (its own
// included) has the extent clear of its interior edges: (wx1 + 2 < x1 or wx1 == 0), (wy1 + 2 < y1
// or wy1 == 0), (wx2 - 2 > x2 or wx2 == width), (wy2 - 2 > y2 or wy2 == height).
void tile_fragments(const float* extents, const std::int64_t* window_of_row, std::size_t n,
                    const float* windows, std::size_t t, float width, float height,
                    std::uint8_t* fragment);

// extents: (n, 4) float32; offsets: (n,) float32 class offset of every row (added to all four
// coordinates); lone: f fragment rows; kept: k kept rows. restore[i] = 1 when no kept row has an
// overlap with lone[i] strictly greater than half the fragment's area. Overlap and area follow the
// reference: prod(max(min(e2, k2) - max(e1, k1), 0)) and (e2 - e1) * (e2' - e1'), float32, NaN
// (an infinite offset against itself) never greater.
void lone_fragments(const float* extents, const float* offsets, std::size_t n,
                    const std::int64_t* lone, std::size_t f, const std::int64_t* kept,
                    std::size_t k, std::uint8_t* restore);

}  // namespace fastpipo
