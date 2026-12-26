#pragma once

// Internal: row scans shared by the mask kernels. Mask bytes are 0 or 1 unless said otherwise.

#include <cstdint>
#include <cstring>

namespace fastpipo::masks::rows {

// Index of the first / last non-zero byte of row[0, w), or -1. Eight bytes at a time over the zero
// runs.
inline std::int32_t first_nonzero(const std::uint8_t* row, std::int32_t w) {
    std::int32_t x = 0;
    for (; x + 8 <= w; x += 8) {
        std::uint64_t word;
        std::memcpy(&word, row + x, 8);
        if (word) break;
    }
    for (; x < w; ++x)
        if (row[x]) return x;
    return -1;
}

inline std::int32_t last_nonzero(const std::uint8_t* row, std::int32_t w) {
    std::int32_t x = w;
    for (; x - 8 >= 0; x -= 8) {
        std::uint64_t word;
        std::memcpy(&word, row + x - 8, 8);
        if (word) break;
    }
    for (--x; x >= 0; --x)
        if (row[x]) return x;
    return -1;
}

// Number of positions where both rows are set. Mask bytes are 0 or 1, so eight at a time can be
// ANDed and the set bits counted.
inline std::int64_t and_count(const std::uint8_t* pa, const std::uint8_t* pb, std::int32_t len) {
    std::int64_t n = 0;
    std::int32_t k = 0;
    for (; k + 8 <= len; k += 8) {
        std::uint64_t wa, wb;
        std::memcpy(&wa, pa + k, 8);
        std::memcpy(&wb, pb + k, 8);
        const std::uint64_t w = wa & wb;
        if (!w) continue;
        n += static_cast<std::int64_t>((w * 0x0101010101010101ULL) >>
                                       56);  // sum of the eight 0/1 bytes
    }
    for (; k < len; ++k) n += (pa[k] & pb[k]) != 0;
    return n;
}

}  // namespace fastpipo::masks::rows
