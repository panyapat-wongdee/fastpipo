#include "fastpipo/masks/crops.hpp"

#include <algorithm>
#include <cstring>

namespace fastpipo::masks {

OwnedCrops dense_to_crops(const std::uint8_t* dense, std::size_t n, std::int32_t h,
                          std::int32_t w) {
    OwnedCrops out;
    out.indptr.assign(n + 1, 0);
    out.offsets.assign(n * 2, 0);
    out.shapes.assign(n * 2, 0);
    const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t* m = dense + i * plane;
        std::int32_t y0 = h, y1 = -1, x0 = w, x1 = -1;
        for (std::int32_t y = 0; y < h; ++y) {
            const std::uint8_t* row = m + static_cast<std::size_t>(y) * w;
            std::int32_t first = -1, last = -1;
            for (std::int32_t x = 0; x < w; ++x)
                if (row[x]) {
                    first = x;
                    break;
                }
            if (first < 0) continue;
            for (std::int32_t x = w - 1; x >= first; --x)
                if (row[x]) {
                    last = x;
                    break;
                }
            y0 = std::min(y0, y);
            y1 = y;
            x0 = std::min(x0, first);
            x1 = std::max(x1, last);
        }
        if (y1 >= 0) {
            const std::int32_t ch = y1 - y0 + 1, cw = x1 - x0 + 1;
            out.offsets[2 * i] = x0;
            out.offsets[2 * i + 1] = y0;
            out.shapes[2 * i] = ch;
            out.shapes[2 * i + 1] = cw;
            const std::size_t base = out.data.size();
            out.data.resize(base + static_cast<std::size_t>(ch) * cw);
            for (std::int32_t y = 0; y < ch; ++y) {
                const std::uint8_t* src = m + static_cast<std::size_t>(y0 + y) * w + x0;
                std::uint8_t* dst = out.data.data() + base + static_cast<std::size_t>(y) * cw;
                for (std::int32_t x = 0; x < cw; ++x) dst[x] = src[x] != 0;
            }
        }
        out.indptr[i + 1] = static_cast<std::int64_t>(out.data.size());
    }
    return out;
}

void crops_to_dense(const CropSet& c, std::uint8_t* out) {
    const std::size_t plane = static_cast<std::size_t>(c.image_h) * static_cast<std::size_t>(c.image_w);
    std::memset(out, 0, c.n * plane);
    for (std::size_t i = 0; i < c.n; ++i) {
        const std::int32_t x = c.offsets[2 * i], y = c.offsets[2 * i + 1];
        const std::int32_t ch = c.shapes[2 * i], cw = c.shapes[2 * i + 1];
        const std::uint8_t* src = c.data + c.indptr[i];
        std::uint8_t* dst = out + i * plane;
        for (std::int32_t r = 0; r < ch; ++r)
            std::memcpy(dst + static_cast<std::size_t>(y + r) * c.image_w + x,
                        src + static_cast<std::size_t>(r) * cw, static_cast<std::size_t>(cw));
    }
}

std::int64_t crop_area(const CropSet& c, std::size_t i) {
    std::int64_t a = 0;
    for (std::int64_t k = c.indptr[i]; k < c.indptr[i + 1]; ++k) a += c.data[k] != 0;
    return a;
}

}  // namespace fastpipo::masks
