#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastpipo::masks {

// Non-owning view of N boolean crops. Crop i covers rows [y, y + h) and columns [x, x + w) of an
// image_h x image_w image; its h * w bytes (0 or 1) are stored row-major at data[indptr[i]...].
struct CropSet {
    const std::uint8_t* data;
    const std::int64_t* indptr;   // n + 1
    const std::int32_t* offsets;  // n * 2: x, y
    const std::int32_t* shapes;   // n * 2: h, w
    std::size_t n;
    std::int32_t image_h, image_w;
};

struct OwnedCrops {
    std::vector<std::uint8_t> data;
    std::vector<std::int64_t> indptr;
    std::vector<std::int32_t> offsets, shapes;
    CropSet view(std::int32_t h, std::int32_t w) const {
        return CropSet{
            data.data(), indptr.data(), offsets.data(), shapes.data(), shapes.size() / 2, h, w};
    }
};

// Tight crops of N dense masks (n * h * w bytes, any non-zero byte is True). An empty mask gets a
// crop of shape {0, 0} at offset {0, 0}.
OwnedCrops dense_to_crops(const std::uint8_t* dense, std::size_t n, std::int32_t h, std::int32_t w);

// Writes n * image_h * image_w bytes (0 or 1); `out` is fully written. With `out_is_zero` the
// caller guarantees `out` is already zero (a calloc'ed buffer, whose untouched pages the OS maps
// lazily) and only the crop rows are written.
// With `rows`, plane k of `out` is mask rows[k] (`count` of them) instead of every mask in order.
void crops_to_dense(const CropSet& c, std::uint8_t* out, bool out_is_zero = false,
                    const std::int64_t* rows = nullptr, std::size_t count = 0);

// Number of True pixels of crop i.
std::int64_t crop_area(const CropSet& c, std::size_t i);

// Moves crop i by (dx[i], dy[i]) into an out_h x out_w image and clips it to the image; a crop that
// ends up fully outside becomes an empty crop {0, 0} at offset {0, 0}. Pixels are unchanged.
OwnedCrops shift_clip(const CropSet& c, const std::int32_t* dx, const std::int32_t* dy,
                      std::int32_t out_h, std::int32_t out_w);

}  // namespace fastpipo::masks
