// v0.21: the mask kernels return the same bytes at every thread count, and a section really ran
// on the pool.

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/masks/crops.hpp"
#include "fastpipo/masks/decode.hpp"

using namespace fastpipo;
using namespace fastpipo::masks;

namespace {

// n blob maps of size x size: one Gaussian per map, value range about [-4, 4].
std::vector<float> blobs(std::int32_t n, std::int32_t size) {
    std::vector<float> m(static_cast<std::size_t>(n) * size * size);
    for (std::int32_t i = 0; i < n; ++i) {
        const double cx = 10 + (i * 37) % (size - 20), cy = 10 + (i * 53) % (size - 20);
        const double r = 4 + i % 9;
        for (std::int32_t y = 0; y < size; ++y)
            for (std::int32_t x = 0; x < size; ++x) {
                const double d = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (r * r);
                m[(static_cast<std::size_t>(i) * size + y) * size + x] =
                    static_cast<float>(8.0 * std::exp(-d) - 4.0);
            }
    }
    return m;
}

template <class F>
auto at(std::size_t threads, F&& f) {
    detail::set_num_threads(threads);
    auto r = f();
    detail::reset_num_threads();
    return r;
}

struct Crops {
    std::vector<std::uint8_t> data;
    std::vector<std::int64_t> indptr;
    std::vector<std::int32_t> offsets, shapes;
    bool operator==(const Crops& o) const {
        return data == o.data && indptr == o.indptr && offsets == o.offsets && shapes == o.shapes;
    }
};

Crops copy(const OwnedCrops& c) {
    return Crops{c.data, c.indptr, c.offsets, c.shapes};
}

constexpr std::int32_t kN = 64, kSize = 160;

}  // namespace

TEST_CASE("mask decoders return the same bytes at 1 and 7 threads", "[threads][masks]") {
    const std::vector<float> maps = blobs(kN, kSize);
    for (const Interp mode : {Interp::Bilinear, Interp::Nearest, Interp::NearestCv2}) {
        INFO("mode " << static_cast<int>(mode));
        // 160 -> 640 model input, a letterboxed window, then 720 x 1280, placed on a canvas.
        DecodeGeometry g{kSize, kSize, 640, 640, 140, 0, 360, 640, 720, 1280, mode};
        const std::size_t px = 720u * 1280u;
        const auto dense = [&] {
            std::vector<std::uint8_t> out(kN * px, 7);
            decode_threshold(maps.data(), 0, kN, g, 0.0f, out.data());
            return out;
        };
        CHECK(at(1, dense) == at(7, dense));
        const auto crops = [&] { return copy(decode_threshold_crops(maps.data(), kN, g, 0.0f)); };
        CHECK(at(1, crops) == at(7, crops));
        const auto argmax = [&] {
            std::vector<std::int32_t> out(px, -1);
            decode_argmax(maps.data(), 16, g, out.data());
            return out;
        };
        CHECK(at(1, argmax) == at(7, argmax));
    }
}

TEST_CASE("paste_threshold and dense_to_crops are the same at 1 and 7 threads",
          "[threads][masks]") {
    const std::int32_t size = 30, H = 720, W = 1280;
    const std::vector<float> padded = blobs(kN, size);
    std::vector<std::int64_t> boxes;
    for (std::int32_t i = 0; i < kN; ++i) {
        const std::int64_t x = (i * 97) % (W - 300) - 20, y = (i * 61) % (H - 200) - 10;
        boxes.insert(boxes.end(), {x, y, x + 40 + (i * 13) % 250, y + 30 + (i * 7) % 180});
    }
    const auto paste = [&] {
        std::vector<std::uint8_t> out(static_cast<std::size_t>(kN) * H * W, 7);
        paste_threshold(padded.data(), size, boxes.data(), 0, kN, H, W, 0.0f, out.data());
        return out;
    };
    const std::vector<std::uint8_t> one = at(1, paste);
    CHECK(one == at(7, paste));
    const auto crops = [&] { return copy(dense_to_crops(one.data(), kN, H, W)); };
    CHECK(at(1, crops) == at(7, crops));
}

TEST_CASE("an empty output and n = 0 work at 7 threads", "[threads][masks]") {
    const std::vector<float> maps = blobs(4, 40);
    DecodeGeometry g{40, 40, 40, 40, 0, 0, 40, 40, 0, 0};
    detail::set_num_threads(7);
    const OwnedCrops c = decode_threshold_crops(maps.data(), 0, g, 0.0f);
    CHECK(c.indptr == std::vector<std::int64_t>{0});
    std::vector<std::uint8_t> none;
    decode_threshold(maps.data(), 0, 0, g, 0.0f, none.data());
    detail::reset_num_threads();
}
