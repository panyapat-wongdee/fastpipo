#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <vector>

#include "fastpipo/masks/crops.hpp"

using namespace fastpipo::masks;

TEST_CASE("dense_to_crops gives tight crops and crops_to_dense restores the input") {
    const int h = 5, w = 7;
    std::vector<std::uint8_t> m(3 * h * w, 0);
    m[1 * h * w + 4 * w + 6] = 1;  // mask 1: single pixel at x=6, y=4
    for (int y = 1; y <= 3; ++y) m[2 * h * w + y * w + 2] = 1;  // mask 2: L shape
    m[2 * h * w + 3 * w + 3] = 1;
    m[2 * h * w + 3 * w + 4] = 1;

    OwnedCrops oc = dense_to_crops(m.data(), 3, h, w);
    CropSet c = oc.view(h, w);
    REQUIRE(c.n == 3);
    CHECK(oc.offsets[0] == 0);
    CHECK(oc.offsets[1] == 0);
    CHECK(oc.shapes[0] == 0);
    CHECK(oc.shapes[1] == 0);
    CHECK(oc.offsets[2] == 6);  // mask 1 x
    CHECK(oc.offsets[3] == 4);  // mask 1 y
    CHECK(oc.shapes[2] == 1);
    CHECK(oc.shapes[3] == 1);
    CHECK(oc.offsets[4] == 2);  // mask 2 x
    CHECK(oc.offsets[5] == 1);  // mask 2 y
    CHECK(oc.shapes[4] == 3);   // h
    CHECK(oc.shapes[5] == 3);   // w
    CHECK(crop_area(c, 0) == 0);
    CHECK(crop_area(c, 1) == 1);
    CHECK(crop_area(c, 2) == 5);

    std::vector<std::uint8_t> back(m.size(), 9);
    crops_to_dense(c, back.data());
    CHECK(back == m);
}

#include "fastpipo/masks/bilinear.hpp"

TEST_CASE("bilinear_axis follows the torch float32 formula") {
    auto ax = bilinear_axis(2, 4);
    CHECK(ax.i0 == std::vector<std::int32_t>{0, 0, 0, 1});
    CHECK(ax.i1 == std::vector<std::int32_t>{1, 1, 1, 1});
    CHECK(ax.l1[0] == 0.0f);
    CHECK(ax.l1[1] == 0.25f);
    CHECK(ax.l1[2] == 0.75f);
    CHECK(ax.l1[3] == 0.25f);
}

TEST_CASE("bilinear upscale of 2x2 gives hand-computed values") {
    const float src[4] = {0, 1, 2, 3};
    std::vector<float> out(16, -1.0f);
    bilinear(src, 2, 2, 2, bilinear_axis(2, 4), bilinear_axis(2, 4), 0, 4, 0, 4, out.data(), 4);
    CHECK(out[0] == 0.0f);
    CHECK(out[1] == 0.25f);
    CHECK(out[2] == 0.75f);
    CHECK(out[3] == 1.0f);
    CHECK(out[4 * 3 + 3] == 3.0f);
}

TEST_CASE("bilinear 1x1 and equal size") {
    const float one[1] = {5.0f};
    std::vector<float> out(9, 0.0f);
    bilinear(one, 1, 1, 1, bilinear_axis(1, 3), bilinear_axis(1, 3), 0, 3, 0, 3, out.data(), 3);
    for (float v : out) CHECK(v == 5.0f);
    const float src[6] = {1, 2, 3, 4, 5, 6};
    std::vector<float> same(6, 0.0f);
    bilinear(src, 2, 3, 3, bilinear_axis(2, 2), bilinear_axis(3, 3), 0, 2, 0, 3, same.data(), 3);
    for (int i = 0; i < 6; ++i) CHECK(same[i] == src[i]);
}
