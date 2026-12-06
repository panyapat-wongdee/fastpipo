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
