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

#include <cmath>

#include "fastpipo/masks/overlap.hpp"
#include "fastpipo/types.hpp"

namespace {

// 1-row masks on a 1 x W image: ones on [lo, hi).
struct Strips {
    std::vector<std::uint8_t> dense;
    std::size_t n;
    int w;
    Strips(int w_, std::vector<std::pair<int, int>> spans) : dense(spans.size() * w_, 0), n(spans.size()), w(w_) {
        for (std::size_t i = 0; i < spans.size(); ++i)
            for (int x = spans[i].first; x < spans[i].second; ++x) dense[i * w + x] = 1;
    }
};

}  // namespace

TEST_CASE("mask overlap follows supervision's count and quotient types") {
    std::vector<std::uint8_t> m(2 * 5 * 5, 0);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            m[0 * 25 + y * 5 + x] = 1;
            m[1 * 25 + (y + 1) * 5 + (x + 1)] = 1;
        }
    OwnedCrops oc = dense_to_crops(m.data(), 2, 5, 5);
    CropSet c = oc.view(5, 5);
    using fastpipo::Metric;
    CHECK(mask_overlap(c, 0, 1, Metric::IoU, CountType::F32) == static_cast<double>(4.0f / 14.0f));
    CHECK(mask_overlap(c, 0, 1, Metric::IoS, CountType::F32) == static_cast<double>(4.0f / 9.0f));
    CHECK(mask_overlap(c, 0, 1, Metric::IoU, CountType::F64) == 4.0 / 14.0);
    CHECK(mask_overlap(c, 0, 0, Metric::IoU, CountType::F32) == 1.0);
    CHECK(count_type(4096, 4096) == CountType::F32);
    CHECK(count_type(4100, 4100) == CountType::F64);
}

TEST_CASE("empty masks have overlap 0 with everything") {
    std::vector<std::uint8_t> m(2 * 4 * 4, 0);
    m[16 + 5] = 1;
    OwnedCrops oc = dense_to_crops(m.data(), 2, 4, 4);
    CropSet c = oc.view(4, 4);
    using fastpipo::Metric;
    CHECK(mask_overlap(c, 0, 1, Metric::IoU, CountType::F32) == 0.0);
    CHECK(mask_overlap(c, 0, 1, Metric::IoS, CountType::F32) == 0.0);
    CHECK(mask_overlap(c, 0, 0, Metric::IoU, CountType::F32) == 0.0);
}

TEST_CASE("mask_nmm is transitive through the union of the group") {
    // A = [0,10), B = [6,16), C = [12,22): IoU(A,B) = 0.25, IoU(A,C) = 0, IoU(A u B, C) = 4/22.
    Strips s(30, {{0, 10}, {6, 16}, {12, 22}});
    OwnedCrops oc = dense_to_crops(s.dense.data(), 3, 1, 30);
    CropSet c = oc.view(1, 30);
    const std::int64_t rank[3] = {0, 1, 2};  // A is the best, then B, then C
    using fastpipo::Metric;
    MaskGroups g = mask_nmm(c, rank, nullptr, Metric::IoU, 0.13);
    REQUIRE(g.indptr.size() == 2);
    CHECK(g.indices == std::vector<std::int64_t>{0, 1, 2});
    CHECK(g.unions.shapes[0] == 1);
    CHECK(g.unions.shapes[1] == 22);
    g = mask_nmm(c, rank, nullptr, Metric::IoU, 0.2);
    REQUIRE(g.indptr.size() == 3);
    CHECK(g.indices == std::vector<std::int64_t>{0, 1, 2});
    CHECK(g.indptr == std::vector<std::int64_t>{0, 2, 3});
}

TEST_CASE("mask_nmm merges per class and keeps empty masks alone") {
    Strips s(20, {{0, 10}, {2, 12}, {0, 10}, {0, 0}});
    OwnedCrops oc = dense_to_crops(s.dense.data(), 4, 1, 20);
    CropSet c = oc.view(1, 20);
    const std::int64_t rank[4] = {0, 1, 2, 3};
    const std::int64_t cls[4] = {5, 5, 2, 5};
    using fastpipo::Metric;
    MaskGroups g = mask_nmm(c, rank, cls, Metric::IoU, 0.5);
    // class 2 first (ascending class id), then class 5: {0, 1} and the empty mask {3}
    CHECK(g.indptr == std::vector<std::int64_t>{0, 1, 3, 4});
    CHECK(g.indices == std::vector<std::int64_t>{2, 0, 1, 3});
}
