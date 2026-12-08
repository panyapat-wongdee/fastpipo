#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "fastpipo/algorithms/rtmlib_nms.hpp"

using namespace fastpipo;

namespace {

std::vector<std::int64_t> identity_order(std::size_t n) {
    std::vector<std::int64_t> o(n);
    std::iota(o.begin(), o.end(), std::int64_t{0});
    return o;
}

}  // namespace

TEST_CASE("rtmlib_nms counts one pixel more in every extent", "[rtmlib_nms]") {
    // two 1 x 1 boxes with equal corners: areas (0 + 1) * (0 + 1) = 1, IoU 1
    const std::vector<float> boxes = {5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f};
    const auto keep = rtmlib_nms<float>(boxes.data(), identity_order(2).data(), 2, 0.45f);
    CHECK(keep == std::vector<std::int64_t>{0});
    // disjoint boxes: kept
    const std::vector<float> far = {0.f, 0.f, 1.f, 1.f, 3.f, 3.f, 4.f, 4.f};
    CHECK(rtmlib_nms<float>(far.data(), identity_order(2).data(), 2, 0.45f).size() == 2);
}

TEST_CASE("rtmlib_nms keeps a pair whose overlap equals the threshold", "[rtmlib_nms]") {
    // A: 4 x 4 = 16, B: 2 x 4 = 8 inside A, IoU = 8 / 16 = 0.5
    const std::vector<float> boxes = {0.f, 0.f, 3.f, 3.f, 0.f, 0.f, 1.f, 3.f};
    const auto order = identity_order(2);
    CHECK(rtmlib_nms<float>(boxes.data(), order.data(), 2, 0.5f).size() == 2);
    CHECK(rtmlib_nms<float>(boxes.data(), order.data(), 2, std::nextafter(0.5f, 0.f)).size() == 1);
}

TEST_CASE("rtmlib_nms compares the float32 overlap with the float32 threshold", "[rtmlib_nms]") {
    // A: 3 x 4 = 12, B: 1 x 4 = 4 inside A: IoU = 4 / 12 = float(1/3)
    const std::vector<float> boxes = {0.f, 0.f, 2.f, 3.f, 0.f, 0.f, 0.f, 3.f};
    const auto order = identity_order(2);
    const float third = 4.f / 12.f;
    CHECK(rtmlib_nms<float>(boxes.data(), order.data(), 2, third).size() == 2);
    CHECK(rtmlib_nms<float>(boxes.data(), order.data(), 2, std::nextafter(third, 0.f)).size() == 1);
}

TEST_CASE("rtmlib_nms follows the given order and returns positions in keep order",
          "[rtmlib_nms]") {
    const std::vector<float> boxes = {0.f,  0.f,  10.f, 10.f, 1.f,  1.f,
                                      10.f, 10.f, 50.f, 50.f, 60.f, 60.f};
    const std::vector<std::int64_t> order = {2, 1, 0};
    CHECK(rtmlib_nms<float>(boxes.data(), order.data(), 3, 0.45f) ==
          std::vector<std::int64_t>{2, 1});
}

TEST_CASE("rtmlib_nms with zero and one box, and in double", "[rtmlib_nms]") {
    const std::vector<double> one = {0., 0., 1., 1.};
    const auto order = identity_order(1);
    CHECK(rtmlib_nms<double>(one.data(), order.data(), 1, 0.45) == std::vector<std::int64_t>{0});
    CHECK(rtmlib_nms<double>(nullptr, nullptr, 0, 0.45).empty());
}
