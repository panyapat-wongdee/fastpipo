#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fastpipo/algorithms/tv_nms.hpp"

using namespace fastpipo;

TEST_CASE("tv_nms keeps both boxes when the IoU equals the threshold", "[tv_nms]") {
    const std::vector<float> b = {0, 0, 10, 10, 0, 0, 10, 5};  // IoU = 50 / 100 = 0.5 exactly
    const std::vector<float> s = {0.9f, 0.8f};
    REQUIRE(tv_nms<float>(b.data(), s.data(), 2, 0.5) == std::vector<std::int64_t>{0, 1});
}

TEST_CASE("tv_nms suppresses when the IoU is above the threshold", "[tv_nms]") {
    const std::vector<float> b = {0, 0, 10, 10, 0, 0, 10, 6};  // IoU = 0.6
    const std::vector<float> s = {0.8f, 0.9f};
    REQUIRE(tv_nms<float>(b.data(), s.data(), 2, 0.5) == std::vector<std::int64_t>{1});
}

TEST_CASE("tv_nms compares the float32 IoU with a double threshold", "[tv_nms]") {
    const std::vector<float> b = {0, 0, 3, 1, 2, 0, 5, 1};  // IoU float32(1 / 5)
    const std::vector<float> s = {0.9f, 0.8f};
    const double iou = static_cast<double>(1.0f / 5.0f);
    REQUIRE(tv_nms<float>(b.data(), s.data(), 2, iou) == std::vector<std::int64_t>{0, 1});
    REQUIRE(tv_nms<float>(b.data(), s.data(), 2, std::nextafter(iou, 0.0)) ==
            std::vector<std::int64_t>{0});
}

TEST_CASE("tv_nms orders equal scores by input index", "[tv_nms]") {
    const std::vector<float> b = {0, 0, 10, 10, 0, 0, 10, 10, 100, 100, 110, 110};
    const std::vector<float> s = {0.5f, 0.5f, 0.5f};
    REQUIRE(tv_nms<float>(b.data(), s.data(), 3, 0.5) == std::vector<std::int64_t>{0, 2});
}

TEST_CASE("tv_nms uses unclamped areas for inverted boxes", "[tv_nms]") {
    // Both boxes are inverted on both axes: area 100 each, but the overlap width is 0.
    const std::vector<float> b = {10, 10, 0, 0, 10, 10, 0, 0, 0, 0, 10, 10};
    const std::vector<float> s = {0.9f, 0.8f, 0.7f};
    REQUIRE(tv_nms<float>(b.data(), s.data(), 3, 0.5) == std::vector<std::int64_t>{0, 1, 2});
}

TEST_CASE("tv_nms reports the keeper that suppressed each row", "[tv_nms]") {
    const std::vector<float> b = {0, 0, 10, 10, 0, 0, 10, 9, 0, 0, 10, 8, 50, 50, 60, 60};
    const std::vector<float> s = {0.9f, 0.8f, 0.7f, 0.6f};
    std::vector<std::int64_t> by;
    const auto keep = tv_nms<float>(b.data(), s.data(), 4, 0.5, &by);
    REQUIRE(keep == std::vector<std::int64_t>{0, 3});
    REQUIRE(by == std::vector<std::int64_t>{-1, 0, 0, -1});
}

TEST_CASE("tv_nms handles n = 0 and n = 1 and double input", "[tv_nms]") {
    REQUIRE(tv_nms<float>(nullptr, nullptr, 0, 0.5).empty());
    const std::vector<double> b = {0, 0, 1, 1};
    const std::vector<double> s = {0.1};
    REQUIRE(tv_nms<double>(b.data(), s.data(), 1, 0.5) == std::vector<std::int64_t>{0});
}
