#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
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

namespace {

// Rows of `kind`: 0 spread out, 1 dense clusters on an integer grid (equal boxes, touching edges),
// 2 three classes moved apart in x like the class offset of the decoders, 3 one box across all of
// the others.
template <typename T>
std::vector<T> scene(std::size_t n, int kind, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<T> b(4 * n);
    for (std::size_t i = 0; i < n; ++i) {
        double x = u(rng) * 900.0, y = u(rng) * 900.0, w = 4.0 + u(rng) * 60.0,
               h = 4.0 + u(rng) * 60.0;
        if (kind == 1) {
            x = std::floor(u(rng) * 12.0) * 8.0;
            y = std::floor(u(rng) * 12.0) * 8.0;
            w = 8.0 * (1.0 + std::floor(u(rng) * 3.0));
            h = 8.0 * (1.0 + std::floor(u(rng) * 3.0));
        }
        if (kind == 2) x += 7680.0 * std::floor(u(rng) * 3.0);
        if (kind == 3 && i == n / 2) x = y = -10.0, w = h = 2000.0;
        b[4 * i] = static_cast<T>(x);
        b[4 * i + 1] = static_cast<T>(y);
        b[4 * i + 2] = static_cast<T>(x + w);
        b[4 * i + 3] = static_cast<T>(y + h);
    }
    return b;
}

template <typename T>
void require_same_as_brute_force(const std::vector<T>& boxes, const std::vector<T>& scores,
                                 double threshold) {
    const std::size_t n = scores.size();
    std::vector<std::int64_t> by_grid, by_brute, by_auto;
    const auto brute =
        tv_nms<T>(boxes.data(), scores.data(), n, threshold, &by_brute, PairSearch::BruteForce);
    REQUIRE(tv_nms<T>(boxes.data(), scores.data(), n, threshold, &by_grid, PairSearch::Grid) ==
            brute);
    REQUIRE(tv_nms<T>(boxes.data(), scores.data(), n, threshold, &by_auto) == brute);
    REQUIRE(by_grid == by_brute);
    REQUIRE(by_auto == by_brute);
}

template <typename T>
void compare_scenes() {
    std::mt19937_64 rng(11);
    for (std::size_t n : {2u, 63u, 300u, 1500u})
        for (int kind = 0; kind < 4; ++kind)
            for (double threshold : {0.0, 0.3, 0.7, 1.0}) {
                const auto boxes = scene<T>(n, kind, rng);
                std::uniform_int_distribution<int> level(0, kind == 1 ? 5 : 100000);
                std::vector<T> scores(n);
                for (auto& s : scores) s = static_cast<T>(level(rng)) / T(100000);
                require_same_as_brute_force<T>(boxes, scores, threshold);
            }
}

}  // namespace

TEST_CASE("tv_nms finds the same rows and keepers with and without the grid", "[tv_nms]") {
    compare_scenes<float>();
    compare_scenes<double>();
}

TEST_CASE("tv_nms with boxes the grid cannot index equals the plain scan", "[tv_nms]") {
    std::mt19937_64 rng(5);
    const std::size_t n = 700;
    std::vector<float> scores(n);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (auto& s : scores) s = u(rng);
    const float huge = std::numeric_limits<float>::max(), nan = std::nanf("");
    // no width, inverted, an area that overflows, a NaN corner
    const std::vector<std::vector<float>> odd = {
        {50, 50, 50, 90}, {90, 90, 50, 50}, {-huge, -huge, huge, huge}, {nan, 0, 10, 10}};
    for (const auto& box : odd)
        for (std::size_t copies : {1u, 3u}) {
            auto boxes = scene<float>(n, 1, rng);
            for (std::size_t c = 0; c < copies; ++c)
                std::copy(box.begin(), box.end(), boxes.begin() + 4 * (100 + 200 * c));
            for (double threshold : {0.0, 0.5})
                require_same_as_brute_force<float>(boxes, scores, threshold);
        }
    // a threshold below 0 suppresses boxes that do not touch
    const auto apart = scene<float>(n, 0, rng);
    require_same_as_brute_force<float>(apart, scores, -0.5);
}
