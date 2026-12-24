#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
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

namespace {

template <typename T>
void require_same_as_brute_force(const std::vector<T>& boxes, T threshold) {
    const std::size_t n = boxes.size() / 4;
    const auto order = identity_order(n);
    const auto brute =
        rtmlib_nms<T>(boxes.data(), order.data(), n, threshold, PairSearch::BruteForce);
    CHECK(rtmlib_nms<T>(boxes.data(), order.data(), n, threshold, PairSearch::Grid) == brute);
    CHECK(rtmlib_nms<T>(boxes.data(), order.data(), n, threshold) == brute);
}

// Boxes of whole pixels, many of one pixel, whose neighbors are up to two pixels apart: the pairs
// that only overlap because of the added pixel.
template <typename T>
std::vector<T> pixel_boxes(std::size_t n, T origin, T step, std::mt19937_64& rng) {
    std::uniform_int_distribution<int> at(0, 60), side(0, 4);
    std::vector<T> b(4 * n);
    for (std::size_t i = 0; i < n; ++i) {
        b[4 * i] = origin + step * static_cast<T>(at(rng));
        b[4 * i + 1] = origin + step * static_cast<T>(at(rng));
        b[4 * i + 2] = b[4 * i] + step * static_cast<T>(side(rng));
        b[4 * i + 3] = b[4 * i + 1] + step * static_cast<T>(side(rng));
    }
    return b;
}

}  // namespace

TEST_CASE("rtmlib_nms finds the same boxes with and without the grid", "[rtmlib_nms]") {
    std::mt19937_64 rng(2);
    for (std::size_t n : {2u, 100u, 900u})
        for (double threshold : {0.0, 0.05, 0.45, 1.0}) {
            require_same_as_brute_force<float>(pixel_boxes<float>(n, 0.f, 1.f, rng),
                                               static_cast<float>(threshold));
            require_same_as_brute_force<float>(pixel_boxes<float>(n, -20.f, 0.4f, rng),
                                               static_cast<float>(threshold));
            require_same_as_brute_force<double>(pixel_boxes<double>(n, 0., 0.75, rng), threshold);
        }
}

TEST_CASE("rtmlib_nms with boxes the grid cannot index equals the plain scan", "[rtmlib_nms]") {
    std::mt19937_64 rng(3);
    // from 2^24 on, one more pixel is lost to rounding in float32: a box of one pixel has no width
    // even after it is widened, and it still overlaps its copies
    require_same_as_brute_force<float>(pixel_boxes<float>(600, 16777216.f, 2.f, rng), 0.45f);
    require_same_as_brute_force<float>(pixel_boxes<float>(600, 67108864.f, 8.f, rng), 0.f);
    const float huge = std::numeric_limits<float>::max(), nan = std::nanf("");
    const std::vector<std::vector<float>> odd = {{30, 30, 20, 20},
                                                 {30, 30, 29, 40},
                                                 {-huge, -huge, huge, huge},
                                                 {-huge, 5, huge, 6},
                                                 {nan, 0, 10, 10}};
    for (const auto& box : odd) {
        auto boxes = pixel_boxes<float>(600, 0.f, 1.f, rng);
        std::copy(box.begin(), box.end(), boxes.begin() + 4 * 250);
        std::copy(box.begin(), box.end(), boxes.begin() + 4 * 400);
        require_same_as_brute_force<float>(boxes, 0.45f);
    }
    const auto boxes = pixel_boxes<float>(600, 0.f, 1.f, rng);
    require_same_as_brute_force<float>(boxes, -0.5f);
    require_same_as_brute_force<float>(boxes, nan);
}
