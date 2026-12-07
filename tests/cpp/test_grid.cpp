#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <random>
#include <set>
#include <vector>

#include "fastpipo/geometry/hbb.hpp"
#include "fastpipo/spatial/grid.hpp"

using fastpipo::HbbGeometry;
using fastpipo::UniformGrid;

namespace {

// Random boxes of mixed scales, plus zero-area, inverted and duplicate boxes.
std::vector<float> random_boxes(std::size_t n, std::uint32_t seed, double canvas, double min_size,
                                double max_size) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> pos(0.0, canvas),
        logsize(std::log(min_size), std::log(max_size));
    std::vector<float> b;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = std::round(pos(rng) * 8) / 8, y = std::round(pos(rng) * 8) / 8;
        double w = std::round(std::exp(logsize(rng)) * 8) / 8,
               h = std::round(std::exp(logsize(rng)) * 8) / 8;
        switch (i % 17) {
            case 5:
                w = 0;
                break;  // zero width
            case 11:
                w = -w;
                h = -h;
                break;  // inverted
            case 13:
                if (!b.empty()) {
                    b.insert(b.end(), b.end() - 4, b.end());
                    continue;
                }
                break;  // duplicate
            default:
                break;
        }
        b.insert(b.end(), {static_cast<float>(x), static_cast<float>(y), static_cast<float>(x + w),
                           static_cast<float>(y + h)});
    }
    return b;
}

// Every pair (p, q > p) with positive overlap must be among the grid's candidates, each at most
// once.
void check_superset(const std::vector<float>& boxes) {
    const std::size_t m = boxes.size() / 4;
    HbbGeometry<float> geom(boxes.data());
    UniformGrid<float> grid(boxes.data(), m);
    for (std::size_t p = 0; p < m; ++p) {
        std::vector<std::size_t> got;
        grid.for_each_candidate(p, [&](std::size_t q) { got.push_back(q); });
        std::set<std::size_t> unique(got.begin(), got.end());
        REQUIRE(unique.size() == got.size());  // no duplicates
        for (std::size_t q : got) REQUIRE(q > p);
        for (std::size_t q = p + 1; q < m; ++q)
            if (geom.overlaps(p, q)) REQUIRE(unique.count(q) == 1);
    }
}

}  // namespace

TEST_CASE("grid candidates are a superset of all overlapping pairs", "[grid]") {
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        SECTION("mixed scales, seed " + std::to_string(seed)) {
            check_superset(random_boxes(300, seed, 2000, 2, 1500));
        }
    }
}

TEST_CASE("grid handles tiny and degenerate inputs", "[grid]") {
    check_superset({});
    check_superset({0, 0, 1, 1});
    check_superset({0, 0, 0, 0, 5, 5, 5, 5});                      // nothing eligible
    check_superset({0, 0, 10, 10, 0, 0, 10, 10, 0, 0, 10, 10});    // exact duplicates
    check_superset({0, 0, 10, 10, 10, 0, 20, 10, 0, 10, 10, 20});  // touching edges
}

TEST_CASE("grid with one very large box among small ones", "[grid]") {
    auto boxes = random_boxes(200, 7, 1000, 3, 12);
    boxes.insert(boxes.end(), {0, 0, 5000, 5000});
    boxes.insert(boxes.end(), {-300, -300, 700, 700});
    check_superset(boxes);
}

TEST_CASE("grid with many equal-size boxes on a lattice", "[grid]") {
    std::vector<float> b;
    for (int y = 0; y < 15; ++y)
        for (int x = 0; x < 15; ++x)
            b.insert(b.end(), {x * 10.0f, y * 10.0f, x * 10.0f + 10, y * 10.0f + 10});
    check_superset(b);
}

TEST_CASE("grid with extents beyond the double range terminates and stays a superset", "[grid]") {
    std::vector<double> b;
    for (int i = 0; i < 64; ++i) {
        const double x = i < 32 ? -1e308 : 9e307;
        b.insert(b.end(), {x, 2.0 * i, x + 1e306, 2.0 * i + 1});
    }
    const std::size_t m = b.size() / 4;
    HbbGeometry<double> geom(b.data());
    UniformGrid<double> grid(b.data(), m);
    for (std::size_t p = 0; p < m; ++p) {
        std::set<std::size_t> got;
        grid.for_each_candidate(p, [&](std::size_t q) { got.insert(q); });
        for (std::size_t q = p + 1; q < m; ++q)
            if (geom.overlaps(p, q)) REQUIRE(got.count(q) == 1);
    }
}
