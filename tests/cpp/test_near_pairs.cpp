#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "fastpipo/algorithms/near_pairs.hpp"

using namespace fastpipo;

namespace {
using Ids = std::vector<std::int64_t>;
}

TEST_CASE("near_pairs lists earlier points within the reach of both sizes", "[near_pairs]") {
    // points on a line at 0, 3, 10, 14; sizes 1 each: near when distance^2 <= reach * 2
    const std::vector<double> x = {0, 3, 10, 14}, y(4, 0.0), size(4, 1.0);
    const auto p = near_pairs(x.data(), y.data(), size.data(), 0, 4, 8.0);  // distance <= 4
    CHECK(p.i == Ids{0, 2});
    CHECK(p.j == Ids{1, 3});
    const auto below = near_pairs(x.data(), y.data(), size.data(), 0, 4, std::nextafter(8.0, 0.0));
    CHECK(below.i == Ids{0});
}

TEST_CASE("near_pairs pairs a block of points with every earlier one", "[near_pairs]") {
    const std::vector<double> x(5, 2.0), y(5, 3.0), size(5, 1.0);
    const auto p = near_pairs(x.data(), y.data(), size.data(), 3, 5, 1.0);
    CHECK(p.i == Ids{0, 1, 2, 0, 1, 2, 3});
    CHECK(p.j == Ids{3, 3, 3, 4, 4, 4, 4});
}

TEST_CASE("near_pairs takes an infinite size as near everything", "[near_pairs]") {
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> x = {0, 1e9, -1e9}, y(3, 0.0), size = {1.0, inf, 1.0};
    const auto p = near_pairs(x.data(), y.data(), size.data(), 0, 3, 1.0);
    CHECK(p.i == Ids{0, 1});
    CHECK(p.j == Ids{1, 2});
}

TEST_CASE("near_pairs stops when it has more pairs than asked for", "[near_pairs]") {
    const std::vector<double> x(40, 0.0), y(40, 0.0), size(40, 1.0);
    CHECK(near_pairs(x.data(), y.data(), size.data(), 0, 40, 1.0, 780).complete);  // all pairs
    CHECK(near_pairs(x.data(), y.data(), size.data(), 0, 40, 1.0, 780).i.size() == 780);
    const auto some = near_pairs(x.data(), y.data(), size.data(), 0, 40, 1.0, 100);
    CHECK_FALSE(some.complete);
    CHECK(some.i.size() < 780);
}

TEST_CASE("near_pairs of an empty block", "[near_pairs]") {
    CHECK(near_pairs(nullptr, nullptr, nullptr, 0, 0, 1.0).i.empty());
    const double one = 1.0;
    CHECK(near_pairs(&one, &one, &one, 1, 1, 1.0).i.empty());
    CHECK_THROWS_AS(near_pairs(&one, &one, &one, 1, 0, 1.0), std::invalid_argument);
}
