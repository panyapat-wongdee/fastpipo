#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <vector>

#include "fastpipo/geometry/obb.hpp"

using fastpipo::Metric;
using fastpipo::ObbGeometry;

namespace {

template <typename T>
std::vector<T> square(T x0, T y0, T x1, T y1) {
    return {x0, y0, x1, y0, x1, y1, x0, y1};
}

template <typename T>
std::vector<T> concat(const std::vector<T>& a, const std::vector<T>& b) {
    std::vector<T> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

}  // namespace

TEMPLATE_TEST_CASE("ObbGeometry overlap of axis-aligned squares", "[obb]", float, double) {
    using T = TestType;
    SECTION("identical squares give IoU 1") {
        auto c = concat(square<T>(0, 0, 10, 10), square<T>(0, 0, 10, 10));
        ObbGeometry<T> g(c.data(), 2);
        REQUIRE(g.overlaps(0, 1));
        REQUIRE(g.area(0) == 100.0);
        REQUIRE(g.metric_sv(0, 1, Metric::IoU) == 1.0);
        REQUIRE(g.metric_sv(0, 1, Metric::IoS) == 1.0);
    }
    SECTION("half overlap gives exactly 50/150") {
        auto c = concat(square<T>(0, 0, 10, 10), square<T>(5, 0, 15, 10));
        ObbGeometry<T> g(c.data(), 2);
        REQUIRE(g.metric_sv(0, 1, Metric::IoU) == 50.0 / 150.0);
        REQUIRE(g.metric_sv(1, 0, Metric::IoU) == 50.0 / 150.0);
        REQUIRE(g.metric_sv(0, 1, Metric::IoS) == 0.5);
    }
    SECTION("rotated square nested in a larger one") {
        // Diamond with half-diagonal 3 centred at (10, 10): area 18.
        std::vector<T> diamond = {10, 7, 13, 10, 10, 13, 7, 10};
        auto c = concat(square<T>(0, 0, 20, 20), diamond);
        ObbGeometry<T> g(c.data(), 2);
        REQUIRE(g.area(1) == 18.0);
        REQUIRE(g.metric_sv(0, 1, Metric::IoS) == 1.0);
        REQUIRE(g.metric_sv(0, 1, Metric::IoU) == Catch::Approx(18.0 / 400.0).epsilon(1e-12));
        REQUIRE(g.metric_sv(1, 0, Metric::IoS) == 1.0);
    }
    SECTION("disjoint envelopes") {
        auto c = concat(square<T>(0, 0, 10, 10), square<T>(20, 20, 30, 30));
        ObbGeometry<T> g(c.data(), 2);
        REQUIRE_FALSE(g.overlaps(0, 1));
        REQUIRE(g.metric_sv(0, 1, Metric::IoU) == 0.0);
    }
    SECTION("edge-touching squares") {
        auto c = concat(square<T>(0, 0, 10, 10), square<T>(10, 0, 20, 10));
        ObbGeometry<T> g(c.data(), 2);
        REQUIRE_FALSE(g.overlaps(0, 1));
        REQUIRE(g.metric_sv(0, 1, Metric::IoU) == 0.0);
        REQUIRE(g.metric_sv(0, 1, Metric::IoS) == 0.0);
    }
    SECTION("degenerate quad") {
        std::vector<T> p = {5, 5, 5, 5, 5, 5, 5, 5};
        auto c = concat(square<T>(0, 0, 10, 10), p);
        ObbGeometry<T> g(c.data(), 2);
        REQUIRE(g.area(1) == 0.0);
        REQUIRE(g.metric_sv(0, 1, Metric::IoU) == 0.0);
        REQUIRE(g.metric_sv(1, 0, Metric::IoS) == 0.0);
    }
    SECTION("envelopes and tie key") {
        std::vector<T> diamond = {10, 7, 13, 10, 10, 13, 7, 10};
        ObbGeometry<T> g(diamond.data(), 1);
        const T* e = g.grid_boxes();
        REQUIRE(e[0] == 7);
        REQUIRE(e[1] == 7);
        REQUIRE(e[2] == 13);
        REQUIRE(e[3] == 13);
        T key[4];
        ObbGeometry<T>::tie_key(diamond.data(), key);
        REQUIRE(key[0] == 7);
        REQUIRE(key[3] == 13);
    }
}
