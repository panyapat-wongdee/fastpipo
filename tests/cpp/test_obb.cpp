#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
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

// Non-convex (self-intersecting) quads are outside the contract, but must not corrupt memory: each
// clip edge at most doubles the vertex count, so the fixed buffers are sized for 4 * 2^4 vertices.
// Run under ASan/UBSan in CI.
TEST_CASE("ObbGeometry survives self-intersecting quads", "[obb]") {
    std::uint64_t state = 99;
    auto rnd = [&] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) / 9007199254740992.0;
    };
    const std::size_t n = 400;
    std::vector<double> c(8 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double cx = rnd() * 20, cy = rnd() * 20, r = 5 + rnd() * 25;
        for (int k = 0; k < 4; ++k) {  // corners at random angles: bow-ties, stars, slivers
            const double a = rnd() * 6.283185307179586;
            c[8 * i + 2 * k] = cx + r * std::cos(a);
            c[8 * i + 2 * k + 1] = cy + r * std::sin(a);
        }
    }
    ObbGeometry<double> g(c.data(), n);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const double v = g.metric_sv(i, j, i % 2 ? Metric::IoU : Metric::IoS);
            REQUIRE(v >= 0.0);
            REQUIRE(v <= 1.0);
            sum += v;
        }
    REQUIRE(sum > 0.0);
}
