#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <vector>

#include "fastpipo/geometry/hbb.hpp"

using fastpipo::HbbGeometry;
using fastpipo::Metric;

namespace {
template <typename T>
HbbGeometry<T> geom(const std::vector<T>& boxes) {
    return HbbGeometry<T>(boxes.data());
}
}  // namespace

TEST_CASE("IoU and IoS of overlapping boxes", "[hbb]") {
    const std::vector<float> b = {0, 0, 10, 10, 0, 0, 10, 5};
    auto g = geom(b);
    REQUIRE(g.metric(0, 1, Metric::IoU) == 0.5f);
    REQUIRE(g.metric(0, 1, Metric::IoS) == 1.0f);
    REQUIRE(g.metric(1, 0, Metric::IoU) == g.metric(0, 1, Metric::IoU));
    REQUIRE(g.overlaps(0, 1));
}

TEST_CASE("disjoint and touching boxes have metric zero and do not overlap", "[hbb]") {
    const std::vector<float> b = {0, 0, 10, 10, 10, 0, 20, 10, 50, 50, 60, 60};
    auto g = geom(b);
    REQUIRE(g.metric(0, 1, Metric::IoU) == 0.0f);  // touching edge
    REQUIRE(g.metric(0, 2, Metric::IoS) == 0.0f);
    REQUIRE_FALSE(g.overlaps(0, 1));
    REQUIRE_FALSE(g.overlaps(0, 2));
}

TEST_CASE("zero and negative denominators give zero (phase 1) or NaN (phase 2)", "[hbb]") {
    const std::vector<float> b = {5,  5,  5,  5,  // zero area
                                  5,  5,  5,  5,  // zero area, same place
                                  10, 10, 0,  0,  // inverted: counts as zero area
                                  0,  0,  10, 10};
    auto g = geom(b);
    REQUIRE(g.area(0) == 0.0f);
    REQUIRE(g.area(2) == 0.0f);
    REQUIRE(g.metric(0, 1, Metric::IoU) == 0.0f);
    REQUIRE(g.metric(0, 1, Metric::IoS) == 0.0f);
    REQUIRE(g.metric(2, 3, Metric::IoU) == 0.0f);
    REQUIRE(g.metric(2, 3, Metric::IoS) == 0.0f);

    const double z[4] = {5, 5, 5, 5};
    REQUIRE(std::isnan(HbbGeometry<double>::metric64(z, z, Metric::IoU)));
    REQUIRE(std::isnan(HbbGeometry<double>::metric64(z, z, Metric::IoS)));
}

TEST_CASE("operation order: the denominator is (area_a + area_b) - inter", "[hbb]") {
    // 2^24 + 1 is not representable in float32. The order matters: (a + b) - inter keeps the
    // intermediate sum rounded, a + (b - inter) would not.
    const float big = 16777216.0f;  // 2^24
    const std::vector<float> b = {0, 0, big, 1, 0, 0, 1, 1};
    auto g = geom(b);
    const float inter = 1.0f;
    const float expected = inter / ((big + 1.0f) - inter);
    REQUIRE(g.metric(0, 1, Metric::IoU) == expected);
}

TEST_CASE("float and double metrics can differ in the last bits but follow their own type",
          "[hbb]") {
    const std::vector<double> bd = {0, 0, 3433, 5893, 1239, 2252, 4672, 8145};
    const std::vector<float> bf(bd.begin(), bd.end());
    const double md = geom(bd).metric(0, 1, Metric::IoU);
    const float mf = geom(bf).metric(0, 1, Metric::IoU);
    REQUIRE(mf == Catch::Approx(static_cast<float>(md)).margin(1e-6));
}

TEST_CASE("metric_sv rounds a double metric to float and clamps inverted boxes", "[hbb]") {
    const std::vector<double> b = {0, 0, 3, 3, 0, 0, 3, 1, 5, 5, 0, 0};
    auto g = geom(b);
    // inter 3, areas 9 and 3: IoU 3 / 9 computed in double and rounded to float
    REQUIRE(g.metric_sv(0, 1, Metric::IoU) == static_cast<float>(3.0 / 9.0));
    REQUIRE(g.metric_sv(0, 1, Metric::IoS) == 1.0f);
    REQUIRE(g.metric_sv(0, 2, Metric::IoU) == 0.0f);  // inverted box: zero area, no overlap
}

TEST_CASE("metric_sv returns exactly 0.5 where the double metric is 0.5", "[hbb]") {
    const std::vector<float> b = {0, 0, 10, 10, 0, 0, 10, 5};
    REQUIRE(geom(b).metric_sv(0, 1, Metric::IoU) == 0.5f);
}
