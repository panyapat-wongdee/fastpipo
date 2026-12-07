#include <catch2/catch_test_macros.hpp>
#include <vector>

#include "fastpipo/geometry/eb_polygon.hpp"

using fastpipo::eb::Pt;

namespace {
std::vector<Pt> rect(double x1, double y1, double x2, double y2) {
    return {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
}
}  // namespace

TEST_CASE("rotated IoU of squares overlapping by half is exactly 1/3", "[eb_polygon]") {
    const auto a = rect(0, 0, 2, 2);
    const auto b = rect(1, 0, 3, 2);
    std::vector<Pt> out, scratch;
    REQUIRE(fastpipo::eb::rotated_iou(a.data(), 2, 2, b.data(), 2, 2, out, scratch) == 2.0 / 6.0);
}

TEST_CASE("disjoint boxes have IoU 0 and an empty clip", "[eb_polygon]") {
    const auto a = rect(0, 0, 1, 1);
    const auto b = rect(5, 5, 6, 6);
    std::vector<Pt> out, scratch;
    REQUIRE(fastpipo::eb::rotated_iou(a.data(), 1, 1, b.data(), 1, 1, out, scratch) == 0.0);
    REQUIRE(out.empty());
}

TEST_CASE("parallel edges take the determinant guard and return the subject point",
          "[eb_polygon]") {
    // The clip edge y = 0.5 is parallel to the subject's horizontal edges: |det| < 1e-12 for those
    // pairs.
    const auto a = rect(0, 0, 2, 1);
    const auto b = rect(0, 0, 2, 0.5);
    std::vector<Pt> out, scratch;
    const double iou = fastpipo::eb::rotated_iou(a.data(), 2, 1, b.data(), 2, 0.5, out, scratch);
    REQUIRE(iou == 0.5);
}

TEST_CASE("polygon area handles fewer than three points", "[eb_polygon]") {
    const std::vector<Pt> pts = {{0, 0}, {1, 1}};
    REQUIRE(fastpipo::eb::polygon_area(pts.data(), 0) == 0.0);
    REQUIRE(fastpipo::eb::polygon_area(pts.data(), 1) == 0.0);
    REQUIRE(fastpipo::eb::polygon_area(pts.data(), 2) == 0.0);
    const auto sq = rect(0, 0, 2, 3);
    REQUIRE(fastpipo::eb::polygon_area(sq.data(), 4) == 6.0);
}

TEST_CASE("quadrangle IoU uses the shoelace areas of the ordered corners", "[eb_polygon]") {
    const auto a = rect(0, 0, 2, 2);
    const auto b = rect(1, 0, 3, 2);
    std::vector<Pt> out, scratch;
    REQUIRE(fastpipo::eb::quad_iou(a.data(), 4.0, b.data(), 4.0, out, scratch) == 2.0 / 6.0);
}
