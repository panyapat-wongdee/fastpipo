#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "fastpipo/algorithms/oriented_fusion.hpp"

using namespace fastpipo;

namespace {

constexpr double kPi = 3.14159265358979323846;

// Rotated rows [label, score, weight, model, cx, cy, w, h, angle] with their corners and radii,
// clustered so that many boxes overlap.
struct Rotated {
    std::vector<double> rows, corners, radius;
};

Rotated make_rotated(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> pos(0.0, 1.0), size(0.02, 0.15), ang(-180.0, 180.0);
    Rotated r;
    r.rows.resize(9 * n);
    r.corners.resize(8 * n);
    r.radius.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        double* row = &r.rows[9 * j];
        row[0] = 0;
        row[1] = 1.0 - 0.001 * static_cast<double>(j);  // already in descending score order
        row[2] = 1.0;
        row[3] = static_cast<double>(j % 3);
        row[4] = pos(rng) * 0.3;
        row[5] = pos(rng) * 0.3;
        row[6] = size(rng);
        row[7] = size(rng);
        row[8] = ang(rng);
        const double a = row[8] * kPi / 180.0, c = std::cos(a), s = std::sin(a);
        const double lx[4] = {-row[6] / 2, row[6] / 2, row[6] / 2, -row[6] / 2};
        const double ly[4] = {-row[7] / 2, -row[7] / 2, row[7] / 2, row[7] / 2};
        for (int v = 0; v < 4; ++v) {
            r.corners[8 * j + 2 * v] = row[4] + lx[v] * c - ly[v] * s;
            r.corners[8 * j + 2 * v + 1] = row[5] + lx[v] * s + ly[v] * c;
        }
        r.radius[j] = std::hypot(row[6], row[7]) / 2.0;
    }
    return r;
}

// Runs the clustering loop with a trivial alignment (each member's own values) and returns the step
// results.
std::vector<std::int64_t> run_rotated(const Rotated& r, std::size_t n, double thr,
                                      PairSearch search) {
    EbOrientedFusion state(EbShape::Rotated, r.rows.data(), n, r.corners.data(), r.radius.data(),
                           false, false, search);
    std::vector<std::int64_t> steps;
    double fused[9];
    for (std::size_t j = 0; j < n; ++j) {
        const std::int64_t k = state.step(j, thr);
        steps.push_back(k);
        if (k < 0) continue;
        const double* row = &r.rows[9 * j];
        state.join_rotated(static_cast<std::size_t>(k), j, row[6], row[7], row[8], fused);
        // keep the geometry of the member (any deterministic choice works for comparing two
        // searches)
        state.set_geometry(static_cast<std::size_t>(k), &r.corners[8 * j], r.radius[j]);
    }
    return steps;
}

}  // namespace

TEST_CASE("the envelope index finds the same matches as a scan of every cluster (rotated)",
          "[oriented_fusion]") {
    for (unsigned seed = 1; seed <= 6; ++seed) {
        const std::size_t n = 150;
        const Rotated r = make_rotated(n, seed);
        for (double thr : {-1.0, 0.0, 0.3, 0.7}) {
            const auto scan = run_rotated(r, n, thr, PairSearch::BruteForce);
            const auto indexed = run_rotated(r, n, thr, PairSearch::Grid);
            REQUIRE(scan == indexed);
        }
    }
}

TEST_CASE("join_rotated fuses two members with the reference's sums and float32 rounding",
          "[oriented_fusion]") {
    const std::vector<double> rows = {3, 0.9, 1, 0, 0.5,  0.5, 0.2, 0.1, 0.0,  //
                                      3, 0.6, 2, 1, 0.52, 0.5, 0.2, 0.1, 0.0};
    const std::vector<double> corners = {0.4,  0.45, 0.6,  0.45, 0.6,  0.55, 0.4,  0.55,  //
                                         0.42, 0.45, 0.62, 0.45, 0.62, 0.55, 0.42, 0.55};
    const std::vector<double> radius = {std::hypot(0.2, 0.1) / 2.0, std::hypot(0.2, 0.1) / 2.0};
    EbOrientedFusion state(EbShape::Rotated, rows.data(), 2, corners.data(), radius.data(), false,
                           false, PairSearch::BruteForce);
    REQUIRE(state.step(0, 0.5) == ~std::int64_t(0));
    REQUIRE(state.step(1, 0.5) == 0);
    double fused[9];
    state.join_rotated(0, 1, 0.2, 0.1, 0.0, fused);
    double conf = 0.0 + 0.9;
    conf += 0.6;
    double sum_cx = 0.0 + 0.9 * 0.5;
    sum_cx += 0.6 * 0.52;
    const auto f = [](double x) { return static_cast<double>(static_cast<float>(x)); };
    REQUIRE(fused[0] == 3.0);
    REQUIRE(fused[1] == f(conf / 2.0));
    REQUIRE(fused[2] == f(3.0));  // weights 1 + 2
    REQUIRE(fused[3] == -1.0);
    REQUIRE(fused[4] == f(sum_cx / conf));
    REQUIRE(fused[7] == f((0.0 + 0.9 * 0.1 + 0.6 * 0.1) / conf));
    REQUIRE(fused[8] == 0.0);
    const auto result = state.result();
    REQUIRE(result.indptr == std::vector<std::int64_t>{0, 2});
    REQUIRE(result.indices == std::vector<std::int64_t>{0, 1});
    REQUIRE(result.rows[1] == fused[1]);
}

TEST_CASE("join_quad undoes a cyclic shift of the member's vertices", "[oriented_fusion]") {
    const double base[8] = {0.1,  0.1, 0.4,  0.12,
                            0.42, 0.3, 0.08, 0.28};  // counter-clockwise on screen
    for (bool f32_division : {false, true}) {
        double expected[12];
        for (int shift = 0; shift < 4; ++shift) {
            std::vector<double> rows(24, 0.0);
            rows[1] = 0.9;
            rows[2] = 1.0;
            rows[13] = 0.6;
            rows[14] = 1.0;
            rows[15] = 1.0;
            for (int v = 0; v < 4; ++v) {
                rows[4 + 2 * v] = base[2 * v];
                rows[5 + 2 * v] = base[2 * v + 1];
                const int p = (v + shift) % 4;
                rows[16 + 2 * v] =
                    base[2 * p] + 1e-4;  // a slightly different box, with the vertices rolled
                rows[17 + 2 * v] = base[2 * p + 1] + 1e-4;
            }
            std::vector<double> corners(16);
            for (int c = 0; c < 8; ++c) {
                corners[c] = rows[4 + c];
                corners[8 + c] = rows[16 + c];
            }
            EbOrientedFusion state(EbShape::Quadrangle, rows.data(), 2, corners.data(), nullptr,
                                   false, f32_division, PairSearch::BruteForce);
            REQUIRE(state.step(0, 0.1) < 0);
            REQUIRE(state.step(1, 0.1) == 0);
            double fused[12];
            state.join_quad(0, 1, fused);
            if (shift == 0) {
                std::copy(fused, fused + 12, expected);
            } else {
                for (int c = 0; c < 12; ++c) REQUIRE(fused[c] == expected[c]);
            }
        }
    }
}

TEST_CASE(
    "a label that float32 cannot hold stops a joined cluster from matching, as in the reference",
    "[oriented_fusion]") {
    const double label = 16777217.0;  // 2**24 + 1
    std::vector<double> rows;
    std::vector<double> corners;
    std::vector<double> radius;
    for (int i = 0; i < 3; ++i) {
        const double row[9] = {label, 0.9 - 0.1 * i, 1, double(i), 0.5, 0.5, 0.2, 0.1, 0.0};
        rows.insert(rows.end(), row, row + 9);
        const double c[8] = {0.4, 0.45, 0.6, 0.45, 0.6, 0.55, 0.4, 0.55};
        corners.insert(corners.end(), c, c + 8);
        radius.push_back(std::hypot(0.2, 0.1) / 2.0);
    }
    EbOrientedFusion state(EbShape::Rotated, rows.data(), 3, corners.data(), radius.data(), false,
                           false, PairSearch::BruteForce);
    REQUIRE(state.step(0, 0.5) == ~std::int64_t(0));
    REQUIRE(state.step(1, 0.5) == 0);
    double fused[9];
    state.join_rotated(0, 1, 0.2, 0.1, 0.0, fused);
    REQUIRE(fused[0] == 16777216.0);  // the label went through float32
    state.set_geometry(0, corners.data(), radius[0]);
    REQUIRE(state.step(2, 0.5) ==
            ~std::int64_t(1));  // a new cluster: the labels no longer compare equal
    const auto terms = state.terms(0);
    REQUIRE(terms.size() == 6);
    REQUIRE(terms.back() == 0.0 + 0.9 + 0.8);
}
