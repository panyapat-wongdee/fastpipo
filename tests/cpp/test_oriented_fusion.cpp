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

// ---- deferred geometry (v0.20) ----

namespace {

void corners_of(const double* row, double* out) {
    const double a = row[8] * kPi / 180.0, c = std::cos(a), s = std::sin(a);
    const double lx[4] = {-row[6] / 2, row[6] / 2, row[6] / 2, -row[6] / 2};
    const double ly[4] = {-row[7] / 2, -row[7] / 2, row[7] / 2, row[7] / 2};
    for (int v = 0; v < 4; ++v) {
        out[2 * v] = row[4] + lx[v] * c - ly[v] * s;
        out[2 * v + 1] = row[5] + lx[v] * s + ly[v] * c;
    }
}

// Python's floored `%` wrap, as the reference.
double wrap(double a) {
    double m = std::fmod(a + 90.0, 180.0);
    if (m == 0.0)
        m = 0.0;
    else if (m < 0.0)
        m += 180.0;
    return m - 90.0;
}

// align_to_reference with libm logs (what the deferred step decides with, away from near-ties).
void align(const double* m, const double* ref, double& bw, double& bh, double& ba) {
    const double ds = wrap(m[8] - ref[8]), dw = wrap(m[8] + 90.0 - ref[8]);
    const double same = std::fabs(std::log(m[6] / ref[6])) + std::fabs(std::log(m[7] / ref[7])) +
                        std::fabs(ds * kPi / 180.0);
    const double swap = std::fabs(std::log(m[7] / ref[6])) + std::fabs(std::log(m[6] / ref[7])) +
                        std::fabs(dw * kPi / 180.0);
    if (swap < same) {
        bw = m[7], bh = m[6], ba = ref[8] + dw;
    } else {
        bw = m[6], bh = m[7], ba = ref[8] + ds;
    }
}

void join_step(EbOrientedFusion& state, const Rotated& r, std::size_t j, std::int64_t k,
               const std::vector<std::int64_t>& first) {
    double fused[9], corners[8], bw, bh, ba;
    align(&r.rows[9 * j], &r.rows[9 * static_cast<std::size_t>(first[static_cast<std::size_t>(k)])],
          bw, bh, ba);
    state.join_rotated(static_cast<std::size_t>(k), j, bw, bh, ba, fused);
    corners_of(fused, corners);
    state.set_geometry(static_cast<std::size_t>(k), corners, std::hypot(fused[6], fused[7]) / 2.0);
}

EbOrientedResult stepwise(const Rotated& r, std::size_t n, double thr, PairSearch search) {
    EbOrientedFusion state(EbShape::Rotated, r.rows.data(), n, r.corners.data(), r.radius.data(),
                           false, false, search);
    std::vector<std::int64_t> first;
    for (std::size_t j = 0; j < n; ++j) {
        const std::int64_t k = state.step(j, thr);
        if (k < 0)
            first.push_back(static_cast<std::int64_t>(j));
        else
            join_step(state, r, j, k, first);
    }
    return state.result();
}

EbOrientedResult deferred(const Rotated& r, std::size_t n, double thr, PairSearch search,
                          std::size_t& flushes, std::size_t& aligns) {
    EbOrientedFusion state(EbShape::Rotated, r.rows.data(), n, r.corners.data(), r.radius.data(),
                           false, false, search);
    std::vector<std::int64_t> first;
    auto flush = [&] {
        const std::size_t b = state.pending_count();
        if (b == 0) return;
        ++flushes;
        std::vector<double> fused(9 * b), corners(8 * b), radius(b);
        state.pending_rows(fused.data());
        for (std::size_t i = 0; i < b; ++i) {
            corners_of(&fused[9 * i], &corners[8 * i]);
            radius[i] = std::hypot(fused[9 * i + 6], fused[9 * i + 7]) / 2.0;
        }
        state.finish_geometry(corners.data(), radius.data());
    };
    for (std::size_t j = 0; j < n;) {
        const std::int64_t k = state.step_deferred(j, thr);
        if (k == EbOrientedFusion::kFlush) {
            flush();
            continue;
        }
        if (k == EbOrientedFusion::kAlign) {
            ++aligns;
            flush();
            const std::int64_t kk = state.step(j, thr);
            REQUIRE(kk >= 0);
            join_step(state, r, j, kk, first);
        } else if (k < 0) {
            first.push_back(static_cast<std::int64_t>(j));
        }
        ++j;
    }
    flush();
    return state.result();
}

}  // namespace

TEST_CASE("deferred geometry gives the stepwise result (rotated, index and scan)",
          "[oriented_fusion]") {
    for (unsigned seed : {1u, 2u, 3u}) {
        const std::size_t n = 600;
        Rotated r = make_rotated(n, seed);
        // near-ties of the alignment: members that are the first box turned by 90 degrees
        for (std::size_t j = 1; j < n; j += 50) {
            r.rows[9 * j + 4] = r.rows[4];
            r.rows[9 * j + 5] = r.rows[5];
            r.rows[9 * j + 6] = r.rows[7];
            r.rows[9 * j + 7] = r.rows[6];
            r.rows[9 * j + 8] = r.rows[8] + 90.0;
            std::copy(&r.corners[0], &r.corners[8], &r.corners[8 * j]);
            r.radius[j] = r.radius[0];
        }
        for (PairSearch search : {PairSearch::Grid, PairSearch::BruteForce}) {
            for (double thr : {0.1, 0.55}) {
                const EbOrientedResult want = stepwise(r, n, thr, search);
                std::size_t flushes = 0, aligns = 0;
                const EbOrientedResult got = deferred(r, n, thr, search, flushes, aligns);
                REQUIRE(got.rows == want.rows);
                REQUIRE(got.indptr == want.indptr);
                REQUIRE(got.indices == want.indices);
                CHECK(flushes > 0);
            }
        }
    }
}

TEST_CASE("deferred geometry gives the stepwise result (quadrangle)", "[oriented_fusion]") {
    const std::size_t n = 500;
    const Rotated r = make_rotated(n, 7);
    std::vector<double> rows(12 * n);
    for (std::size_t j = 0; j < n; ++j) {
        std::copy(&r.rows[9 * j], &r.rows[9 * j] + 4, &rows[12 * j]);
        std::copy(&r.corners[8 * j], &r.corners[8 * j] + 8, &rows[12 * j + 4]);
    }
    for (double thr : {0.1, 0.55}) {
        EbOrientedFusion a(EbShape::Quadrangle, rows.data(), n, r.corners.data(), nullptr, false,
                           false, PairSearch::Grid);
        double fused[12];
        for (std::size_t j = 0; j < n; ++j) {
            const std::int64_t k = a.step(j, thr);
            if (k < 0) continue;
            a.join_quad(static_cast<std::size_t>(k), j, fused);
            double ordered[8];
            // the reference's order where C++ can decide it, else the points as they are (the
            // deferred loop below uses the same stand-in for the orders it leaves to NumPy)
            if (!eb_order_quadrangle(fused + 4, ordered)) std::copy(fused + 4, fused + 12, ordered);
            a.set_geometry(static_cast<std::size_t>(k), ordered, 0.0);
        }
        EbOrientedFusion b(EbShape::Quadrangle, rows.data(), n, r.corners.data(), nullptr, false,
                           false, PairSearch::Grid);
        auto flush = [&] {
            const std::size_t m = b.pending_count();
            if (m == 0) return;
            std::vector<double> f(12 * m), corners(8 * m);
            b.pending_rows(f.data());
            for (std::size_t i = 0; i < m; ++i)
                std::copy(&f[12 * i + 4], &f[12 * i + 12], &corners[8 * i]);
            b.finish_geometry(corners.data(), nullptr);
        };
        for (std::size_t j = 0; j < n;) {
            if (b.step_deferred(j, thr) == EbOrientedFusion::kFlush) {
                flush();
                continue;
            }
            ++j;
        }
        flush();
        const EbOrientedResult want = a.result(), got = b.result();
        REQUIRE(got.rows == want.rows);
        REQUIRE(got.indices == want.indices);
        REQUIRE(got.indptr == want.indptr);
    }
}

TEST_CASE("an alignment too close to call is left to the caller", "[oriented_fusion]") {
    // two squares on the same centre, 45 degrees apart: both parametrizations cost the same
    std::vector<double> rows = {0, 0.9, 1, 0, 0.5, 0.5, 0.1, 0.1, 0.0,
                                0, 0.8, 1, 1, 0.5, 0.5, 0.1, 0.1, 45.0};
    std::vector<double> corners(16), radius(2);
    for (std::size_t j = 0; j < 2; ++j) {
        corners_of(&rows[9 * j], &corners[8 * j]);
        radius[j] = std::hypot(0.1, 0.1) / 2.0;
    }
    EbOrientedFusion state(EbShape::Rotated, rows.data(), 2, corners.data(), radius.data(), false,
                           false, PairSearch::BruteForce);
    REQUIRE(state.step_deferred(0, 0.1) < 0);
    REQUIRE(state.step_deferred(1, 0.1) == EbOrientedFusion::kAlign);
    REQUIRE(state.pending_count() == 0);
    REQUIRE(state.step(1, 0.1) == 0);  // nothing changed: the plain step still matches
}

TEST_CASE("eb_order_quadrangle: counter-clockwise from the lowest y, undecided on near-ties",
          "[oriented_fusion]") {
    // a square given in a scrambled order: sorted by angle around the centre, starting at the
    // lowest y (the lowest x on ties)
    const double pts[8] = {1, 1, 0, 0, 0, 1, 1, 0};
    double out[8];
    REQUIRE(eb_order_quadrangle(pts, out));
    const double want[8] = {0, 0, 1, 0, 1, 1, 0, 1};
    for (int i = 0; i < 8; ++i) CHECK(out[i] == want[i]);
    // two vertices on the same ray from the centre: their angles tie
    const double tie[8] = {0, 0, 1, 1,
                           4, 0, 0, 4};  // (0, 0) and (1, 1) on one ray from (1.25, 1.25)
    REQUIRE_FALSE(eb_order_quadrangle(tie, out));
    const double nan[8] = {0, 0, 1, 0, 1, std::nan(""), 0, 1};
    REQUIRE_FALSE(eb_order_quadrangle(nan, out));
}
