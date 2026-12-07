#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "fastpipo/algorithms/fusion_nd.hpp"

using namespace fastpipo;

namespace {

std::vector<std::int64_t> descending_order(const std::vector<double>& scores) {
    std::vector<std::int64_t> order(scores.size());
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::int64_t a, std::int64_t b) { return scores[a] > scores[b]; });
    return order;
}

}  // namespace

TEST_CASE("eb_fuse_1d joins overlapping segments into a float32 weighted mean", "[fusion_nd]") {
    const std::vector<double> boxes = {0.10, 0.50, 0.12, 0.52};
    const std::vector<double> scores = {0.9, 0.7};
    const std::vector<double> weights = {1.0, 1.0};
    const std::vector<std::int64_t> classes = {0, 0};
    const auto order = descending_order(scores);
    const auto r = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                              order.data(), 2, 0.55, false, false);
    REQUIRE(r.scores.size() == 1);
    REQUIRE(r.joined[0] == 1);
    const float x1 =
        static_cast<float>(static_cast<double>(static_cast<float>(0.9 * 0.10)) + 0.7 * 0.12);
    const float x2 =
        static_cast<float>(static_cast<double>(static_cast<float>(0.9 * 0.50)) + 0.7 * 0.52);
    const double conf = 0.9 + 0.7;
    REQUIRE(r.boxes[0] == static_cast<double>(static_cast<float>(static_cast<double>(x1) / conf)));
    REQUIRE(r.boxes[1] == static_cast<double>(static_cast<float>(static_cast<double>(x2) / conf)));
    REQUIRE(r.scores[0] == static_cast<double>(static_cast<float>(conf / 2.0)));
    REQUIRE(r.weights[0] == 2.0);
    REQUIRE(r.indices == std::vector<std::int64_t>{0, 1});
}

TEST_CASE("eb_fuse_1d keeps a singleton as its float64 row", "[fusion_nd]") {
    const std::vector<double> boxes = {0.1, 0.2, 0.6, 0.9};
    const std::vector<double> scores = {0.8, 0.5};
    const std::vector<double> weights = {1.0, 1.0};
    const std::vector<std::int64_t> classes = {0, 0};
    const auto order = descending_order(scores);
    const auto r = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                              order.data(), 2, 0.55, false, false);
    REQUIRE(r.scores.size() == 2);
    REQUIRE(r.joined == std::vector<std::uint8_t>{0, 0});
    REQUIRE(r.boxes == std::vector<double>{0.1, 0.2, 0.6, 0.9});
    REQUIRE(r.scores == std::vector<double>{0.8, 0.5});
}

TEST_CASE("eb_fuse_1d: a joined cluster no longer matches a label that float32 cannot hold",
          "[fusion_nd]") {
    const std::int64_t big = (std::int64_t{1} << 24) + 1;
    const std::vector<double> boxes = {0.1, 0.5, 0.11, 0.51, 0.12, 0.52};
    const std::vector<double> scores = {0.9, 0.8, 0.7};
    const std::vector<double> weights = {1.0, 1.0, 1.0};
    const std::vector<std::int64_t> classes = {big, big, big};
    const auto order = descending_order(scores);
    const auto strict = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                                   order.data(), 3, 0.55, false, false);
    REQUIRE(strict.scores.size() ==
            2);  // the third segment cannot join the float32-labelled cluster
    const auto loose = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                                  order.data(), 3, -2.0, false, false);
    REQUIRE(loose.scores.size() == 1);  // the mismatch is IoU -1, above a threshold of -2
    // without the float32 label (the native API) the exact integer label groups everything
    const auto exact = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                                  order.data(), 3, 0.55, false, false, PairSearch::Auto, false);
    REQUIRE(exact.scores.size() == 1);
}

TEST_CASE("eb_fuse_1d records the joins of a zero total score", "[fusion_nd]") {
    const std::vector<double> boxes = {0.10, 0.50, 0.11, 0.51};
    const std::vector<double> scores = {0.0, 0.0};
    const std::vector<double> weights = {1.0, 1.0};
    const std::vector<std::int64_t> classes = {0, 0};
    const std::vector<std::int64_t> order = {0, 1};
    const auto r = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                              order.data(), 2, 0.55, false, false);
    REQUIRE(r.replay_cluster == std::vector<std::int64_t>{0});
    REQUIRE(r.replay_size == std::vector<std::int64_t>{2});
    REQUIRE(std::isnan(r.boxes[0]));
}

TEST_CASE("eb_fuse_1d: the interval index equals the plain scan", "[fusion_nd]") {
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> pos(0.0, 1.0), len(0.002, 0.03), sc(0.05, 0.95);
    const std::size_t n = 1000;
    std::vector<double> boxes(2 * n), scores(n), weights(n, 1.0);
    std::vector<std::int64_t> classes(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double a = pos(rng) * 0.95;
        boxes[2 * i] = a;
        boxes[2 * i + 1] = a + len(rng);
        scores[i] = sc(rng) + static_cast<double>(i) * 1e-9;
        classes[i] = static_cast<std::int64_t>(i % 3);
    }
    std::vector<std::int64_t> order(n);
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return classes[a] != classes[b] ? classes[a] < classes[b] : scores[a] > scores[b];
    });
    for (double thr : {0.0, 0.3, 0.55}) {
        const auto grid = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                                     order.data(), n, thr, false, false, PairSearch::Grid);
        const auto brute = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                                      order.data(), n, thr, false, false, PairSearch::BruteForce);
        REQUIRE(grid.indptr == brute.indptr);
        REQUIRE(grid.indices == brute.indices);
        REQUIRE(grid.boxes == brute.boxes);
        REQUIRE(grid.scores == brute.scores);
        REQUIRE(grid.joined.size() == brute.joined.size());
    }
}

// ---- 3D
// ---------------------------------------------------------------------------------------------

namespace {

// IoU of a cluster row and a new box, with the cluster volume in float32 or in float64.
double iou3(const double* a, const double* b, bool f32_volume) {
    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = std::max(a[k], b[k]);
        hi[k] = std::min(a[3 + k], b[3 + k]);
    }
    const double inter =
        std::max(0.0, hi[0] - lo[0]) * std::max(0.0, hi[1] - lo[1]) * std::max(0.0, hi[2] - lo[2]);
    if (inter == 0.0) return 0.0;
    double vol_a;
    if (f32_volume) {
        const float dx = static_cast<float>(a[3]) - static_cast<float>(a[0]);
        const float dy = static_cast<float>(a[4]) - static_cast<float>(a[1]);
        const float dz = static_cast<float>(a[5]) - static_cast<float>(a[2]);
        const float v = dx * dy;
        vol_a = static_cast<double>(v * dz);
    } else {
        vol_a = (a[3] - a[0]) * (a[4] - a[1]) * (a[5] - a[2]);
    }
    const double vol_b = (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]);
    return inter / ((vol_a + vol_b) - inter);
}

}  // namespace

TEST_CASE(
    "eb_fuse_3d: the volume of a joined cluster is float32, so a near-threshold box decides "
    "differently",
    "[fusion_nd]") {
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int checked = 0;
    for (int trial = 0; trial < 4000 && checked < 20; ++trial) {
        double boxes[18];
        for (int k = 0; k < 3; ++k) {
            const double lo = u(rng) * 0.3, size = 0.2 + u(rng) * 0.3;
            for (int box = 0; box < 3; ++box) {
                const double jitter = (u(rng) - 0.5) * 0.04;
                boxes[6 * box + k] = lo + jitter;
                boxes[6 * box + 3 + k] = lo + size + jitter;
            }
        }
        const std::vector<double> scores = {0.9, 0.8, 0.7};
        const std::vector<std::int64_t> classes = {0, 0, 0}, order = {0, 1, 2};
        // the cluster row of the first two boxes (thr -1 forces the join)
        const auto pair =
            eb_fuse_3d(boxes, scores.data(), classes.data(), order.data(), 2, -1.0, false, false);
        REQUIRE(pair.scores.size() == 1);
        const double* row = pair.boxes.data();
        const double v32 = iou3(row, boxes + 12, true);
        const double v64 = iou3(row, boxes + 12, false);
        if (v32 == v64) continue;
        const double thr = std::min(v32, v64);
        if (!(iou3(boxes, boxes + 6, false) > thr))
            continue;  // the first two boxes must form the cluster
        ++checked;
        const auto r =
            eb_fuse_3d(boxes, scores.data(), classes.data(), order.data(), 3, thr, false, false);
        // float32 volume: the third box joins when v32 > thr, which holds exactly when v32 > v64
        REQUIRE(r.scores.size() == (v32 > v64 ? 1u : 2u));
    }
    REQUIRE(checked > 0);
}

TEST_CASE("eb_fuse_3d: a NaN cluster has IoU 0 and joins at a negative threshold", "[fusion_nd]") {
    const std::vector<double> boxes = {0.0, 0.0, 0.0, 0.1, 0.1, 0.1,  //
                                       0.5, 0.5, 0.5, 0.6, 0.6, 0.6,  //
                                       0.8, 0.8, 0.8, 0.9, 0.9, 0.9};
    const std::vector<double> scores = {0.0, 0.0, 0.0};
    const std::vector<std::int64_t> classes = {0, 0, 0}, order = {0, 1, 2};
    const auto r = eb_fuse_3d(boxes.data(), scores.data(), classes.data(), order.data(), 3, -0.5,
                              false, false);
    REQUIRE(r.scores.size() == 1);
    REQUIRE(r.indices == std::vector<std::int64_t>{0, 1, 2});
    REQUIRE(r.replay_cluster.size() == 2);  // the second and the third join each divide by 0
    REQUIRE(r.replay_size == std::vector<std::int64_t>{2, 3});
    REQUIRE(std::isnan(r.boxes[0]));
}

TEST_CASE("eb_fuse_3d: the x-y index equals the plain scan", "[fusion_nd]") {
    std::mt19937_64 rng(6);
    std::uniform_real_distribution<double> pos(0.0, 0.95), len(0.01, 0.06), sc(0.05, 0.95);
    const std::size_t n = 1000;
    std::vector<double> boxes(6 * n), scores(n);
    std::vector<std::int64_t> classes(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < 3; ++k) {
            const double a = pos(rng);
            boxes[6 * i + k] = a;
            boxes[6 * i + 3 + k] = a + len(rng);
        }
        scores[i] = sc(rng) + static_cast<double>(i) * 1e-9;
        classes[i] = static_cast<std::int64_t>(i % 2);
    }
    std::vector<std::int64_t> order(n);
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return classes[a] != classes[b] ? classes[a] < classes[b] : scores[a] > scores[b];
    });
    for (double thr : {0.0, 0.05, 0.3}) {
        const auto grid = eb_fuse_3d(boxes.data(), scores.data(), classes.data(), order.data(), n,
                                     thr, false, false, PairSearch::Grid);
        const auto brute = eb_fuse_3d(boxes.data(), scores.data(), classes.data(), order.data(), n,
                                      thr, false, false, PairSearch::BruteForce);
        REQUIRE(grid.indptr == brute.indptr);
        REQUIRE(grid.indices == brute.indices);
        REQUIRE(grid.boxes == brute.boxes);
        REQUIRE(grid.scores == brute.scores);
    }
}

TEST_CASE("eb_fuse_1d flags a join whose float32 sum overflows", "[fusion_nd]") {
    const std::vector<double> boxes = {0.10, 0.50, 0.11, 0.51};
    const std::vector<double> scores = {
        3e38, 2e38};  // score * coordinate stays finite, the sum of the products too
    const std::vector<double> weights = {1.0, 1.0};
    const std::vector<std::int64_t> classes = {0, 0}, order = {0, 1};
    const auto ok = eb_fuse_1d(boxes.data(), scores.data(), weights.data(), classes.data(),
                               order.data(), 2, 0.55, false, false);
    REQUIRE(ok.replay_cluster.empty());
    const std::vector<double> big = {3e38, 3e38};
    const std::vector<double> wide = {1.0, 5.0, 1.0, 5.0};  // 3e38 * 5 + 3e38 * 5 overflows float32
    const auto r = eb_fuse_1d(wide.data(), big.data(), weights.data(), classes.data(), order.data(),
                              2, 0.55, false, false);
    REQUIRE(r.replay_cluster == std::vector<std::int64_t>{0});
}
