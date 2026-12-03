#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "fastpipo/algorithms/fusion.hpp"
#include "fastpipo/spatial/envelope_index.hpp"

using namespace fastpipo;

TEST_CASE("EnvelopeIndex returns a cluster after grow moves it into the query", "[fusion]") {
    const std::vector<double> boxes = {0, 0, 1, 1, 10, 10, 11, 11, 20, 20, 21, 21};
    EnvelopeIndex<double> index(boxes.data(), 3);
    index.insert(0, &boxes[0]);
    index.insert(1, &boxes[4]);
    const double query[4] = {0.5, 0.5, 5, 5};
    std::vector<std::size_t> hit;
    index.for_each_candidate(query, [&](std::size_t c) { hit.push_back(c); });
    REQUIRE(hit == std::vector<std::size_t>{0});

    const double moved[4] = {0, 0, 11, 11};
    index.grow(1, moved);
    hit.clear();
    index.for_each_candidate(query, [&](std::size_t c) { hit.push_back(c); });
    std::sort(hit.begin(), hit.end());
    REQUIRE(hit == std::vector<std::size_t>{0, 1});  // each exactly once, though cluster 1 spans cells
}

TEST_CASE("EnvelopeIndex ignores a touching envelope", "[fusion]") {
    const std::vector<double> boxes = {0, 0, 1, 1, 1, 0, 2, 1};
    EnvelopeIndex<double> index(boxes.data(), 2);
    index.insert(0, &boxes[0]);
    const double query[4] = {1, 0, 2, 1};
    std::size_t hits = 0;
    index.for_each_candidate(query, [&](std::size_t) { ++hits; });
    REQUIRE(hits == 0);
}

TEST_CASE("sv_wbf fuses two overlapping boxes into one cluster", "[fusion]") {
    const std::vector<double> boxes = {0, 0, 10, 10, 1, 1, 11, 11};
    const std::vector<double> scores = {0.9, 0.8};
    const auto r = sv_wbf(boxes.data(), scores.data(), nullptr, 2, Metric::IoU, 0.5);
    REQUIRE(r.sizes == std::vector<std::int64_t>{2});
    REQUIRE(r.indices == std::vector<std::int64_t>{0, 1});
    REQUIRE(r.indptr == std::vector<std::int64_t>{0, 2});
    REQUIRE(r.exponents == std::vector<std::int32_t>{0});
    REQUIRE(std::ldexp(r.weight_sums[0] / 2.0, r.exponents[0]) == (0.9 + 0.8) / 2.0);
}

TEST_CASE("sv_wbf keeps distant boxes apart and orders classes", "[fusion]") {
    const std::vector<double> boxes = {0, 0, 10, 10, 50, 50, 60, 60, 1, 1, 11, 11};
    const std::vector<double> scores = {0.5, 0.9, 0.7};
    const std::vector<std::int64_t> cls = {3, 3, 1};
    const auto r = sv_wbf(boxes.data(), scores.data(), cls.data(), 3, Metric::IoU, 0.5);
    REQUIRE(r.class_ids == std::vector<std::int64_t>{1, 3, 3});
    // class 3 visits input 1 (0.9) first, then input 0 (0.5)
    REQUIRE(r.indices == std::vector<std::int64_t>{2, 1, 0});
}

TEST_CASE("sv_wbf: equal scores keep input order, all-zero scores fuse as a plain mean", "[fusion]") {
    const std::vector<double> boxes = {0, 0, 10, 10, 2, 0, 12, 10, 4, 0, 14, 10};
    const std::vector<double> scores = {0.0, 0.0, 0.0};
    const auto r = sv_wbf(boxes.data(), scores.data(), nullptr, 3, Metric::IoU, 0.3);
    REQUIRE(r.sizes == std::vector<std::int64_t>{3});
    REQUIRE(r.indices == std::vector<std::int64_t>{0, 1, 2});
    REQUIRE(r.boxes[0] == 2.0);  // origin 0 + mean offset (0 + 2 + 4) / 3
    REQUIRE(r.weight_sums[0] == 0.0);
}

TEST_CASE("sv_wbf with the envelope index equals brute force", "[fusion]") {
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int trial = 0; trial < 12; ++trial) {
        const std::size_t n = 150 + 90 * trial;
        std::vector<double> boxes(4 * n), scores(n);
        std::vector<std::int64_t> cls(n);
        const int hubs = 3 + trial;
        for (std::size_t i = 0; i < n; ++i) {
            const double cx = std::floor(u(rng) * hubs) / hubs + u(rng) * 0.03;
            const double cy = std::floor(u(rng) * hubs) / hubs + u(rng) * 0.03;
            const double w = 0.02 + u(rng) * (trial % 3 == 0 ? 0.3 : 0.05);
            const double h = 0.02 + u(rng) * 0.05;
            boxes[4 * i] = cx, boxes[4 * i + 1] = cy, boxes[4 * i + 2] = cx + w, boxes[4 * i + 3] = cy + h;
            scores[i] = std::round(u(rng) * 40) / 40;  // ties
            cls[i] = static_cast<std::int64_t>(i % 2);
        }
        for (Metric metric : {Metric::IoU, Metric::IoS})
            for (double thr : {0.0, 0.3, 0.6}) {
                const auto a = sv_wbf(boxes.data(), scores.data(), cls.data(), n, metric, thr,
                                      PairSearch::Grid);
                const auto b = sv_wbf(boxes.data(), scores.data(), cls.data(), n, metric, thr,
                                      PairSearch::BruteForce);
                REQUIRE(a.boxes == b.boxes);
                REQUIRE(a.indices == b.indices);
                REQUIRE(a.indptr == b.indptr);
                REQUIRE(a.weight_sums == b.weight_sums);
            }
    }
}

TEST_CASE("sv_wbf on 5000 identical boxes makes one cluster", "[fusion]") {
    const std::size_t n = 5000;
    std::vector<double> boxes(4 * n), scores(n);
    for (std::size_t i = 0; i < n; ++i) {
        boxes[4 * i + 2] = 10, boxes[4 * i + 3] = 10;
        scores[i] = 0.5;
    }
    const auto r = sv_wbf(boxes.data(), scores.data(), nullptr, n, Metric::IoU, 0.5);
    REQUIRE(r.sizes == std::vector<std::int64_t>{5000});
}
