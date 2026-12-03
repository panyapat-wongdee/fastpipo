#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "fastpipo/algorithms/soft_nms.hpp"

using namespace fastpipo;

namespace {
const std::vector<double> kBoxes = {0, 0, 10, 10, 5, 0, 15, 10, 12, 0, 20, 10};
}

TEST_CASE("eb_overlap_pairs returns only the overlapping pairs with hand IoUs", "[soft_nms]") {
    const auto pairs = eb_overlap_pairs<double>(kBoxes.data(), nullptr, 3);
    REQUIRE(pairs.i == std::vector<std::int64_t>{0, 1});
    REQUIRE(pairs.j == std::vector<std::int64_t>{1, 2});
    REQUIRE(pairs.value[0] == 50.0 / 150.0);
    REQUIRE(pairs.value[1] == 30.0 / 150.0);
}

TEST_CASE("eb_overlap_pairs works per class and on float input", "[soft_nms]") {
    const std::vector<float> b = {0, 0, 10, 10, 5, 0, 15, 10, 12, 0, 20, 10};
    const std::vector<std::int64_t> cls = {0, 1, 1};
    const auto pairs = eb_overlap_pairs<float>(b.data(), cls.data(), 3);
    REQUIRE(pairs.i == std::vector<std::int64_t>{1});
    REQUIRE(pairs.j == std::vector<std::int64_t>{2});
}

TEST_CASE("sv_overlap_pairs rounds the metric to float32", "[soft_nms]") {
    const auto pairs = sv_overlap_pairs<double>(kBoxes.data(), nullptr, 3, Metric::IoU);
    REQUIRE(pairs.i.size() == 2);
    REQUIRE(pairs.value[0] == static_cast<float>(50.0 / 150.0));
    const auto ios = sv_overlap_pairs<double>(kBoxes.data(), nullptr, 3, Metric::IoS);
    REQUIRE(ios.value[0] == 0.5f);
}

TEST_CASE("sv_decay_sum adds the squares in rank order of the earlier box", "[soft_nms]") {
    // Three boxes, all pairs overlap. Rank: item 2 first, then 0, then 1.
    PairList<float> pairs;
    pairs.i = {0, 0, 1};
    pairs.j = {1, 2, 2};
    pairs.value = {0.5f, 0.25f, 0.125f};
    const std::vector<std::int64_t> rank = {1, 2, 0};
    const auto s = sv_decay_sum(pairs, rank.data(), 3);
    REQUIRE(s[2] == 0.0f);
    REQUIRE(s[0] == 0.25f * 0.25f);
    REQUIRE(s[1] == 0.125f * 0.125f + 0.5f * 0.5f);
}

TEST_CASE("soft_select on two identical boxes", "[soft_nms]") {
    PairList<double> pairs;
    pairs.i = {0};
    pairs.j = {1};
    pairs.value = {1.0};
    const std::vector<double> w = {0.5};
    const std::vector<double> scores = {0.9, 0.8};
    const auto r = soft_select<double>(scores.data(), nullptr, 2, pairs, w.data());
    REQUIRE(r.scores == std::vector<double>{0.9, 0.8 * 0.5});
    REQUIRE(r.layout == std::vector<std::int64_t>{0, 1});
}

TEST_CASE("soft_select follows the swap layout of the reference", "[soft_nms]") {
    PairList<double> pairs;
    pairs.i = {0, 1};
    pairs.j = {1, 2};
    pairs.value = {0.0, 0.0};
    const std::vector<double> w = {0.1, 0.5};
    const std::vector<double> scores = {0.5, 0.9, 0.8};
    // step 0: item 1 (0.9) swaps with position 0 -> [1, 0, 2]; item 0 -> 0.05, item 2 -> 0.4.
    // step 1: position 1 holds item 0 (0.05) < item 2 (0.4): swap -> [1, 2, 0].
    const auto r = soft_select<double>(scores.data(), nullptr, 3, pairs, w.data());
    REQUIRE(r.layout == std::vector<std::int64_t>{1, 2, 0});
    REQUIRE(r.scores == std::vector<double>{0.05, 0.9, 0.4});
}

TEST_CASE("soft_select breaks ties by layout position and swaps only on a strict gain", "[soft_nms]") {
    PairList<double> pairs;  // no overlaps
    const std::vector<float> scores = {0.5f, 0.5f, 0.5f};
    const auto r = soft_select<float>(scores.data(), nullptr, 3, pairs, nullptr);
    REQUIRE(r.layout == std::vector<std::int64_t>{0, 1, 2});
}

TEST_CASE("soft_select keeps buckets apart and orders them by class id", "[soft_nms]") {
    PairList<double> pairs;
    const std::vector<double> scores = {0.9, 0.5, 0.7, 0.6};
    const std::vector<std::int64_t> cls = {5, 2, 5, 2};
    const auto r = soft_select<double>(scores.data(), cls.data(), 4, pairs, nullptr);
    REQUIRE(r.layout == std::vector<std::int64_t>{3, 1, 0, 2});
}

TEST_CASE("heap and scan selection agree on random input, with ties", "[soft_nms]") {
    std::mt19937_64 rng(7);
    for (int trial = 0; trial < 60; ++trial) {
        const std::size_t n = 40 + trial * 7;
        std::vector<double> scores(n);
        std::uniform_int_distribution<int> level(0, 6);
        for (auto& s : scores) s = level(rng) / 7.0;
        PairList<double> pairs;
        std::vector<double> w;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = a + 1; b < n; ++b)
                if (u(rng) < 0.08) {
                    pairs.i.push_back(static_cast<std::int64_t>(a));
                    pairs.j.push_back(static_cast<std::int64_t>(b));
                    pairs.value.push_back(0.5);
                    w.push_back(trial % 2 ? 1.0 - u(rng) : std::exp(-u(rng)));
                }
        const auto heap = soft_select<double>(scores.data(), nullptr, n, pairs, w.data(),
                                              SelectMode::Heap);
        const auto scan = soft_select<double>(scores.data(), nullptr, n, pairs, w.data(),
                                              SelectMode::Scan);
        REQUIRE(heap.layout == scan.layout);
        REQUIRE(heap.scores == scan.scores);
    }
}

TEST_CASE("eb_nms keeps the first and the distant box", "[soft_nms]") {
    const std::vector<double> boxes = {0, 0, 10, 10, 1, 0, 11, 10, 50, 50, 60, 60};
    const std::vector<double> scores = {0.9, 0.8, 0.7};
    const auto keep = eb_nms<double>(boxes.data(), scores.data(), nullptr, 3, 0.5);
    REQUIRE(keep == std::vector<std::int64_t>{0, 2});
}

TEST_CASE("eb_nms keeps a pair whose overlap equals the threshold", "[soft_nms]") {
    // Two boxes whose IoU is exactly 1/3.
    const std::vector<double> boxes = {0, 0, 10, 10, 5, 0, 15, 10};
    const std::vector<double> scores = {0.9, 0.8};
    REQUIRE(eb_nms<double>(boxes.data(), scores.data(), nullptr, 2, 50.0 / 150.0).size() == 2);
    REQUIRE(eb_nms<double>(boxes.data(), scores.data(), nullptr, 2,
                           std::nextafter(50.0 / 150.0, 0.0)).size() == 1);
}

TEST_CASE("eb_nms with a grid agrees with brute force", "[soft_nms]") {
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const std::size_t n = 600;
    std::vector<double> boxes(4 * n);
    std::vector<double> scores(n);
    std::vector<std::int64_t> cls(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = u(rng) * 0.9, y = u(rng) * 0.9, w = u(rng) * 0.1 + 0.01, h = u(rng) * 0.1 + 0.01;
        boxes[4 * i] = x;
        boxes[4 * i + 1] = y;
        boxes[4 * i + 2] = x + w;
        boxes[4 * i + 3] = y + h;
        scores[i] = (static_cast<double>(i) + 1.0) / 1000.0;
        cls[i] = static_cast<std::int64_t>(i % 2);
    }
    const auto a = eb_nms<double>(boxes.data(), scores.data(), cls.data(), n, 0.3);
    const auto b = eb_nms<double>(boxes.data(), scores.data(), cls.data(), n, 0.3, PairSearch::BruteForce);
    REQUIRE(a == b);
}
