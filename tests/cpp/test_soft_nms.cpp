#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "fastpipo/algorithms/soft_nms.hpp"
#include "fastpipo/geometry/hbb.hpp"
#include "fastpipo/geometry/obb.hpp"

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

TEST_CASE("soft_select breaks ties by layout position and swaps only on a strict gain",
          "[soft_nms]") {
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
        const auto heap =
            soft_select<double>(scores.data(), nullptr, n, pairs, w.data(), SelectMode::Heap);
        const auto scan =
            soft_select<double>(scores.data(), nullptr, n, pairs, w.data(), SelectMode::Scan);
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
    REQUIRE(
        eb_nms<double>(boxes.data(), scores.data(), nullptr, 2, std::nextafter(50.0 / 150.0, 0.0))
            .size() == 1);
}

TEST_CASE("eb_nms follows an explicit order among tied boxes", "[soft_nms]") {
    const std::vector<double> boxes = {0, 0, 10, 10, 0, 0, 10, 10, 0, 0, 10, 10};
    const std::vector<double> scores = {0.5, 0.5, 0.5};
    const std::vector<std::int64_t> order = {2, 0, 1};
    REQUIRE(eb_nms<double>(boxes.data(), scores.data(), nullptr, 3, 0.5, PairSearch::Auto,
                           order.data()) == std::vector<std::int64_t>{2});
    REQUIRE(eb_nms<double>(boxes.data(), scores.data(), nullptr, 3, 0.5) ==
            std::vector<std::int64_t>{0});
}

TEST_CASE("eb_nms with a grid agrees with brute force", "[soft_nms]") {
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const std::size_t n = 600;
    std::vector<double> boxes(4 * n);
    std::vector<double> scores(n);
    std::vector<std::int64_t> cls(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = u(rng) * 0.9, y = u(rng) * 0.9, w = u(rng) * 0.1 + 0.01,
                     h = u(rng) * 0.1 + 0.01;
        boxes[4 * i] = x;
        boxes[4 * i + 1] = y;
        boxes[4 * i + 2] = x + w;
        boxes[4 * i + 3] = y + h;
        scores[i] = (static_cast<double>(i) + 1.0) / 1000.0;
        cls[i] = static_cast<std::int64_t>(i % 2);
    }
    const auto a = eb_nms<double>(boxes.data(), scores.data(), cls.data(), n, 0.3);
    const auto b =
        eb_nms<double>(boxes.data(), scores.data(), cls.data(), n, 0.3, PairSearch::BruteForce);
    REQUIRE(a == b);
}

namespace {
// Rotated rectangles as (x0, y0, ..., x3, y3) corners, clustered so that many pairs overlap.
std::vector<double> rotated_rects(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> pos(0.0, 60.0), size(4.0, 20.0),
        ang(0.0, 3.14159265358979);
    std::vector<double> out(8 * n);
    for (std::size_t k = 0; k < n; ++k) {
        const double cx = pos(rng), cy = pos(rng), w = size(rng), h = size(rng), a = ang(rng);
        const double c = std::cos(a), s = std::sin(a);
        const double lx[4] = {-w / 2, w / 2, w / 2, -w / 2}, ly[4] = {-h / 2, -h / 2, h / 2, h / 2};
        for (int v = 0; v < 4; ++v) {
            out[8 * k + 2 * v] = cx + lx[v] * c - ly[v] * s;
            out[8 * k + 2 * v + 1] = cy + lx[v] * s + ly[v] * c;
        }
    }
    return out;
}
}  // namespace

TEST_CASE(
    "sv_obb_overlap_pairs takes the higher ranked box as the clipping subject, grid or brute force",
    "[soft_nms]") {
    const std::size_t n = 90;
    const auto corners = rotated_rects(n, 3);
    std::vector<std::int64_t> rank(n);
    for (std::size_t k = 0; k < n; ++k)
        rank[k] = static_cast<std::int64_t>((k * 37) % n);  // a permutation
    const auto brute = sv_obb_overlap_pairs<double>(corners.data(), nullptr, n, Metric::IoU,
                                                    rank.data(), PairSearch::BruteForce);
    const auto grid = sv_obb_overlap_pairs<double>(corners.data(), nullptr, n, Metric::IoU,
                                                   rank.data(), PairSearch::Grid);
    REQUIRE(!brute.i.empty());
    REQUIRE(brute.i == grid.i);
    REQUIRE(brute.j == grid.j);
    REQUIRE(brute.value == grid.value);
    ObbGeometry<double> g(corners.data(), n);
    for (std::size_t e = 0; e < brute.i.size(); ++e) {
        const auto a = static_cast<std::size_t>(brute.i[e]),
                   b = static_cast<std::size_t>(brute.j[e]);
        const double expected =
            rank[a] < rank[b] ? g.metric_sv(a, b, Metric::IoU) : g.metric_sv(b, a, Metric::IoU);
        REQUIRE(brute.value[e] == expected);
    }
}

TEST_CASE("sv_decay_sum in float64 equals the brute-force sum over the ranked rows", "[soft_nms]") {
    const std::size_t n = 70;
    const auto corners = rotated_rects(n, 5);
    std::vector<std::int64_t> rank(n);
    for (std::size_t k = 0; k < n; ++k) rank[k] = static_cast<std::int64_t>((k * 29) % n);
    const auto pairs = sv_obb_overlap_pairs<double>(corners.data(), nullptr, n, Metric::IoU,
                                                    rank.data(), PairSearch::BruteForce);
    const auto got = sv_decay_sum<double>(pairs, rank.data(), n);
    // reference: dense matrix over the sorted order, rows added in rank order
    std::vector<std::size_t> at(n);
    for (std::size_t k = 0; k < n; ++k) at[static_cast<std::size_t>(rank[k])] = k;
    ObbGeometry<double> g(corners.data(), n);
    for (std::size_t j = 0; j < n; ++j) {
        double s = 0.0;
        for (std::size_t r = 0; r < static_cast<std::size_t>(rank[j]); ++r) {
            const double v = g.metric_sv(at[r], j, Metric::IoU);
            s += v * v;
        }
        REQUIRE(got[j] == s);
    }
}

TEST_CASE("sv_reselect selects the highest current score again after every decay", "[soft_nms]") {
    // 0 decays 1 below 2, so 2 is selected second and decays 1 again: 0.8 * 0.5 * 0.5.
    const std::vector<double> scores{0.9, 0.8, 0.7};
    const std::vector<std::int64_t> rank{0, 1, 2}, i{0, 1}, j{1, 2};
    const std::vector<double> factor{0.5, 0.5};
    const auto out =
        sv_reselect<double>(scores.data(), rank.data(), 3, i.data(), j.data(), factor.data(), 2);
    CHECK(out == std::vector<double>{0.9, 0.2, 0.7});
}

TEST_CASE("sv_reselect breaks a tie of current scores by the lower rank", "[soft_nms]") {
    const std::vector<double> scores{0.9, 0.5, 0.45};
    const std::vector<std::int64_t> rank{0, 1, 2}, i{0, 1}, j{1, 2};
    const std::vector<double> factor{0.9, 0.5};  // 0.5 * 0.9 == 0.45 exactly: rows 1 and 2 tie
    const auto out =
        sv_reselect<double>(scores.data(), rank.data(), 3, i.data(), j.data(), factor.data(), 2);
    CHECK(out[1] == 0.45);
    CHECK(out[2] == 0.225);  // row 1 (rank 1) was selected first and decayed row 2
    const std::vector<std::int64_t> swapped{0, 2, 1};  // now row 2 ranks first
    const auto out2 =
        sv_reselect<double>(scores.data(), swapped.data(), 3, i.data(), j.data(), factor.data(), 2);
    CHECK(out2[2] == 0.45);
    CHECK(out2[1] == 0.225);
}

TEST_CASE("sv_reselect rounds the product to the score type and handles small inputs",
          "[soft_nms]") {
    const std::vector<float> scores{0.9f, 0.8f};
    const std::vector<std::int64_t> rank{0, 1}, i{0}, j{1};
    const std::vector<double> factor{0.7};
    const auto out =
        sv_reselect<float>(scores.data(), rank.data(), 2, i.data(), j.data(), factor.data(), 1);
    CHECK(out[0] == 0.9f);
    CHECK(out[1] == static_cast<float>(static_cast<double>(0.8f) * 0.7));
    CHECK(sv_reselect<float>(nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0).empty());
    const float one = 0.5f;
    const std::int64_t r0 = 0;
    CHECK(sv_reselect<float>(&one, &r0, 1, nullptr, nullptr, nullptr, 0) ==
          std::vector<float>{0.5f});
    const std::vector<std::int64_t> bad_rank{0, 0};
    CHECK_THROWS_AS(
        sv_reselect<float>(scores.data(), bad_rank.data(), 2, i.data(), j.data(), factor.data(), 1),
        std::invalid_argument);
}

namespace {

// supervision's loop as it is written: argmax over the rows in rank order, then decay.
template <typename S>
std::vector<S> plain_reselect(std::vector<S> score, const std::vector<std::int64_t>& rank,
                              const std::vector<std::int64_t>& i,
                              const std::vector<std::int64_t>& j,
                              const std::vector<double>& factor) {
    const std::size_t n = score.size();
    std::vector<std::size_t> at(n);
    for (std::size_t x = 0; x < n; ++x) at[static_cast<std::size_t>(rank[x])] = x;
    std::vector<char> done(n, 0);
    for (std::size_t round = 0; round < n; ++round) {
        std::size_t best = n;
        for (std::size_t x : at)
            if (!done[x] && (best == n || score[x] > score[best])) best = x;
        done[best] = 1;
        for (std::size_t k = 0; k < i.size(); ++k) {
            const auto a = static_cast<std::size_t>(i[k]), b = static_cast<std::size_t>(j[k]);
            if (a != best && b != best) continue;
            const std::size_t y = a == best ? b : a;
            if (!done[y]) score[y] = static_cast<S>(static_cast<double>(score[y]) * factor[k]);
        }
    }
    return score;
}

template <typename S>
void compare_reselect(double lowest_score, double largest_factor) {
    std::mt19937_64 rng(21);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int trial = 0; trial < 60; ++trial) {
        const std::size_t n = 2 + static_cast<std::size_t>(trial) * 3;
        std::vector<S> score(n);
        for (auto& s : score) {
            s = static_cast<S>(lowest_score + (1.0 - lowest_score) * u(rng));
            if (trial % 2) s = static_cast<S>(std::round(static_cast<double>(s) * 4.0) / 4.0);
        }
        std::vector<std::int64_t> rank(n), i, j;
        std::iota(rank.begin(), rank.end(), std::int64_t{0});
        std::shuffle(rank.begin(), rank.end(), rng);
        std::vector<double> factor;
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = a + 1; b < n; ++b)
                if (u(rng) < 4.0 / static_cast<double>(n)) {
                    i.push_back(static_cast<std::int64_t>(a));
                    j.push_back(static_cast<std::int64_t>(b));
                    const double f = largest_factor * u(rng);
                    factor.push_back(trial % 3 == 0 ? std::round(f * 2.0) / 2.0 : f);
                }
        REQUIRE(sv_reselect<S>(score.data(), rank.data(), n, i.data(), j.data(), factor.data(),
                               i.size()) == plain_reselect<S>(score, rank, i, j, factor));
    }
}

}  // namespace

TEST_CASE("sv_reselect equals the plain selection loop, with ties and factors of 0 and 1",
          "[soft_nms]") {
    compare_reselect<float>(0.0, 1.0);
    compare_reselect<double>(0.0, 1.0);
}

TEST_CASE("sv_reselect equals the plain loop when a decay can raise a score", "[soft_nms]") {
    compare_reselect<float>(-1.0, 1.0);   // a negative score rises towards 0
    compare_reselect<double>(0.0, 1.75);  // a factor above 1
}

TEST_CASE("the pair searches list the same pairs with and without the grid", "[soft_nms]") {
    std::mt19937_64 rng(4);
    std::uniform_int_distribution<int> at(0, 40), side(0, 9);
    const std::size_t n = 400;
    std::vector<float> boxes(4 * n);
    for (std::size_t k = 0; k < n; ++k) {  // an integer grid: many boxes only touch
        boxes[4 * k] = static_cast<float>(at(rng));
        boxes[4 * k + 1] = static_cast<float>(at(rng));
        boxes[4 * k + 2] = boxes[4 * k] + static_cast<float>(side(rng));
        boxes[4 * k + 3] = boxes[4 * k + 1] + static_cast<float>(side(rng));
    }
    const auto sv = sv_overlap_pairs<float>(boxes.data(), nullptr, n, Metric::IoS);
    const auto sv_all =
        sv_overlap_pairs<float>(boxes.data(), nullptr, n, Metric::IoS, PairSearch::BruteForce);
    CHECK(sv.i == sv_all.i);
    CHECK(sv.j == sv_all.j);
    CHECK(sv.value == sv_all.value);
    const auto eb = eb_overlap_pairs<float>(boxes.data(), nullptr, n);
    const auto eb_all = eb_overlap_pairs<float>(boxes.data(), nullptr, n, PairSearch::BruteForce);
    CHECK(eb.i == eb_all.i);
    CHECK(eb.j == eb_all.j);
    CHECK(eb.value == eb_all.value);
}

namespace {
template <typename T>
void check_pairs_against_the_metric(std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    for (int trial = 0; trial < 60; ++trial) {
        const std::size_t n = static_cast<std::size_t>(pick(0, 200));
        const float unit = trial % 2 ? 1.0f : 0.37f;  // whole numbers give touching and equal boxes
        std::vector<T> b(4 * n);
        for (std::size_t k = 0; k < n; ++k) {
            const T x = static_cast<T>(static_cast<float>(pick(-20, 90)) * unit),
                    y = static_cast<T>(static_cast<float>(pick(-20, 90)) * unit);
            const bool odd = pick(0, 11) == 0;  // inverted or without area
            b[4 * k] = x;
            b[4 * k + 1] = y;
            b[4 * k + 2] = x + static_cast<T>(static_cast<float>(pick(odd ? -9 : 1, 30)) * unit);
            b[4 * k + 3] = y + static_cast<T>(static_cast<float>(pick(odd ? -9 : 1, 30)) * unit);
        }
        std::vector<std::int64_t> cls(n);
        for (auto& c : cls) c = pick(0, 2);
        const HbbGeometry<T> g(b.data(), n);
        for (const Metric metric : {Metric::IoU, Metric::IoS})
            for (const PairSearch search :
                 {PairSearch::Auto, PairSearch::Grid, PairSearch::BruteForce}) {
                const auto got = sv_overlap_pairs<T>(b.data(), cls.data(), n, metric, search);
                std::size_t at = 0;
                for (std::int64_t c = 0; c < 3; ++c)
                    for (std::size_t p = 0; p < n; ++p)
                        for (std::size_t q = p + 1; q < n; ++q) {
                            if (cls[p] != c || cls[q] != c) continue;
                            const float v = g.metric_sv(p, q, metric);
                            if (!(v > 0.0f)) continue;
                            REQUIRE(at < got.i.size());
                            REQUIRE((got.i[at] == static_cast<std::int64_t>(p) &&
                                     got.j[at] == static_cast<std::int64_t>(q)));
                            REQUIRE(got.value[at] == v);
                            ++at;
                        }
                REQUIRE(at == got.i.size());
            }
    }
}
}  // namespace

TEST_CASE("sv_overlap_pairs lists every pair with the value of the box geometry", "[soft_nms]") {
    check_pairs_against_the_metric<float>(1);
    check_pairs_against_the_metric<double>(2);
}
