#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "fastpipo/algorithms/oks_nms.hpp"

using namespace fastpipo;
using Catch::Approx;

namespace {

OksParams params(const std::vector<double>& vars, std::size_t d = 2, bool vis = false,
                 double vt = 0.0, bool area_f32 = false) {
    return OksParams{vars.data(), vars.size(), d, vis, vt, area_f32};
}

// The reference's sums in NumPy's pairwise order, written independently of the library.
double pairwise_ref(const double* a, std::size_t n) {
    if (n < 8) {
        double r = 0.0;
        for (std::size_t i = 0; i < n; ++i) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        std::size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_ref(a, n2) + pairwise_ref(a + n2, n - n2);
}

}  // namespace

TEST_CASE("oks of one joint at the same point is 1", "[oks]") {
    const std::vector<double> vars{1.0};
    const float g[2] = {3.0f, 4.0f};
    CHECK(oks<float>(g, g, 5.0, 5.0, params(vars)) == 1.0);
}

TEST_CASE("oks hand value, K = 1", "[oks]") {
    const std::vector<double> vars{1.0};  // sigma 0.5
    const double g[2] = {0.0, 0.0}, x[2] = {1.0, 0.0};
    // e = 1 / 1 / (1 + eps) / 2, oks = exp(-e), stored as float32
    const double want = static_cast<double>(static_cast<float>(std::exp(-0.5)));
    CHECK(oks<double>(g, x, 1.0, 1.0, params(vars)) == Approx(want).margin(1e-7));
    CHECK(oks<double>(g, x, 1.0, 1.0, params(vars)) ==
          static_cast<double>(static_cast<float>(oks<double>(g, x, 1.0, 1.0, params(vars)))));
}

TEST_CASE("oks eps term keeps zero areas finite", "[oks]") {
    const std::vector<double> vars{0.01};
    const double g[2] = {0.0, 0.0}, same[2] = {0.0, 0.0}, far[2] = {1.0, 1.0};
    CHECK(oks<double>(g, same, 0.0, 0.0, params(vars)) == 1.0);  // 0 / eps = 0, exp(0) = 1
    CHECK(oks<double>(g, far, 0.0, 0.0, params(vars)) == 0.0);   // exp(-huge) = 0
}

TEST_CASE("oks is stored as float32", "[oks]") {
    const std::vector<double> vars{1.0};
    const double g[2] = {0.0, 0.0}, x[2] = {0.3, 0.1};
    const double v = oks<double>(g, x, 1.0, 1.0, params(vars));
    CHECK(v == static_cast<double>(static_cast<float>(v)));
}

TEST_CASE("oks float32 coordinates square and add in float32", "[oks]") {
    const std::vector<double> vars{0.04};
    const float g[2] = {0.1f, 0.2f}, x[2] = {0.7f, 0.9f};
    const float dx = x[0] - g[0], dy = x[1] - g[1];
    const float s = dx * dx + dy * dy;
    const double e =
        static_cast<double>(s) / 0.04 / (2.0 + std::numeric_limits<double>::epsilon()) / 2;
    CHECK(oks<float>(g, x, 2.0, 2.0, params(vars)) ==
          static_cast<double>(static_cast<float>(std::exp(-e))));
}

TEST_CASE("oks float32 areas round the area sum to float", "[oks]") {
    const std::vector<double> vars{1.0};
    const double g[2] = {0.0, 0.0}, x[2] = {1.0, 1.0};
    const double ag = 0.1f, ax = 0.2f;  // exact floats
    const double sum32 =
        static_cast<double>(static_cast<float>(static_cast<float>(ag) + static_cast<float>(ax)));
    const double e = 2.0 / 1.0 / (sum32 / 2 + std::numeric_limits<double>::epsilon()) / 2;
    CHECK(oks<double>(g, x, ag, ax, params(vars, 2, false, 0.0, true)) ==
          static_cast<double>(static_cast<float>(std::exp(-e))));
}

TEST_CASE("oks visibility filter counts pairs above the threshold in both instances", "[oks]") {
    const std::vector<double> vars{1.0, 1.0, 1.0};
    // d = 3: x, y, visibility
    const double g[9] = {0, 0, 0.9, 0, 0, 0.1, 5, 5, 0.9};
    const double x[9] = {0, 0, 0.9, 9, 9, 0.9, 5, 5, 0.2};
    // only joint 0 counts (joint 1: g below, joint 2: x below)
    CHECK(oks<double>(g, x, 1.0, 1.0, params(vars, 3, true, 0.5)) == 1.0);
    // the threshold is a strict `>`: a visibility equal to it does not count
    CHECK(oks<double>(g, x, 1.0, 1.0, params(vars, 3, true, 0.9)) == 0.0);
    // no counted pair gives 0, never a division by zero
    CHECK(oks<double>(g, x, 1.0, 1.0, params(vars, 3, true, 5.0)) == 0.0);
}

TEST_CASE("oks visibility threshold compares in the keypoint dtype", "[oks]") {
    const std::vector<double> vars{1.0};
    const float g[3] = {0.0f, 0.0f, 0.3f}, x[3] = {0.0f, 0.0f, 0.3f};
    // float32(0.3) is not > 0.3 as a float32 comparison (equal), although > as doubles
    CHECK(oks<float>(g, x, 1.0, 1.0, params(vars, 3, true, 0.3)) == 0.0);
}

TEST_CASE("oks sum follows the pairwise order", "[oks]") {
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u(0.0, 30.0);
    for (std::size_t k : {7u, 8u, 9u, 17u, 133u, 200u}) {
        std::vector<double> vars(k, 0.0625);
        for (int rep = 0; rep < 200; ++rep) {
            std::vector<double> g(2 * k), x(2 * k);
            for (auto& v : g) v = u(rng);
            for (auto& v : x) v = u(rng);
            std::vector<double> terms(k);
            for (std::size_t j = 0; j < k; ++j) {
                const double dx = x[2 * j] - g[2 * j], dy = x[2 * j + 1] - g[2 * j + 1];
                const double s = dx * dx + dy * dy;
                terms[j] =
                    std::exp(-(s / vars[j] / (500.0 + std::numeric_limits<double>::epsilon()) / 2));
            }
            const double want = static_cast<double>(
                static_cast<float>(pairwise_ref(terms.data(), k) / static_cast<double>(k)));
            CHECK(oks<double>(g.data(), x.data(), 500.0, 500.0, params(vars)) == want);
        }
    }
}

namespace {

std::vector<std::int64_t> identity(std::size_t n) {
    std::vector<std::int64_t> v(n);
    std::iota(v.begin(), v.end(), 0);
    return v;
}

}  // namespace

TEST_CASE("oks_nms keeps rows with oks <= threshold in the queue", "[oks_nms]") {
    const std::vector<double> vars{1.0};
    // instances: 0 at x=0, 1 at x=0 (oks 1 with 0), 2 far
    const double k[3 * 2] = {0, 0, 0, 0, 100, 0};
    const double areas[3] = {1, 1, 1};
    std::vector<std::int64_t> by;
    const auto keep = oks_nms<double>(k, identity(3).data(), areas, 3, 0.5, params(vars), &by);
    REQUIRE(keep == std::vector<std::int64_t>{0, 2});
    CHECK(by == std::vector<std::int64_t>{-1, 0, -1});
}

TEST_CASE("oks_nms threshold compares in float32 like the reference", "[oks_nms]") {
    const std::vector<double> vars{1.0};
    // oks stored as float32 equals float32(thr) exactly; float32(0.8) > 0.8 as doubles, so a double
    // comparison would suppress the row and the reference keeps it
    const double thr = 0.8;
    REQUIRE(static_cast<double>(static_cast<float>(thr)) > thr);
    // find a distance whose oks rounds to float32(0.8)
    double lo = 0.0, hi = 5.0;
    const double g[2] = {0, 0};
    auto o = [&](double d) {
        const double x[2] = {d, 0};
        return oks<double>(g, x, 1.0, 1.0, params(vars));
    };
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (o(mid) > static_cast<double>(static_cast<float>(thr)) ? lo : hi) = mid;
    }
    const double d = hi;
    REQUIRE(o(d) == static_cast<double>(static_cast<float>(thr)));
    const double k[4] = {0, 0, d, 0};
    const double areas[2] = {1, 1};
    const auto keep = oks_nms<double>(k, identity(2).data(), areas, 2, thr, params(vars), nullptr);
    CHECK(keep.size() == 2);
}

TEST_CASE("oks_nms processes rows in the given order", "[oks_nms]") {
    const std::vector<double> vars{1.0};
    const double k[3 * 2] = {0, 0, 0, 0, 0, 0};
    const double areas[3] = {1, 1, 1};
    const std::int64_t order[3] = {2, 0, 1};
    std::vector<std::int64_t> by;
    const auto keep = oks_nms<double>(k, order, areas, 3, 0.5, params(vars), &by);
    REQUIRE(keep == std::vector<std::int64_t>{2});
    CHECK(by == std::vector<std::int64_t>{2, 2, -1});
}

TEST_CASE("oks_nms empty and single input", "[oks_nms]") {
    const std::vector<double> vars{1.0};
    std::vector<std::int64_t> by;
    CHECK(oks_nms<double>(nullptr, nullptr, nullptr, 0, 0.5, params(vars), &by).empty());
    CHECK(by.empty());
    const double k[2] = {1, 1}, a[1] = {1};
    const std::int64_t o[1] = {0};
    CHECK(oks_nms<double>(k, o, a, 1, 0.5, params(vars), &by) == std::vector<std::int64_t>{0});
}

TEST_CASE("soft_oks_nms rescores the queue with the float32 Gaussian", "[soft_oks_nms]") {
    const std::vector<double> vars{1.0};
    const double k[2 * 2] = {0, 0, 0.5, 0};
    const double areas[2] = {1, 1};
    const double scores[2] = {0.9, 0.8};
    const std::vector<std::int64_t> order = identity(2);
    const float ov = static_cast<float>(oks<double>(k, k + 2, 1.0, 1.0, params(vars)));
    const float w = std::exp(-(ov * ov) / 0.9f);
    std::vector<double> kept;
    const auto keep = soft_oks_nms<double>(k, order.data(), scores, false, areas, 2, 0.9, -1,
                                           params(vars), &kept);
    REQUIRE(keep == std::vector<std::int64_t>{0, 1});
    CHECK(kept[0] == 0.9);
    CHECK(kept[1] == 0.8 * static_cast<double>(w));
}

TEST_CASE("soft_oks_nms re-sorts after rescoring", "[soft_oks_nms]") {
    const std::vector<double> vars{1.0};
    // 0 and 1 coincide, 2 is far away: 1 drops below 2 after 0 is kept
    const double k[3 * 2] = {0, 0, 0, 0, 100, 0};
    const double areas[3] = {1, 1, 1};
    const double scores[3] = {0.9, 0.85, 0.5};
    std::vector<double> kept;
    const auto keep = soft_oks_nms<double>(k, identity(3).data(), scores, false, areas, 3, 0.9, -1,
                                           params(vars), &kept);
    CHECK(keep == std::vector<std::int64_t>{0, 2, 1});
    CHECK(kept[1] == 0.5);  // far instance: oks 0, weight exactly 1
}

TEST_CASE("soft_oks_nms stops at max_det", "[soft_oks_nms]") {
    const std::vector<double> vars{1.0};
    const double k[3 * 2] = {0, 0, 50, 0, 100, 0};
    const double areas[3] = {1, 1, 1};
    const double scores[3] = {0.9, 0.8, 0.7};
    CHECK(soft_oks_nms<double>(k, identity(3).data(), scores, false, areas, 3, 0.9, 2, params(vars),
                               nullptr)
              .size() == 2);
    CHECK(soft_oks_nms<double>(k, identity(3).data(), scores, false, areas, 3, 0.9, 0, params(vars),
                               nullptr)
              .empty());
}

TEST_CASE("soft_oks_nms rounds the product to float32 for float32 scores", "[soft_oks_nms]") {
    const std::vector<double> vars{1.0};
    const double k[2 * 2] = {0, 0, 0.5, 0};
    const double areas[2] = {1, 1};
    const float s1 = 0.7f;
    const double scores[2] = {0.9f, static_cast<double>(s1)};
    const float ov = static_cast<float>(oks<double>(k, k + 2, 1.0, 1.0, params(vars)));
    const float w = std::exp(-(ov * ov) / 0.9f);
    std::vector<double> kept;
    soft_oks_nms<double>(k, identity(2).data(), scores, true, areas, 2, 0.9, -1, params(vars),
                         &kept);
    CHECK(kept[1] == static_cast<double>(s1 * w));
}

TEST_CASE("soft_oks_nms ties re-sort by descending queue position", "[soft_oks_nms]") {
    const std::vector<double> vars{1.0};
    const double k[4 * 2] = {0, 0, 100, 0, 200, 0, 300, 0};
    const double areas[4] = {1, 1, 1, 1};
    const double scores[4] = {0.9, 0.5, 0.5,
                              0.5};  // far apart: weights are exactly 1, scores stay tied
    const auto keep = soft_oks_nms<double>(k, identity(4).data(), scores, false, areas, 4, 0.9, -1,
                                           params(vars), nullptr);
    // every step reverses the tied tail again: [1 2 3] -> [3 2 1], then [2 1] -> [1 2]
    CHECK(keep == std::vector<std::int64_t>{0, 3, 1, 2});
}

TEST_CASE("soft_oks_nms empty input", "[soft_oks_nms]") {
    const std::vector<double> vars{1.0};
    CHECK(soft_oks_nms<double>(nullptr, nullptr, nullptr, false, nullptr, 0, 0.9, 20, params(vars),
                               nullptr)
              .empty());
}

TEST_CASE("soft_oks_nms returns the queue left by max_det with its current scores",
          "[soft_oks_nms]") {
    const std::vector<double> vars{1.0};
    const double k[3 * 2] = {0, 0, 0, 0, 100, 0};
    const double areas[3] = {1, 1, 1};
    const double scores[3] = {0.9, 0.85, 0.5};
    std::vector<double> kept, rest_scores;
    std::vector<std::int64_t> rest;
    const auto keep = soft_oks_nms<double>(k, identity(3).data(), scores, false, areas, 3, 0.9, 1,
                                           params(vars), &kept, &rest, &rest_scores);
    REQUIRE(keep == std::vector<std::int64_t>{0});
    // 1 coincides with 0 and falls below 2 (far, weight exactly 1)
    CHECK(rest == std::vector<std::int64_t>{2, 1});
    CHECK(rest_scores[0] == 0.5);
    CHECK(rest_scores[1] < 0.85);
}

TEST_CASE("soft_oks_nms sorts NaN rescored scores first, like NumPy's argsort()[::-1]",
          "[soft_oks_nms]") {
    // area sum -2 * spacing(1) makes the denominator 0 and the OKS of identical poses 0 / 0 = NaN
    const std::vector<double> vars{1.0};
    const std::size_t n = 40;
    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> k(n * 2, 0.0), areas(n, -eps), scores(n);
    for (std::size_t i = 0; i < n; ++i) scores[i] = 1.0 - 0.01 * static_cast<double>(i);
    std::vector<double> kept;
    const auto keep = soft_oks_nms<double>(k.data(), identity(n).data(), scores.data(), false,
                                           areas.data(), n, 0.9, -1, params(vars), &kept);
    REQUIRE(keep.size() == n);
    // every rescored score is NaN and ties are ordered by descending queue position, so the tail
    // flips each step
    CHECK(std::vector<std::int64_t>(keep.begin(), keep.begin() + 6) ==
          std::vector<std::int64_t>{0, 39, 1, 38, 2, 37});
    std::vector<std::int64_t> sorted = keep;
    std::sort(sorted.begin(), sorted.end());
    CHECK(sorted == identity(n));
    CHECK(std::isnan(kept[1]));
}

TEST_CASE("oks accepts K above the stack buffer", "[oks]") {
    const std::size_t k = 300;
    std::vector<double> vars(k, 0.0625), g(2 * k), x(2 * k);
    for (std::size_t j = 0; j < 2 * k; ++j) {
        g[j] = static_cast<double>(j % 17);
        x[j] = static_cast<double>((j * 7) % 19);
    }
    std::vector<double> terms(k);
    for (std::size_t j = 0; j < k; ++j) {
        const double dx = x[2 * j] - g[2 * j], dy = x[2 * j + 1] - g[2 * j + 1];
        terms[j] = std::exp(-((dx * dx + dy * dy) / vars[j] /
                              (100.0 + std::numeric_limits<double>::epsilon()) / 2));
    }
    const double want = static_cast<double>(
        static_cast<float>(pairwise_ref(terms.data(), k) / static_cast<double>(k)));
    CHECK(oks<double>(g.data(), x.data(), 100.0, 100.0, params(vars)) == want);
}

namespace {

template <typename T>
void require_same_as_every_pair(const std::vector<T>& k, const std::vector<double>& areas,
                                double threshold, const OksParams& p) {
    const std::size_t n = areas.size();
    const auto order = identity(n);
    std::vector<std::int64_t> by, by_all;
    const auto all = oks_nms<T>(k.data(), order.data(), areas.data(), n, threshold, p, &by_all,
                                PairSearch::BruteForce);
    CHECK(oks_nms<T>(k.data(), order.data(), areas.data(), n, threshold, p, &by) == all);
    CHECK(by == by_all);
}

// `n` poses of `k` joints (x, y, visibility) in groups of near copies.
template <typename T>
std::vector<T> poses(std::size_t n, std::size_t k, double extent, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<T> out(n * k * 3);
    std::vector<double> base(k * 2);
    for (std::size_t i = 0; i < n; ++i) {
        if (i % 3 == 0) {
            const double cx = u(rng) * extent, cy = u(rng) * extent;
            for (std::size_t j = 0; j < k; ++j) {
                base[2 * j] = cx + 40.0 * u(rng);
                base[2 * j + 1] = cy + 80.0 * u(rng);
            }
        }
        for (std::size_t j = 0; j < k; ++j) {
            out[(i * k + j) * 3] = static_cast<T>(base[2 * j] + 3.0 * u(rng));
            out[(i * k + j) * 3 + 1] = static_cast<T>(base[2 * j + 1] + 3.0 * u(rng));
            out[(i * k + j) * 3 + 2] = static_cast<T>(u(rng));
        }
    }
    return out;
}

}  // namespace

TEST_CASE("oks_nms that skips distant poses equals the loop over every pair", "[oks_nms]") {
    std::mt19937_64 rng(8);
    std::vector<double> vars(17);
    for (std::size_t j = 0; j < vars.size(); ++j)
        vars[j] = std::pow(0.05 + 0.01 * static_cast<double>(j % 7), 2);
    std::uniform_real_distribution<double> area(0.0, 6000.0);
    for (double extent : {60.0, 300.0, 3000.0})
        for (double threshold : {0.0, 1e-30, 0.05, 0.5, 0.9, 1.0})
            for (bool visible : {false, true}) {
                std::vector<double> areas(240);
                for (auto& a : areas) a = static_cast<double>(static_cast<float>(area(rng)));
                areas[7] = 0.0;
                require_same_as_every_pair<float>(poses<float>(240, 17, extent, rng), areas,
                                                  threshold, params(vars, 3, visible, 0.4, true));
                require_same_as_every_pair<double>(poses<double>(240, 17, extent, rng), areas,
                                                   threshold, params(vars, 3, visible, 0.4));
            }
}

TEST_CASE("oks_nms skips no pose whose similarity is not an ordinary number", "[oks_nms]") {
    std::mt19937_64 rng(9);
    const double nan = std::nan(""), inf = std::numeric_limits<double>::infinity();
    const std::vector<double> vars(5, 0.01);
    const auto base = poses<double>(90, 5, 2000.0, rng);
    const std::vector<double> areas(90, 900.0);
    for (double bad : {nan, inf, -inf, 1e200}) {
        auto k = base;
        k[30 * 15 + 3] = bad;  // one x of pose 30
        require_same_as_every_pair<double>(k, areas, 0.5, params(vars, 3));
    }
    for (double bad : {nan, inf, -900.0, -5000.0, 1e300}) {
        auto a = areas;
        a[4] = a[40] = bad;
        require_same_as_every_pair<double>(base, a, 0.5, params(vars, 3));
        require_same_as_every_pair<double>(base, a, 0.5, params(vars, 3, false, 0.0, true));
    }
    for (double bad : {nan, inf, 0.0, -0.01, 1e-300}) {
        std::vector<double> v = vars;
        v[2] = bad;
        require_same_as_every_pair<double>(base, areas, 0.5, params(v, 3));
    }
    // float32 squares of tiny distances round to 0, and the similarity is then 1
    std::vector<float> tiny(6 * 2);
    for (std::size_t i = 0; i < 6; ++i) tiny[2 * i] = static_cast<float>(i) * 1e-30f;
    require_same_as_every_pair<float>(tiny, std::vector<double>(6, 0.0), 0.5,
                                      params(std::vector<double>{1e-60}));
    for (double threshold : {-0.5, 1.5})
        require_same_as_every_pair<double>(base, areas, threshold, params(vars, 3));
}
