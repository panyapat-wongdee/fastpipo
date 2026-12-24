#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "fastpipo/decode/scores.hpp"

using namespace fastpipo;

namespace {
// (nc, A) block, class-major: block[c * A + a]
const std::vector<float> kBlock = {
    0.1f, 0.9f, 0.3f, 0.6f,  // class 0
    0.8f, 0.9f, 0.2f, 0.7f,  // class 1
    0.2f, 0.1f, 0.3f, 0.6f,  // class 2
};
}  // namespace

TEST_CASE("scan_channel_major keeps the best class per anchor above the threshold", "[scores]") {
    const auto c = scan_channel_major(kBlock.data(), 3, 4, 0.5f, false);
    REQUIRE(c.anchor == std::vector<std::int64_t>{0, 1, 3});
    REQUIRE(c.cls == std::vector<std::int64_t>{
                         1, 0, 1});  // anchor 1 ties 0.9 / 0.9: first class; anchor 3: 0.7
    REQUIRE(c.score == std::vector<float>{0.8f, 0.9f, 0.7f});
}

TEST_CASE("scan_channel_major takes the first class on a tie and needs a strictly greater score",
          "[scores]") {
    const std::vector<float> b = {0.5f, 0.5f, 0.5f, 0.5f};  // 2 classes, 2 anchors, all equal 0.5
    REQUIRE(scan_channel_major(b.data(), 2, 2, 0.5f, false).anchor.empty());
    const auto c = scan_channel_major(b.data(), 2, 2, 0.4f, false);
    REQUIRE(c.cls == std::vector<std::int64_t>{0, 0});
}

TEST_CASE("scan_channel_major multi-label lists anchor-major then class ascending", "[scores]") {
    const auto c = scan_channel_major(kBlock.data(), 3, 4, 0.5f, true);
    REQUIRE(c.anchor == std::vector<std::int64_t>{0, 1, 1, 3, 3, 3});
    REQUIRE(c.cls == std::vector<std::int64_t>{1, 0, 1, 0, 1, 2});
    REQUIRE(c.score == std::vector<float>{0.8f, 0.9f, 0.9f, 0.6f, 0.7f, 0.6f});
}

TEST_CASE("scan_channel_major ignores rows after the class block and handles A = 0", "[scores]") {
    // the extra rows are not part of the block the caller passes: only num_classes rows are read
    const std::vector<float> b = {0.9f, 0.1f, 5.0f,
                                  5.0f};  // 1 class, 2 anchors, then 2 extra values
    const auto c = scan_channel_major(b.data(), 1, 2, 0.5f, false);
    REQUIRE(c.anchor == std::vector<std::int64_t>{0});
    const auto e = scan_channel_major(b.data(), 1, 0, 0.5f, true);
    REQUIRE(e.anchor.empty());
}

// ---- scan_topk ----

#include <cmath>

namespace {
float sigm(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}
}  // namespace

TEST_CASE("scan_topk identity returns the k largest in score-descending order", "[scores]") {
    const std::vector<float> v = {0.2f, 0.9f, 0.4f, 0.7f, 0.1f, 0.8f};  // 2 rows x 3 cols
    const auto t = scan_topk(v.data(), nullptr, 2, 3, Activation::Identity, false, 0.0f, 3);
    REQUIRE(t.flat == std::vector<std::int64_t>{1, 5, 3});
    REQUIRE(t.score == std::vector<float>{0.9f, 0.8f, 0.7f});
}

TEST_CASE("scan_topk orders equal scores by ascending flat index and keeps k above the count",
          "[scores]") {
    const std::vector<float> v = {0.5f, 0.9f, 0.5f, 0.5f, 0.9f, 0.1f};
    const auto t = scan_topk(v.data(), nullptr, 1, 6, Activation::Identity, false, 0.0f, 100);
    REQUIRE(t.flat == std::vector<std::int64_t>{1, 4, 0, 2, 3, 5});
    const auto cut = scan_topk(v.data(), nullptr, 1, 6, Activation::Identity, false, 0.0f, 3);
    REQUIRE(cut.flat == std::vector<std::int64_t>{1, 4, 0});
}

TEST_CASE("scan_topk applies the threshold before the cut with a strict comparison", "[scores]") {
    const std::vector<float> v = {0.5f, 0.9f, 0.5f, 0.6f};
    const auto t = scan_topk(v.data(), nullptr, 1, 4, Activation::Identity, true, 0.5f, 10);
    REQUIRE(t.flat == std::vector<std::int64_t>{1, 3});
    REQUIRE(scan_topk(v.data(), nullptr, 1, 4, Activation::Identity, true, 0.5f, 1).flat ==
            std::vector<std::int64_t>{1});
}

TEST_CASE("scan_topk sigmoid activates before the threshold", "[scores]") {
    const std::vector<float> x = {-3.0f, 0.0f, 2.0f, 5.0f, -8.0f, 1.0f};
    const auto t = scan_topk(x.data(), nullptr, 2, 3, Activation::Sigmoid, true, 0.5f, 10);
    REQUIRE(t.flat == std::vector<std::int64_t>{3, 2, 5});
    REQUIRE(t.score == std::vector<float>{sigm(5.0f), sigm(2.0f), sigm(1.0f)});
    // the threshold compares the activated score: sigmoid(0) is exactly 0.5, not above it
    REQUIRE(scan_topk(x.data(), nullptr, 2, 3, Activation::Sigmoid, true, 0.5f, 10).flat.size() ==
            3);
}

TEST_CASE("scan_topk sigmoid prefilter never drops an element above the threshold", "[scores]") {
    std::vector<float> x(4000);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = -6.0f + 12.0f * static_cast<float>(i) / 3999.0f;
    for (const float thr : {0.01f, 0.05f, 0.3f, 0.5f, 0.97f}) {
        const auto t = scan_topk(x.data(), nullptr, 1, 4000, Activation::Sigmoid, true, thr, 4000);
        std::size_t expect = 0;
        for (const float v : x) expect += sigm(v) > thr ? 1 : 0;
        REQUIRE(t.flat.size() == expect);
    }
}

TEST_CASE("scan_topk sqrt of the sigmoid product uses the per-row auxiliary logit", "[scores]") {
    const std::vector<float> x = {1.0f, -1.0f, 2.0f, 0.5f};  // 2 rows x 2 cols
    const std::vector<float> aux = {0.0f, 3.0f};
    const auto t =
        scan_topk(x.data(), aux.data(), 2, 2, Activation::SqrtSigmoidProduct, false, 0.0f, 4);
    const float s0 = std::sqrt(sigm(1.0f) * sigm(0.0f));
    const float s2 = std::sqrt(sigm(2.0f) * sigm(3.0f));
    REQUIRE(t.flat[0] == 2);
    REQUIRE(t.score[0] == s2);
    REQUIRE(t.score[1] == std::sqrt(sigm(0.5f) * sigm(3.0f)));
    REQUIRE(t.score[2] == s0);
}

TEST_CASE("scan_topk with k = 0 or no rows is empty", "[scores]") {
    const std::vector<float> v = {0.5f};
    REQUIRE(scan_topk(v.data(), nullptr, 1, 1, Activation::Identity, false, 0.0f, 0).flat.empty());
    REQUIRE(scan_topk(v.data(), nullptr, 0, 3, Activation::Identity, false, 0.0f, 5).flat.empty());
}

// ---- all_finite ----

#include <limits>

TEST_CASE("all_finite accepts finite values and rejects NaN and both infinities anywhere",
          "[scores]") {
    std::vector<float> v(10007, 1.5f);
    v[3] = -0.0f;
    v[4] = std::numeric_limits<float>::denorm_min();
    v[5] = std::numeric_limits<float>::max();
    REQUIRE(all_finite(v.data(), v.size()));
    REQUIRE(all_finite(static_cast<const float*>(nullptr), 0));
    for (const std::size_t pos :
         {std::size_t{0}, std::size_t{4095}, std::size_t{4096}, v.size() - 1}) {
        for (const float bad :
             {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity()}) {
            std::vector<float> w = v;
            w[pos] = bad;
            REQUIRE_FALSE(all_finite(w.data(), w.size()));
        }
    }
}

TEST_CASE("all_finite on doubles rejects NaN and both infinities anywhere", "[scores]") {
    std::vector<double> v(5003, 2.5);
    v[3] = -0.0;
    v[4] = std::numeric_limits<double>::denorm_min();
    v[5] = std::numeric_limits<double>::max();
    v[6] = static_cast<double>(std::numeric_limits<float>::max()) * 4.0;  // finite in double
    REQUIRE(all_finite(v.data(), v.size()));
    REQUIRE(all_finite(static_cast<const double*>(nullptr), 0));
    for (const std::size_t pos :
         {std::size_t{0}, std::size_t{4095}, std::size_t{4096}, v.size() - 1}) {
        for (const double bad :
             {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity()}) {
            std::vector<double> w = v;
            w[pos] = bad;
            REQUIRE_FALSE(all_finite(w.data(), w.size()));
        }
    }
}

TEST_CASE("columns_from lists the columns that are not below the floor", "[scores]") {
    std::mt19937 rng(2);
    const float inf = std::numeric_limits<float>::infinity();
    for (std::size_t n = 0; n < 150; ++n) {
        std::vector<float> row(n);
        for (auto& v : row)
            v = static_cast<float>(static_cast<int>(rng() % 9) - 4);  // ties with the floor
        if (n > 5) row[rng() % n] = std::numeric_limits<float>::quiet_NaN();
        for (const float floor : {0.0f, 3.0f, 9.0f, -inf}) {
            std::vector<std::int32_t> want, got(n), base(n);
            for (std::size_t c = 0; c < n; ++c)
                if (!(row[c] < floor)) want.push_back(static_cast<std::int32_t>(c));
            got.resize(detail::columns_from(row.data(), n, floor, got.data()));
            base.resize(detail::columns_from_baseline(row.data(), n, floor, base.data()));
            INFO("n " << n << " floor " << floor);
            REQUIRE(got == want);
            REQUIRE(base == want);
        }
    }
}

TEST_CASE("scan_topk equals a full stable sort of every score", "[scores]") {
    std::mt19937 rng(6);
    for (int trial = 0; trial < 300; ++trial) {
        // the last trials have enough candidates to cut the list several times
        const std::int64_t rows = 1 + rng() % 7, cols = trial < 280 ? 1 + rng() % 90 : 9000;
        std::vector<float> x(static_cast<std::size_t>(rows * cols)),
            aux(static_cast<std::size_t>(rows));
        for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 41) - 20) / 7.0f;  // ties
        for (auto& v : aux) v = static_cast<float>(static_cast<int>(rng() % 41) - 20) / 7.0f;
        for (const Activation act :
             {Activation::Identity, Activation::Sigmoid, Activation::SqrtSigmoidProduct}) {
            const bool cut = trial % 3 != 0;
            const float threshold = trial % 3 == 1 ? 0.5f : x[0];
            std::vector<std::pair<float, std::int64_t>> all;
            for (std::int64_t i = 0; i < rows * cols; ++i) {
                const auto sig = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
                float s = x[static_cast<std::size_t>(i)];
                if (act == Activation::Sigmoid) s = sig(s);
                if (act == Activation::SqrtSigmoidProduct)
                    s = std::sqrt(sig(s) * sig(aux[static_cast<std::size_t>(i / cols)]));
                if (!cut || s > threshold) all.emplace_back(s, i);
            }
            std::stable_sort(all.begin(), all.end(),
                             [](auto& a, auto& b) { return a.first > b.first; });
            for (const std::int64_t k : {std::int64_t{1}, std::int64_t{13}, rows * cols + 5}) {
                const TopK t = scan_topk(x.data(), aux.data(), rows, cols, act, cut, threshold, k);
                const std::size_t keep = std::min(all.size(), static_cast<std::size_t>(k));
                INFO("trial " << trial << " activation " << static_cast<int>(act) << " k " << k);
                REQUIRE(t.flat.size() == keep);
                for (std::size_t i = 0; i < keep; ++i) {
                    REQUIRE(t.flat[i] == all[i].second);
                    REQUIRE(t.score[i] == all[i].first);
                }
            }
        }
    }
}
