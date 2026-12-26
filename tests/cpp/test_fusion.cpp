#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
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
    REQUIRE(hit ==
            std::vector<std::size_t>{0, 1});  // each exactly once, though cluster 1 spans cells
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

TEST_CASE("sv_wbf: equal scores keep input order, all-zero scores fuse as a plain mean",
          "[fusion]") {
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
            boxes[4 * i] = cx, boxes[4 * i + 1] = cy, boxes[4 * i + 2] = cx + w,
                      boxes[4 * i + 3] = cy + h;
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

namespace {

// Hand model of get_weighted_box (WBF): float32 accumulation, float64 products.
void wbf_hand(const std::vector<std::array<double, 4>>& members, const std::vector<double>& scores,
              bool f32_division, float out[4], double& conf) {
    float c[4] = {0, 0, 0, 0};
    conf = 0.0;
    for (std::size_t m = 0; m < members.size(); ++m) {
        for (int k = 0; k < 4; ++k)
            c[k] = static_cast<float>(static_cast<double>(c[k]) + scores[m] * members[m][k]);
        conf += scores[m];
    }
    for (int k = 0; k < 4; ++k)
        out[k] = f32_division ? c[k] / static_cast<float>(conf)
                              : static_cast<float>(static_cast<double>(c[k]) / conf);
}

}  // namespace

TEST_CASE("eb_fuse WBF rounds a joined cluster through float32, a singleton stays float64",
          "[fusion]") {
    const std::vector<double> boxes = {0.1,  0.1, 0.5, 0.5, 0.12, 0.1,
                                       0.52, 0.5, 0.7, 0.7, 0.9,  0.9};
    const std::vector<double> scores = {0.9, 0.8, 0.3};
    const std::vector<double> weights = {1.0, 1.0, 1.0};
    const std::vector<std::int64_t> cls = {0, 0, 0};
    const std::vector<std::int64_t> order = {0, 1, 2};
    for (bool f32_division : {false, true}) {
        const auto r = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(),
                               order.data(), 3, 0.5, EbMode::Wbf, false, f32_division);
        REQUIRE(r.indptr == std::vector<std::int64_t>{0, 2, 3});
        float hand[4];
        double conf;
        wbf_hand({{0.1, 0.1, 0.5, 0.5}, {0.12, 0.1, 0.52, 0.5}}, {0.9, 0.8}, f32_division, hand,
                 conf);
        for (int k = 0; k < 4; ++k) REQUIRE(r.boxes[k] == static_cast<double>(hand[k]));
        REQUIRE(r.scores[0] == static_cast<double>(static_cast<float>(conf / 2.0)));
        REQUIRE(r.weights[0] == 2.0);
        // singleton: untouched float64 values
        REQUIRE(r.boxes[4] == 0.7);
        REQUIRE(r.scores[1] == 0.3);
    }
}

TEST_CASE("eb_fuse WBF conf_max takes the largest member score", "[fusion]") {
    const std::vector<double> boxes = {0.1, 0.1, 0.5, 0.5, 0.12, 0.1, 0.52, 0.5};
    const std::vector<double> scores = {0.8, 0.9};
    const std::vector<double> weights = {1.0, 1.0};
    const std::vector<std::int64_t> cls = {0, 0};
    const std::vector<std::int64_t> order = {1, 0};
    const auto r = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), order.data(), 2,
                           0.5, EbMode::Wbf, true, false);
    REQUIRE(r.scores[0] == static_cast<double>(static_cast<float>(0.9)));
    REQUIRE(r.indices == std::vector<std::int64_t>{1, 0});
}

TEST_CASE("eb_fuse NMW weights members by score times IoU with the first box", "[fusion]") {
    const std::vector<double> boxes = {0.1, 0.1, 0.5, 0.5, 0.2, 0.1, 0.6, 0.5, 0.7, 0.7, 0.9, 0.9};
    const std::vector<double> scores = {0.9, 0.8, 0.3};
    const std::vector<double> weights = {1.0, 1.0, 1.0};
    const std::vector<std::int64_t> cls = {0, 0, 0};
    const std::vector<std::int64_t> order = {0, 1, 2};
    const auto r = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), order.data(), 3,
                           0.5, EbMode::Nmw, false, false);
    REQUIRE(r.indptr == std::vector<std::int64_t>{0, 2, 3});
    const double inter = (0.5 - 0.2) * (0.5 - 0.1);
    const double iou = inter / (((0.5 - 0.1) * (0.5 - 0.1) + (0.6 - 0.2) * (0.5 - 0.1)) - inter);
    const double w0 = 0.9 * 1.0, w1 = 0.8 * iou;
    float c = 0;
    float expected[4];
    const double a[4] = {0.1, 0.1, 0.5, 0.5}, b[4] = {0.2, 0.1, 0.6, 0.5};
    for (int k = 0; k < 4; ++k) {
        c = 0;
        c = static_cast<float>(static_cast<double>(c) + w0 * a[k]);
        c = static_cast<float>(static_cast<double>(c) + w1 * b[k]);
        expected[k] = static_cast<float>(static_cast<double>(c) / (w0 + w1));
        REQUIRE(r.boxes[static_cast<std::size_t>(k)] == static_cast<double>(expected[k]));
    }
    REQUIRE(r.scores[0] == static_cast<double>(static_cast<float>(0.9)));
    // the singleton also goes through the float32 row: c = f32(0.3 * 0.7), then divided by 0.3
    const float s = static_cast<float>(0.3 * 0.7);
    REQUIRE(r.boxes[4] == static_cast<double>(static_cast<float>(static_cast<double>(s) / 0.3)));
}

TEST_CASE("eb_fuse: a cluster whose scores are all zero gets NaN coordinates, like the reference",
          "[fusion]") {
    const std::vector<double> boxes = {0.1,  0.1, 0.5,  0.5, 0.12, 0.1,
                                       0.52, 0.5, 0.11, 0.1, 0.51, 0.5};
    const std::vector<double> scores = {0.0, 0.0, 0.0};
    const std::vector<double> weights = {1.0, 1.0, 1.0};
    const std::vector<std::int64_t> cls = {0, 0, 0};
    const std::vector<std::int64_t> order = {0, 1, 2};
    const auto r = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), order.data(), 3,
                           0.5, EbMode::Wbf, false, false);
    // the first join gives a NaN fused box, and a NaN IoU makes the next box join it at once
    REQUIRE(r.indptr == std::vector<std::int64_t>{0, 3});
    REQUIRE(std::isnan(r.boxes[0]));
}

TEST_CASE("eb_fuse with the envelope index equals brute force", "[fusion]") {
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int trial = 0; trial < 10; ++trial) {
        const std::size_t n = 200 + 120 * trial;
        std::vector<double> boxes(4 * n), scores(n), weights(n, 1.0);
        std::vector<std::int64_t> cls(n), order(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double cx = std::floor(u(rng) * 8) / 8 + u(rng) * 0.04;
            const double cy = std::floor(u(rng) * 8) / 8 + u(rng) * 0.04;
            const double w = 0.02 + u(rng) * 0.08, h = 0.02 + u(rng) * 0.08;
            boxes[4 * i] = cx, boxes[4 * i + 1] = cy, boxes[4 * i + 2] = cx + w,
                      boxes[4 * i + 3] = cy + h;
            scores[i] = (static_cast<double>(i) + 1.0) / (static_cast<double>(n) + 1.0);
            cls[i] = static_cast<std::int64_t>(i % 3);
        }
        // buckets contiguous by class, each by descending score
        std::vector<std::int64_t> idx(n);
        for (std::size_t i = 0; i < n; ++i) idx[i] = static_cast<std::int64_t>(i);
        std::stable_sort(idx.begin(), idx.end(), [&](std::int64_t a, std::int64_t b) {
            if (cls[a] != cls[b]) return cls[a] < cls[b];
            return scores[a] > scores[b];
        });
        order = idx;
        for (EbMode mode : {EbMode::Wbf, EbMode::Nmw})
            for (double thr : {0.0, 0.3, 0.6}) {
                const auto a = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(),
                                       order.data(), n, thr, mode, false, false, PairSearch::Grid);
                const auto b =
                    eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), order.data(),
                            n, thr, mode, false, false, PairSearch::BruteForce);
                REQUIRE(a.boxes == b.boxes);
                REQUIRE(a.scores == b.scores);
                REQUIRE(a.indices == b.indices);
                REQUIRE(a.indptr == b.indptr);
            }
    }
}

TEST_CASE("seed_neighbors on four boxes", "[fusion]") {
    const std::vector<double> boxes = {0, 0, 10, 10, 1, 0, 11, 10, 50, 50, 60, 60, 0, 0, 10, 10};
    const auto r = seed_neighbors(boxes.data(), nullptr, 4, 0.5);
    REQUIRE(r.indptr == std::vector<std::int64_t>{0, 3, 6, 7, 10});
    REQUIRE(r.indices == std::vector<std::int64_t>{0, 1, 3, 0, 1, 3, 2, 0, 1, 3});
}

TEST_CASE("seed_neighbors with the grid equals brute force; classes stay apart", "[fusion]") {
    std::mt19937_64 rng(9);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const std::size_t n = 500;
    std::vector<double> boxes(4 * n);
    std::vector<std::int64_t> cls(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = u(rng) * 0.9, y = u(rng) * 0.9, w = 0.02 + u(rng) * 0.1,
                     h = 0.02 + u(rng) * 0.1;
        boxes[4 * i] = x, boxes[4 * i + 1] = y, boxes[4 * i + 2] = x + w, boxes[4 * i + 3] = y + h;
        cls[i] = static_cast<std::int64_t>(i / 250);
    }
    for (double thr : {0.0, 0.4}) {
        const auto a = seed_neighbors(boxes.data(), cls.data(), n, thr, PairSearch::Grid);
        const auto b = seed_neighbors(boxes.data(), cls.data(), n, thr, PairSearch::BruteForce);
        REQUIRE(a.indptr == b.indptr);
        REQUIRE(a.indices == b.indices);
        for (std::size_t row = 0; row < n; ++row)
            for (auto k = a.indptr[row]; k < a.indptr[row + 1]; ++k)
                REQUIRE(cls[static_cast<std::size_t>(a.indices[static_cast<std::size_t>(k)])] ==
                        cls[row]);
    }
}

TEST_CASE("fusion with the envelope index equals brute force when one box spans the whole extent",
          "[fusion]") {
    std::mt19937_64 rng(21);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const std::size_t n = 1500;
    std::vector<double> boxes(4 * n), scores(n), weights(n, 1.0);
    std::vector<std::int64_t> cls(n, 0), order(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = u(rng) * 0.9, y = u(rng) * 0.9;
        boxes[4 * i] = x, boxes[4 * i + 1] = y, boxes[4 * i + 2] = x + 0.01 + u(rng) * 0.03,
                  boxes[4 * i + 3] = y + 0.01 + u(rng) * 0.03;
        scores[i] = (static_cast<double>(i) + 1.0) / (static_cast<double>(n) + 1.0);
    }
    // outliers: one box far wider than the rest, one far away
    boxes[0] = -5e7, boxes[1] = 0.0, boxes[2] = 5e7, boxes[3] = 1.0;
    boxes[4] = 3e6, boxes[5] = 3e6, boxes[6] = 3e6 + 0.02, boxes[7] = 3e6 + 0.02;
    for (std::size_t i = 0; i < n; ++i)
        order[i] = static_cast<std::int64_t>(n - 1 - i);  // descending score
    for (double thr : {0.0, 0.3, 0.6}) {
        const auto a =
            sv_wbf(boxes.data(), scores.data(), nullptr, n, Metric::IoU, thr, PairSearch::Grid);
        const auto b = sv_wbf(boxes.data(), scores.data(), nullptr, n, Metric::IoU, thr,
                              PairSearch::BruteForce);
        REQUIRE(a.boxes == b.boxes);
        REQUIRE(a.indices == b.indices);
        for (EbMode mode : {EbMode::Wbf, EbMode::Nmw}) {
            const auto c = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(),
                                   order.data(), n, thr, mode, false, false, PairSearch::Grid);
            const auto d =
                eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), order.data(), n,
                        thr, mode, false, false, PairSearch::BruteForce);
            REQUIRE(c.boxes == d.boxes);
            REQUIRE(c.indices == d.indices);
        }
    }
}

TEST_CASE("eb_fuse index equals brute force with zero-area and inverted boxes", "[fusion]") {
    const std::size_t n = 100;
    std::vector<double> boxes, scores, weights(n, 1.0);
    std::vector<std::int64_t> cls(n, 0), order(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double o = 0.1 + 0.004 * static_cast<double>(i);
        if (i % 2 == 0)
            boxes.insert(boxes.end(), {o, o, o, o});  // zero area
        else if (i % 4 == 1)
            boxes.insert(boxes.end(), {o + 0.2, o + 0.2, o, o});  // inverted
        else
            boxes.insert(boxes.end(), {o, o, o + 0.2, o + 0.2});
        scores.push_back(1.0 - 0.005 * static_cast<double>(i));
        order[i] = static_cast<std::int64_t>(i);
    }
    for (EbMode mode : {EbMode::Wbf, EbMode::Nmw}) {
        const auto ref = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(),
                                 order.data(), n, 0.5, mode, false, false, PairSearch::BruteForce);
        for (PairSearch s : {PairSearch::Grid, PairSearch::Auto}) {
            const auto r = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(),
                                   order.data(), n, 0.5, mode, false, false, s);
            REQUIRE(r.indptr == ref.indptr);
            REQUIRE(r.indices == ref.indices);
            REQUIRE(r.scores.size() == ref.scores.size());
            for (std::size_t k = 0; k < r.scores.size(); ++k)
                REQUIRE(((std::isnan(r.scores[k]) && std::isnan(ref.scores[k])) ||
                         r.scores[k] == ref.scores[k]));
        }
    }
}

namespace {

struct Scene {
    std::vector<double> boxes, corners, frames, scores;
    std::vector<std::int64_t> classes, sources;
    std::vector<double> factors;
    std::vector<std::uint8_t> can_seed;
};

// Clusters of turned boxes with ties in the scores, two classes and three sources.
Scene scene(std::size_t n, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Scene s;
    for (std::size_t i = 0; i < n; ++i) {
        const double cx = std::floor(u(rng) * 6) * 50 + 30 + u(rng) * 6;
        const double cy = std::floor(u(rng) * 6) * 50 + 30 + u(rng) * 6;
        const double w = 12 + u(rng) * 12, h = 10 + u(rng) * 10, a = u(rng) - 0.5;
        const double c = std::cos(a), si = std::sin(a);
        double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
        for (const auto& [sx, sy] : std::array<std::pair<double, double>, 4>{
                 {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}}}) {
            const double x = cx + sx * w * c - sy * h * si, y = cy + sx * w * si + sy * h * c;
            s.corners.push_back(x);
            s.corners.push_back(y);
            x0 = std::min(x0, x), x1 = std::max(x1, x);
            y0 = std::min(y0, y), y1 = std::max(y1, y);
        }
        s.frames.push_back(c);
        s.frames.push_back(si);
        for (double v : {x0, y0, x1, y1}) s.boxes.push_back(v);
        s.scores.push_back(std::round(u(rng) * 20) / 20);
        s.classes.push_back(static_cast<std::int64_t>(i % 2));
        s.sources.push_back(static_cast<std::int64_t>(u(rng) * 3));
        s.factors.push_back(s.sources.back() == 0 ? 1.0 : 0.6);
        s.can_seed.push_back(u(rng) < 0.7);
    }
    return s;
}

SvFusionOptions with_everything(const Scene& s, PairSearch search) {
    SvFusionOptions o;
    o.thr = 0.3;
    o.sources = s.sources.data();
    o.factors = s.factors.data();
    o.can_seed = s.can_seed.data();
    o.search = search;
    return o;
}

void require_equal(const SvFusion& a, const SvFusion& b) {
    REQUIRE(a.boxes == b.boxes);
    REQUIRE(a.indptr == b.indptr);
    REQUIRE(a.indices == b.indices);
    REQUIRE(a.weight_sums == b.weight_sums);
    REQUIRE(a.exponents == b.exponents);
}

}  // namespace

TEST_CASE("sv_wbf keeps one row per source in a cluster and honours can_seed", "[fusion]") {
    const std::vector<double> boxes = {0, 0, 10, 10, 0, 0, 10, 10, 0, 0, 10, 10, 50, 50, 60, 60};
    const std::vector<double> scores = {0.9, 0.8, 0.7, 0.6};
    const std::vector<std::int64_t> sources = {0, 0, 1, 1};
    const std::vector<std::uint8_t> can_seed = {1, 1, 1, 0};
    SvFusionOptions o;
    o.sources = sources.data();
    o.can_seed = can_seed.data();
    const auto r = sv_wbf(boxes.data(), scores.data(), nullptr, 4, o);
    REQUIRE(r.indptr == std::vector<std::int64_t>{0, 2, 3});  // row 3 seeds nothing
    REQUIRE(r.indices == std::vector<std::int64_t>{0, 2, 1});
}

TEST_CASE("supervision fusion with the envelope index equals brute force", "[fusion]") {
    for (unsigned seed = 0; seed < 8; ++seed) {
        const Scene s = scene(300, seed);
        const std::size_t n = s.scores.size();
        const auto grid = with_everything(s, PairSearch::Grid);
        const auto brute = with_everything(s, PairSearch::BruteForce);
        require_equal(sv_wbf(s.boxes.data(), s.scores.data(), s.classes.data(), n, grid),
                      sv_wbf(s.boxes.data(), s.scores.data(), s.classes.data(), n, brute));
        for (bool fma : {false, true}) {
            const auto r = sv_wbf_oriented(s.corners.data(), s.frames.data(), fma, s.scores.data(),
                                           s.classes.data(), n, grid);
            REQUIRE(r.sizes.size() < n / 2);  // rows did fuse
            require_equal(r, sv_wbf_oriented(s.corners.data(), s.frames.data(), fma,
                                             s.scores.data(), s.classes.data(), n, brute));
        }
    }
}

namespace {

// Three 1 x 4 masks at row 0: 1100, 0110, 0011.
const std::vector<std::uint8_t> kRuns = {1, 1, 1, 1, 1, 1};
const std::vector<std::int64_t> kRunStart = {0, 2, 4, 6};
const std::vector<std::int32_t> kRunOffset = {0, 0, 1, 0, 2, 0};
const std::vector<std::int32_t> kRunShape = {1, 2, 1, 2, 1, 2};
const std::vector<double> kRunBoxes = {0, 0, 2, 1, 1, 0, 3, 1, 2, 0, 4, 1};

SvMaskFusion fuse_runs(const std::vector<double>& scores, bool uniform = false) {
    const masks::CropSet c{
        kRuns.data(), kRunStart.data(), kRunOffset.data(), kRunShape.data(), 3, 1, 4};
    SvFusionOptions o;
    o.thr = 0.2;
    o.uniform = uniform;
    return sv_wbf_masks(c, kRunBoxes.data(), scores.data(), nullptr, nullptr, o);
}

}  // namespace

TEST_CASE("sv_wbf_masks keeps the pixels with half of the votes", "[fusion]") {
    // 1100 (0.5) + 0110 (0.25): 0.5, 0.75, 0.25 of 0.75 -> 1100; 0011 overlaps none of it.
    auto r = fuse_runs({0.5, 0.25, 0.125});
    REQUIRE(r.complete);
    REQUIRE(r.rows.sizes == std::vector<std::int64_t>{2, 1});
    REQUIRE(r.fused.data == std::vector<std::uint8_t>{1, 1, 0});
    REQUIRE(r.fused.shapes == std::vector<std::int32_t>{1, 3, 0, 0});
    // equal votes tie, and a tie keeps the pixel: 1110, which 0011 then joins: 1, 2, 2, 1 of 3
    r = fuse_runs({0.5, 0.25, 0.125}, true);
    REQUIRE(r.rows.sizes == std::vector<std::int64_t>{3});
    REQUIRE(r.fused.data == std::vector<std::uint8_t>{0, 1, 1, 0});
    REQUIRE(r.fused.offsets == std::vector<std::int32_t>{0, 0});
}

TEST_CASE("sv_wbf_masks counts votes exactly in 64 and 128 bits", "[fusion]") {
    // The second mask holds one unit in the last place more or less than half of the votes.
    const double half = 0.3, more = std::nextafter(half, 1.0);
    auto r = fuse_runs({half, half, 0.0});
    REQUIRE(r.fused.data == std::vector<std::uint8_t>{1, 1, 1});
    r = fuse_runs({more, half, 0.0});
    REQUIRE(r.fused.data == std::vector<std::uint8_t>{1, 1, 0});
    // 2^-60 needs more than 62 bits next to 0.3; it still breaks the tie.
    r = fuse_runs({half, half, std::ldexp(1.0, -60)}, false);
    REQUIRE(r.complete);
    REQUIRE(fuse_runs({half, half, 1e-200}).complete == false);
}

TEST_CASE("seed_fuse averages the members of a cluster and reports what NumPy would warn about",
          "[fusion]") {
    // label, score, weight, model, x1, y1, x2, y2
    std::vector<double> rows = {2, 0.75, 1, 0, 0.0, 0.0, 0.5, 0.5,
                                2, 0.25, 1, 1, 0.5, 0.0, 1.0, 0.5};
    const std::vector<std::int64_t> indptr = {0, 2}, indices = {0, 1};
    std::vector<float> out(8);
    REQUIRE(seed_fuse(rows.data(), 2, indptr.data(), indices.data(), 1, false, true, out.data()));
    CHECK(out == std::vector<float>{2.f, 0.5f, 2.f, -1.f, 0.125f, 0.f, 0.625f, 0.5f});
    REQUIRE(seed_fuse(rows.data(), 2, indptr.data(), indices.data(), 1, true, true, out.data()));
    CHECK(out[1] == 0.75f);
    rows[1] = rows[9] = 0.0;  // the scores add up to 0
    CHECK_FALSE(
        seed_fuse(rows.data(), 2, indptr.data(), indices.data(), 1, false, true, out.data()));
}
