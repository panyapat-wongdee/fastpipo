#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../../src/core/checks.hpp"
#include "fastpipo/algorithms/fusion.hpp"
#include "fastpipo/algorithms/fusion_nd.hpp"
#include "fastpipo/algorithms/oks_nms.hpp"
#include "fastpipo/algorithms/rtmlib_nms.hpp"
#include "fastpipo/algorithms/soft_nms.hpp"
#include "fastpipo/geometry/hbb.hpp"
#include "fastpipo/masks/crops.hpp"
#include "fastpipo/masks/overlap.hpp"
#include "fastpipo/merge.hpp"

using namespace fastpipo;

namespace {
const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();
}  // namespace

TEST_CASE("check helpers accept valid and reject invalid input", "[checks]") {
    const std::vector<double> ok = {0.0, 1.5, -2.0};
    const std::vector<double> bad = {0.0, kNaN};
    const std::vector<double> inf = {kInf};
    REQUIRE_NOTHROW(detail::require_finite(ok.data(), ok.size(), "scores"));
    REQUIRE_THROWS_AS(detail::require_finite(bad.data(), bad.size(), "scores"),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(detail::require_finite(inf.data(), inf.size(), "scores"),
                      std::invalid_argument);
    REQUIRE_NOTHROW(detail::require_in_range(0.5, 0.0, 1.0, "threshold"));
    REQUIRE_THROWS_AS(detail::require_in_range(-0.5, 0.0, 1.0, "threshold"), std::invalid_argument);
    REQUIRE_THROWS_AS(detail::require_in_range(kNaN, 0.0, 1.0, "threshold"), std::invalid_argument);
    REQUIRE_NOTHROW(detail::require_not_nan(0.3, "threshold"));
    REQUIRE_THROWS_AS(detail::require_not_nan(kNaN, "threshold"), std::invalid_argument);
    const std::vector<std::int64_t> idx = {0, 2, 1};
    REQUIRE_NOTHROW(detail::require_indices(idx.data(), 3, 3, "i"));
    REQUIRE_THROWS_AS(detail::require_indices(idx.data(), 3, 2, "i"), std::invalid_argument);
    REQUIRE_NOTHROW(detail::require_permutation(idx.data(), 3, "order"));
    const std::vector<std::int64_t> dup = {0, 1, 1};
    REQUIRE_THROWS_AS(detail::require_permutation(dup.data(), 3, "order"), std::invalid_argument);
    const std::vector<std::int64_t> neg = {0, -1, 2};
    REQUIRE_THROWS_AS(detail::require_permutation(neg.data(), 3, "order"), std::invalid_argument);
}

TEST_CASE("merge rejects a supervision threshold outside [0, 1] on both search paths", "[checks]") {
    const std::size_t n = 100;
    std::vector<float> boxes, scores;
    for (std::size_t i = 0; i < n; ++i) {
        const float o = static_cast<float>(i);
        boxes.insert(boxes.end(), {o, 0.0f, o + 5.0f, 5.0f});
        scores.push_back(1.0f - 0.005f * static_cast<float>(i));
    }
    for (PairSearch ps : {PairSearch::Grid, PairSearch::BruteForce}) {
        MergeOptions opt;
        opt.semantics = Semantics::Supervision;
        opt.method = Method::GreedyNmm;
        opt.threshold = -0.5;
        opt.pair_search = ps;
        REQUIRE_THROWS_AS(
            (merge<HbbGeometry<float>, float>(boxes.data(), scores.data(), nullptr, n, opt, {})),
            std::invalid_argument);
        opt.threshold = 1.5;
        REQUIRE_THROWS_AS(
            (merge<HbbGeometry<float>, float>(boxes.data(), scores.data(), nullptr, n, opt, {})),
            std::invalid_argument);
    }
}

TEST_CASE("merge, eb_nms and sv_wbf reject a NaN score", "[checks]") {
    const std::vector<float> fb = {0, 0, 1, 1, 0, 0, 1, 1};
    const std::vector<float> fs = {0.5f, std::nanf("")};
    MergeOptions opt;
    REQUIRE_THROWS_AS((merge<HbbGeometry<float>, float>(fb.data(), fs.data(), nullptr, 2, opt, {})),
                      std::invalid_argument);
    const std::vector<double> db = {0, 0, 1, 1, 0, 0, 1, 1};
    const std::vector<double> ds = {0.5, kNaN};
    REQUIRE_THROWS_AS(
        eb_nms<double>(db.data(), ds.data(), nullptr, 2, 0.5, PairSearch::Auto, nullptr),
        std::invalid_argument);
    REQUIRE_THROWS_AS(sv_wbf(db.data(), ds.data(), nullptr, 2, Metric::IoU, 0.5, PairSearch::Auto),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(sv_wbf(db.data(), std::vector<double>{0.5, 0.4}.data(), nullptr, 2,
                             Metric::IoU, kNaN, PairSearch::Auto),
                      std::invalid_argument);
}

TEST_CASE("eb_fuse accepts null class ids as one class and rejects a non-permutation order",
          "[checks]") {
    const std::vector<double> boxes = {0.1, 0.1, 0.5, 0.5, 0.12, 0.1, 0.52, 0.5};
    const std::vector<double> scores = {0.9, 0.8};
    const std::vector<double> weights = {1.0, 1.0};
    const std::vector<std::int64_t> cls = {0, 0};
    const std::vector<std::int64_t> order = {0, 1};
    const auto a = eb_fuse(boxes.data(), scores.data(), weights.data(), nullptr, order.data(), 2,
                           0.5, EbMode::Wbf, false, false);
    const auto b = eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), order.data(), 2,
                           0.5, EbMode::Wbf, false, false);
    REQUIRE(a.indptr == b.indptr);
    REQUIRE(a.boxes == b.boxes);
    const std::vector<std::int64_t> bad = {0, 0};
    REQUIRE_THROWS_AS(eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), bad.data(),
                              2, 0.5, EbMode::Wbf, false, false),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(eb_fuse(boxes.data(), scores.data(), weights.data(), cls.data(), order.data(),
                              2, kNaN, EbMode::Wbf, false, false),
                      std::invalid_argument);
    const std::vector<std::int64_t> visit = {1, 1};
    REQUIRE_THROWS_AS(eb_nms<double>(boxes.data(), scores.data(), nullptr, 2, 0.5, PairSearch::Auto,
                                     visit.data()),
                      std::invalid_argument);
}

TEST_CASE("check helpers reject null pointers", "[checks]") {
    REQUIRE_THROWS_AS(detail::require_permutation(nullptr, 2, "order"), std::invalid_argument);
    REQUIRE_THROWS_AS(detail::require_indices(nullptr, 2, 5, "i"), std::invalid_argument);
    REQUIRE_NOTHROW(detail::require_permutation(nullptr, 0, "order"));
}

TEST_CASE("sv_decay_sum rejects a rank that is not a permutation", "[checks]") {
    PairList<float> pairs;
    pairs.i = {0};
    pairs.j = {1};
    pairs.value = {0.5f};
    const std::vector<std::int64_t> good = {0, 1}, bad = {0, 0}, range = {0, 5};
    REQUIRE_NOTHROW(sv_decay_sum<float>(pairs, good.data(), 2));
    REQUIRE_THROWS_AS(sv_decay_sum<float>(pairs, bad.data(), 2), std::invalid_argument);
    REQUIRE_THROWS_AS(sv_decay_sum<float>(pairs, range.data(), 2), std::invalid_argument);
}

TEST_CASE("sv_reselect rejects a non-finite score", "[checks]") {
    const std::vector<double> scores = {0.9, kNaN};
    const std::vector<std::int64_t> rank = {0, 1}, i = {0}, j = {1};
    const std::vector<double> factor = {0.5};
    REQUIRE_THROWS_AS(
        sv_reselect<double>(scores.data(), rank.data(), 2, i.data(), j.data(), factor.data(), 1),
        std::invalid_argument);
    const std::vector<double> infinite = {kInf, 0.5};
    REQUIRE_THROWS_AS(
        sv_reselect<double>(infinite.data(), rank.data(), 2, i.data(), j.data(), factor.data(), 1),
        std::invalid_argument);
}

// The threshold 1 keeps every box in its own cluster, so a duplicate index cannot link a box to
// itself.
TEST_CASE("eb_fuse_1d and eb_fuse_3d reject an order that is not a permutation", "[checks]") {
    const std::vector<double> segments = {0.1, 0.5, 0.2, 0.6};
    const std::vector<double> cubes = {0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.2, 0.2, 0.2, 0.6, 0.6, 0.6};
    const std::vector<double> scores = {0.9, 0.8}, weights = {1.0, 1.0};
    const std::vector<std::int64_t> cls = {0, 0}, good = {1, 0}, bad = {0, 0};
    REQUIRE_NOTHROW(eb_fuse_1d(segments.data(), scores.data(), weights.data(), cls.data(),
                               good.data(), 2, 1.0, false, false));
    REQUIRE_THROWS_AS(eb_fuse_1d(segments.data(), scores.data(), weights.data(), cls.data(),
                                 bad.data(), 2, 1.0, false, false),
                      std::invalid_argument);
    REQUIRE_NOTHROW(
        eb_fuse_3d(cubes.data(), scores.data(), cls.data(), good.data(), 2, 1.0, false, false));
    REQUIRE_THROWS_AS(
        eb_fuse_3d(cubes.data(), scores.data(), cls.data(), bad.data(), 2, 1.0, false, false),
        std::invalid_argument);
}

TEST_CASE("the keypoint and rtmlib NMS reject an order that is not a permutation", "[checks]") {
    const std::vector<double> kpts = {1.0, 1.0, 50.0, 50.0}, areas = {4.0, 4.0},
                              scores = {0.9, 0.8};
    const std::vector<double> vars = {0.01};
    const OksParams p{vars.data(), 1, 2, false, 0.0, false};
    const std::vector<std::int64_t> good = {1, 0}, bad = {0, 0};
    REQUIRE(oks_nms<double>(kpts.data(), good.data(), areas.data(), 2, 0.5, p, nullptr).size() ==
            2);
    REQUIRE_THROWS_AS(oks_nms<double>(kpts.data(), bad.data(), areas.data(), 2, 0.5, p, nullptr),
                      std::invalid_argument);
    REQUIRE(soft_oks_nms<double>(kpts.data(), good.data(), scores.data(), false, areas.data(), 2,
                                 0.5, -1, p, nullptr)
                .size() == 2);
    REQUIRE_THROWS_AS(soft_oks_nms<double>(kpts.data(), bad.data(), scores.data(), false,
                                           areas.data(), 2, 0.5, -1, p, nullptr),
                      std::invalid_argument);
    const std::vector<double> boxes = {0, 0, 4, 4, 20, 20, 24, 24};
    REQUIRE(rtmlib_nms<double>(boxes.data(), good.data(), 2, 0.5).size() == 2);
    REQUIRE_THROWS_AS(rtmlib_nms<double>(boxes.data(), bad.data(), 2, 0.5), std::invalid_argument);
}

TEST_CASE("mask_nmm rejects a rank that is not a permutation", "[checks]") {
    const std::vector<std::uint8_t> dense = {1, 1, 0, 0, 0, 0, 1, 1};
    const masks::OwnedCrops crops = masks::dense_to_crops(dense.data(), 2, 1, 4);
    const std::vector<std::int64_t> good = {1, 0}, bad = {0, 0};
    REQUIRE(
        masks::mask_nmm(crops.view(1, 4), good.data(), nullptr, Metric::IoU, 0.5).indices.size() ==
        2);
    REQUIRE_THROWS_AS(masks::mask_nmm(crops.view(1, 4), bad.data(), nullptr, Metric::IoU, 0.5),
                      std::invalid_argument);
}

TEST_CASE("eb_fuse_1d and eb_fuse_3d accept null class ids as one class", "[checks]") {
    const std::vector<double> segments = {0.1, 0.5, 0.12, 0.5};
    const std::vector<double> cubes = {0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.5, 0.5, 0.52};
    const std::vector<double> scores = {0.9, 0.8}, weights = {1.0, 1.0};
    const std::vector<std::int64_t> cls = {0, 0}, order = {0, 1};
    const auto a1 = eb_fuse_1d(segments.data(), scores.data(), weights.data(), nullptr,
                               order.data(), 2, 0.5, false, false);
    const auto b1 = eb_fuse_1d(segments.data(), scores.data(), weights.data(), cls.data(),
                               order.data(), 2, 0.5, false, false);
    REQUIRE(b1.indptr == std::vector<std::int64_t>{0, 2});
    REQUIRE(a1.indptr == b1.indptr);
    REQUIRE(a1.boxes == b1.boxes);
    REQUIRE(a1.class_ids == b1.class_ids);
    const auto a3 =
        eb_fuse_3d(cubes.data(), scores.data(), nullptr, order.data(), 2, 0.5, false, false);
    const auto b3 =
        eb_fuse_3d(cubes.data(), scores.data(), cls.data(), order.data(), 2, 0.5, false, false);
    REQUIRE(b3.indptr == std::vector<std::int64_t>{0, 2});
    REQUIRE(a3.indptr == b3.indptr);
    REQUIRE(a3.boxes == b3.boxes);
    REQUIRE(a3.class_ids == b3.class_ids);
}
