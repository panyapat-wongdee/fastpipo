#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/merge.hpp"

using namespace fastpipo;

namespace {

MergeResult<float> run(Method method, Semantics semantics, const std::vector<float>& boxes,
                       const std::vector<float>& scores, double threshold,
                       Metric metric = Metric::IoU, bool agnostic = true,
                       const std::vector<std::int64_t>* classes = nullptr,
                       PairSearch ps = PairSearch::Auto) {
    MergeOptions opt;
    opt.method = method;
    opt.semantics = semantics;
    opt.metric = metric;
    opt.threshold = threshold;
    opt.class_agnostic = agnostic;
    opt.pair_search = ps;
    return merge<HbbGeometry<float>, float>(
        boxes.data(), scores.data(), classes ? classes->data() : nullptr, scores.size(), opt);
}

std::vector<std::int64_t> members(const MergeResult<float>& r, std::size_t k) {
    return {r.indices.begin() + r.indptr[k], r.indices.begin() + r.indptr[k + 1]};
}

using V = std::vector<std::int64_t>;
// A, B, C: A-B and B-C have IoU > 0.5, A-C has IoU 0.25.
const std::vector<float> kChain = {0, 0, 10, 10, 3, 0, 13, 10, 6, 0, 16, 10};
const std::vector<float> kChainScores = {0.9f, 0.8f, 0.7f};

}  // namespace

TEST_CASE("NMS: equality suppresses in sahi semantics and not in supervision", "[merge][nms]") {
    const std::vector<float> boxes = {0, 0, 10, 10, 0, 0, 10, 5};  // IoU exactly 0.5
    const std::vector<float> scores = {0.9f, 0.8f};
    auto sahi = run(Method::Nms, Semantics::Sahi, boxes, scores, 0.5);
    REQUIRE(sahi.keep == V{0});
    REQUIRE(members(sahi, 0) == V{1});
    auto sv = run(Method::Nms, Semantics::Supervision, boxes, scores, 0.5);
    REQUIRE(sv.keep == V{0, 1});
}

TEST_CASE("NMS: sahi output is score descending across classes, supervision is input order",
          "[merge][nms]") {
    const std::vector<float> boxes = {0, 0, 10, 10, 100, 100, 110, 110, 200, 200, 210, 210};
    const std::vector<float> scores = {0.5f, 0.9f, 0.7f};
    const std::vector<std::int64_t> classes = {0, 1, 2};
    auto sahi = run(Method::Nms, Semantics::Sahi, boxes, scores, 0.5, Metric::IoU, false, &classes);
    REQUIRE(sahi.keep == V{1, 2, 0});
    auto sv =
        run(Method::Nms, Semantics::Supervision, boxes, scores, 0.5, Metric::IoU, false, &classes);
    REQUIRE(sv.keep == V{0, 1, 2});
}

TEST_CASE("greedy NMM (sahi): A/B/C example gives one box", "[merge][greedy]") {
    const std::vector<float> boxes = {0, 0, 10, 10, 0, 0, 20, 10, 0, 0, 8, 10};
    auto r = run(Method::GreedyNmm, Semantics::Sahi, boxes, {0.9f, 0.8f, 0.7f}, 0.5);
    REQUIRE(r.keep == V{0});
    REQUIRE(members(r, 0) == V{1, 2});
    REQUIRE(r.boxes == std::vector<float>{0, 0, 20, 10});
    REQUIRE(r.scores == std::vector<float>{0.9f});
    REQUIRE(r.merged == std::vector<std::uint8_t>{1, 0});  // C no longer matches the grown box
}

TEST_CASE("greedy NMM (sahi): phase 2 drops a member that no longer matches the grown box",
          "[merge][greedy]") {
    const std::vector<float> boxes = {0, 0, 10, 10, 0, 0, 20, 10, 0, 0, 10, 5};
    auto r = run(Method::GreedyNmm, Semantics::Sahi, boxes, {0.9f, 0.8f, 0.7f}, 0.5);
    REQUIRE(r.merged == std::vector<std::uint8_t>{1, 0});
}

TEST_CASE("NMM (sahi): chain joins phase 1, phase 2 drops the far member", "[merge][nmm]") {
    auto r = run(Method::Nmm, Semantics::Sahi, kChain, kChainScores, 0.5);
    REQUIRE(r.keep == V{0});
    REQUIRE(members(r, 0) == V{1, 2});
    REQUIRE(r.merged == std::vector<std::uint8_t>{1, 0});
    REQUIRE(r.boxes == std::vector<float>{0, 0, 13, 10});
    auto g = run(Method::GreedyNmm, Semantics::Sahi, kChain, kChainScores, 0.5);
    REQUIRE(g.keep == V{0, 2});
}

TEST_CASE("NMM (sahi) without re-check (SAHI PR #1524): every member merges", "[merge][nmm]") {
    MergeOptions opt;
    opt.method = Method::Nmm;
    opt.metric = Metric::IoU;
    opt.threshold = 0.3;
    opt.class_agnostic = true;
    opt.recheck_members = false;
    // The PR's example: C joins only through B (IoU(A, C) = 0).
    const std::vector<float> boxes = {0, 0, 10, 10, 5, 0, 15, 10, 10, 0, 20, 10};
    const std::vector<float> scores = {0.9f, 0.8f, 0.7f};
    auto r = merge<HbbGeometry<float>, float>(boxes.data(), scores.data(), nullptr, 3, opt);
    REQUIRE(r.keep == V{0});
    REQUIRE(r.merged == std::vector<std::uint8_t>{1, 1});
    REQUIRE(r.boxes == std::vector<float>{0, 0, 20, 10});
    opt.recheck_members = true;
    auto old = merge<HbbGeometry<float>, float>(boxes.data(), scores.data(), nullptr, 3, opt);
    REQUIRE(old.boxes == std::vector<float>{0, 0, 15, 10});
    opt.method = Method::GreedyNmm;
    opt.recheck_members = false;
    auto greedy_without_recheck = [&] {
        return merge<HbbGeometry<float>, float>(boxes.data(), scores.data(), nullptr, 3, opt);
    };
    REQUIRE_THROWS_AS(greedy_without_recheck(), std::invalid_argument);
}

TEST_CASE("NMM (sahi): equal scores do not claim, exact duplicates do", "[merge][nmm]") {
    auto eq = run(Method::Nmm, Semantics::Sahi, {0, 0, 10, 10, 3, 0, 13, 10}, {0.9f, 0.9f}, 0.5);
    REQUIRE(eq.keep == V{0, 1});
    auto dup = run(Method::Nmm, Semantics::Sahi, {0, 0, 10, 10, 0, 0, 10, 10}, {0.9f, 0.9f}, 0.5);
    REQUIRE(dup.keep == V{0});
    REQUIRE(members(dup, 0) == V{1});
}

TEST_CASE("NMM (sahi): claims are listed in input index order", "[merge][nmm]") {
    const std::vector<float> boxes = {0, 0, 10, 10, 0, 0, 10, 9, 0, 0, 10, 8, 0, 0, 10, 10};
    auto r = run(Method::Nmm, Semantics::Sahi, boxes, {0.5f, 0.6f, 0.7f, 0.9f}, 0.5);
    REQUIRE(r.keep == V{3});
    REQUIRE(members(r, 0) == V{0, 1, 2});
}

TEST_CASE("greedy NMM (supervision): area-weighted score and union", "[merge][supervision]") {
    const std::vector<float> boxes = {0, 0, 10, 10, 0, 0, 10, 5};
    auto r = run(Method::GreedyNmm, Semantics::Supervision, boxes, {0.9f, 0.6f}, 0.5);
    REQUIRE(r.keep == V{0});
    REQUIRE(r.boxes == std::vector<float>{0, 0, 10, 10});
    const float expected = static_cast<float>(
        (100.0 * static_cast<double>(0.9f) + 50.0 * static_cast<double>(0.6f)) / 150.0);
    REQUIRE(r.scores[0] == expected);
}

TEST_CASE("greedy NMM (supervision): no chaining, threshold 0 needs positive overlap",
          "[merge][supervision]") {
    auto chain = run(Method::GreedyNmm, Semantics::Supervision, kChain, kChainScores, 0.5);
    REQUIRE(chain.keep == V{0, 2});
    auto zero = run(Method::GreedyNmm, Semantics::Supervision,
                    {0, 0, 10, 10, 100, 100, 110, 110, 10, 0, 20, 10}, {0.9f, 0.8f, 0.7f}, 0.0);
    REQUIRE(zero.keep == V{0, 1, 2});
}

TEST_CASE("NMM with supervision semantics is rejected", "[merge]") {
    REQUIRE_THROWS_AS(run(Method::Nmm, Semantics::Supervision, kChain, kChainScores, 0.5),
                      std::invalid_argument);
}

TEST_CASE("empty input gives an empty result", "[merge]") {
    auto r = run(Method::GreedyNmm, Semantics::Sahi, {}, {}, 0.5);
    REQUIRE(r.keep.empty());
    REQUIRE(r.indptr == V{0});
}

TEST_CASE("grid and brute force agree on a larger bucket", "[merge]") {
    std::vector<float> boxes, scores;
    for (int i = 0; i < 400; ++i) {
        const float x = static_cast<float>((i * 37) % 300), y = static_cast<float>((i * 91) % 300);
        const float s = static_cast<float>(8 + (i * 13) % 40);
        boxes.insert(boxes.end(), {x, y, x + s, y + s});
        scores.push_back(0.5f + static_cast<float>(i) * 0.001f);
    }
    for (Method m : {Method::Nms, Method::GreedyNmm, Method::Nmm}) {
        auto a = run(m, Semantics::Sahi, boxes, scores, 0.3, Metric::IoS, true, nullptr,
                     PairSearch::Grid);
        auto b = run(m, Semantics::Sahi, boxes, scores, 0.3, Metric::IoS, true, nullptr,
                     PairSearch::BruteForce);
        REQUIRE(a.keep == b.keep);
        REQUIRE(a.boxes == b.boxes);
        REQUIRE(a.indices == b.indices);
        REQUIRE(a.merged == b.merged);
    }
}

TEST_CASE("phase 2 inputs: float64 values decide the re-check and give float64 output", "[merge]") {
    // Phase 1 on float32 copies, phase 2 on the float64 originals (SAHI's ObjectPrediction values).
    // The third box matches the grown box only in float64 (found by random search, see
    // tests/python/golden/test_phase2_float64.py).
    const std::vector<double> b64 = {3837.54649353027344, 2945.13909912109375, 3860.4296875,
                                     2984.1120910644531,  3837.54649353027344, 2945.13909912109375,
                                     3865.61248779296875, 2984.1120910644531,  3837.54649353027344,
                                     2945.13909912109375, 3857.9465637207031,  2985.67041015625};
    const std::vector<double> s64 = {0.9, 0.8, 0.7};
    std::vector<float> b32(b64.begin(), b64.end()), s32(s64.begin(), s64.end());
    MergeOptions opt;
    opt.metric = Metric::IoU;
    opt.threshold = 0.7063324451446533;
    opt.class_agnostic = true;
    auto rounded = merge<HbbGeometry<float>, float>(b32.data(), s32.data(), nullptr, 3, opt);
    REQUIRE(rounded.merged == std::vector<std::uint8_t>{1, 0});
    REQUIRE(rounded.boxes64.empty());
    Phase2Input p2{b64.data(), s64.data()};
    auto exact = merge<HbbGeometry<float>, float>(b32.data(), s32.data(), nullptr, 3, opt, p2);
    REQUIRE(exact.merged == std::vector<std::uint8_t>{1, 1});
    REQUIRE(exact.boxes64 == std::vector<double>{b64[0], b64[1], b64[6], b64[11]});
    REQUIRE(exact.scores64 == std::vector<double>{0.9});
    opt.semantics = Semantics::Supervision;
    auto sv_with_p2 = [&] {
        return merge<HbbGeometry<float>, float>(b32.data(), s32.data(), nullptr, 3, opt, p2);
    };
    REQUIRE_THROWS_AS(sv_with_p2(), std::invalid_argument);
}

// ---- Oriented boxes (supervision semantics) -------------------------------------------------

#include <cmath>

namespace {

// Rotated rectangle: centre, size, angle in radians; corners in a fixed winding order.
void push_rect(std::vector<float>& out, double cx, double cy, double w, double h, double a) {
    const double c = std::cos(a), s = std::sin(a);
    const double lx[4] = {-w / 2, w / 2, w / 2, -w / 2};
    const double ly[4] = {-h / 2, -h / 2, h / 2, h / 2};
    for (int k = 0; k < 4; ++k) {
        out.push_back(static_cast<float>(cx + lx[k] * c - ly[k] * s));
        out.push_back(static_cast<float>(cy + lx[k] * s + ly[k] * c));
    }
}

MergeResult<float> run_obb(Method method, const std::vector<float>& corners,
                           const std::vector<float>& scores, double threshold,
                           Metric metric = Metric::IoU, bool agnostic = true,
                           const std::vector<std::int64_t>* classes = nullptr,
                           PairSearch ps = PairSearch::Auto,
                           Semantics semantics = Semantics::Supervision) {
    MergeOptions opt;
    opt.method = method;
    opt.semantics = semantics;
    opt.metric = metric;
    opt.threshold = threshold;
    opt.class_agnostic = agnostic;
    opt.pair_search = ps;
    return merge<ObbGeometry<float>, float>(
        corners.data(), scores.data(), classes ? classes->data() : nullptr, scores.size(), opt);
}

// A and B nearly coincide (IoU > 0.5); C crosses A as an X: envelopes overlap, polygons barely do.
std::vector<float> x_shape_boxes() {
    std::vector<float> c;
    const double pi4 = std::atan(1.0);
    push_rect(c, 50, 50, 40, 6, pi4);
    push_rect(c, 51, 50, 40, 6, pi4);
    push_rect(c, 50, 50, 40, 6, -pi4);
    return c;
}

}  // namespace

TEST_CASE("OBB NMS keeps the X-shaped box", "[merge][obb]") {
    const auto r = run_obb(Method::Nms, x_shape_boxes(), {0.9f, 0.8f, 0.7f}, 0.5);
    REQUIRE(r.keep == V{0, 2});
    REQUIRE(r.boxes.size() == 2 * 8);
    REQUIRE(members(r, 0) == V{1});
}

TEST_CASE("OBB greedy NMM groups the near duplicate only", "[merge][obb]") {
    const auto r = run_obb(Method::GreedyNmm, x_shape_boxes(), {0.9f, 0.8f, 0.7f}, 0.5);
    REQUIRE(r.keep == V{0, 2});
    REQUIRE(members(r, 0) == V{1});
    REQUIRE(members(r, 1).empty());
    REQUIRE(r.merged == std::vector<std::uint8_t>{1});
    // The keeper rows are returned unchanged; Python merges the corners.
    REQUIRE(r.boxes.size() == 2 * 8);
    REQUIRE(r.scores[0] == 0.9f);
}

TEST_CASE("OBB rejects sahi semantics and transitive NMM", "[merge][obb]") {
    const auto boxes = x_shape_boxes();
    const std::vector<float> scores = {0.9f, 0.8f, 0.7f};
    REQUIRE_THROWS_AS(run_obb(Method::Nms, boxes, scores, 0.5, Metric::IoU, true, nullptr,
                              PairSearch::Auto, Semantics::Sahi),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(run_obb(Method::Nmm, boxes, scores, 0.5), std::invalid_argument);
}

TEST_CASE("OBB grid and brute force agree on clustered boxes", "[merge][obb]") {
    std::uint64_t state = 12345;
    auto rnd = [&] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) / 9007199254740992.0;
    };
    std::vector<float> corners, scores;
    std::vector<std::int64_t> classes;
    const double pi = std::acos(-1.0);
    for (int obj = 0; obj < 170; ++obj) {
        const double cx = rnd() * 600, cy = rnd() * 400, w = 10 + rnd() * 90, h = 10 + rnd() * 90;
        const double a = (rnd() - 0.5) * pi;
        for (int d = 0; d < 3 && corners.size() < 500 * 8; ++d) {
            push_rect(corners, cx + (rnd() - 0.5) * 4, cy + (rnd() - 0.5) * 4, w, h,
                      a + (rnd() - 0.5) * 0.05);
            scores.push_back(static_cast<float>(0.05 + 0.9 * rnd()));
            classes.push_back(static_cast<std::int64_t>(rnd() * 3));
        }
    }
    REQUIRE(scores.size() == 500);
    for (Method method : {Method::Nms, Method::GreedyNmm}) {
        for (Metric metric : {Metric::IoU, Metric::IoS}) {
            const auto g =
                run_obb(method, corners, scores, 0.3, metric, false, &classes, PairSearch::Grid);
            const auto b = run_obb(method, corners, scores, 0.3, metric, false, &classes,
                                   PairSearch::BruteForce);
            REQUIRE(g.keep == b.keep);
            REQUIRE(g.indptr == b.indptr);
            REQUIRE(g.indices == b.indices);
            REQUIRE(g.keep.size() < 500);  // something was suppressed
        }
    }
}

namespace {

// Seam-like boxes: clusters of about eight overlapping copies, five classes.
struct Scene {
    std::vector<float> boxes, scores;
    std::vector<std::int64_t> classes;
};

Scene seam_scene(std::size_t n, unsigned seed) {
    std::uint64_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    auto next = [&] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    };
    Scene s;
    const std::size_t clusters = n / 8;
    std::vector<double> cx(clusters), cy(clusters);
    for (std::size_t c = 0; c < clusters; ++c) {
        cx[c] = next() * 6000.0;
        cy[c] = next() * 6000.0;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t c = static_cast<std::size_t>(next() * static_cast<double>(clusters));
        const double x = cx[c] + next() * 8.0, y = cy[c] + next() * 8.0;
        const double w = 12.0 + next() * 48.0, h = 12.0 + next() * 48.0;
        s.boxes.insert(s.boxes.end(), {static_cast<float>(x), static_cast<float>(y),
                                       static_cast<float>(x + w), static_cast<float>(y + h)});
        s.scores.push_back(static_cast<float>(0.05 + 0.95 * next()));
        s.classes.push_back(static_cast<std::int64_t>(next() * 5.0));
    }
    return s;
}

template <typename T>
void require_same(const MergeResult<T>& a, const MergeResult<T>& b) {
    CHECK(a.boxes == b.boxes);
    CHECK(a.scores == b.scores);
    CHECK(a.class_ids == b.class_ids);
    CHECK(a.keep == b.keep);
    CHECK(a.indptr == b.indptr);
    CHECK(a.indices == b.indices);
    CHECK(a.merged == b.merged);
    CHECK(a.boxes64 == b.boxes64);
    CHECK(a.scores64 == b.scores64);
}

}  // namespace

TEST_CASE("merge returns the same result at 1 and 7 threads on 50,000 seam boxes",
          "[merge][threads]") {
    const Scene s = seam_scene(50000, 3);
    struct Config {
        Method method;
        Semantics semantics;
        Metric metric;
        bool agnostic;
    };
    const Config configs[] = {
        {Method::GreedyNmm, Semantics::Sahi, Metric::IoS, false},
        {Method::GreedyNmm, Semantics::Sahi, Metric::IoU, true},
        {Method::GreedyNmm, Semantics::Supervision, Metric::IoU, false},
        {Method::Nmm, Semantics::Sahi, Metric::IoU, false},
        {Method::Nmm, Semantics::Sahi, Metric::IoS, true},
        {Method::Nms, Semantics::Sahi, Metric::IoU, false},
        {Method::Nms, Semantics::Supervision, Metric::IoU, true},
    };
    for (const Config& c : configs) {
        MergeOptions opt;
        opt.method = c.method;
        opt.semantics = c.semantics;
        opt.metric = c.metric;
        opt.threshold = 0.4;
        opt.class_agnostic = c.agnostic;
        auto at = [&](std::size_t threads) {
            fastpipo::detail::set_num_threads(threads);
            auto r = merge<HbbGeometry<float>, float>(s.boxes.data(), s.scores.data(),
                                                      s.classes.data(), s.scores.size(), opt);
            fastpipo::detail::reset_num_threads();
            return r;
        };
        const auto one = at(1);
        INFO("method " << static_cast<int>(c.method) << " semantics "
                       << static_cast<int>(c.semantics) << " agnostic " << c.agnostic);
        require_same(one, at(7));
        require_same(one, at(64));
    }
}
