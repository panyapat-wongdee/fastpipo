// v0.21: the soft-NMS and fusion kernels return the same result at every thread count, and the
// parallel helpers they use behave as documented.

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "fastpipo/algorithms/fusion.hpp"
#include "fastpipo/algorithms/fusion_nd.hpp"
#include "fastpipo/algorithms/soft_nms.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/spatial/grid.hpp"
#include "parallel_buckets.hpp"

using namespace fastpipo;

namespace {

struct Scene {
    std::vector<double> boxes, scores, weights;
    std::vector<float> boxes32;
    std::vector<std::int64_t> classes, order, rank;
};

// Clusters of about eight overlapping boxes in [0, 1]^2, `classes` classes; `order` groups the
// boxes by class (ascending) and sorts each class by descending score; `rank` is the global
// score rank.
Scene scene(std::size_t n, std::int64_t classes, unsigned seed) {
    std::uint64_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    auto next = [&] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    };
    Scene s;
    const std::size_t clusters = n / 8;
    std::vector<double> cx(clusters), cy(clusters);
    for (std::size_t c = 0; c < clusters; ++c) {
        cx[c] = next() * 0.95;
        cy[c] = next() * 0.95;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t c = static_cast<std::size_t>(next() * static_cast<double>(clusters));
        const double x = cx[c] + next() * 0.002, y = cy[c] + next() * 0.002;
        const double w = 0.003 + next() * 0.01, h = 0.003 + next() * 0.01;
        for (const double v : {x, y, x + w, y + h}) {
            s.boxes.push_back(v);
            s.boxes32.push_back(static_cast<float>(v));
        }
        s.scores.push_back(0.05 + 0.95 * next());
        s.weights.push_back(1.0);
        s.classes.push_back(static_cast<std::int64_t>(next() * static_cast<double>(classes)));
    }
    s.order.resize(n);
    std::iota(s.order.begin(), s.order.end(), std::int64_t{0});
    std::stable_sort(s.order.begin(), s.order.end(), [&](std::int64_t a, std::int64_t b) {
        if (s.classes[a] != s.classes[b]) return s.classes[a] < s.classes[b];
        return s.scores[a] > s.scores[b];
    });
    std::vector<std::int64_t> by_score(n);
    std::iota(by_score.begin(), by_score.end(), std::int64_t{0});
    std::stable_sort(by_score.begin(), by_score.end(),
                     [&](std::int64_t a, std::int64_t b) { return s.scores[a] > s.scores[b]; });
    s.rank.resize(n);
    for (std::size_t r = 0; r < n; ++r)
        s.rank[static_cast<std::size_t>(by_score[r])] = static_cast<std::int64_t>(r);
    return s;
}

template <class F>
auto at(std::size_t threads, F&& f) {
    detail::set_num_threads(threads);
    auto r = f();
    detail::reset_num_threads();
    return r;
}

// One class (a single bucket) and five classes, so both the per-bucket and the in-bucket sections
// run.
const Scene& one_class() {
    static const Scene s = scene(30000, 1, 7);
    return s;
}
const Scene& five_classes() {
    static const Scene s = scene(30000, 5, 8);
    return s;
}

}  // namespace

TEST_CASE("for_each_bucket runs every bucket once and keeps the bucket order", "[threads]") {
    for (const std::size_t threads : {1, 7}) {
        detail::set_num_threads(threads);
        std::vector<std::size_t> sizes = {5, 40000, 3, 0, 20000, 1};
        std::vector<std::vector<std::size_t>> parts;
        detail::for_each_bucket(
            sizes, 1000, [&](std::size_t count) { parts.assign(count, {}); },
            [&](std::size_t b) { parts[b].assign(sizes[b] % 7 + 1, b); });
        detail::reset_num_threads();
        REQUIRE(parts.size() == sizes.size());
        for (std::size_t b = 0; b < sizes.size(); ++b)
            CHECK(parts[b] == std::vector<std::size_t>(sizes[b] % 7 + 1, b));
    }
}

TEST_CASE("pair lists are the same at 1 and 7 threads", "[threads][soft_nms]") {
    for (const Scene* s : {&one_class(), &five_classes()}) {
        const std::size_t n = s->scores.size();
        const auto sv = [&] {
            return sv_overlap_pairs<float>(s->boxes32.data(), s->classes.data(), n, Metric::IoU);
        };
        const auto eb = [&] {
            return eb_overlap_pairs<double>(s->boxes.data(), s->classes.data(), n);
        };
        const auto a = at(1, sv), b = at(7, sv);
        CHECK(a.i == b.i);
        CHECK(a.j == b.j);
        CHECK(a.value == b.value);
        const auto c = at(1, eb), d = at(7, eb);
        CHECK(c.i == d.i);
        CHECK(c.j == d.j);
        CHECK(c.value == d.value);
        REQUIRE(c.i.size() > n);  // the scene is dense enough to have many pairs
    }
}

TEST_CASE("oriented pair lists are the same at 1 and 7 threads", "[threads][soft_nms]") {
    const Scene& s = five_classes();
    const std::size_t n = 8000;
    std::vector<float> corners(8 * n);
    for (std::size_t k = 0; k < n; ++k) {
        const double* b = &s.boxes[4 * k];
        const double c[8] = {b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]};
        for (int q = 0; q < 8; ++q) corners[8 * k + q] = static_cast<float>(c[q]);
    }
    std::vector<std::int64_t> rank(n);
    std::iota(rank.begin(), rank.end(), std::int64_t{0});
    const auto f = [&] {
        return sv_obb_overlap_pairs<float>(corners.data(), s.classes.data(), n, Metric::IoU,
                                           rank.data());
    };
    const auto a = at(1, f), b = at(7, f);
    CHECK(a.i == b.i);
    CHECK(a.j == b.j);
    CHECK(a.value == b.value);
}

TEST_CASE("sv_reselect is the same at 1 and 7 threads", "[threads][soft_nms]") {
    for (const Scene* s : {&one_class(), &five_classes()}) {
        const std::size_t n = s->scores.size();
        const auto pairs =
            sv_overlap_pairs<float>(s->boxes32.data(), s->classes.data(), n, Metric::IoU);
        std::vector<double> factor(pairs.value.size());
        for (std::size_t k = 0; k < factor.size(); ++k)
            factor[k] = std::exp(-static_cast<double>(pairs.value[k]) * pairs.value[k] / 0.5);
        std::vector<float> scores(s->scores.begin(), s->scores.end());
        const auto f = [&] {
            return sv_reselect<float>(scores.data(), s->rank.data(), n, pairs.i.data(),
                                      pairs.j.data(), factor.data(), factor.size());
        };
        CHECK(at(1, f) == at(7, f));
    }
}

TEST_CASE("soft_select and eb_nms are the same at 1 and 7 threads", "[threads][soft_nms]") {
    const Scene& s = five_classes();
    const std::size_t n = s.scores.size();
    const auto pairs = eb_overlap_pairs<double>(s.boxes.data(), s.classes.data(), n);
    std::vector<double> w(pairs.value.size());
    for (std::size_t k = 0; k < w.size(); ++k)
        w[k] = std::exp(-pairs.value[k] * pairs.value[k] / 0.5);
    const auto sel = [&] {
        return soft_select<double>(s.scores.data(), s.classes.data(), n, pairs, w.data());
    };
    const auto a = at(1, sel), b = at(7, sel);
    CHECK(a.scores == b.scores);
    CHECK(a.layout == b.layout);
    const auto nms = [&] {
        return eb_nms<double>(s.boxes.data(), s.scores.data(), s.classes.data(), n, 0.5);
    };
    CHECK(at(1, nms) == at(7, nms));
}

TEST_CASE("WBF, NMW and the seed neighbours are the same at 1 and 7 threads", "[threads][fusion]") {
    for (const Scene* s : {&one_class(), &five_classes()}) {
        const std::size_t n = s->scores.size();
        const auto sv = [&] {
            return sv_wbf(s->boxes.data(), s->scores.data(), s->classes.data(), n, Metric::IoU,
                          0.55);
        };
        const auto a = at(1, sv), b = at(7, sv);
        CHECK(a.boxes == b.boxes);
        CHECK(a.weight_sums == b.weight_sums);
        CHECK(a.indices == b.indices);
        CHECK(a.indptr == b.indptr);
        for (const EbMode mode : {EbMode::Wbf, EbMode::Nmw}) {
            const auto eb = [&] {
                return eb_fuse(s->boxes.data(), s->scores.data(), s->weights.data(),
                               s->classes.data(), s->order.data(), n, 0.55, mode, false, false);
            };
            const auto c = at(1, eb), d = at(7, eb);
            CHECK(c.boxes == d.boxes);
            CHECK(c.scores == d.scores);
            CHECK(c.indices == d.indices);
            CHECK(c.indptr == d.indptr);
            CHECK(c.class_ids == d.class_ids);
        }
        const auto seeds = [&] {
            return seed_neighbors(s->boxes.data(), s->classes.data(), n, 0.55);
        };
        const auto e = at(1, seeds), f = at(7, seeds);
        CHECK(e.indptr == f.indptr);
        CHECK(e.indices == f.indices);
    }
}

TEST_CASE("supervision fusion of oriented boxes and masks is the same at 1 and 7 threads",
          "[threads][fusion]") {
    const Scene& s = five_classes();
    const std::size_t n = 4000;
    const auto same = [](const SvFusion& a, const SvFusion& b) {
        CHECK(a.boxes == b.boxes);
        CHECK(a.weight_sums == b.weight_sums);
        CHECK(a.indices == b.indices);
        CHECK(a.indptr == b.indptr);
    };
    std::vector<double> corners, frames;
    std::vector<std::uint8_t> pixels;
    std::vector<std::int64_t> start{0};
    std::vector<std::int32_t> offsets, shapes;
    for (std::size_t i = 0; i < n; ++i) {
        const double* b = &s.boxes[4 * i];
        for (const double v : {b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]})
            corners.push_back(v);
        frames.push_back(1.0);
        frames.push_back(0.0);
        const auto x = static_cast<std::int32_t>(b[0] * 1000),
                   y = static_cast<std::int32_t>(b[1] * 1000);
        const std::int32_t w = 6 + static_cast<std::int32_t>(i % 5),
                           h = 6 + static_cast<std::int32_t>(i % 3);
        for (std::int32_t k = 0; k < w * h; ++k) pixels.push_back(k % 7 != 0);
        start.push_back(static_cast<std::int64_t>(pixels.size()));
        offsets.push_back(x);
        offsets.push_back(y);
        shapes.push_back(h);
        shapes.push_back(w);
    }
    SvFusionOptions options;
    options.thr = 0.4;
    const auto oriented = [&] {
        return sv_wbf_oriented(corners.data(), frames.data(), false, s.scores.data(),
                               s.classes.data(), n, options);
    };
    const auto a = at(1, oriented);
    CHECK(a.sizes.size() < n);
    same(a, at(7, oriented));
    const masks::CropSet crops{pixels.data(), start.data(), offsets.data(), shapes.data(), n,
                               1100,          1100};
    const auto fused = [&] {
        return sv_wbf_masks(crops, s.boxes.data(), s.scores.data(), s.classes.data(), nullptr,
                            options);
    };
    const auto c = at(1, fused), d = at(7, fused);
    CHECK(c.rows.sizes.size() < n);
    same(c.rows, d.rows);
    CHECK(c.fused.data == d.fused.data);
    CHECK(c.fused.offsets == d.fused.offsets);
    CHECK(c.fused.shapes == d.fused.shapes);
    CHECK(c.fused.indptr == d.fused.indptr);
}

TEST_CASE("1D and 3D WBF are the same at 1 and 7 threads", "[threads][fusion]") {
    const Scene& s = five_classes();
    const std::size_t n = s.scores.size();
    std::vector<double> seg(2 * n), box(6 * n);
    for (std::size_t k = 0; k < n; ++k) {
        seg[2 * k] = s.boxes[4 * k];
        seg[2 * k + 1] = s.boxes[4 * k + 2];
        const double* b = &s.boxes[4 * k];
        const double v[6] = {b[0], b[1], 0.1, b[2], b[3], 0.2 + b[0]};
        for (int q = 0; q < 6; ++q) box[6 * k + q] = v[q];
    }
    const auto one = [&] {
        return eb_fuse_1d(seg.data(), s.scores.data(), s.weights.data(), s.classes.data(),
                          s.order.data(), n, 0.5, false, false);
    };
    const auto three = [&] {
        return eb_fuse_3d(box.data(), s.scores.data(), s.classes.data(), s.order.data(), n, 0.3,
                          false, false);
    };
    for (const auto& f : {std::function<EbFusionNd()>(one), std::function<EbFusionNd()>(three)}) {
        const auto a = at(1, f), b = at(7, f);
        CHECK(a.boxes == b.boxes);
        CHECK(a.scores == b.scores);
        CHECK(a.weights == b.weights);
        CHECK(a.joined == b.joined);
        CHECK(a.replay_cluster == b.replay_cluster);
        CHECK(a.replay_size == b.replay_size);
        CHECK(a.class_ids == b.class_ids);
        CHECK(a.indptr == b.indptr);
        CHECK(a.indices == b.indices);
    }
}

TEST_CASE("soft_select rejects a pair across classes", "[threads][soft_nms]") {
    // Not produced by the pair searches, but the private binding accepts the arrays: the heap of
    // one bucket would index a box of another one (out of bounds before v0.21).
    PairList<double> pairs;
    pairs.i = {0};
    pairs.j = {1};
    pairs.value = {0.9};
    const std::vector<double> scores = {0.9, 0.8};
    const std::vector<std::int64_t> cls = {0, 1};
    const std::vector<double> w = {0.5};
    CHECK_THROWS_AS(soft_select<double>(scores.data(), cls.data(), 2, pairs, w.data()),
                    std::invalid_argument);
}

TEST_CASE("a large pair search does not keep its per-thread scratch", "[threads][soft_nms]") {
    // One bucket of more boxes than the scratch keeps: the chunked, shared-grid path.
    const Scene s = scene(2 * kGridStampsKept, 1, 21);
    const std::size_t n = s.scores.size();
    detail::set_num_threads(1);  // every chunk on this thread, so its scratch is the one checked
    const auto pairs = eb_overlap_pairs<double>(s.boxes.data(), s.classes.data(), n);
    detail::reset_num_threads();
    REQUIRE(pairs.i.size() > n);
    CHECK(thread_grid_stamps().seen.capacity() <= kGridStampsKept);
}
