// v0.21: decoding, keypoint, pose, preprocessing and pairwise kernels return the same bits at
// every thread count.

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "fastpipo/algorithms/oks_nms.hpp"
#include "fastpipo/algorithms/pairwise.hpp"
#include "fastpipo/algorithms/tv_nms.hpp"
#include "fastpipo/decode/heatmaps.hpp"
#include "fastpipo/decode/pose.hpp"
#include "fastpipo/decode/scores.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/preprocess/pack.hpp"

using namespace fastpipo;
using fastpipo::preprocess::pack;
using fastpipo::preprocess::PackParams;

namespace {

struct Rng {
    std::uint64_t state;
    double next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
};

template <class F>
auto at(std::size_t threads, F&& f) {
    detail::set_num_threads(threads);
    auto r = f();
    detail::reset_num_threads();
    return r;
}

// Clustered xyxy boxes and scores with ties.
void boxes(std::size_t n, unsigned seed, std::vector<float>& b, std::vector<float>& s) {
    Rng r{seed};
    const std::size_t clusters = n / 6 + 1;
    std::vector<double> cx(clusters), cy(clusters);
    for (std::size_t c = 0; c < clusters; ++c) {
        cx[c] = r.next() * 3000;
        cy[c] = r.next() * 3000;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t c = static_cast<std::size_t>(r.next() * static_cast<double>(clusters));
        const double x = cx[c] + r.next() * 10, y = cy[c] + r.next() * 10;
        const double w = 10 + r.next() * 50, h = 10 + r.next() * 50;
        b.insert(b.end(), {static_cast<float>(x), static_cast<float>(y), static_cast<float>(x + w),
                           static_cast<float>(y + h)});
        s.push_back(static_cast<float>(std::floor(r.next() * 200) / 200));
    }
}

}  // namespace

TEST_CASE("tv_nms is the same at 1, 7 and 64 threads", "[threads][decode]") {
    for (const std::size_t n : {std::size_t{500}, std::size_t{40000}}) {
        std::vector<float> b, s;
        boxes(n, 3, b, s);
        for (const double thr : {0.3, 0.7}) {
            const auto f = [&] {
                std::vector<std::int64_t> by;
                auto keep = tv_nms<float>(b.data(), s.data(), n, thr, &by);
                keep.insert(keep.end(), by.begin(), by.end());
                return keep;
            };
            const auto one = at(1, f);
            CHECK(one == at(7, f));
            CHECK(one == at(64, f));
        }
    }
}

TEST_CASE("OKS NMS and soft OKS NMS are the same at 1 and 7 threads", "[threads][decode]") {
    const std::size_t n = 1500, k = 17;
    Rng r{9};
    std::vector<float> kp(n * k * 3);
    std::vector<double> areas(n), scores(n), vars(k);
    for (std::size_t j = 0; j < k; ++j) vars[j] = std::pow(2 * (0.025 + 0.005 * j), 2);
    for (std::size_t i = 0; i < n; ++i) {
        const double cx = std::floor(r.next() * 40) * 30, cy = std::floor(r.next() * 20) * 30;
        for (std::size_t j = 0; j < k; ++j) {
            kp[(i * k + j) * 3] = static_cast<float>(cx + r.next() * 25);
            kp[(i * k + j) * 3 + 1] = static_cast<float>(cy + r.next() * 25);
            kp[(i * k + j) * 3 + 2] = static_cast<float>(r.next());
        }
        areas[i] = 400 + r.next() * 600;
        scores[i] = r.next();
    }
    std::vector<std::int64_t> order(n);
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::int64_t a, std::int64_t b) { return scores[a] > scores[b]; });
    const OksParams p{vars.data(), k, 3, true, 0.2, false};
    const auto hard = [&] {
        std::vector<std::int64_t> by;
        auto keep = oks_nms<float>(kp.data(), order.data(), areas.data(), n, 0.5, p, &by);
        keep.insert(keep.end(), by.begin(), by.end());
        return keep;
    };
    CHECK(at(1, hard) == at(7, hard));
    const auto soft = [&] {
        std::vector<double> ks, rest_scores;
        std::vector<std::int64_t> rest;
        auto keep = soft_oks_nms<float>(kp.data(), order.data(), scores.data(), false, areas.data(),
                                        n, 0.9, 400, p, &ks, &rest, &rest_scores);
        std::vector<double> all(keep.begin(), keep.end());
        all.insert(all.end(), ks.begin(), ks.end());
        all.insert(all.end(), rest.begin(), rest.end());
        all.insert(all.end(), rest_scores.begin(), rest_scores.end());
        return all;
    };
    CHECK(at(1, soft) == at(7, soft));
}

TEST_CASE("score scans are the same at 1 and 7 threads", "[threads][decode]") {
    const std::int64_t classes = 80, anchors = 33600;
    Rng r{11};
    std::vector<float> block(static_cast<std::size_t>(classes * anchors));
    for (auto& v : block) v = static_cast<float>(std::pow(r.next(), 6));
    for (const bool multi : {false, true}) {
        const auto f = [&] {
            const Candidates c = scan_channel_major(block.data(), classes, anchors, 0.2f, multi);
            std::vector<double> all(c.anchor.begin(), c.anchor.end());
            all.insert(all.end(), c.cls.begin(), c.cls.end());
            all.insert(all.end(), c.score.begin(), c.score.end());
            return all;
        };
        CHECK(at(1, f) == at(7, f));
    }
    std::vector<float> logits(static_cast<std::size_t>(40000 * 91)), aux(40000);
    for (auto& v : logits) v = static_cast<float>(r.next() * 8 - 6);
    for (auto& v : aux) v = static_cast<float>(r.next() * 4 - 2);
    for (const Activation act : {Activation::Sigmoid, Activation::SqrtSigmoidProduct}) {
        const auto f = [&] {
            const TopK t = scan_topk(logits.data(), aux.data(), 40000, 91, act, true, 0.05f, 1000);
            std::vector<double> all(t.flat.begin(), t.flat.end());
            all.insert(all.end(), t.score.begin(), t.score.end());
            return all;
        };
        CHECK(at(1, f) == at(7, f));
    }
}

TEST_CASE("heatmap_argmax and gaussian_reflect are the same at 1 and 7 threads",
          "[threads][decode]") {
    const std::int64_t maps = 256 * 17, h = 56, w = 56;
    Rng r{13};
    std::vector<float> in(static_cast<std::size_t>(maps * h * w));
    for (auto& v : in) v = static_cast<float>(r.next());
    const auto argmax = [&] {
        std::vector<std::int64_t> pos(static_cast<std::size_t>(maps));
        std::vector<float> val(static_cast<std::size_t>(maps));
        heatmap_argmax(in.data(), maps, h, w, 64, 48, pos.data(), val.data());
        std::vector<double> all(pos.begin(), pos.end());
        all.insert(all.end(), val.begin(), val.end());
        return all;
    };
    CHECK(at(1, argmax) == at(7, argmax));
    const std::vector<double> weights = {0.2, 0.15, 0.1, 0.05, 0.02, 0.01};
    const auto blur = [&] {
        std::vector<float> out(in.size());
        gaussian_reflect(in.data(), out.data(), static_cast<std::size_t>(maps), 56, 56,
                         weights.data(), 5);
        return out;
    };
    CHECK(at(1, blur) == at(7, blur));
}

TEST_CASE("pack and box_iou_matrix are the same at 1 and 7 threads", "[threads][decode]") {
    const int h = 1080, w = 1920;
    Rng r{17};
    std::vector<std::uint8_t> img(static_cast<std::size_t>(h) * w * 3);
    for (auto& v : img) v = static_cast<std::uint8_t>(r.next() * 256);
    std::vector<float> fimg(img.begin(), img.end());
    PackParams p;
    p.src_channel[0] = 2;
    p.src_channel[2] = 0;
    for (int k = 0; k < 3; ++k) {
        p.divisor[k] = 255.f;
        p.mean[k] = 0.4f + 0.01f * static_cast<float>(k);
        p.stdv[k] = 0.25f;
    }
    const float pad[3] = {0.5f, 0.5f, 0.5f};
    for (const bool nchw : {true, false}) {
        p.nchw = nchw;
        const auto u8 = [&] {
            std::vector<float> out(3u * 1100 * 1920);
            pack<std::uint8_t, float>(img.data(), w * 3, 3, 1, h, w, out.data(), 1100, 1920, 10, 0,
                                      pad, p);
            return out;
        };
        CHECK(at(1, u8) == at(7, u8));
        const auto f32 = [&] {
            std::vector<float> out(3u * 1100 * 1920);
            pack<float, float>(fimg.data(), w * 3, 3, 1, h, w, out.data(), 1100, 1920, 10, 0, pad,
                               p);
            return out;
        };
        CHECK(at(1, f32) == at(7, f32));
    }
    std::vector<float> b, s;
    boxes(3000, 5, b, s);
    for (const Metric m : {Metric::IoU, Metric::IoS}) {
        const auto iou = [&] {
            std::vector<float> out(3000u * 1500u);
            box_iou_matrix<float>(b.data(), 3000, b.data() + 4 * 1500, 1500, m, out.data());
            return out;
        };
        CHECK(at(1, iou) == at(7, iou));
    }
}

TEST_CASE("tv_nms_many returns each image's tv_nms at 1 and 7 threads", "[threads][decode]") {
    std::vector<std::vector<float>> b(6), s(6);
    for (unsigned i = 0; i < 6; ++i) boxes(i == 3 ? 0 : 3000 + 500 * i, 20 + i, b[i], s[i]);
    std::vector<const float*> bp, sp;
    std::vector<std::size_t> n;
    for (unsigned i = 0; i < 6; ++i) {
        bp.push_back(b[i].data());
        sp.push_back(s[i].data());
        n.push_back(s[i].size());
    }
    const auto many = [&] { return tv_nms_many<float>(bp.data(), sp.data(), n.data(), 6, 0.5); };
    const auto one = at(1, many);
    CHECK(one == at(7, many));
    for (unsigned i = 0; i < 6; ++i) CHECK(one[i] == tv_nms<float>(bp[i], sp[i], n[i], 0.5));
}
