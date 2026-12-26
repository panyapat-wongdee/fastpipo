#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "../../src/core/bilinear_avx2.hpp"
#include "fastpipo/detail/cpu.hpp"
#include "fastpipo/masks/crops.hpp"
#include "fastpipo/masks/overlap.hpp"

using namespace fastpipo::masks;
using fastpipo::Metric;

TEST_CASE("dense_to_crops gives tight crops and crops_to_dense restores the input") {
    const int h = 5, w = 7;
    std::vector<std::uint8_t> m(3 * h * w, 0);
    m[1 * h * w + 4 * w + 6] = 1;                               // mask 1: single pixel at x=6, y=4
    for (int y = 1; y <= 3; ++y) m[2 * h * w + y * w + 2] = 1;  // mask 2: L shape
    m[2 * h * w + 3 * w + 3] = 1;
    m[2 * h * w + 3 * w + 4] = 1;

    OwnedCrops oc = dense_to_crops(m.data(), 3, h, w);
    CropSet c = oc.view(h, w);
    REQUIRE(c.n == 3);
    CHECK(oc.offsets[0] == 0);
    CHECK(oc.offsets[1] == 0);
    CHECK(oc.shapes[0] == 0);
    CHECK(oc.shapes[1] == 0);
    CHECK(oc.offsets[2] == 6);  // mask 1 x
    CHECK(oc.offsets[3] == 4);  // mask 1 y
    CHECK(oc.shapes[2] == 1);
    CHECK(oc.shapes[3] == 1);
    CHECK(oc.offsets[4] == 2);  // mask 2 x
    CHECK(oc.offsets[5] == 1);  // mask 2 y
    CHECK(oc.shapes[4] == 3);   // h
    CHECK(oc.shapes[5] == 3);   // w
    CHECK(crop_area(c, 0) == 0);
    CHECK(crop_area(c, 1) == 1);
    CHECK(crop_area(c, 2) == 5);

    std::vector<std::uint8_t> back(m.size(), 9);
    crops_to_dense(c, back.data());
    CHECK(back == m);
}

TEST_CASE("crops_to_dense into a zeroed buffer writes only the crops (v0.20)") {
    const int h = 6, w = 9;
    std::vector<std::uint8_t> m(2 * h * w, 0);
    for (int y = 2; y <= 4; ++y) m[1 * h * w + y * w + 5] = 1;
    m[3 * w + 1] = 1;
    OwnedCrops oc = dense_to_crops(m.data(), 2, h, w);
    CropSet c = oc.view(h, w);
    std::vector<std::uint8_t> zeroed(m.size(), 0);
    crops_to_dense(c, zeroed.data(), /*out_is_zero=*/true);
    CHECK(zeroed == m);
    // outside the crops nothing is written: a marker there survives
    std::vector<std::uint8_t> marked(m.size(), 0);
    marked[0] = 7;
    crops_to_dense(c, marked.data(), true);
    CHECK(marked[0] == 7);
}

TEST_CASE("crops_to_dense writes the masks of the rows asked for") {
    const std::vector<std::uint8_t> m = {1, 0, 0,      0, /**/ 0, 1,
                                         1, 0, /**/ 0, 0, 0,      1};  // three 2 x 2 masks
    OwnedCrops oc = dense_to_crops(m.data(), 3, 2, 2);
    const std::vector<std::int64_t> rows = {2, 0};
    std::vector<std::uint8_t> out(8, 9);
    crops_to_dense(oc.view(2, 2), out.data(), false, rows.data(), rows.size());
    CHECK(out == std::vector<std::uint8_t>{0, 0, 0, 1, 1, 0, 0, 0});
}

#include "fastpipo/masks/bilinear.hpp"

TEST_CASE("bilinear_axis follows the torch float32 formula") {
    auto ax = bilinear_axis(2, 4);
    CHECK(ax.i0 == std::vector<std::int32_t>{0, 0, 0, 1});
    CHECK(ax.i1 == std::vector<std::int32_t>{1, 1, 1, 1});
    CHECK(ax.l1[0] == 0.0f);
    CHECK(ax.l1[1] == 0.25f);
    CHECK(ax.l1[2] == 0.75f);
    CHECK(ax.l1[3] == 0.25f);
}

TEST_CASE("bilinear_axis computes the source index without a fused multiply-add (torch 2.15)") {
    // 28 -> 137: columns 20, 21 and 78 are the ones where fma(scale, j + 0.5, -0.5) differs in the
    // last bit
    const auto ax = bilinear_axis(28, 137);
    CHECK(ax.l1[20] == 0.68978118896484375f);
    CHECK(ax.l1[21] == 0.89416027069091797f);
    CHECK(ax.l1[78] == 0.54379463195800781f);
}

TEST_CASE("bilinear upscale of 2x2 gives hand-computed values") {
    const float src[4] = {0, 1, 2, 3};
    std::vector<float> out(16, -1.0f);
    bilinear(src, 2, 2, 2, bilinear_axis(2, 4), bilinear_axis(2, 4), 0, 4, 0, 4, out.data(), 4);
    CHECK(out[0] == 0.0f);
    CHECK(out[1] == 0.25f);
    CHECK(out[2] == 0.75f);
    CHECK(out[3] == 1.0f);
    CHECK(out[4 * 3 + 3] == 3.0f);
}

TEST_CASE("bilinear 1x1 and equal size") {
    const float one[1] = {5.0f};
    std::vector<float> out(9, 0.0f);
    bilinear(one, 1, 1, 1, bilinear_axis(1, 3), bilinear_axis(1, 3), 0, 3, 0, 3, out.data(), 3);
    for (float v : out) CHECK(v == 5.0f);
    const float src[6] = {1, 2, 3, 4, 5, 6};
    std::vector<float> same(6, 0.0f);
    bilinear(src, 2, 3, 3, bilinear_axis(2, 2), bilinear_axis(3, 3), 0, 2, 0, 3, same.data(), 3);
    for (int i = 0; i < 6; ++i) CHECK(same[i] == src[i]);
}

#include <cmath>

#include "fastpipo/masks/overlap.hpp"
#include "fastpipo/types.hpp"

namespace {

// 1-row masks on a 1 x W image: ones on [lo, hi).
struct Strips {
    std::vector<std::uint8_t> dense;
    std::size_t n;
    int w;
    Strips(int w_, std::vector<std::pair<int, int>> spans)
        : dense(spans.size() * w_, 0), n(spans.size()), w(w_) {
        for (std::size_t i = 0; i < spans.size(); ++i)
            for (int x = spans[i].first; x < spans[i].second; ++x) dense[i * w + x] = 1;
    }
};

}  // namespace

TEST_CASE("mask overlap follows supervision's count and quotient types") {
    std::vector<std::uint8_t> m(2 * 5 * 5, 0);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            m[0 * 25 + y * 5 + x] = 1;
            m[1 * 25 + (y + 1) * 5 + (x + 1)] = 1;
        }
    OwnedCrops oc = dense_to_crops(m.data(), 2, 5, 5);
    CropSet c = oc.view(5, 5);
    using fastpipo::Metric;
    CHECK(mask_overlap(c, 0, 1, Metric::IoU, CountType::F32) == static_cast<double>(4.0f / 14.0f));
    CHECK(mask_overlap(c, 0, 1, Metric::IoS, CountType::F32) == static_cast<double>(4.0f / 9.0f));
    CHECK(mask_overlap(c, 0, 1, Metric::IoU, CountType::F64) == 4.0 / 14.0);
    CHECK(mask_overlap(c, 0, 0, Metric::IoU, CountType::F32) == 1.0);
    CHECK(count_type(4096, 4096) == CountType::F32);
    CHECK(count_type(4100, 4100) == CountType::F64);
}

TEST_CASE("empty masks have overlap 0 with everything") {
    std::vector<std::uint8_t> m(2 * 4 * 4, 0);
    m[16 + 5] = 1;
    OwnedCrops oc = dense_to_crops(m.data(), 2, 4, 4);
    CropSet c = oc.view(4, 4);
    using fastpipo::Metric;
    CHECK(mask_overlap(c, 0, 1, Metric::IoU, CountType::F32) == 0.0);
    CHECK(mask_overlap(c, 0, 1, Metric::IoS, CountType::F32) == 0.0);
    CHECK(mask_overlap(c, 0, 0, Metric::IoU, CountType::F32) == 0.0);
}

TEST_CASE("mask_nmm is transitive through the union of the group") {
    // A = [0,10), B = [6,16), C = [12,22): IoU(A,B) = 0.25, IoU(A,C) = 0, IoU(A u B, C) = 4/22.
    Strips s(30, {{0, 10}, {6, 16}, {12, 22}});
    OwnedCrops oc = dense_to_crops(s.dense.data(), 3, 1, 30);
    CropSet c = oc.view(1, 30);
    const std::int64_t rank[3] = {0, 1, 2};  // A is the best, then B, then C
    using fastpipo::Metric;
    MaskGroups g = mask_nmm(c, rank, nullptr, Metric::IoU, 0.13);
    REQUIRE(g.indptr.size() == 2);
    CHECK(g.indices == std::vector<std::int64_t>{0, 1, 2});
    CHECK(g.unions.shapes[0] == 1);
    CHECK(g.unions.shapes[1] == 22);
    g = mask_nmm(c, rank, nullptr, Metric::IoU, 0.2);
    REQUIRE(g.indptr.size() == 3);
    CHECK(g.indices == std::vector<std::int64_t>{0, 1, 2});
    CHECK(g.indptr == std::vector<std::int64_t>{0, 2, 3});
}

TEST_CASE("mask_nmm merges per class and keeps empty masks alone") {
    Strips s(20, {{0, 10}, {2, 12}, {0, 10}, {0, 0}});
    OwnedCrops oc = dense_to_crops(s.dense.data(), 4, 1, 20);
    CropSet c = oc.view(1, 20);
    const std::int64_t rank[4] = {0, 1, 2, 3};
    const std::int64_t cls[4] = {5, 5, 2, 5};
    using fastpipo::Metric;
    MaskGroups g = mask_nmm(c, rank, cls, Metric::IoU, 0.5);
    // class 2 first (ascending class id), then class 5: {0, 1} and the empty mask {3}
    CHECK(g.indptr == std::vector<std::int64_t>{0, 1, 3, 4});
    CHECK(g.indices == std::vector<std::int64_t>{2, 0, 1, 3});
    CHECK(g.unions.shapes == std::vector<std::int32_t>{1, 10, 1, 12, 0, 0});
    // without the crops of single masks: the same groups, and only the merged mask has pixels
    g = mask_nmm(c, rank, cls, Metric::IoU, 0.5, false);
    CHECK(g.indices == std::vector<std::int64_t>{2, 0, 1, 3});
    CHECK(g.unions.shapes == std::vector<std::int32_t>{0, 0, 1, 12, 0, 0});
    CHECK(g.unions.data == std::vector<std::uint8_t>(12, 1));
}

#include "fastpipo/masks/decode.hpp"

TEST_CASE("decode_argmax with a window that is not at the origin") {
    // two 4x4 maps; the window is the central 2x2 and goes to a 2x2 output (identity resize)
    std::vector<float> maps(2 * 16, 0.0f);
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x) {
            maps[y * 4 + x] = static_cast<float>(x);              // map 0 grows to the right
            maps[16 + y * 4 + x] = static_cast<float>(y) + 0.5f;  // map 1 grows downward
        }
    DecodeGeometry g{4, 4, 4, 4, 1, 1, 2, 2, 2, 2};
    std::vector<std::int32_t> out(4, -1);
    decode_argmax(maps.data(), 2, g, out.data());
    // window pixels (y, x): (1,1) 1 vs 1.5 -> map 1; (1,2) 2 vs 1.5 -> map 0; (2,1) 1 vs 2.5 -> 1;
    // (2,2) 2 vs 2.5 -> 1
    CHECK(out == std::vector<std::int32_t>{1, 0, 1, 1});
}

TEST_CASE("decode_threshold with bounds, an empty box and an upsample stage") {
    // one 2x2 map upsampled to 4x4, window = all of it, output 4x4
    const float map[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    DecodeGeometry g{2, 2, 4, 4, 0, 0, 4, 4, 4, 4};
    std::vector<std::uint8_t> full(16, 9);
    decode_threshold(map, 0, 1, g, 1.5f, full.data());
    // the bottom rows are the large ones
    CHECK(full[15] == 1);
    CHECK(full[0] == 0);
    const std::int32_t bounds[4] = {1, 2, 3, 4};  // columns [1, 3), rows [2, 4)
    std::vector<std::uint8_t> cut(16, 9);
    decode_threshold(map, 0, 1, g, 1.5f, cut.data(), bounds);
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x) {
            const bool inside = x >= 1 && x < 3 && y >= 2 && y < 4;
            CHECK(cut[y * 4 + x] == (inside ? full[y * 4 + x] : 0));
        }
    const std::int32_t empty[4] = {2, 1, 2, 3};  // c1 == c0
    std::vector<std::uint8_t> none(16, 9);
    decode_threshold(map, 0, 1, g, 1.5f, none.data(), empty);
    CHECK(none == std::vector<std::uint8_t>(16, 0));
}

TEST_CASE("paste_threshold clips a box that straddles the image and skips one outside") {
    // padded 3x3 map: a 1 in the centre, 0 elsewhere (one map of a 1x1 mask)
    const float padded[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    const std::int64_t boxes[8] = {
        -1, -1, 3,  3,    // 5x5 resize, straddles the top left of a 4x4 image
        10, 10, 14, 14};  // fully outside
    std::vector<std::uint8_t> out(2 * 16, 9);
    paste_threshold(padded, 3, boxes, 0, 2, 4, 4, 0.25f, out.data());
    // expected: resize the map to 5x5 and take rows / columns 1..4 (box origin is -1)
    const Axis a = bilinear_axis(3, 5);
    std::vector<float> big(25);
    bilinear(padded, 3, 3, 3, a, a, 0, 5, 0, 5, big.data(), 5);
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            CHECK(out[y * 4 + x] == (big[(y + 1) * 5 + (x + 1)] > 0.25f ? 1 : 0));
    CHECK(std::vector<std::uint8_t>(out.begin() + 16, out.end()) ==
          std::vector<std::uint8_t>(16, 0));
}

TEST_CASE("shift_clip clips crops to the image and empties those fully outside") {
    std::vector<std::uint8_t> m(3 * 2 * 2, 1);  // three 2x2 masks of ones in a 2x2 image
    OwnedCrops oc = dense_to_crops(m.data(), 3, 2, 2);
    CropSet c = oc.view(2, 2);
    const std::int32_t dx[3] = {-1, 5, 1}, dy[3] = {-1, 5, 1};
    OwnedCrops s = shift_clip(c, dx, dy, 3, 3);
    // mask 0 moved to (-1, -1): only its (1, 1) pixel stays, at (0, 0)
    CHECK(s.offsets[0] == 0);
    CHECK(s.offsets[1] == 0);
    CHECK(s.shapes[0] == 1);
    CHECK(s.shapes[1] == 1);
    // mask 1 is outside
    CHECK(s.shapes[2] == 0);
    CHECK(s.shapes[3] == 0);
    CHECK(s.indptr[2] == s.indptr[1]);
    // mask 2 at (1, 1) fits in 3x3
    CHECK(s.offsets[4] == 1);
    CHECK(s.shapes[4] == 2);
    CHECK(s.shapes[5] == 2);
    CropSet cs = s.view(3, 3);
    CHECK(crop_area(cs, 0) == 1);
    CHECK(crop_area(cs, 1) == 0);
    CHECK(crop_area(cs, 2) == 4);
}

TEST_CASE("mask_nms_select suppresses with a strict threshold and only along kept masks") {
    // A=[0,10), B=[2,12) (IoU 8/12), C=[4,14): C overlaps B (8/12) but B is suppressed by A, so C
    // stays unless A hits it
    Strips s(30, {{0, 10}, {2, 12}, {4, 14}, {20, 30}});
    OwnedCrops oc = dense_to_crops(s.dense.data(), 4, 1, 30);
    CropSet c = oc.view(1, 30);
    const std::int64_t rank[4] = {0, 1, 2, 3};
    const std::int64_t pi[3] = {0, 0, 1}, pj[3] = {1, 2, 2};
    using fastpipo::Metric;
    NmsClaims r = mask_nms_select(c, rank, pi, pj, 3, Metric::IoU, 0.5);
    // IoU(A,B)=8/12 > 0.5 suppresses B; IoU(A,C)=6/14 < 0.5; B is gone so B-C is never evaluated
    CHECK(r.keeper == std::vector<std::int64_t>{0});
    CHECK(r.member == std::vector<std::int64_t>{1});
    r = mask_nms_select(c, rank, pi, pj, 3, Metric::IoU, 0.9);
    CHECK(r.member.empty());
}

#ifdef FASTPIPO_X86_DISPATCH
TEST_CASE("the intrinsic row kernels of the resize give the scalar bits") {
    using namespace fastpipo::detail;
    if (!(cpu_features().avx2 && cpu_features().fma)) SKIP("no AVX2 and FMA on this CPU");
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> val(-3.0f, 3.0f), unit(0.0f, 1.0f);
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    for (const std::int32_t in : {1, 7, 33}) {
        for (std::int32_t width = 1; width <= 75; ++width) {
            const Axis x = bilinear_axis(in, width);
            std::vector<float> p(in);
            for (auto& v : p) v = val(rng);
            for (std::int32_t c0 = 0; c0 < 10 && c0 < width; ++c0) {
                const std::int32_t n = width - c0;
                INFO("in " << in << " width " << width << " c0 " << c0);
                std::vector<float> want(n), got(n);
                for (std::int32_t c = c0; c < width; ++c)
                    want[c - c0] = std::fma(x.l0[c], p[x.i0[c]], x.l1[c] * p[x.i1[c]]);
                row_across_avx2(p.data(), x, c0, width, got.data());
                REQUIRE(same(want, got));

                std::vector<float> top(n), bot(n);
                for (auto& v : top) v = std::round(val(rng) * 4) / 4;  // ties with `best` below
                for (auto& v : bot) v = std::round(val(rng) * 4) / 4;
                const float h1 = width % 3 == 0 ? 0.0f : unit(rng), h0 = 1.0f - h1;
                for (std::int32_t k = 0; k < n; ++k) want[k] = std::fma(h0, top[k], h1 * bot[k]);
                row_down_avx2(top.data(), bot.data(), h0, h1, n, got.data());
                REQUIRE(same(want, got));

                const float thr = want[n / 2];  // one value is equal to the threshold
                std::vector<std::uint8_t> bits(n + 1, 7), bits_want(n + 1, 7);
                for (std::int32_t k = 0; k < n; ++k) bits_want[k] = want[k] > thr;
                row_above_avx2(top.data(), bot.data(), h0, h1, n, thr, bits.data());
                REQUIRE(bits == bits_want);  // and nothing is written past the end

                std::vector<float> best(n), best_want;
                std::vector<std::int32_t> lab(n, 2), lab_want(n, 2);
                for (std::int32_t k = 0; k < n; ++k) best[k] = k % 2 ? want[k] : val(rng);
                best_want = best;
                for (std::int32_t k = 0; k < n; ++k)
                    if (want[k] > best_want[k]) {
                        best_want[k] = want[k];
                        lab_want[k] = 5;
                    }
                row_argmax_avx2(top.data(), bot.data(), h0, h1, n, best.data(), lab.data(), 5);
                REQUIRE(same(best, best_want));
                REQUIRE(lab == lab_want);
            }
        }
    }
}
#endif

namespace {

// The decoders written the plain way: resize whole maps with `bilinear`, then compare. `value`
// holds the (n, out_h, out_w) resized maps.
std::vector<float> plain_values(const std::vector<float>& maps, std::int32_t n,
                                const DecodeGeometry& g) {
    std::vector<float> mid(static_cast<std::size_t>(g.mid_h) * g.mid_w);
    std::vector<float> value(static_cast<std::size_t>(n) * g.out_h * g.out_w);
    const Axis my = resize_axis(g.map_h, g.mid_h, g.mode),
               mx = resize_axis(g.map_w, g.mid_w, g.mode);
    const Axis y = resize_axis(g.win_h, g.out_h, g.mode), x = resize_axis(g.win_w, g.out_w, g.mode);
    const auto sample = [](const float* p, std::int32_t stride, const Axis& ay, const Axis& ax,
                           std::int32_t r, std::int32_t c) {
        const float* p0 = p + static_cast<std::ptrdiff_t>(ay.i0[r]) * stride;
        const float* p1 = p + static_cast<std::ptrdiff_t>(ay.i1[r]) * stride;
        const float top = std::fma(ax.l0[c], p0[ax.i0[c]], ax.l1[c] * p0[ax.i1[c]]);
        const float bot = std::fma(ax.l0[c], p1[ax.i0[c]], ax.l1[c] * p1[ax.i1[c]]);
        return std::fma(ay.l0[r], top, ay.l1[r] * bot);
    };
    for (std::int32_t i = 0; i < n; ++i) {
        const float* map = maps.data() + static_cast<std::size_t>(i) * g.map_h * g.map_w;
        const float* src = map;
        std::int32_t stride = g.map_w;
        if (g.mid_h != g.map_h || g.mid_w != g.map_w) {
            for (std::int32_t r = 0; r < g.mid_h; ++r)
                for (std::int32_t c = 0; c < g.mid_w; ++c)
                    mid[static_cast<std::size_t>(r) * g.mid_w + c] =
                        sample(map, g.map_w, my, mx, r, c);
            src = mid.data();
            stride = g.mid_w;
        }
        src += static_cast<std::ptrdiff_t>(g.top) * stride + g.left;
        for (std::int32_t r = 0; r < g.out_h; ++r)
            for (std::int32_t c = 0; c < g.out_w; ++c)
                value[(static_cast<std::size_t>(i) * g.out_h + r) * g.out_w + c] =
                    sample(src, stride, y, x, r, c);
    }
    return value;
}

bool same_crops(const OwnedCrops& a, const OwnedCrops& b) {
    return a.data == b.data && a.indptr == b.indptr && a.offsets == b.offsets &&
           a.shapes == b.shapes;
}

}  // namespace

TEST_CASE("the decoders equal a plain resize followed by the comparison") {
    std::mt19937 rng(11);
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    std::normal_distribution<float> val(0.0f, 1.0f);
    for (int trial = 0; trial < 400; ++trial) {
        DecodeGeometry g{};
        g.map_h = pick(1, 12);
        g.map_w = pick(1, 12);
        const bool two = trial % 2 == 0;
        g.mid_h = two ? pick(1, 40) : g.map_h;
        g.mid_w = two ? pick(1, 40) : g.map_w;
        g.top = pick(0, g.mid_h - 1);
        g.left = pick(0, g.mid_w - 1);
        g.win_h = pick(1, g.mid_h - g.top);
        g.win_w = pick(1, g.mid_w - g.left);
        g.out_h = pick(1, 50);
        g.out_w = pick(1, 90);
        g.mode = static_cast<Interp>(trial % 5 < 3 ? 0 : trial % 5 - 2);
        const bool canvas = trial % 3 == 0;
        if (canvas) {
            g.place_top = pick(0, 5);
            g.place_left = pick(0, 5);
            g.canvas_h = g.out_h + g.place_top + pick(0, 5);
            g.canvas_w = g.out_w + g.place_left + pick(0, 5);
        }
        const std::int32_t n = pick(1, 4), H = g.cvs_h(), W = g.cvs_w();
        std::vector<float> maps(static_cast<std::size_t>(n) * g.map_h * g.map_w);
        for (auto& v : maps) v = trial % 7 == 0 ? std::round(val(rng)) : val(rng);  // tied values
        const std::vector<float> value = plain_values(maps, n, g);
        const float thr = trial % 4 == 0 ? value[value.size() / 2] : 0.0f;
        const std::size_t px = static_cast<std::size_t>(H) * W;
        std::vector<std::int32_t> bounds(4 * static_cast<std::size_t>(n));
        for (std::int32_t i = 0; i < n; ++i) {
            bounds[4 * i] = pick(0, W);
            bounds[4 * i + 1] = pick(0, H);
            bounds[4 * i + 2] = pick(0, W);
            bounds[4 * i + 3] = pick(0, H);
        }
        for (const std::uint8_t fill : {std::uint8_t{0}, std::uint8_t{1}}) {
            for (const bool bounded : {false, true}) {
                std::vector<std::uint8_t> want(n * px, 0);
                for (std::int32_t i = 0; i < n; ++i)
                    for (std::int32_t r = 0; r < H; ++r)
                        for (std::int32_t c = 0; c < W; ++c) {
                            const std::int32_t* b = &bounds[4 * i];
                            if (bounded && (c < b[0] || r < b[1] || c >= b[2] || r >= b[3]))
                                continue;
                            const std::int32_t pr = r - g.place_top, pc = c - g.place_left;
                            const bool in = pr >= 0 && pr < g.out_h && pc >= 0 && pc < g.out_w;
                            want[i * px + static_cast<std::size_t>(r) * W + c] =
                                in ? value[(static_cast<std::size_t>(i) * g.out_h + pr) * g.out_w +
                                           pc] > thr
                                   : fill;
                        }
                for (const bool simd : {true, false}) {
                    INFO("trial " << trial << " fill " << int(fill) << " bounded " << bounded
                                  << " simd " << simd);
                    masks_simd_enabled() = simd;
                    const std::int32_t* b = bounded ? bounds.data() : nullptr;
                    std::vector<std::uint8_t> out(n * px, 9), zeroed(n * px, 0);
                    decode_threshold(maps.data(), 0, n, g, thr, out.data(), b, fill);
                    decode_threshold(maps.data(), 0, n, g, thr, zeroed.data(), b, fill, true);
                    const OwnedCrops crops =
                        decode_threshold_crops(maps.data(), n, g, thr, fill, b);
                    masks_simd_enabled() = true;
                    REQUIRE(out == want);
                    REQUIRE(zeroed == want);
                    REQUIRE(same_crops(crops, dense_to_crops(want.data(), n, H, W)));
                }
            }
        }
        std::vector<std::int32_t> labels(px, -7);
        for (std::int32_t r = 0; r < g.out_h; ++r)
            for (std::int32_t c = 0; c < g.out_w; ++c) {
                std::int32_t at = 0;
                const auto v = [&](std::int32_t i) {
                    return value[(static_cast<std::size_t>(i) * g.out_h + r) * g.out_w + c];
                };
                for (std::int32_t i = 1; i < n; ++i)
                    if (v(i) > v(at)) at = i;
                labels[static_cast<std::size_t>(r + g.place_top) * W + c + g.place_left] = at;
            }
        for (const bool simd : {true, false}) {
            INFO("trial " << trial << " argmax simd " << simd);
            masks_simd_enabled() = simd;
            std::vector<std::int32_t> out(px, 3);
            decode_argmax(maps.data(), n, g, out.data(), -7);
            masks_simd_enabled() = true;
            REQUIRE(out == labels);
        }
    }
}

TEST_CASE("decode_argmax with regions decided on the source map equals the plain argmax") {
    std::mt19937 rng(21);
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    std::normal_distribution<float> val(0.0f, 1.0f);
    constexpr float kInf = std::numeric_limits<float>::infinity();
    for (int trial = 0; trial < 200; ++trial) {
        DecodeGeometry g{};
        g.map_h = pick(1, 14);
        g.map_w = pick(1, 14);
        const bool two = trial % 2 == 0;
        g.mid_h = two ? pick(8, 60) : g.map_h;
        g.mid_w = two ? pick(8, 60) : g.map_w;
        g.top = pick(0, g.mid_h / 3);
        g.left = pick(0, g.mid_w / 3);
        g.win_h = pick(1, g.mid_h - g.top);
        g.win_w = pick(1, g.mid_w - g.left);
        g.out_h = pick(60, 200);
        g.out_w = pick(60, 330);
        if (trial % 3 == 0) {
            g.place_top = 3;
            g.place_left = 2;
            g.canvas_h = g.out_h + 7;
            g.canvas_w = g.out_w + 5;
        }
        const std::int32_t n = pick(2, 9);
        const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
        std::vector<float> maps(n * map_px);
        const int kind = trial / 2 % 10;
        for (std::int32_t c = 0; c < n; ++c) {
            // a region per class, so that one class wins most of the image
            const int cy = pick(0, g.map_h), cx = pick(0, g.map_w);
            for (std::int32_t r = 0; r < g.map_h; ++r)
                for (std::int32_t k = 0; k < g.map_w; ++k) {
                    float v = -std::hypot(static_cast<float>(r - cy), static_cast<float>(k - cx));
                    if (kind == 1) v = std::round(v);  // equal classes
                    if (kind == 2) v = val(rng);       // nothing to decide early
                    if (kind == 3) v = 1.0f;           // every class ties
                    // classes one step apart
                    if (kind == 4) v = 2.0f - std::ldexp(static_cast<float>(5 - c % 3), -23);
                    // a few subnormal steps: the resize rounds different values to equal ones
                    if (kind == 5) v = std::ldexp(static_cast<float>(c), -149);
                    if (kind == 6) v *= 3e37f;  // near the float range
                    if (kind == 7 && c == 1 && r == k) v = std::nanf("");
                    if (kind == 8 && (r + c) % 4 == 0) v = c % 2 ? kInf : -kInf;
                    if (kind == 9) v = (c % 2 ? 0.0f : -0.0f);
                    maps[c * map_px + static_cast<std::size_t>(r) * g.map_w + k] = v;
                }
        }
        const std::vector<float> value = plain_values(maps, n, g);
        const std::int32_t H = g.cvs_h(), W = g.cvs_w();
        std::vector<std::int32_t> want(static_cast<std::size_t>(H) * W, -7);
        for (std::int32_t r = 0; r < g.out_h; ++r)
            for (std::int32_t c = 0; c < g.out_w; ++c) {
                const auto v = [&](std::int32_t i) {
                    return value[(static_cast<std::size_t>(i) * g.out_h + r) * g.out_w + c];
                };
                std::int32_t at = 0;
                for (std::int32_t i = 1; i < n; ++i)
                    if (v(i) > v(at)) at = i;
                want[static_cast<std::size_t>(r + g.place_top) * W + c + g.place_left] = at;
            }
        for (const bool simd : {true, false}) {
            INFO("trial " << trial << " simd " << simd);
            masks_simd_enabled() = simd;
            std::vector<std::int32_t> out(want.size(), 3);
            decode_argmax(maps.data(), n, g, out.data(), -7);
            masks_simd_enabled() = true;
            REQUIRE(out == want);
        }
    }
}

TEST_CASE("the bounded decoders write only inside the bounds of a zeroed output") {
    const std::vector<float> maps(2 * 4 * 4, 1.0f);
    const DecodeGeometry g{4, 4, 4, 4, 0, 0, 4, 4, 8, 9};
    const std::int32_t bounds[8] = {2, 1, 5, 4, 3, 3, 3, 8};  // the second is empty
    std::vector<std::uint8_t> out(2 * 72, 9);
    decode_threshold(maps.data(), 0, 2, g, 0.0f, out.data(), bounds, 0, /*out_is_zero=*/true);
    for (int k = 0; k < 144; ++k) {
        const bool in = k < 72 && k / 9 >= 1 && k / 9 < 4 && k % 9 >= 2 && k % 9 < 5;
        CHECK(out[k] == (in ? 1 : 9));
    }
    const std::int64_t boxes[4] = {2, 1, 4, 3};
    std::vector<std::uint8_t> pasted(72, 9);
    paste_threshold(maps.data(), 4, boxes, 0, 1, 8, 9, 0.0f, pasted.data(), /*out_is_zero=*/true);
    CHECK(std::equal(pasted.begin(), pasted.end(), out.begin()));
}

TEST_CASE("paste_threshold_crops gives the tight crops of paste_threshold") {
    std::mt19937 rng(5);
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    std::uniform_real_distribution<float> val(0.0f, 1.0f);
    for (int trial = 0; trial < 150; ++trial) {
        const std::int32_t n = pick(1, 5), size = pick(1, 9), H = pick(1, 60), W = pick(1, 60);
        std::vector<float> maps(static_cast<std::size_t>(n) * size * size);
        for (auto& v : maps) v = val(rng);
        std::vector<std::int64_t> boxes(4 * static_cast<std::size_t>(n));
        for (std::int32_t i = 0; i < n; ++i) {
            boxes[4 * i] = pick(-30, W + 10);
            boxes[4 * i + 1] = pick(-30, H + 10);
            boxes[4 * i + 2] = boxes[4 * i] + pick(-2, 50);
            boxes[4 * i + 3] = boxes[4 * i + 1] + pick(-2, 50);
        }
        const float thr = trial % 5 == 0 ? 2.0f : 0.5f;  // 2: every mask is empty
        std::vector<std::uint8_t> dense(static_cast<std::size_t>(n) * H * W, 9);
        paste_threshold(maps.data(), size, boxes.data(), 0, n, H, W, thr, dense.data());
        INFO("trial " << trial);
        REQUIRE(same_crops(paste_threshold_crops(maps.data(), size, boxes.data(), n, H, W, thr),
                           dense_to_crops(dense.data(), n, H, W)));
    }
}

TEST_CASE("nearest_axis follows the torch and cv2 index rules") {
    // 2 -> 218: the two rules pick a different source at output index 109 (torch 0, cv2 1)
    const Axis t = nearest_axis(2, 218, Interp::Nearest, 0, 218);
    const Axis c = nearest_axis(2, 218, Interp::NearestCv2, 0, 218);
    int diff = 0;
    for (int j = 0; j < 218; ++j) {
        diff += t.i0[j] != c.i0[j];
        CHECK(t.i0[j] == t.i1[j]);
        CHECK(t.l0[j] == 1.0f);
        CHECK(t.l1[j] == 0.0f);
    }
    CHECK(diff == 1);
    CHECK(t.i0[109] == 0);
    CHECK(c.i0[109] == 1);

    // 7 -> 3 picks 0, 2, 4 in both rules; equal sizes are the identity; in = 1 is all zeros
    for (Interp rule : {Interp::Nearest, Interp::NearestCv2}) {
        const Axis d = nearest_axis(7, 3, rule, 0, 3);
        CHECK(d.i0 == std::vector<std::int32_t>{0, 2, 4});
        const Axis same = nearest_axis(5, 5, rule, 0, 5);
        CHECK(same.i0 == std::vector<std::int32_t>{0, 1, 2, 3, 4});
        const Axis one = nearest_axis(1, 9, rule, 0, 9);
        CHECK(one.i0 == std::vector<std::int32_t>(9, 0));
        // a window equals the slice of the full axis
        const Axis full = nearest_axis(11, 37, rule, 0, 37);
        const Axis win = nearest_axis(11, 37, rule, 5, 20);
        REQUIRE(win.i0.size() == 15);
        for (int k = 0; k < 15; ++k) CHECK(win.i0[k] == full.i0[5 + k]);
    }
}

TEST_CASE("decode_threshold with a nearest mode gathers source pixels") {
    // 3x4 ramp map (value = 10 * y + x) resized to 6x8 with each rule; threshold selects the
    // pixels whose gathered value is above 12.5
    std::vector<float> map(12);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 4; ++x) map[y * 4 + x] = static_cast<float>(10 * y + x);
    for (Interp rule : {Interp::Nearest, Interp::NearestCv2}) {
        const Axis ay = nearest_axis(3, 6, rule, 0, 6), ax = nearest_axis(4, 8, rule, 0, 8);
        for (bool simd : {true, false}) {
            masks_simd_enabled() = simd;
            DecodeGeometry g{3, 4, 3, 4, 0, 0, 3, 4, 6, 8, rule};
            std::vector<std::uint8_t> out(48, 9);
            decode_threshold(map.data(), 0, 1, g, 12.5f, out.data());
            for (int y = 0; y < 6; ++y)
                for (int x = 0; x < 8; ++x)
                    CHECK(out[y * 8 + x] == (map[ay.i0[y] * 4 + ax.i0[x]] > 12.5f ? 1 : 0));
        }
    }
    masks_simd_enabled() = true;
}

TEST_CASE("decode_threshold and decode_argmax place the result inside a canvas with a fill") {
    // a 3x3 result (identity resize of a ramp) placed at (1, 2) inside a 5x6 canvas
    std::vector<float> map(9);
    for (int k = 0; k < 9; ++k) map[k] = static_cast<float>(k);  // 0..8
    DecodeGeometry g{3, 3, 3, 3, 0, 0, 3, 3, 3, 3};
    g.place_top = 1;
    g.place_left = 2;
    g.canvas_h = 5;
    g.canvas_w = 6;
    for (std::uint8_t fill : {std::uint8_t{0}, std::uint8_t{1}}) {
        std::vector<std::uint8_t> out(30, 7);
        decode_threshold(map.data(), 0, 1, g, 4.5f, out.data(), nullptr, fill);
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 6; ++x) {
                const bool in = y >= 1 && y < 4 && x >= 2 && x < 5;
                const std::uint8_t want = in ? (map[(y - 1) * 3 + (x - 2)] > 4.5f ? 1 : 0) : fill;
                CHECK(out[y * 6 + x] == want);
            }
        // bounds [1, 5) x [0, 3) in canvas coordinates: the fill stays inside, 0 elsewhere
        const std::int32_t bounds[4] = {1, 0, 5, 3};
        std::vector<std::uint8_t> cut(30, 7);
        decode_threshold(map.data(), 0, 1, g, 4.5f, cut.data(), bounds, fill);
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 6; ++x) {
                const bool inb = x >= 1 && x < 5 && y < 3;
                const bool in = y >= 1 && y < 4 && x >= 2 && x < 5;
                std::uint8_t want = 0;
                if (inb) want = in ? (map[(y - 1) * 3 + (x - 2)] > 4.5f ? 1 : 0) : fill;
                CHECK(cut[y * 6 + x] == want);
            }
    }
    // argmax: two classes, class 1 wins on the right column; the fill is the label 7
    std::vector<float> two(18, 0.0f);
    for (int y = 0; y < 3; ++y) two[9 + y * 3 + 2] = 1.0f;
    std::vector<std::int32_t> lab(30, -5);
    decode_argmax(two.data(), 2, g, lab.data(), 7);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 6; ++x) {
            const bool in = y >= 1 && y < 4 && x >= 2 && x < 5;
            CHECK(lab[y * 6 + x] == (in ? (x == 4 ? 1 : 0) : 7));
        }
    // an empty placed rectangle gives an all-fill canvas
    DecodeGeometry e{3, 3, 3, 3, 0, 0, 3, 3, 0, 0};
    e.canvas_h = 2;
    e.canvas_w = 2;
    std::vector<std::uint8_t> all(4, 0);
    decode_threshold(map.data(), 0, 1, e, 4.5f, all.data(), nullptr, 1);
    CHECK(all == std::vector<std::uint8_t>(4, 1));
}

namespace {

// The crops that `decode_threshold_crops` must return: the tight crops of the dense result.
OwnedCrops dense_crops(const std::vector<float>& maps, std::int32_t n, const DecodeGeometry& g,
                       float thr, std::uint8_t fill) {
    std::vector<std::uint8_t> dense(static_cast<std::size_t>(n) * g.cvs_h() * g.cvs_w());
    decode_threshold(maps.data(), 0, n, g, thr, dense.data(), nullptr, fill);
    return dense_to_crops(dense.data(), static_cast<std::size_t>(n), g.cvs_h(), g.cvs_w());
}

void check_crops_equal(const OwnedCrops& got, const OwnedCrops& want) {
    CHECK(got.data == want.data);
    CHECK(got.indptr == want.indptr);
    CHECK(got.offsets == want.offsets);
    CHECK(got.shapes == want.shapes);
}

}  // namespace

TEST_CASE("decode_threshold_crops equals the tight crops of the dense result") {
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    struct Case {
        int map_h, map_w, mid_h, mid_w, top, left, win_h, win_w, out_h, out_w;
    };
    const Case cases[] = {
        {5, 7, 5, 7, 0, 0, 5, 7, 23, 31},     // upscale, one stage
        {5, 7, 12, 16, 2, 3, 8, 10, 40, 37},  // two stages with a window
        {9, 9, 9, 9, 1, 1, 7, 7, 4, 5},       // downscale
        {6, 6, 6, 6, 0, 0, 6, 6, 6, 6},       // same size
        {1, 1, 1, 1, 0, 0, 1, 1, 9, 9},       // one pixel
    };
    for (const Case& c : cases)
        for (Interp mode : {Interp::Bilinear, Interp::Nearest, Interp::NearestCv2})
            for (float thr : {0.0f, 0.7f, -1.5f, 1e30f, -1e30f}) {
                std::vector<float> maps(static_cast<std::size_t>(4) * c.map_h * c.map_w);
                for (float& v : maps) v = dist(rng);
                DecodeGeometry g{c.map_h, c.map_w, c.mid_h, c.mid_w, c.top, c.left,
                                 c.win_h, c.win_w, c.out_h, c.out_w, mode};
                check_crops_equal(decode_threshold_crops(maps.data(), 4, g, thr, 0),
                                  dense_crops(maps, 4, g, thr, 0));
                // a placement inside a larger canvas, with both fills
                DecodeGeometry p = g;
                p.place_top = 3;
                p.place_left = 2;
                p.canvas_h = c.out_h + 7;
                p.canvas_w = c.out_w + 5;
                for (std::uint8_t fill : {std::uint8_t{0}, std::uint8_t{1}})
                    check_crops_equal(decode_threshold_crops(maps.data(), 4, p, thr, fill),
                                      dense_crops(maps, 4, p, thr, fill));
            }
}

TEST_CASE(
    "test_window_threshold_plateau: values at or just below the threshold keep the window safe") {
    // Maps made of the threshold and values one ulp or a small step below it: no source exceeds the
    // threshold, but the rounding of the kernel can push a bilinear output above it (found by
    // search for thresholds 0.1 and -3.3 on 9 x 9 maps resized to 66 and 59 pixels).
    std::mt19937 rng(11);
    int rounded_up = 0;
    for (int trial = 0; trial < 1500; ++trial) {
        const float thrs[] = {0.1f, 0.3f, -3.3f, 0.0f, -0.1f, 1e5f, 12.7f};
        const float thr = thrs[rng() % 7];
        const float below = std::nextafter(thr, -INFINITY);
        const float step = thr == 0.0f ? -1e-3f : thr - std::fabs(thr) * 1e-3f;
        const float vals[4] = {thr, below, std::nextafter(below, -INFINITY), step};
        const int n = 2 + static_cast<int>(rng() % 8);
        const int out = static_cast<int>(n * (1.1 + (rng() % 800) / 100.0));
        std::vector<float> map(static_cast<std::size_t>(n) * n);
        for (float& v : map) v = vals[rng() % 4];
        if (trial % 5 == 0) map[rng() % map.size()] = std::nextafter(thr, INFINITY);
        DecodeGeometry g{n, n, n, n, 0, 0, n, n, out, out};
        const OwnedCrops want = dense_crops(map, 1, g, thr, 0);
        rounded_up += !want.data.empty();
        check_crops_equal(decode_threshold_crops(map.data(), 1, g, thr, 0), want);
    }
    CHECK(rounded_up > 0);  // the search above must have found cases where rounding goes up
}

TEST_CASE(
    "decode_threshold_crops gives the empty crop for a map with nothing above the threshold") {
    const std::vector<float> map(4 * 4, -1.0f);
    DecodeGeometry g{4, 4, 4, 4, 0, 0, 4, 4, 9, 9};
    const OwnedCrops oc = decode_threshold_crops(map.data(), 1, g, 0.0f, 0);
    CHECK(oc.data.empty());
    CHECK(oc.shapes == std::vector<std::int32_t>{0, 0});
    CHECK(oc.offsets == std::vector<std::int32_t>{0, 0});
    CHECK(oc.indptr == std::vector<std::int64_t>{0, 0});
}

TEST_CASE("cross_overlaps equals mask_overlap on the concatenated set, zero-area masks give 0") {
    const int h = 20, w = 23, na = 7, nb_ = 5;
    std::mt19937 rng(3);
    std::vector<std::uint8_t> dense(static_cast<std::size_t>(na + nb_) * h * w, 0);
    for (int k = 0; k < na + nb_; ++k) {
        if (k == 2 || k == na + 1) continue;  // empty masks
        const int y0 = rng() % 8, x0 = rng() % 8, hh = 6 + rng() % 12, ww = 6 + rng() % 12;
        for (int y = y0; y < std::min(h, y0 + hh); ++y)
            for (int x = x0; x < std::min(w, x0 + ww); ++x)
                dense[(static_cast<std::size_t>(k) * h + y) * w + x] = (rng() % 4) != 0;
    }
    const OwnedCrops all = dense_to_crops(dense.data(), na + nb_, h, w);
    const OwnedCrops ca = dense_to_crops(dense.data(), na, h, w);
    const OwnedCrops cb =
        dense_to_crops(dense.data() + static_cast<std::size_t>(na) * h * w, nb_, h, w);
    const CropSet call = all.view(h, w), a = ca.view(h, w), b = cb.view(h, w);
    for (Metric metric : {Metric::IoU, Metric::IoS})
        for (CountType type : {CountType::F32, CountType::F64}) {
            std::vector<double> out(static_cast<std::size_t>(na) * nb_, -1.0);
            cross_overlaps(a, b, metric, type, out.data());
            int positive = 0;
            for (int i = 0; i < na; ++i)
                for (int j = 0; j < nb_; ++j) {
                    const double want = mask_overlap(call, i, na + j, metric, type);
                    CHECK(out[static_cast<std::size_t>(i) * nb_ + j] == want);
                    positive += want > 0;
                }
            CHECK(positive > 3);
            CHECK(out[2 * nb_ + 0] == 0.0);  // an empty mask of `a` overlaps nothing
            CHECK(out[0 * nb_ + 1] >= 0.0);
        }
    // an empty set gives an empty matrix
    const OwnedCrops none = dense_to_crops(dense.data(), 0, h, w);
    std::vector<double> nothing;
    cross_overlaps(none.view(h, w), b, Metric::IoU, CountType::F32, nothing.data());
}

TEST_CASE("float_threshold narrows a double without undefined behavior past the float range") {
    const double fmax = static_cast<double>(std::numeric_limits<float>::max());
    CHECK(float_threshold(0.5) == 0.5f);
    CHECK(float_threshold(-3.3) == static_cast<float>(-3.3));
    CHECK(float_threshold(fmax) == std::numeric_limits<float>::max());
    CHECK(float_threshold(-fmax) == std::numeric_limits<float>::lowest());
    // between FLT_MAX and the rounding limit the value still rounds to FLT_MAX, as numpy does
    CHECK(float_threshold(std::nextafter(fmax, INFINITY)) == std::numeric_limits<float>::max());
    CHECK(float_threshold(1e39) == INFINITY);
    CHECK(float_threshold(-1e39) == -INFINITY);
    CHECK(float_threshold(1e300) == INFINITY);
    CHECK(float_threshold(3.4028235677973366e38) == INFINITY);  // the rounding tie goes to infinity
    CHECK(float_threshold(std::nextafter(3.4028235677973366e38, 0.0)) ==
          std::numeric_limits<float>::max());
}

TEST_CASE("decode_threshold_crops is not widened by a large value elsewhere in the map") {
    // a 3x3 blob above the threshold, and one huge negative pixel far away: the window stays on the
    // blob
    const int n = 40, out = 400;
    std::vector<float> map(static_cast<std::size_t>(n) * n, -5.0f);
    for (int y = 10; y < 13; ++y)
        for (int x = 10; x < 13; ++x) map[y * n + x] = 5.0f;
    map[0] = -1e9f;
    DecodeGeometry g{n, n, n, n, 0, 0, n, n, out, out};
    const OwnedCrops oc = decode_threshold_crops(map.data(), 1, g, 0.0f, 0);
    check_crops_equal(oc, dense_crops(map, 1, g, 0.0f, 0));
    // a window that reached the corner would still tighten to the blob, so check the window itself
    const ThresholdWindow w = decode_threshold_window(map.data(), g, 0.0f);
    CHECK(w.r0 >= 80);
    CHECK(w.r1 <= 160);
    CHECK(w.c0 >= 80);
    CHECK(w.c1 <= 160);
}

TEST_CASE("the window of a map resized twice holds every set pixel and stays on the object") {
    std::mt19937 rng(17);
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    for (int trial = 0; trial < 1500; ++trial) {
        DecodeGeometry g{};
        g.map_h = pick(1, 14);
        g.map_w = pick(1, 14);
        g.mid_h = pick(1, 45);
        g.mid_w = pick(1, 45);
        g.top = pick(0, g.mid_h - 1);
        g.left = pick(0, g.mid_w - 1);
        g.win_h = pick(1, g.mid_h - g.top);
        g.win_w = pick(1, g.mid_w - g.left);
        g.out_h = pick(1, 60);
        g.out_w = pick(1, 60);
        g.mode = static_cast<Interp>(trial % 5 < 3 ? 0 : trial % 5 - 2);
        // Most pixels are far below the threshold; the others are equal to it or one step away.
        const float thr = std::uniform_real_distribution<float>(-4.0f, 4.0f)(rng);
        std::vector<float> map(static_cast<std::size_t>(g.map_h) * g.map_w, -1e6f);
        for (auto& v : map)
            if (trial % 3 == 0 || pick(0, 5) == 0) {
                v = thr;
                if (trial % 7 == 0) v = std::nextafter(v, pick(0, 1) ? 100.0f : -100.0f);
                if (trial % 7 == 1) v = std::nextafter(v, -100.0f);
            }
        const std::vector<float> value = plain_values(map, 1, g);
        const ThresholdWindow w = decode_threshold_window(map.data(), g, thr);
        INFO("trial " << trial);
        for (std::int32_t r = 0; r < g.out_h; ++r)
            for (std::int32_t c = 0; c < g.out_w; ++c)
                if (value[static_cast<std::size_t>(r) * g.out_w + c] > thr)
                    REQUIRE((r >= w.r0 && r < w.r1 && c >= w.c0 && c < w.c1));
        std::vector<std::uint8_t> dense(value.size());
        for (std::size_t k = 0; k < value.size(); ++k) dense[k] = value[k] > thr;
        REQUIRE(same_crops(decode_threshold_crops(map.data(), 1, g, thr),
                           dense_to_crops(dense.data(), 1, g.out_h, g.out_w)));
    }

    std::vector<float> map(40 * 40, -5.0f);  // a 3 x 3 object in a map resized 40 -> 160 -> 400
    for (int y = 10; y < 13; ++y)
        for (int x = 20; x < 23; ++x) map[y * 40 + x] = 5.0f;
    map[0] = -1e9f;
    const DecodeGeometry g{40, 40, 160, 160, 0, 0, 160, 160, 400, 400};
    const ThresholdWindow w = decode_threshold_window(map.data(), g, 0.0f);
    CHECK((w.r0 >= 80 && w.r1 <= 145 && w.c0 >= 180 && w.c1 <= 245));
}

TEST_CASE("overlap_value counts the union exactly, as supervision 0.33 (a + (b - inter))") {
    // 12,000,001 + 8,000,000 is odd and above 2**24, so float32 would round the sum; the exact
    // union is 16,000,001
    const double got = overlap_value(4000000, 12000001, 8000000, Metric::IoU, CountType::F32);
    CHECK(got == static_cast<double>(4000000.0f / 16000001.0f));
}
