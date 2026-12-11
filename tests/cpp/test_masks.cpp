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
TEST_CASE("the intrinsic bilinear row kernel gives the baseline bits") {
    using namespace fastpipo::detail;
    if (!(cpu_features().avx2 && cpu_features().fma)) SKIP("no AVX2 and FMA on this CPU");
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> val(-3.0f, 3.0f);
    for (const std::int32_t in : {1, 7, 33}) {
        for (std::int32_t width = 1; width <= 40; ++width) {
            const Axis x = bilinear_axis(in, width);
            std::vector<float> p0(in), p1(in);
            for (auto& v : p0) v = val(rng);
            for (auto& v : p1) v = val(rng);
            const float h1 = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng), h0 = 1.0f - h1;
            for (std::int32_t c0 = 0; c0 < 10 && c0 < width; ++c0) {
                std::vector<float> want(width - c0), got(width - c0);
                for (std::int32_t c = c0; c < width; ++c) {
                    const float top = std::fma(x.l0[c], p0[x.i0[c]], x.l1[c] * p0[x.i1[c]]);
                    const float bot = std::fma(x.l0[c], p1[x.i0[c]], x.l1[c] * p1[x.i1[c]]);
                    want[c - c0] = std::fma(h0, top, h1 * bot);
                }
                fastpipo::masks::bilinear_row_avx2_intrin(p0.data(), p1.data(), h0, h1, x, c0,
                                                          width, got.data());
                INFO("in " << in << " width " << width << " c0 " << c0);
                REQUIRE(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0);
            }
        }
    }
}
#endif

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

TEST_CASE("overlap_value counts the union exactly, as supervision 0.33 (a + (b - inter))") {
    // 12,000,001 + 8,000,000 is odd and above 2**24, so float32 would round the sum; the exact
    // union is 16,000,001
    const double got = overlap_value(4000000, 12000001, 8000000, Metric::IoU, CountType::F32);
    CHECK(got == static_cast<double>(4000000.0f / 16000001.0f));
}
