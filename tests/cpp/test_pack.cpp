#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "fastpipo/preprocess/pack.hpp"

using namespace fastpipo::preprocess;

namespace {

// 2 x 3 image, 3 channels (R, G, B), value = 10 * (y * 3 + x) + channel.
std::vector<std::uint8_t> make_image() {
    std::vector<std::uint8_t> img(2 * 3 * 3);
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 3; ++x)
            for (int c = 0; c < 3; ++c)
                img[(y * 3 + x) * 3 + c] = static_cast<std::uint8_t>(10 * (y * 3 + x) + c);
    return img;
}

PackParams rgb_to_bgr_params(bool nchw) {
    PackParams p;
    p.out_channels = 3;
    p.src_channel[0] = 2;
    p.src_channel[1] = 1;
    p.src_channel[2] = 0;
    for (int k = 0; k < 3; ++k) {
        p.divisor[k] = 255.f;
        p.mean[k] = 0.5f;
        p.stdv[k] = 0.25f;
    }
    p.nchw = nchw;
    return p;
}

float ref(std::uint8_t v) {
    return (static_cast<float>(v) / 255.f - 0.5f) / 0.25f;
}

}  // namespace

TEST_CASE("pack NCHW: channel swap, normalize and pad") {
    const auto img = make_image();
    const float pad[3] = {-1.f, -2.f, -3.f};
    std::vector<float> out(3 * 4 * 5, 99.f);
    pack<std::uint8_t, float>(img.data(), 9, 3, 1, 2, 3, out.data(), 4, 5, 1, 1, pad,
                              rgb_to_bgr_params(true));
    for (int k = 0; k < 3; ++k)
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 5; ++x) {
                const float got = out[(k * 4 + y) * 5 + x];
                const bool inside = y >= 1 && y < 3 && x >= 1 && x < 4;
                if (inside) {
                    const int i = (y - 1) * 3 + (x - 1);
                    REQUIRE(got == ref(static_cast<std::uint8_t>(10 * i + (2 - k))));
                } else {
                    REQUIRE(got == pad[k]);
                }
            }
}

TEST_CASE("pack NHWC matches NCHW") {
    const auto img = make_image();
    const float pad[3] = {-1.f, -2.f, -3.f};
    std::vector<float> a(3 * 4 * 5), b(3 * 4 * 5);
    pack<std::uint8_t, float>(img.data(), 9, 3, 1, 2, 3, a.data(), 4, 5, 1, 1, pad,
                              rgb_to_bgr_params(true));
    pack<std::uint8_t, float>(img.data(), 9, 3, 1, 2, 3, b.data(), 4, 5, 1, 1, pad,
                              rgb_to_bgr_params(false));
    for (int k = 0; k < 3; ++k)
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 5; ++x) REQUIRE(a[(k * 4 + y) * 5 + x] == b[(y * 5 + x) * 3 + k]);
}

TEST_CASE("pack gray replication") {
    const std::uint8_t g[4] = {0, 85, 170, 255};
    PackParams p;
    p.out_channels = 3;
    p.src_channel[0] = p.src_channel[1] = p.src_channel[2] = 0;
    for (int k = 0; k < 3; ++k) p.divisor[k] = 255.f;
    const float pad[3] = {0.f, 0.f, 0.f};
    std::vector<float> out(3 * 2 * 2);
    pack<std::uint8_t, float>(g, 2, 1, 1, 2, 2, out.data(), 2, 2, 0, 0, pad, p);
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < 4; ++i) REQUIRE(out[k * 4 + i] == static_cast<float>(g[i]) / 255.f);
}

TEST_CASE("pack quantize to int8 clamps and rounds half to even") {
    const float f[3] = {1.5f, 0.5f / 128.f, -3.f};
    PackParams p;
    p.out_channels = 1;
    p.src_channel[0] = 0;
    p.quantize = true;
    p.q_scale = 1.f / 128.f;
    p.q_zero_point = 0;
    const std::int8_t pad[1] = {0};
    std::vector<std::int8_t> out(3);
    pack<float, std::int8_t>(f, 3, 1, 1, 1, 3, out.data(), 1, 3, 0, 0, pad, p);
    REQUIRE(out[0] == 127);
    REQUIRE(out[1] == 0);
    REQUIRE(out[2] == -128);
}

TEST_CASE("pack unquantized uint8 casts the value") {
    const std::uint8_t src[2] = {7, 200};
    PackParams p;
    p.out_channels = 1;
    p.src_channel[0] = 0;
    const std::uint8_t pad[1] = {114};
    std::vector<std::uint8_t> out(4);
    pack<std::uint8_t, std::uint8_t>(src, 2, 1, 1, 1, 2, out.data(), 1, 4, 0, 1, pad, p);
    REQUIRE(out[0] == 114);
    REQUIRE(out[1] == 7);
    REQUIRE(out[2] == 200);
    REQUIRE(out[3] == 114);
}

TEST_CASE("float_to_half") {
    REQUIRE(float_to_half(0.f) == 0x0000);
    REQUIRE(float_to_half(-0.f) == 0x8000);
    REQUIRE(float_to_half(1.f) == 0x3c00);
    REQUIRE(float_to_half(65504.f) == 0x7bff);
    REQUIRE(float_to_half(65520.f) == 0x7c00);  // rounds up to inf
    REQUIRE(float_to_half(65519.f) == 0x7bff);
    REQUIRE(float_to_half(1e-8f) == 0x0000);  // below half of the smallest subnormal (2^-25)
    REQUIRE(float_to_half(6e-8f) == 0x0001);  // smallest subnormal is 2^-24 ~ 5.96e-8
    REQUIRE(float_to_half(std::numeric_limits<float>::infinity()) == 0x7c00);
    REQUIRE((float_to_half(std::nanf("")) & 0x7c00) == 0x7c00);
    REQUIRE((float_to_half(std::nanf("")) & 0x03ff) != 0);
}

namespace {
float half_to_float(std::uint16_t h) {
    const int e = (h >> 10) & 0x1f;
    const int m = h & 0x3ff;
    float v = e == 0 ? std::ldexp(static_cast<float>(m), -24)
                     : std::ldexp(static_cast<float>(m | 0x400), e - 25);
    return (h & 0x8000) ? -v : v;
}
}  // namespace

TEST_CASE("float_to_half round-trips every finite half and rounds midpoints to even") {
    for (std::uint32_t h = 0; h < 0x7c00; ++h) {  // finite non-negative halves
        const float a = half_to_float(static_cast<std::uint16_t>(h));
        REQUIRE(float_to_half(a) == h);
        REQUIRE(float_to_half(-a) == (h | 0x8000u));
        if (h + 1 < 0x7c00) {
            const float b = half_to_float(static_cast<std::uint16_t>(h + 1));
            const float mid = (a + b) / 2;  // exact in float32
            const std::uint16_t even =
                (h % 2 == 0) ? static_cast<std::uint16_t>(h) : static_cast<std::uint16_t>(h + 1);
            REQUIRE(float_to_half(mid) == even);
            REQUIRE(float_to_half(std::nextafter(mid, b)) ==
                    h + 1);  // just above the midpoint rounds up
            REQUIRE(float_to_half(std::nextafter(mid, a)) == h);  // just below rounds down
        }
    }
    REQUIRE(float_to_half(65520.f) ==
            0x7c00);  // the midpoint above 65504 rounds to even, which is inf
    REQUIRE(float_to_half(-65520.f) == 0xfc00);
}

namespace {

template <class Out>
std::vector<Out> pack_row(const std::vector<float>& vals, bool quantize, bool simd) {
    PackParams p;
    p.out_channels = 1;
    p.src_channel[0] = 0;
    p.quantize = quantize;
    p.q_scale = 1.f;
    p.q_zero_point = 0;
    const Out pad[1] = {0};
    const int w = static_cast<int>(vals.size());
    std::vector<Out> out(vals.size());
    const bool prev = detail::simd_enabled();
    detail::simd_enabled() = simd;
    pack<float, Out>(vals.data(), w, 1, 1, 1, w, out.data(), 1, w, 0, 0, pad, p);
    detail::simd_enabled() = prev;
    return out;
}

template <class Out>
Out clamp_ref(float v, bool quantize) {
    const float lo = static_cast<float>(std::numeric_limits<Out>::min());
    const float hi = static_cast<float>(std::numeric_limits<Out>::max());
    if (std::isnan(v)) return std::numeric_limits<Out>::min();
    if (quantize) v = std::rint(v);
    v = std::min(std::max(v, lo), hi);
    return static_cast<Out>(v);
}

}  // namespace

TEST_CASE("pack clamps out-of-range and NaN the same on every path", "[pack]") {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> vals = {-1e9f, -1.f, 0.f,  127.5f, 255.f, 300.f, 1e9f,  nan,
                               inf,   -inf, 2.5f, 3.5f,   -0.5f, 127.f, 128.f, 254.9f};
    for (bool quantize : {false, true}) {
        for (bool simd : {false, true}) {
            const auto u = pack_row<std::uint8_t>(vals, quantize, simd);
            const auto s = pack_row<std::int8_t>(vals, quantize, simd);
            for (std::size_t i = 0; i < vals.size(); ++i) {
                INFO("value " << vals[i] << " quantize " << quantize << " simd " << simd);
                REQUIRE(u[i] == clamp_ref<std::uint8_t>(vals[i], quantize));
                REQUIRE(s[i] == clamp_ref<std::int8_t>(vals[i], quantize));
            }
        }
    }
}

TEST_CASE("pack float64 arithmetic: the table is the double expression rounded once", "[pack]") {
    std::vector<std::uint8_t> img(256);
    for (int v = 0; v < 256; ++v) img[v] = static_cast<std::uint8_t>(v);
    // rtmlib 0.0.16 RTMPose constants, channel 0
    constexpr double mean = 123.675, stdv = 58.395;
    PackParams p;
    p.out_channels = 1;
    p.src_channel[0] = 0;
    p.mean[0] = static_cast<float>(mean);
    p.stdv[0] = static_cast<float>(stdv);
    p.f64_arith = true;
    p.divisor64[0] = 1.0;
    p.mean64[0] = mean;
    p.stdv64[0] = stdv;
    const float pad[1] = {0.f};
    std::vector<float> got(256), f32(256);
    pack<std::uint8_t, float>(img.data(), 256, 1, 1, 1, 256, got.data(), 1, 256, 0, 0, pad, p);
    p.f64_arith = false;
    pack<std::uint8_t, float>(img.data(), 256, 1, 1, 1, 256, f32.data(), 1, 256, 0, 0, pad, p);
    int differs = 0;
    for (int v = 0; v < 256; ++v) {
        const float want = static_cast<float>((static_cast<double>(v) / 1.0 - mean) / stdv);
        REQUIRE(got[v] == want);
        differs += got[v] != f32[v];
    }
    REQUIRE(differs > 0);
}

TEST_CASE("pack float64 arithmetic is rejected for input and output types it does not cover",
          "[pack]") {
    const std::vector<std::uint16_t> img16 = {1, 2};
    const std::vector<std::uint8_t> img8 = {1, 2};
    PackParams p;
    p.out_channels = 1;
    p.f64_arith = true;
    const float padf[1] = {0.f};
    const std::uint16_t padh[1] = {0};
    std::vector<float> outf(2);
    std::vector<std::uint16_t> outh(2);
    CHECK_THROWS_AS(
        (pack<std::uint16_t, float>(img16.data(), 2, 1, 1, 1, 2, outf.data(), 1, 2, 0, 0, padf, p)),
        std::invalid_argument);
    CHECK_THROWS_AS((pack<std::uint8_t, std::uint16_t>(img8.data(), 2, 1, 1, 1, 2, outh.data(), 1,
                                                       2, 0, 0, padh, p)),
                    std::invalid_argument);
    CHECK_NOTHROW(
        (pack<std::uint8_t, float>(img8.data(), 2, 1, 1, 1, 2, outf.data(), 1, 2, 0, 0, padf, p)));
}
