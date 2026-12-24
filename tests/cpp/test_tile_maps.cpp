// v0.24: the tile map merge against the per-window rule written plainly.

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "fastpipo/algorithms/tile_maps.hpp"

using namespace fastpipo;

namespace {

struct Case {
    std::int64_t H, W, h, w;
    std::vector<std::int64_t> windows;  // x1, y1, x2, y2
    std::size_t t() const { return windows.size() / 4; }
};

Case random_case(std::mt19937& rng) {
    const auto pick = [&](std::int64_t lo, std::int64_t hi) {
        return std::uniform_int_distribution<std::int64_t>(lo, hi)(rng);
    };
    Case c;
    c.H = pick(1, 40);
    c.W = pick(1, 90);
    c.h = pick(1, c.H);
    c.w = pick(1, c.W);
    const std::int64_t t = pick(1, 7);
    for (std::int64_t i = 0; i < t; ++i) {
        const std::int64_t x = pick(0, c.W - c.w), y = pick(0, c.H - c.h);
        c.windows.insert(c.windows.end(), {x, y, x + c.w, y + c.h});
    }
    return c;
}

float weight(const Case& c, std::int64_t y, std::int64_t x) {
    return static_cast<float>(std::min({y + 1, c.h - y, x + 1, c.w - x}));
}

template <typename T>
void check_center(const Case& c, std::mt19937& rng) {
    const std::size_t px = static_cast<std::size_t>(c.h * c.w);
    std::vector<std::vector<T>> maps(c.t(), std::vector<T>(px));
    std::vector<const void*> ptr;
    for (auto& m : maps) {
        for (auto& v : m) v = static_cast<T>(rng());
        ptr.push_back(m.data());
    }
    std::vector<T> want(static_cast<std::size_t>(c.H * c.W), T(0)), got(want), base(want);
    std::vector<float> best(want.size(), 0.0f);
    for (std::size_t i = 0; i < c.t(); ++i)
        for (std::int64_t y = 0; y < c.h; ++y)
            for (std::int64_t x = 0; x < c.w; ++x) {
                const auto at = static_cast<std::size_t>((c.windows[4 * i + 1] + y) * c.W +
                                                         c.windows[4 * i] + x);
                if (weight(c, y, x) > best[at]) {
                    best[at] = weight(c, y, x);
                    want[at] = maps[i][static_cast<std::size_t>(y * c.w + x)];
                }
            }
    tile_maps_center(ptr.data(), sizeof(T), c.windows.data(), c.t(), c.H, c.W, got.data());
    detail::tile_maps_center_baseline(ptr.data(), sizeof(T), c.windows.data(), c.t(), c.H, c.W,
                                      base.data());
    REQUIRE(got == want);
    REQUIRE(base == want);
}

template <typename T>
void check_blend(const Case& c, std::mt19937& rng) {
    const std::size_t px = static_cast<std::size_t>(c.h * c.w);
    std::uniform_real_distribution<T> val(T(-5), T(20));
    std::vector<std::vector<T>> maps(c.t(), std::vector<T>(px));
    std::vector<const T*> ptr;
    for (auto& m : maps) {
        for (auto& v : m) v = val(rng);
        ptr.push_back(m.data());
    }
    const std::size_t n = static_cast<std::size_t>(c.H * c.W);
    std::vector<T> want(n, T(0)), got(n, T(9)), base(n, T(9));
    std::vector<float> sum(n, 0.0f);
    for (std::size_t i = 0; i < c.t(); ++i)
        for (std::int64_t y = 0; y < c.h; ++y)
            for (std::int64_t x = 0; x < c.w; ++x) {
                const auto at = static_cast<std::size_t>((c.windows[4 * i + 1] + y) * c.W +
                                                         c.windows[4 * i] + x);
                const T p = maps[i][static_cast<std::size_t>(y * c.w + x)] *
                            static_cast<T>(weight(c, y, x));
                want[at] = want[at] + p;
                sum[at] = sum[at] + weight(c, y, x);
            }
    for (std::size_t k = 0; k < n; ++k) want[k] = want[k] / static_cast<T>(sum[k]);  // 0 / 0 is NaN
    tile_maps_blend(ptr.data(), c.windows.data(), c.t(), c.H, c.W, got.data());
    detail::tile_maps_blend_baseline(ptr.data(), c.windows.data(), c.t(), c.H, c.W, base.data());
    for (std::size_t k = 0; k < n; ++k) {
        const bool nan = want[k] != want[k];
        REQUIRE((nan ? got[k] != got[k] : std::memcmp(&got[k], &want[k], sizeof(T)) == 0));
        REQUIRE((nan ? base[k] != base[k] : std::memcmp(&base[k], &want[k], sizeof(T)) == 0));
    }
}

}  // namespace

TEST_CASE("tile maps: center and blend follow the per-window rule", "[tile_maps]") {
    std::mt19937 rng(21);
    for (int trial = 0; trial < 300; ++trial) {
        const Case c = random_case(rng);
        INFO("trial " << trial);
        check_center<std::uint8_t>(c, rng);
        check_center<std::uint16_t>(c, rng);
        check_center<std::int32_t>(c, rng);
        check_center<std::uint64_t>(c, rng);
        check_blend<float>(c, rng);
        check_blend<double>(c, rng);
    }
}
