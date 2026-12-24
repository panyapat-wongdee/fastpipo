#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "fastpipo/algorithms/tile_fragments.hpp"

using namespace fastpipo;

namespace {

// Two windows of a 100 x 50 image: (0, 0, 60, 50) and (40, 0, 100, 50).
const std::vector<float> kWindows = {0, 0, 60, 50, 40, 0, 100, 50};

std::vector<std::uint8_t> fragments(const std::vector<float>& extents,
                                    const std::vector<std::int64_t>& own, float w = 100,
                                    float h = 50) {
    std::vector<std::uint8_t> out(own.size(), 7);
    tile_fragments(extents.data(), own.data(), own.size(), kWindows.data(), 2, w, h, out.data());
    return out;
}

}  // namespace

TEST_CASE("tile_fragments: a box cut by the interior edge and seen whole by the neighbor",
          "[tile_fragments]") {
    // x 45..60 touches the right edge of window 0 (60 - 2 <= 60) and sits inside window 1 (42 <
    // 45).
    REQUIRE(fragments({45, 10, 60, 20}, {0}) == std::vector<std::uint8_t>{1});
}

TEST_CASE("tile_fragments: the same box at the image border is not a fragment",
          "[tile_fragments]") {
    // window 1's right edge is the image border: the box touches only a border.
    REQUIRE(fragments({90, 10, 100, 20}, {1}) == std::vector<std::uint8_t>{0});
}

TEST_CASE("tile_fragments: an object larger than both windows is not a fragment",
          "[tile_fragments]") {
    REQUIRE(fragments({1, 1, 99, 49}, {0}) == std::vector<std::uint8_t>{0});
}

TEST_CASE("tile_fragments: equality at wx1 + 2 counts as touching and as not clear",
          "[tile_fragments]") {
    // window 1 starts at x = 40; a box of window 1 with x1 = 42 touches (<=) the interior edge.
    // Window 0 holds x 40..60 clear of its edge? Its right edge is 60 - 2 = 58 > x2 = 50: yes, but
    // 42 is not strictly greater than 40 + 2 for window 1 itself, so only window 0 can see it.
    REQUIRE(fragments({42, 10, 50, 20}, {1}) == std::vector<std::uint8_t>{1});
    // x2 = 58 is not strictly below window 0's 58: no window sees it clear (window 1: 42 < 41
    // false).
    REQUIRE(fragments({41, 10, 58, 20}, {1}) == std::vector<std::uint8_t>{0});
}

TEST_CASE("tile_fragments: float32 rounding of the + 2", "[tile_fragments]") {
    // 2^24 + 1 is not representable: 16777216 + 2 = 16777218 exactly, but the window below uses
    // 16777217 -> 16777216 in float32, so 16777219 - 2 stays exact and the order is decided in
    // float32.
    const float big = 16777216.0f;
    const std::vector<float> win = {big + 1.0f, 0, big + 100.0f, 10, 0, 0, big * 2.0f, 10};
    const std::vector<float> ext = {big + 1.0f, 1, big + 50.0f, 2};
    std::uint8_t out = 7;
    const std::int64_t own = 0;
    tile_fragments(ext.data(), &own, 1, win.data(), 2, big * 2.0f, 10, &out);
    // x1 <= wx1 + 2: wx1 = 16777216 (rounded), + 2 = 16777218 >= x1 -> candidate; window 1
    // (0..2^25) is the border on x and y, so it sees the box clear -> fragment.
    REQUIRE(out == 1);
}

TEST_CASE("tile_fragments: n = 0 and t = 0", "[tile_fragments]") {
    tile_fragments(nullptr, nullptr, 0, nullptr, 0, 10, 10, nullptr);
    SUCCEED();
}

TEST_CASE("tile_fragments: bad indices and non-finite values throw", "[tile_fragments]") {
    std::uint8_t out = 0;
    const std::vector<float> e = {1, 1, 2, 2};
    const std::int64_t bad = 2;
    REQUIRE_THROWS_AS(tile_fragments(e.data(), &bad, 1, kWindows.data(), 2, 100, 50, &out),
                      std::invalid_argument);
    const std::int64_t neg = -1;
    REQUIRE_THROWS_AS(tile_fragments(e.data(), &neg, 1, kWindows.data(), 2, 100, 50, &out),
                      std::invalid_argument);
    const std::vector<float> nan = {std::numeric_limits<float>::quiet_NaN(), 1, 2, 2};
    const std::int64_t ok = 0;
    REQUIRE_THROWS_AS(tile_fragments(nan.data(), &ok, 1, kWindows.data(), 2, 100, 50, &out),
                      std::invalid_argument);
}

TEST_CASE("lone_fragments: no kept rows restores everything", "[tile_fragments]") {
    const std::vector<float> e = {0, 0, 10, 10, 20, 20, 30, 30};
    const std::vector<float> off = {0, 0};
    const std::vector<std::int64_t> lone = {0, 1};
    std::vector<std::uint8_t> out(2, 7);
    lone_fragments(e.data(), off.data(), 2, lone.data(), 2, nullptr, 0, out.data());
    REQUIRE(out == std::vector<std::uint8_t>{1, 1});
}

TEST_CASE("lone_fragments: exactly half covered is restored, more is not", "[tile_fragments]") {
    // row 0 is the fragment (10 x 10 = 100); row 1 covers x 0..5 (half), row 2 covers x 0..6.
    const std::vector<float> e = {0, 0, 10, 10, 0, 0, 5, 10, 0, 0, 6, 10};
    const std::vector<float> off = {0, 0, 0};
    const std::int64_t lone = 0;
    std::uint8_t out = 7;
    const std::int64_t k1 = 1, k2 = 2;
    lone_fragments(e.data(), off.data(), 3, &lone, 1, &k1, 1, &out);
    REQUIRE(out == 1);
    lone_fragments(e.data(), off.data(), 3, &lone, 1, &k2, 1, &out);
    REQUIRE(out == 0);
}

TEST_CASE("lone_fragments: a kept box of another class does not cover", "[tile_fragments]") {
    const std::vector<float> e = {0, 0, 10, 10, 0, 0, 10, 10};
    const std::vector<float> off = {0, 21};  // different class offsets move the extents apart
    const std::int64_t lone = 0, kept = 1;
    std::uint8_t out = 7;
    lone_fragments(e.data(), off.data(), 2, &lone, 1, &kept, 1, &out);
    REQUIRE(out == 1);
}

TEST_CASE("lone_fragments: an infinite offset against itself never covers", "[tile_fragments]") {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> e = {0, 0, 10, 10, 0, 0, 10, 10};
    const std::vector<float> off = {inf, inf};
    const std::int64_t lone = 0, kept = 1;
    std::uint8_t out = 7;
    lone_fragments(e.data(), off.data(), 2, &lone, 1, &kept, 1, &out);
    REQUIRE(out == 1);
}

TEST_CASE("lone_fragments: f = 0, k = 0 and bad indices", "[tile_fragments]") {
    lone_fragments(nullptr, nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
    const std::vector<float> e = {0, 0, 1, 1};
    const std::vector<float> off = {0};
    const std::int64_t bad = 1;
    std::uint8_t out = 0;
    REQUIRE_THROWS_AS(lone_fragments(e.data(), off.data(), 1, &bad, 1, nullptr, 0, &out),
                      std::invalid_argument);
    const std::int64_t zero = 0;
    REQUIRE_THROWS_AS(lone_fragments(e.data(), off.data(), 1, &zero, 1, &bad, 1, &out),
                      std::invalid_argument);
}

TEST_CASE("lone_fragments: every size and odd box equals the test of each pair",
          "[tile_fragments]") {
    std::mt19937 rng(4);
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    constexpr float kInf = std::numeric_limits<float>::infinity();
    // NaN of either side is the result, as in torch
    const auto lesser = [](float a, float b) {
        return std::isnan(a) || std::isnan(b) ? NAN : std::min(a, b);
    };
    const auto greater = [](float a, float b) {
        return std::isnan(a) || std::isnan(b) ? NAN : std::max(a, b);
    };
    std::size_t covered = 0, total = 0;
    for (int trial = 0; trial < 500; ++trial) {
        const std::size_t f = static_cast<std::size_t>(pick(0, 60)),
                          k = static_cast<std::size_t>(pick(0, 90)), n = f + k;
        std::vector<float> e, off;
        for (std::size_t i = 0; i < n; ++i) {
            const float x = static_cast<float>(pick(0, 200)) / 4,
                        y = static_cast<float>(pick(0, 800)) / 4;
            float w = static_cast<float>(pick(1, 80)) / 4, h = static_cast<float>(pick(1, 80)) / 4;
            if (trial % 4 == 1 && pick(0, 9) == 0) w = -w;  // inverted
            if (trial % 4 == 1 && pick(0, 9) == 0) h = -h;
            if (trial % 4 == 2 && pick(0, 9) == 0) h = pick(0, 1) ? 0.0f : 1e9f;  // empty, tall
            if (trial % 4 == 2 && pick(0, 30) == 0) w = std::numeric_limits<float>::max();
            e.insert(e.end(), {x, y, x + w, y + h});
            float o = static_cast<float>(pick(0, 2)) * 1000.0f;
            if (trial % 4 == 3 && pick(0, 9) == 0) o = pick(0, 1) ? kInf : -kInf;
            off.push_back(o);
        }
        std::vector<std::int64_t> perm(n);
        for (std::size_t i = 0; i < n; ++i) perm[i] = static_cast<std::int64_t>(i);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<std::uint8_t> want(f), got(f, 7);
        for (std::size_t i = 0; i < f; ++i) {
            const auto a = static_cast<std::size_t>(perm[i]);
            float p[4];
            for (int c = 0; c < 4; ++c) p[c] = e[4 * a + c] + off[a];
            const float half = ((p[2] - p[0]) * (p[3] - p[1])) / 2.0f;
            bool cover = false;
            for (std::size_t j = f; j < n; ++j) {
                const auto b = static_cast<std::size_t>(perm[j]);
                float q[4];
                for (int c = 0; c < 4; ++c) q[c] = e[4 * b + c] + off[b];
                const float w = greater(lesser(p[2], q[2]) - greater(p[0], q[0]), 0.0f);
                const float h = greater(lesser(p[3], q[3]) - greater(p[1], q[1]), 0.0f);
                cover = cover || w * h > half;
            }
            want[i] = cover ? 0 : 1;
            covered += cover;
            ++total;
        }
        lone_fragments(e.data(), off.data(), n, perm.data(), f, perm.data() + f, k, got.data());
        INFO("trial " << trial << " f " << f << " k " << k);
        REQUIRE(got == want);
    }
    CHECK(covered > total / 20);
    CHECK(covered < total);
}
