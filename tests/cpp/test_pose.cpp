#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "fastpipo/decode/pose.hpp"

using namespace fastpipo;

TEST_CASE("row_argmax returns the first maximum of each row", "[pose]") {
    const std::vector<float> a = {1.f,  3.f,  3.f,  2.f,   // tie: first
                                  -5.f, -2.f, -9.f, -2.f,  // negative values, tie
                                  7.f,  1.f,  1.f,  1.f};  // first element
    std::vector<std::int64_t> idx(3);
    std::vector<float> val(3);
    row_argmax(a.data(), 3, 4, idx.data(), val.data());
    CHECK(idx == std::vector<std::int64_t>{1, 1, 0});
    CHECK(val == std::vector<float>{3.f, -2.f, 7.f});
}

TEST_CASE("row_argmax with a single column and with doubles", "[pose]") {
    const std::vector<double> a = {4.0, -1.0, 0.0};
    std::vector<std::int64_t> idx(3, 9);
    std::vector<double> val(3);
    row_argmax(a.data(), 3, 1, idx.data(), val.data());
    CHECK(idx == std::vector<std::int64_t>{0, 0, 0});
    CHECK(val == a);
    const std::vector<double> b = {0.25, 0.75, 0.75, 0.5};
    row_argmax(b.data(), 1, 4, idx.data(), val.data());
    CHECK(idx[0] == 1);
    CHECK(val[0] == 0.75);
}

TEST_CASE("row_argmax of zero rows writes nothing", "[pose]") {
    std::int64_t idx = 5;
    float val = 5.f;
    row_argmax(static_cast<const float*>(nullptr), 0, 3, &idx, &val);
    CHECK(idx == 5);
    CHECK(val == 5.f);
}

namespace {

// Independent reference: scipy's reflect extension through the period-2n fold, the symmetric sum in
// scipy's order (centre, then the pairs from the outermost to the nearest), one axis at a time,
// float32 storage between the axes.
std::int64_t fold(std::int64_t i, std::int64_t n) {
    const std::int64_t period = 2 * n;
    std::int64_t t = ((i % period) + period) % period;
    return t >= n ? period - 1 - t : t;
}

std::vector<float> naive_blur(const std::vector<float>& in, std::int64_t h, std::int64_t w,
                              const std::vector<double>& wt) {
    const std::int64_t r = static_cast<std::int64_t>(wt.size()) - 1;
    std::vector<float> a(in.size()), b(in.size());
    for (std::int64_t y = 0; y < h; ++y)
        for (std::int64_t x = 0; x < w; ++x) {
            double acc = static_cast<double>(in[y * w + x]) * wt[0];
            for (std::int64_t j = r; j >= 1; --j)
                acc += (static_cast<double>(in[fold(y - j, h) * w + x]) +
                        static_cast<double>(in[fold(y + j, h) * w + x])) *
                       wt[j];
            a[y * w + x] = static_cast<float>(acc);
        }
    for (std::int64_t y = 0; y < h; ++y)
        for (std::int64_t x = 0; x < w; ++x) {
            double acc = static_cast<double>(a[y * w + x]) * wt[0];
            for (std::int64_t j = r; j >= 1; --j)
                acc += (static_cast<double>(a[y * w + fold(x - j, w)]) +
                        static_cast<double>(a[y * w + fold(x + j, w)])) *
                       wt[j];
            b[y * w + x] = static_cast<float>(acc);
        }
    return b;
}

}  // namespace

TEST_CASE("gaussian_reflect on a 1 x 1 map returns the value times the weight sum", "[pose]") {
    const std::vector<double> wt = {0.5, 0.25, 0.125};  // not normalized on purpose
    const std::vector<float> in = {3.f};
    std::vector<float> out(1);
    gaussian_reflect(in.data(), out.data(), 1, 1, 1, wt.data(), 2);
    // every tap reflects onto the single value: two passes of (w0 + 2 w1 + 2 w2) = 1.25
    CHECK(out[0] == naive_blur(in, 1, 1, wt)[0]);
    CHECK(out[0] == static_cast<float>(static_cast<double>(static_cast<float>(3.0 * 1.25)) * 1.25));
}

TEST_CASE("gaussian_reflect matches the naive reflect loop, radius above the side included",
          "[pose]") {
    const std::vector<double> wt = {0.4, 0.2, 0.1, 0.05, 0.025, 0.0125};  // radius 5
    for (auto [h, w] : {std::pair<int, int>{3, 4}, {64, 48}, {2, 3}, {64, 1}, {1, 7}, {5, 5}}) {
        std::vector<float> in(static_cast<std::size_t>(h * w) * 2);  // two maps
        for (std::size_t i = 0; i < in.size(); ++i)
            in[i] = static_cast<float>((i * 2654435761u) % 1000) / 37.f - 5.f;
        std::vector<float> out(in.size());
        gaussian_reflect(in.data(), out.data(), 2, h, w, wt.data(), 5);
        for (int m = 0; m < 2; ++m) {
            const std::vector<float> one(in.begin() + m * h * w, in.begin() + (m + 1) * h * w);
            const auto want = naive_blur(one, h, w, wt);
            for (int i = 0; i < h * w; ++i)
                REQUIRE(out[static_cast<std::size_t>(m * h * w + i)] == want[i]);
        }
    }
}

TEST_CASE("gaussian_reflect has the bits of the portable loop at every width and radius",
          "[pose]") {
    for (std::size_t radius : {0u, 1u, 5u, 20u}) {
        std::vector<double> wt(radius + 1);
        for (std::size_t j = 0; j <= radius; ++j)
            wt[j] = std::exp(-0.03 * static_cast<double>(j * j)) / 7.3;
        for (std::size_t w : {1u, 3u, 15u, 16u, 17u, 31u, 32u, 48u, 50u})
            for (std::size_t h : {1u, 7u, 64u}) {
                std::vector<float> in(2 * h * w);
                for (std::size_t i = 0; i < in.size(); ++i)
                    in[i] = static_cast<float>((i * 2654435761u) % 100003) / 77777.f - 0.4f;
                std::vector<float> out(in.size()), want(in.size());
                gaussian_reflect(in.data(), out.data(), 2, h, w, wt.data(), radius);
                detail::gaussian_reflect_baseline(in.data(), want.data(), 2, h, w, wt.data(),
                                                  radius);
                REQUIRE(std::memcmp(out.data(), want.data(), out.size() * sizeof(float)) == 0);
            }
    }
}

TEST_CASE("gaussian_reflect with radius 0 is the identity scaled by the weight", "[pose]") {
    const std::vector<double> wt = {1.0};
    const std::vector<float> in = {1.f, -2.f, 3.5f, 4.f};
    std::vector<float> out(4);
    gaussian_reflect(in.data(), out.data(), 1, 2, 2, wt.data(), 0);
    CHECK(out == in);
}

TEST_CASE("row_argmax equals the plain scan on every length, with ties across lanes", "[pose]") {
    for (std::size_t cols : {1u, 2u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 33u, 384u, 513u}) {
        for (int mode = 0; mode < 3; ++mode) {
            const std::size_t rows = 5;
            std::vector<float> a(rows * cols);
            for (std::size_t i = 0; i < a.size(); ++i) {
                const unsigned h = static_cast<unsigned>(i * 2654435761u) >> 7;
                a[i] = mode == 0   ? static_cast<float>(h % 1000) / 7.f - 50.f
                       : mode == 1 ? static_cast<float>(h % 3)    // many ties
                                   : -static_cast<float>(h % 5);  // all <= 0
            }
            std::vector<std::int64_t> idx(rows);
            std::vector<float> val(rows);
            row_argmax(a.data(), rows, cols, idx.data(), val.data());
            for (std::size_t r = 0; r < rows; ++r) {
                std::size_t at = 0;
                for (std::size_t c = 1; c < cols; ++c)
                    if (a[r * cols + c] > a[r * cols + at]) at = c;
                REQUIRE(idx[r] == static_cast<std::int64_t>(at));
                REQUIRE(val[r] == a[r * cols + at]);
            }
        }
    }
}

// ---- row_argmax_finite (v0.20): one pass, first maximum, NaN / inf check ----

namespace {

template <typename T>
std::vector<T> hashed_rows(std::size_t rows, std::size_t cols, int mode) {
    std::vector<T> a(rows * cols);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const unsigned h = static_cast<unsigned>(i * 2654435761u) >> 7;
        a[i] = mode == 0   ? static_cast<T>(h % 1000) / T(7) - T(50)
               : mode == 1 ? static_cast<T>(h % 3)          // many ties
               : mode == 2 ? -static_cast<T>(h % 5) - T(1)  // all negative
                           : (h % 2 ? T(0) : -T(0));        // zeros of both signs
    }
    return a;
}

// Both entry points (the dispatched one and the baseline loop) against the plain scan.
template <typename T>
void check_fused(const std::vector<T>& a, std::size_t rows, std::size_t cols) {
    std::vector<std::int64_t> idx(rows), idx_base(rows);
    std::vector<T> val(rows), val_base(rows);
    REQUIRE(row_argmax_finite(a.data(), rows, cols, idx.data(), val.data()));
    REQUIRE(
        detail::row_argmax_finite_baseline(a.data(), rows, cols, idx_base.data(), val_base.data()));
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t at = 0;
        for (std::size_t c = 1; c < cols; ++c)
            if (a[r * cols + c] > a[r * cols + at]) at = c;
        REQUIRE(idx[r] == static_cast<std::int64_t>(at));
        REQUIRE(idx_base[r] == static_cast<std::int64_t>(at));
        // the value is the element at the index, bit for bit (the sign of a zero included)
        REQUIRE(std::memcmp(&val[r], &a[r * cols + at], sizeof(T)) == 0);
        REQUIRE(std::memcmp(&val_base[r], &a[r * cols + at], sizeof(T)) == 0);
    }
}

}  // namespace

TEST_CASE("row_argmax_finite equals the plain scan on every length, ties and signed zeros",
          "[pose]") {
    for (std::size_t cols : {1u, 2u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 33u, 384u, 513u}) {
        for (int mode = 0; mode < 4; ++mode) {
            check_fused(hashed_rows<float>(5, cols, mode), 5, cols);
            check_fused(hashed_rows<double>(5, cols, mode), 5, cols);
        }
    }
    // the first maximum sits in a later lane than an equal maximum of an earlier lane's later chunk
    std::vector<float> a(64, 0.f);
    a[37] = 5.f;  // lane 5 of chunk 2
    a[18] = 5.f;  // lane 2 of chunk 1: first
    check_fused(a, 1, 64);
}

TEST_CASE("row_argmax_finite rejects NaN and both infinities at any position", "[pose]") {
    const std::size_t rows = 3, cols = 37;
    for (const std::size_t pos : {std::size_t{0}, std::size_t{55}, rows * cols - 1}) {
        for (const float bad :
             {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity()}) {
            std::vector<float> a = hashed_rows<float>(rows, cols, 0);
            a[pos] = bad;
            std::vector<std::int64_t> idx(rows);
            std::vector<float> val(rows);
            REQUIRE_FALSE(row_argmax_finite(a.data(), rows, cols, idx.data(), val.data()));
            REQUIRE_FALSE(
                detail::row_argmax_finite_baseline(a.data(), rows, cols, idx.data(), val.data()));
            std::vector<double> d(a.begin(), a.end());
            std::vector<double> dval(rows);
            REQUIRE_FALSE(row_argmax_finite(d.data(), rows, cols, idx.data(), dval.data()));
        }
    }
    std::int64_t idx = 5;
    float val = 5.f;
    REQUIRE(row_argmax_finite(static_cast<const float*>(nullptr), 0, 3, &idx, &val));
    CHECK(idx == 5);
}

TEST_CASE("row_argmax: the AVX2 path and the baseline loop agree, infinities included", "[pose]") {
    for (std::size_t cols : {1u, 3u, 8u, 31u, 32u, 33u, 384u, 1000u}) {
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<float> a = hashed_rows<float>(4, cols, mode);
            if (mode == 0 && cols > 2) {
                a[1] = std::numeric_limits<float>::infinity();
                a[cols + 2] = -std::numeric_limits<float>::infinity();
            }
            std::vector<std::int64_t> i1(4), i2(4);
            std::vector<float> v1(4), v2(4);
            row_argmax(a.data(), 4, cols, i1.data(), v1.data());
            detail::row_argmax_baseline(a.data(), 4, cols, i2.data(), v2.data());
            REQUIRE(i1 == i2);
            REQUIRE(v1 == v2);
            std::vector<double> d(a.begin(), a.end());
            std::vector<double> w1(4), w2(4);
            row_argmax(d.data(), 4, cols, i1.data(), w1.data());
            detail::row_argmax_baseline(d.data(), 4, cols, i2.data(), w2.data());
            REQUIRE(i1 == i2);
            REQUIRE(w1 == w2);
        }
    }
}

TEST_CASE("gaussian_reflect_at reads the pixels of the whole blurred map", "[pose]") {
    std::mt19937 rng(4);
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    for (int trial = 0; trial < 200; ++trial) {
        const std::size_t maps = static_cast<std::size_t>(pick(1, 4)),
                          h = static_cast<std::size_t>(pick(1, 20)),
                          w = static_cast<std::size_t>(pick(1, 20)),
                          radius = static_cast<std::size_t>(pick(0, 12));
        std::vector<double> wt(radius + 1);
        for (std::size_t j = 0; j <= radius; ++j)
            wt[j] = std::exp(-0.1 * static_cast<double>(j * j)) / 3.1;
        std::vector<float> in(maps * h * w), whole(in.size());
        for (auto& v : in) v = pick(0, 5) == 0 ? -0.0f : static_cast<float>(pick(-999, 999)) / 77.f;
        gaussian_reflect(in.data(), whole.data(), maps, h, w, wt.data(), radius);
        std::vector<std::int64_t> at;
        for (int q = 0; q < 60; ++q) {  // runs of one map with many rows, and jumps between maps
            const std::int64_t m =
                q % 9 && q % 11 ? at[at.size() - 3] : pick(0, static_cast<int>(maps) - 1);
            at.insert(at.end(),
                      {m, pick(0, static_cast<int>(h) - 1), pick(0, static_cast<int>(w) - 1)});
        }
        std::vector<float> got(60);
        gaussian_reflect_at(in.data(), h, w, wt.data(), radius, at.data(), 60, got.data());
        for (std::size_t q = 0; q < 60; ++q) {
            const float want = whole[(static_cast<std::size_t>(at[3 * q]) * h +
                                      static_cast<std::size_t>(at[3 * q + 1])) *
                                         w +
                                     static_cast<std::size_t>(at[3 * q + 2])];
            INFO("trial " << trial << " point " << q);
            REQUIRE(std::memcmp(&got[q], &want, sizeof(float)) == 0);
        }
    }
}

TEST_CASE("flip_average mirrors the rows, exchanges the joints and shifts", "[pose]") {
    const std::vector<double> maps = {1, 2, 3, 0, 0, 0}, flipped = {0, 0, 0, 10, 20, 30};
    const std::vector<std::int64_t> partner = {1, 0};
    const FlipShape shape{1, 2, 1, 3};
    std::vector<double> out(6);
    REQUIRE(
        flip_average(maps.data(), flipped.data(), shape, partner.data(), true, false, out.data()));
    CHECK(out == std::vector<double>{15.5, 11, 6.5, 0, 0, 0});
    REQUIRE(
        flip_average(maps.data(), flipped.data(), shape, partner.data(), true, true, out.data()));
    CHECK(out == std::vector<double>{15.5, 16, 11.5, 0, 0, 0});
    REQUIRE(
        flip_average(maps.data(), flipped.data(), shape, partner.data(), false, false, out.data()));
    CHECK(out == std::vector<double>{5.5, 11, 16.5, 0, 0, 0});
    std::vector<double> bad = flipped;
    bad[4] = std::numeric_limits<double>::infinity();
    CHECK_FALSE(
        flip_average(maps.data(), bad.data(), shape, partner.data(), true, false, out.data()));
}
