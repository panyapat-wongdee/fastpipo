#include <catch2/catch_test_macros.hpp>
#include <cstdint>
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
