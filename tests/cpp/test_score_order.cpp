#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "buckets.hpp"
#include "score_order.hpp"

using namespace fastpipo;

namespace {

template <typename T>
std::vector<T> make_scores(std::mt19937& gen, std::size_t n, int kind) {
    std::uniform_real_distribution<T> unit(T(-1), T(1));
    std::vector<T> s(n);
    for (std::size_t i = 0; i < n; ++i) {
        s[i] = unit(gen);
        if (kind == 1) s[i] = std::round(s[i] * T(10)) / T(10);  // many ties, both zeros
        if (kind == 2) s[i] = T(0.5);
        if (kind == 3) s[i] *= std::numeric_limits<T>::denorm_min() * T(1000);
        if (kind == 4) s[i] *= std::numeric_limits<T>::max();
        if (kind == 5 && i % 5 == 0) s[i] = i % 2 ? T(0) : -T(0);
        if (kind == 6 && i % 3 == 0)
            s[i] = i % 2 ? std::numeric_limits<T>::infinity() : -std::numeric_limits<T>::infinity();
    }
    return s;
}

template <typename T>
void check_order() {
    std::mt19937 gen(5);
    for (const std::size_t n : {0u, 1u, 2u, 23u, 24u, 31u, 32u, 33u, 63u, 64u, 65u, 257u, 5000u})
        for (int kind = 0; kind < 7; ++kind) {
            const std::vector<T> s = make_scores<T>(gen, n, kind);
            std::vector<int> key(n);  // a second key with ties, so the rank below needs the index
            for (int& k : key) k = static_cast<int>(gen() % 3);
            const auto rank = [&](std::int64_t a, std::int64_t b) {
                if (s[a] != s[b]) return s[a] > s[b];
                if (key[a] != key[b]) return key[a] < key[b];
                return a < b;
            };
            std::vector<std::int64_t> ids(n);  // some of the rows, not in order
            std::iota(ids.begin(), ids.end(), std::int64_t{0});
            std::shuffle(ids.begin(), ids.end(), gen);
            ids.resize(n - n / 4);
            std::vector<std::int64_t> want = ids;
            std::sort(want.begin(), want.end(), rank);
            INFO("n " << n << " kind " << kind);
            REQUIRE(detail::order_by_score(ids, s.data(), rank, ids.size()));
            REQUIRE(ids == want);
        }
}

}  // namespace

TEST_CASE("order_by_score equals a comparison sort by score and rank") {
    check_order<float>();
    check_order<double>();
}

TEST_CASE("order_by_score leaves the order alone when more rows are tied than allowed") {
    std::vector<float> s(400, 0.25f);
    for (std::size_t i = 0; i < 300; ++i) s[i] = static_cast<float>(i);
    std::vector<std::int64_t> ids(400);
    std::iota(ids.begin(), ids.end(), std::int64_t{0});
    const std::vector<std::int64_t> before = ids;
    const auto rank = [&](std::int64_t a, std::int64_t b) {
        return s[a] != s[b] ? s[a] > s[b] : a < b;
    };
    REQUIRE_FALSE(detail::order_by_score(ids, s.data(), rank, 99));
    REQUIRE(ids == before);
    REQUIRE(detail::order_by_score(ids, s.data(), rank, 100));
    REQUIRE(ids.front() == 299);
    REQUIRE(ids[299] == 300);  // 0.25 comes after 1
    REQUIRE(ids[399] == 0);
}

TEST_CASE("stable_score_order keeps the input order of equal values") {
    std::mt19937 gen(6);
    for (const std::size_t n : {0u, 1u, 40u, 700u})
        for (int kind = 0; kind < 7; ++kind) {
            const std::vector<float> s = make_scores<float>(gen, n, kind);
            std::vector<std::uint32_t> down(n), up(n);
            std::iota(down.begin(), down.end(), 0u);
            up = down;
            std::stable_sort(down.begin(), down.end(), [&](auto a, auto b) { return s[a] > s[b]; });
            std::stable_sort(up.begin(), up.end(), [&](auto a, auto b) { return s[a] < s[b]; });
            const auto value = [&](std::size_t i) { return s[i]; };
            REQUIRE(detail::stable_score_order<float>(n, value) == down);
            REQUIRE(detail::stable_score_order<float>(n, value, /*ascending=*/true) == up);
        }
}

TEST_CASE("group_by_class equals a stable sort by class id") {
    std::mt19937 gen(7);
    constexpr std::int64_t lowest = std::numeric_limits<std::int64_t>::min();
    constexpr std::int64_t highest = std::numeric_limits<std::int64_t>::max();
    const std::vector<std::vector<std::int64_t>> palettes = {{0},
                                                             {0, 1, 2, 3},
                                                             {-5, 7, 90},
                                                             {5, 100000, 7},
                                                             {lowest, highest, 0},
                                                             {highest, highest - 1}};
    for (const std::size_t n : {0u, 1u, 9u, 300u, 3000u})
        for (const auto& palette : palettes) {
            std::vector<std::int64_t> cls(n), want(n);
            for (auto& c : cls) c = palette[gen() % palette.size()];
            std::iota(want.begin(), want.end(), std::int64_t{0});
            std::stable_sort(want.begin(), want.end(),
                             [&](std::int64_t a, std::int64_t b) { return cls[a] < cls[b]; });
            REQUIRE(detail::group_by_class(cls.data(), n) == want);
            REQUIRE(detail::make_buckets(cls.data(), n).idx == want);
        }
}
