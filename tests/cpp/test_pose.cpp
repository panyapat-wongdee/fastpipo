#include <catch2/catch_test_macros.hpp>
#include <cstdint>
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
