#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "fastpipo/algorithms/row_tools.hpp"

using namespace fastpipo;

namespace {
using Ids = std::vector<std::int64_t>;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
}  // namespace

TEST_CASE("rows_in_unit_range accepts only ordered boxes in [0, 1] with finite scores",
          "[row_tools]") {
    const std::vector<double> good = {0.0, 0.1, 0.5, 1.0}, score = {0.3};
    CHECK(rows_in_unit_range(good.data(), score.data(), 1, 2));
    for (const std::vector<double>& bad :
         {std::vector<double>{0.5, 0.1, 0.2, 1.0}, std::vector<double>{0.0, 0.1, 0.5, 1.1},
          std::vector<double>{-0.1, 0.1, 0.5, 1.0}, std::vector<double>{0.0, 0.1, 0.0, 1.0},
          std::vector<double>{0.0, kNan, 0.5, 1.0}})
        CHECK_FALSE(rows_in_unit_range(bad.data(), score.data(), 1, 2));
    CHECK_FALSE(rows_in_unit_range(good.data(), &kNan, 1, 2));
}

TEST_CASE("first_seen_codes numbers the classes as they appear", "[row_tools]") {
    const Ids ids = {7, -3, 7, 0, -3, std::numeric_limits<std::int64_t>::min()};
    const ClassCodes c = first_seen_codes(ids.data(), ids.size());
    CHECK(c.codes == Ids{0, 1, 0, 2, 1, 3});
    CHECK(c.classes == Ids{7, -3, 0, std::numeric_limits<std::int64_t>::min()});
    CHECK(first_seen_codes(nullptr, 0).classes.empty());
}

TEST_CASE("largest_first is the head of a stable descending sort", "[row_tools]") {
    const std::vector<float> s = {0.5f, 0.9f, -0.0f, 0.9f, 0.0f, 0.5f};
    CHECK(largest_first(s.data(), s.size(), 4) == Ids{1, 3, 0, 5});
    CHECK(largest_first(s.data(), s.size(), 99) == Ids{1, 3, 0, 5, 2, 4});
}

TEST_CASE("take_groups reorders the groups of a CSR", "[row_tools]") {
    const Ids indptr = {0, 2, 2, 5}, indices = {4, 1, 0, 3, 2}, order = {2, 0, 1};
    const RowGroups g = take_groups(indptr.data(), 3, indices.data(), 5, order.data(), 3);
    CHECK(g.indptr == Ids{0, 3, 5, 5});
    CHECK(g.indices == Ids{0, 3, 2, 4, 1});
    const Ids bad = {3};
    CHECK_THROWS_AS(take_groups(indptr.data(), 3, indices.data(), 5, bad.data(), 1),
                    std::invalid_argument);
}
