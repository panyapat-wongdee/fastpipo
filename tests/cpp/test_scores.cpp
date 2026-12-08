#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <vector>

#include "fastpipo/decode/scores.hpp"

using namespace fastpipo;

namespace {
// (nc, A) block, class-major: block[c * A + a]
const std::vector<float> kBlock = {
    0.1f, 0.9f, 0.3f, 0.6f,  // class 0
    0.8f, 0.9f, 0.2f, 0.7f,  // class 1
    0.2f, 0.1f, 0.3f, 0.6f,  // class 2
};
}  // namespace

TEST_CASE("scan_channel_major keeps the best class per anchor above the threshold", "[scores]") {
    const auto c = scan_channel_major(kBlock.data(), 3, 4, 0.5f, false);
    REQUIRE(c.anchor == std::vector<std::int64_t>{0, 1, 3});
    REQUIRE(c.cls == std::vector<std::int64_t>{
                         1, 0, 1});  // anchor 1 ties 0.9 / 0.9: first class; anchor 3: 0.7
    REQUIRE(c.score == std::vector<float>{0.8f, 0.9f, 0.7f});
}

TEST_CASE("scan_channel_major takes the first class on a tie and needs a strictly greater score",
          "[scores]") {
    const std::vector<float> b = {0.5f, 0.5f, 0.5f, 0.5f};  // 2 classes, 2 anchors, all equal 0.5
    REQUIRE(scan_channel_major(b.data(), 2, 2, 0.5f, false).anchor.empty());
    const auto c = scan_channel_major(b.data(), 2, 2, 0.4f, false);
    REQUIRE(c.cls == std::vector<std::int64_t>{0, 0});
}

TEST_CASE("scan_channel_major multi-label lists anchor-major then class ascending", "[scores]") {
    const auto c = scan_channel_major(kBlock.data(), 3, 4, 0.5f, true);
    REQUIRE(c.anchor == std::vector<std::int64_t>{0, 1, 1, 3, 3, 3});
    REQUIRE(c.cls == std::vector<std::int64_t>{1, 0, 1, 0, 1, 2});
    REQUIRE(c.score == std::vector<float>{0.8f, 0.9f, 0.9f, 0.6f, 0.7f, 0.6f});
}

TEST_CASE("scan_channel_major ignores rows after the class block and handles A = 0", "[scores]") {
    // the extra rows are not part of the block the caller passes: only num_classes rows are read
    const std::vector<float> b = {0.9f, 0.1f, 5.0f,
                                  5.0f};  // 1 class, 2 anchors, then 2 extra values
    const auto c = scan_channel_major(b.data(), 1, 2, 0.5f, false);
    REQUIRE(c.anchor == std::vector<std::int64_t>{0});
    const auto e = scan_channel_major(b.data(), 1, 0, 0.5f, true);
    REQUIRE(e.anchor.empty());
}
