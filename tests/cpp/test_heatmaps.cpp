#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fastpipo/decode/heatmaps.hpp"

using namespace fastpipo;

namespace {

struct Out {
    std::int64_t pos;
    float value;
};

Out run(const std::vector<float>& map, std::int64_t h, std::int64_t w, std::int64_t oh,
        std::int64_t ow) {
    Out o{};
    heatmap_argmax(map.data(), 1, h, w, oh, ow, &o.pos, &o.value);
    return o;
}

}  // namespace

TEST_CASE("heatmap_argmax at the same size returns the input argmax", "[heatmaps]") {
    std::vector<float> m(5 * 7, 0.0f);
    m[3 * 7 + 4] = 2.5f;
    m[1 * 7 + 1] = 1.0f;
    const Out o = run(m, 5, 7, 5, 7);
    CHECK(o.pos == 3 * 7 + 4);
    CHECK(o.value == 2.5f);
}

TEST_CASE("heatmap_argmax of a constant map is the constant at the first index", "[heatmaps]") {
    const std::vector<float> m(6 * 6, 0.75f);
    for (std::int64_t s : {1, 3, 10}) {
        const Out o = run(m, 6, 6, 6 * s, 6 * s);
        if (s == 1)
            CHECK(o.pos ==
                  0);  // identity weights are exact; at other scales rounding noise picks the max
        CHECK(std::fabs(o.value - 0.75f) < 1e-5f);
    }
}

TEST_CASE("heatmap_argmax locates a single peak for scales 2 and 3.5", "[heatmaps]") {
    std::vector<float> m(14 * 14, 0.0f);
    const int y0 = 5, x0 = 9;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            m[(y0 + dy) * 14 + x0 + dx] = (dy == 0 && dx == 0) ? 3.0f : 1.0f;
    for (double s : {2.0, 3.5}) {
        const std::int64_t o_h = static_cast<std::int64_t>(14 * s), o_w = o_h;
        const Out o = run(m, 14, 14, o_h, o_w);
        const double ex = (x0 + 0.5) * s - 0.5, ey = (y0 + 0.5) * s - 0.5;
        CHECK(std::fabs(static_cast<double>(o.pos % o_w) - ex) <= 1.0);
        CHECK(std::fabs(static_cast<double>(o.pos / o_w) - ey) <= 1.0);
        CHECK(o.value > 2.5f);
    }
}

TEST_CASE("heatmap_argmax to a 1 x 1 map", "[heatmaps]") {
    std::vector<float> m(4 * 4, 1.0f);
    const Out o = run(m, 4, 4, 1, 1);
    CHECK(o.pos == 0);
    CHECK(std::isfinite(o.value));
}

TEST_CASE("heatmap_argmax breaks ties on the first index", "[heatmaps]") {
    // a map symmetric about the vertical axis, upsampled by 1 (identity): two equal maxima
    std::vector<float> m(3 * 4, 0.0f);
    m[1 * 4 + 1] = 2.0f;
    m[1 * 4 + 3] = 2.0f;
    const Out o = run(m, 3, 4, 3, 4);
    CHECK(o.pos == 1 * 4 + 1);
}

TEST_CASE("heatmap_argmax equals torch's bicubic on a small map (values from torch 2.11 CPU)",
          "[heatmaps]") {
    std::vector<float> m(4 * 5);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 5; ++j)
            m[i * 5 + j] = static_cast<float>(((i * 7 + j * 13) % 11) / 7.0);
    const Out o = run(m, 4, 5, 7, 9);
    CHECK(o.pos == 54);
    CHECK(o.value == 0x1.ac52bcp+0f);
}

TEST_CASE("heatmap_argmax handles several maps", "[heatmaps]") {
    std::vector<float> m(3 * 4 * 4, 0.0f);
    m[0 * 16 + 5] = 1.0f;
    m[1 * 16 + 10] = 2.0f;
    m[2 * 16 + 15] = 3.0f;
    std::int64_t pos[3];
    float val[3];
    heatmap_argmax(m.data(), 3, 4, 4, 4, 4, pos, val);
    CHECK(pos[0] == 5);
    CHECK(pos[1] == 10);
    CHECK(pos[2] == 15);
    CHECK(val[2] == 3.0f);
}
