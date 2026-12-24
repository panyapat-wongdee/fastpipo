// v0.24: the vectorized rows of box_iou_matrix against HbbGeometry::metric_sv, bit for bit.

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "fastpipo/algorithms/pairwise.hpp"
#include "fastpipo/geometry/hbb.hpp"

using namespace fastpipo;

namespace {

// Overlapping, touching, empty, inverted and repeated boxes, signed zeros and huge coordinates.
template <typename T>
std::vector<T> boxes(std::size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<double> at(-20.0, 60.0), size(-3.0, 40.0);
    std::vector<T> b;
    for (std::size_t i = 0; i < n; ++i) {
        double x = at(rng), y = at(rng), w = size(rng), h = size(rng);
        if (i % 3 == 0) x = std::round(x / 10) * 10, y = std::round(y / 10) * 10, w = h = 10;
        if (i % 11 == 0) w = 0;
        if (i % 13 == 0) x = -0.0, w = 0.0;
        if (i % 17 == 0)
            x = y = -std::numeric_limits<T>::max() / 2, w = h = std::numeric_limits<T>::max();
        b.insert(b.end(), {static_cast<T>(x), static_cast<T>(y), static_cast<T>(x + w),
                           static_cast<T>(y + h)});
    }
    return b;
}

template <typename T>
void check(std::size_t n, std::size_t m, std::mt19937& rng) {
    const std::vector<T> a = boxes<T>(n, rng), b = boxes<T>(m, rng);
    std::vector<T> all(a);
    all.insert(all.end(), b.begin(), b.end());
    const HbbGeometry<T> g(all.data(), n + m);
    for (const Metric metric : {Metric::IoU, Metric::IoS}) {
        std::vector<float> want(n * m), got(n * m, -1.0f), base(n * m, -1.0f);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < m; ++j) want[i * m + j] = g.metric_sv(i, n + j, metric);
        box_iou_matrix<T>(a.data(), n, b.data(), m, metric, got.data());
        detail::box_iou_matrix_baseline<T>(a.data(), n, b.data(), m, metric, base.data());
        if (want.empty()) continue;
        INFO("n " << n << " m " << m << " metric " << static_cast<int>(metric));
        REQUIRE(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0);
        REQUIRE(std::memcmp(want.data(), base.data(), want.size() * sizeof(float)) == 0);
    }
}

}  // namespace

TEST_CASE("box_iou_matrix equals metric_sv for every pair", "[pairwise]") {
    std::mt19937 rng(3);
    for (std::size_t m = 0; m <= 21; ++m) {
        check<float>(19, m, rng);
        check<double>(19, m, rng);
    }
    check<float>(180, 233, rng);
    check<double>(180, 233, rng);
}
