#include "fastpipo/algorithms/tile_maps.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#include "fastpipo/detail/cpu.hpp"

// The row loops are plain C++ compiled twice on x86-64 with GCC and clang: for the baseline target
// and for AVX2, chosen at run time. MSVC has no target attribute and keeps the baseline loops.
#if defined(FASTPIPO_X86_DISPATCH) && !defined(_MSC_VER)
#define FASTPIPO_MAPS_AVX2 1
#define FASTPIPO_MAPS_INLINE __attribute__((always_inline)) inline
#else
#define FASTPIPO_MAPS_INLINE inline
#endif
#if defined(__GNUC__) || defined(__clang__)
#define FASTPIPO_MAPS_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define FASTPIPO_MAPS_RESTRICT __restrict
#else
#define FASTPIPO_MAPS_RESTRICT
#endif

namespace fastpipo {
namespace {

// Pixels of one row of window `id`: wx holds min(x + 1, w - x), wy is min(y + 1, h - y).
FASTPIPO_MAPS_INLINE void center_impl(const float* FASTPIPO_MAPS_RESTRICT wx, float wy,
                                      std::int32_t id, std::size_t w,
                                      float* FASTPIPO_MAPS_RESTRICT best,
                                      std::int32_t* FASTPIPO_MAPS_RESTRICT owner) {
    for (std::size_t x = 0; x < w; ++x) {
        const float k = wx[x] < wy ? wx[x] : wy;
        const bool more = k > best[x];
        best[x] = more ? k : best[x];
        owner[x] = more ? id : owner[x];
    }
}

template <typename T>
FASTPIPO_MAPS_INLINE void add_impl(const T* FASTPIPO_MAPS_RESTRICT map,
                                   const float* FASTPIPO_MAPS_RESTRICT wx, float wy, std::size_t w,
                                   T* FASTPIPO_MAPS_RESTRICT sum,
                                   float* FASTPIPO_MAPS_RESTRICT weight) {
    for (std::size_t x = 0; x < w; ++x) {
        const float k = wx[x] < wy ? wx[x] : wy;
        sum[x] += map[x] * static_cast<T>(k);
        weight[x] += k;
    }
}

template <typename T>
FASTPIPO_MAPS_INLINE void divide_impl(T* FASTPIPO_MAPS_RESTRICT sum,
                                      const float* FASTPIPO_MAPS_RESTRICT weight, std::size_t n) {
    for (std::size_t x = 0; x < n; ++x) sum[x] = sum[x] / static_cast<T>(weight[x]);
}

struct Baseline {
    static void center(const float* wx, float wy, std::int32_t id, std::size_t w, float* best,
                       std::int32_t* owner) {
        center_impl(wx, wy, id, w, best, owner);
    }
    template <typename T>
    static void add(const T* map, const float* wx, float wy, std::size_t w, T* sum, float* weight) {
        add_impl(map, wx, wy, w, sum, weight);
    }
    template <typename T>
    static void divide(T* sum, const float* weight, std::size_t n) {
        divide_impl(sum, weight, n);
    }
};

#ifdef FASTPIPO_MAPS_AVX2
struct Avx2 {
    FASTPIPO_TARGET("avx2")
    static void center(const float* wx, float wy, std::int32_t id, std::size_t w, float* best,
                       std::int32_t* owner) {
        center_impl(wx, wy, id, w, best, owner);
    }
    template <typename T>
    FASTPIPO_TARGET("avx2")
    static void add(const T* map, const float* wx, float wy, std::size_t w, T* sum, float* weight) {
        add_impl(map, wx, wy, w, sum, weight);
    }
    template <typename T>
    FASTPIPO_TARGET("avx2")
    static void divide(T* sum, const float* weight, std::size_t n) {
        divide_impl(sum, weight, n);
    }
};
#endif

// Calls row(y, window, map row, wy) for the windows that cover output row y, in window order, and
// done(y) after them.
struct Windows {
    const std::int64_t* at;
    std::size_t t;
    std::int64_t h, w;
    std::vector<float> wx;

    Windows(const std::int64_t* windows, std::size_t t_)
        : at(windows), t(t_), h(windows[3] - windows[1]), w(windows[2] - windows[0]) {
        wx.resize(static_cast<std::size_t>(w));
        for (std::int64_t x = 0; x < w; ++x)
            wx[static_cast<std::size_t>(x)] = static_cast<float>(std::min(x + 1, w - x));
    }

    template <typename Row>
    void covering(std::int64_t y, Row&& row) const {
        for (std::size_t i = 0; i < t; ++i) {
            const std::int64_t r = y - at[4 * i + 1];
            if (r < 0 || r >= h) continue;
            row(i, static_cast<std::size_t>(at[4 * i]), static_cast<std::size_t>(r * w),
                static_cast<float>(std::min(r + 1, h - r)));
        }
    }
};

template <class Loops>
void center_maps(const void* const* maps, std::size_t item, const std::int64_t* windows,
                 std::size_t t, std::int64_t H, std::int64_t W, void* out) {
    if (t == 0) return;
    const Windows win(windows, t);
    const std::size_t width = static_cast<std::size_t>(W), w = static_cast<std::size_t>(win.w);
    std::vector<float> best(width);
    std::vector<std::int32_t> owner(width);
    auto* dst = static_cast<std::uint8_t*>(out);
    for (std::int64_t y = 0; y < H; ++y, dst += width * item) {
        std::fill(best.begin(), best.end(), 0.0f);
        std::fill(owner.begin(), owner.end(), -1);
        const std::int64_t* at = win.at;
        win.covering(y, [&](std::size_t i, std::size_t x1, std::size_t, float wy) {
            Loops::center(win.wx.data(), wy, static_cast<std::int32_t>(i), w, best.data() + x1,
                          owner.data() + x1);
        });
        // copy each run of pixels owned by one window
        for (std::size_t x = 0; x < width;) {
            const std::int32_t id = owner[x];
            std::size_t end = x + 1;
            while (end < width && owner[end] == id) ++end;
            if (id >= 0) {
                const std::int64_t* q = at + 4 * static_cast<std::size_t>(id);
                const auto from = static_cast<std::size_t>((y - q[1]) * win.w +
                                                           static_cast<std::int64_t>(x) - q[0]);
                std::memcpy(dst + x * item,
                            static_cast<const std::uint8_t*>(maps[id]) + from * item,
                            (end - x) * item);
            }
            x = end;
        }
    }
}

template <class Loops, typename T>
void blend_maps(const T* const* maps, const std::int64_t* windows, std::size_t t, std::int64_t H,
                std::int64_t W, T* out) {
    if (t == 0) return;
    const Windows win(windows, t);
    const std::size_t width = static_cast<std::size_t>(W), w = static_cast<std::size_t>(win.w);
    std::vector<float> weight(width);
    for (std::int64_t y = 0; y < H; ++y) {
        T* dst = out + static_cast<std::size_t>(y) * width;
        std::fill(dst, dst + width, T(0));
        std::fill(weight.begin(), weight.end(), 0.0f);
        win.covering(y, [&](std::size_t i, std::size_t x1, std::size_t row, float wy) {
            Loops::add(maps[i] + row, win.wx.data(), wy, w, dst + x1, weight.data() + x1);
        });
        Loops::divide(dst, weight.data(), width);
    }
}

}  // namespace

void tile_maps_center(const void* const* maps, std::size_t item_size, const std::int64_t* windows,
                      std::size_t t, std::int64_t H, std::int64_t W, void* out) {
#ifdef FASTPIPO_MAPS_AVX2
    if (detail::cpu_features().avx2) {
        center_maps<Avx2>(maps, item_size, windows, t, H, W, out);
        return;
    }
#endif
    center_maps<Baseline>(maps, item_size, windows, t, H, W, out);
}

template <typename T>
void tile_maps_blend(const T* const* maps, const std::int64_t* windows, std::size_t t,
                     std::int64_t H, std::int64_t W, T* out) {
#ifdef FASTPIPO_MAPS_AVX2
    if (detail::cpu_features().avx2) {
        blend_maps<Avx2, T>(maps, windows, t, H, W, out);
        return;
    }
#endif
    blend_maps<Baseline, T>(maps, windows, t, H, W, out);
}

template void tile_maps_blend<float>(const float* const*, const std::int64_t*, std::size_t,
                                     std::int64_t, std::int64_t, float*);
template void tile_maps_blend<double>(const double* const*, const std::int64_t*, std::size_t,
                                      std::int64_t, std::int64_t, double*);

namespace detail {
void tile_maps_center_baseline(const void* const* maps, std::size_t item_size,
                               const std::int64_t* windows, std::size_t t, std::int64_t H,
                               std::int64_t W, void* out) {
    center_maps<Baseline>(maps, item_size, windows, t, H, W, out);
}

template <typename T>
void tile_maps_blend_baseline(const T* const* maps, const std::int64_t* windows, std::size_t t,
                              std::int64_t H, std::int64_t W, T* out) {
    blend_maps<Baseline, T>(maps, windows, t, H, W, out);
}

template void tile_maps_blend_baseline<float>(const float* const*, const std::int64_t*, std::size_t,
                                              std::int64_t, std::int64_t, float*);
template void tile_maps_blend_baseline<double>(const double* const*, const std::int64_t*,
                                               std::size_t, std::int64_t, std::int64_t, double*);
}  // namespace detail

}  // namespace fastpipo
