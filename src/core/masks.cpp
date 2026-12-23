#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <map>
#include <numeric>

#include "checks.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/masks/bilinear.hpp"
#include "fastpipo/masks/crops.hpp"
#include "fastpipo/masks/decode.hpp"
#include "fastpipo/masks/overlap.hpp"

// Runtime dispatch to an AVX2 + FMA build of the resize loop on x86-64 (no ifunc: it does not exist
// on musl). GCC and clang compile the shared loop a second time with a target attribute; MSVC has
// no such attribute and calls the hand-written intrinsic kernel (bilinear_avx2.hpp).
#include "bilinear_avx2.hpp"
#include "fastpipo/detail/cpu.hpp"
#if defined(__GNUC__) || defined(__clang__)
#define FASTPIPO_MASKS_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define FASTPIPO_MASKS_ALWAYS_INLINE inline
#endif

namespace fastpipo::masks {

namespace {

// v0.21: every mask (and every output row of the argmax) is independent, so the decoders split
// them over the pool. A chunk holds at least kChunkPixels output pixels; measured on the benchmark
// machine.
constexpr std::size_t kChunkPixels = std::size_t{1} << 20;

std::size_t items_for(std::size_t pixels_per_item) {
    return std::max<std::size_t>(1, kChunkPixels / std::max<std::size_t>(1, pixels_per_item));
}

// Concatenates per-chunk crops (each with its own indptr starting at 0) in chunk order.
void append_crops(OwnedCrops& out, const OwnedCrops& part) {
    const auto base = static_cast<std::int64_t>(out.data.size());
    out.data.insert(out.data.end(), part.data.begin(), part.data.end());
    out.offsets.insert(out.offsets.end(), part.offsets.begin(), part.offsets.end());
    out.shapes.insert(out.shapes.end(), part.shapes.begin(), part.shapes.end());
    for (std::size_t k = 1; k < part.indptr.size(); ++k)
        out.indptr.push_back(base + part.indptr[k]);
}

// Index of the first / last non-zero byte of row[0, w), or -1. Eight bytes at a time over the zero
// runs.
std::int32_t first_nonzero(const std::uint8_t* row, std::int32_t w) {
    std::int32_t x = 0;
    for (; x + 8 <= w; x += 8) {
        std::uint64_t word;
        std::memcpy(&word, row + x, 8);
        if (word) break;
    }
    for (; x < w; ++x)
        if (row[x]) return x;
    return -1;
}

std::int32_t last_nonzero(const std::uint8_t* row, std::int32_t w) {
    std::int32_t x = w;
    for (; x - 8 >= 0; x -= 8) {
        std::uint64_t word;
        std::memcpy(&word, row + x - 8, 8);
        if (word) break;
    }
    for (--x; x >= 0; --x)
        if (row[x]) return x;
    return -1;
}

}  // namespace

namespace {

// Appends the tight crop of the h x w mask `m` to `out`, moved by (ox, oy); an empty mask gets a
// crop of shape {0, 0} at offset {0, 0}. `out.indptr` must hold the start of the first crop.
void append_tight(OwnedCrops& out, const std::uint8_t* m, std::int32_t h, std::int32_t w,
                  std::int32_t ox, std::int32_t oy) {
    std::int32_t y0 = h, y1 = -1, x0 = w, x1 = -1;
    for (std::int32_t y = 0; y < h; ++y) {
        const std::uint8_t* row = m + static_cast<std::size_t>(y) * w;
        std::int32_t first = first_nonzero(row, w);
        if (first < 0) continue;
        std::int32_t last = last_nonzero(row, w);
        y0 = std::min(y0, y);
        y1 = y;
        x0 = std::min(x0, first);
        x1 = std::max(x1, last);
    }
    if (y1 < 0) {
        out.offsets.insert(out.offsets.end(), {0, 0});
        out.shapes.insert(out.shapes.end(), {0, 0});
    } else {
        const std::int32_t ch = y1 - y0 + 1, cw = x1 - x0 + 1;
        out.offsets.insert(out.offsets.end(), {ox + x0, oy + y0});
        out.shapes.insert(out.shapes.end(), {ch, cw});
        const std::size_t base = out.data.size();
        out.data.resize(base + static_cast<std::size_t>(ch) * cw);
        for (std::int32_t y = 0; y < ch; ++y) {
            const std::uint8_t* src = m + static_cast<std::size_t>(y0 + y) * w + x0;
            std::uint8_t* dst = out.data.data() + base + static_cast<std::size_t>(y) * cw;
            for (std::int32_t x = 0; x < cw; ++x) dst[x] = src[x] != 0;
        }
    }
    out.indptr.push_back(static_cast<std::int64_t>(out.data.size()));
}

}  // namespace

OwnedCrops dense_to_crops(const std::uint8_t* dense, std::size_t n, std::int32_t h,
                          std::int32_t w) {
    OwnedCrops out;
    out.indptr.assign(1, 0);
    out.offsets.reserve(n * 2);
    out.shapes.reserve(n * 2);
    const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    std::vector<OwnedCrops> parts;
    detail::parallel_chunks(
        n, items_for(plane), [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t c, std::size_t lo, std::size_t hi) {
            OwnedCrops part;
            part.indptr.assign(1, 0);
            for (std::size_t i = lo; i < hi; ++i) append_tight(part, dense + i * plane, h, w, 0, 0);
            parts[c] = std::move(part);
        });
    for (const OwnedCrops& part : parts) append_crops(out, part);
    return out;
}

void crops_to_dense(const CropSet& c, std::uint8_t* out, bool out_is_zero) {
    const std::size_t plane =
        static_cast<std::size_t>(c.image_h) * static_cast<std::size_t>(c.image_w);
    if (!out_is_zero) std::memset(out, 0, c.n * plane);
    for (std::size_t i = 0; i < c.n; ++i) {
        const std::int32_t x = c.offsets[2 * i], y = c.offsets[2 * i + 1];
        const std::int32_t ch = c.shapes[2 * i], cw = c.shapes[2 * i + 1];
        const std::uint8_t* src = c.data + c.indptr[i];
        std::uint8_t* dst = out + i * plane;
        for (std::int32_t r = 0; r < ch; ++r)
            std::memcpy(dst + static_cast<std::size_t>(y + r) * c.image_w + x,
                        src + static_cast<std::size_t>(r) * cw, static_cast<std::size_t>(cw));
    }
}

OwnedCrops shift_clip(const CropSet& c, const std::int32_t* dx, const std::int32_t* dy,
                      std::int32_t out_h, std::int32_t out_w) {
    OwnedCrops out;
    out.indptr.assign(1, 0);
    for (std::size_t i = 0; i < c.n; ++i) {
        const std::int64_t x = static_cast<std::int64_t>(c.offsets[2 * i]) + dx[i];
        const std::int64_t y = static_cast<std::int64_t>(c.offsets[2 * i + 1]) + dy[i];
        const std::int64_t h = c.shapes[2 * i], w = c.shapes[2 * i + 1];
        const std::int64_t x0 = std::max<std::int64_t>(x, 0),
                           x1 = std::min<std::int64_t>(x + w, out_w);
        const std::int64_t y0 = std::max<std::int64_t>(y, 0),
                           y1 = std::min<std::int64_t>(y + h, out_h);
        if (x1 <= x0 || y1 <= y0) {
            out.offsets.insert(out.offsets.end(), {0, 0});
            out.shapes.insert(out.shapes.end(), {0, 0});
        } else {
            const std::uint8_t* src = c.data + c.indptr[i];
            out.offsets.push_back(static_cast<std::int32_t>(x0));
            out.offsets.push_back(static_cast<std::int32_t>(y0));
            out.shapes.push_back(static_cast<std::int32_t>(y1 - y0));
            out.shapes.push_back(static_cast<std::int32_t>(x1 - x0));
            for (std::int64_t r = y0; r < y1; ++r) {
                const std::uint8_t* row = src + (r - y) * w + (x0 - x);
                out.data.insert(out.data.end(), row, row + (x1 - x0));
            }
        }
        out.indptr.push_back(static_cast<std::int64_t>(out.data.size()));
    }
    return out;
}

std::int64_t crop_area(const CropSet& c, std::size_t i) {
    std::int64_t a = 0;
    for (std::int64_t k = c.indptr[i]; k < c.indptr[i + 1]; ++k) a += c.data[k] != 0;
    return a;
}

Axis bilinear_axis(std::int32_t in, std::int32_t out) {
    return bilinear_axis(in, out, 0, out);
}

Axis bilinear_axis(std::int32_t in, std::int32_t out, std::int32_t j0, std::int32_t j1) {
    Axis a;
    const std::size_t cnt = static_cast<std::size_t>(std::max(j1 - j0, 0));
    a.i0.resize(cnt);
    a.i1.resize(cnt);
    a.l0.resize(cnt);
    a.l1.resize(cnt);
    const float s = static_cast<float>(in) / static_cast<float>(out);
    for (std::int32_t j = j0; j < j1; ++j) {
        // torch 2.15 computes `scale * (j + 0.5) - 0.5` with two roundings (2.12 to 2.14 fused
        // them). The build forbids contraction (-ffp-contract=off, /fp:precise), so these two
        // statements stay two operations.
        const float scaled = s * (static_cast<float>(j) + 0.5f);
        float src = scaled - 0.5f;
        if (src < 0.0f) src = 0.0f;
        const std::int32_t i0 = std::min(static_cast<std::int32_t>(std::floor(src)), in - 1);
        a.i0[j - j0] = i0;
        a.i1[j - j0] = std::min(i0 + 1, in - 1);
        const float l1 = src - static_cast<float>(i0);
        a.l1[j - j0] = l1;
        a.l0[j - j0] = 1.0f - l1;
    }
    return a;
}

Axis nearest_axis(std::int32_t in, std::int32_t out, Interp rule, std::int32_t j0,
                  std::int32_t j1) {
    Axis a;
    const std::size_t cnt = static_cast<std::size_t>(std::max(j1 - j0, 0));
    a.i0.resize(cnt);
    a.l0.assign(cnt, 1.0f);
    a.l1.assign(cnt, 0.0f);
    const float sf = static_cast<float>(in) / static_cast<float>(out);
    const double inv = 1.0 / (static_cast<double>(out) / static_cast<double>(in));
    for (std::int32_t j = j0; j < j1; ++j) {
        const std::int64_t src =
            rule == Interp::Nearest
                ? static_cast<std::int64_t>(std::floor(static_cast<float>(j) * sf))
                : static_cast<std::int64_t>(std::floor(j * inv));
        a.i0[j - j0] = static_cast<std::int32_t>(std::min<std::int64_t>(src, in - 1));
    }
    a.i1 = a.i0;
    return a;
}

Axis resize_axis(std::int32_t in, std::int32_t out, Interp mode, std::int32_t j0, std::int32_t j1) {
    return mode == Interp::Bilinear ? bilinear_axis(in, out, j0, j1)
                                    : nearest_axis(in, out, mode, j0, j1);
}

Axis resize_axis(std::int32_t in, std::int32_t out, Interp mode) {
    return resize_axis(in, out, mode, 0, out);
}

namespace {

// One output row of the resize: columns [c0, c1) of row r. Written once and compiled twice (the
// baseline target and, on x86-64, an AVX2 + FMA build chosen at run time). `std::fma` is the
// exactly rounded fused multiply-add, so a hardware instruction and the library routine give the
// same bits.
FASTPIPO_MASKS_ALWAYS_INLINE void bilinear_row_impl(const float* p0, const float* p1, float h0,
                                                    float h1, const Axis& x, std::int32_t c0,
                                                    std::int32_t c1, float* o) {
    const std::int32_t* xi0 = x.i0.data();
    const std::int32_t* xi1 = x.i1.data();
    const float* xl0 = x.l0.data();
    const float* xl1 = x.l1.data();
    for (std::int32_t c = c0; c < c1; ++c) {
        const std::int32_t xa = xi0[c], xb = xi1[c];
        const float w0 = xl0[c], w1 = xl1[c];
        const float top = std::fma(w0, p0[xa], w1 * p0[xb]);
        const float bot = std::fma(w0, p1[xa], w1 * p1[xb]);
        o[c - c0] = std::fma(h0, top, h1 * bot);
    }
}

void bilinear_row_base(const float* p0, const float* p1, float h0, float h1, const Axis& x,
                       std::int32_t c0, std::int32_t c1, float* o) {
    bilinear_row_impl(p0, p1, h0, h1, x, c0, c1, o);
}

#ifdef FASTPIPO_X86_DISPATCH
#if defined(_MSC_VER) && !defined(__clang__)
FASTPIPO_NOINLINE void bilinear_row_avx2(const float* p0, const float* p1, float h0, float h1,
                                         const Axis& x, std::int32_t c0, std::int32_t c1,
                                         float* o) {
    bilinear_row_avx2_intrin(p0, p1, h0, h1, x, c0, c1, o);
}
#else
__attribute__((target("avx2,fma"))) void bilinear_row_avx2(const float* p0, const float* p1,
                                                           float h0, float h1, const Axis& x,
                                                           std::int32_t c0, std::int32_t c1,
                                                           float* o) {
    bilinear_row_impl(p0, p1, h0, h1, x, c0, c1, o);
}
#endif

bool avx2_usable() {
    const auto& f = ::fastpipo::detail::cpu_features();
    return f.avx2 && f.fma;
}
#endif

}  // namespace

std::atomic<bool>& masks_simd_enabled() {
    static std::atomic<bool> on{true};
    return on;
}

bool masks_avx2_active() {
#ifdef FASTPIPO_X86_DISPATCH
    return avx2_usable() && masks_simd_enabled().load(std::memory_order_relaxed);
#else
    return false;
#endif
}

void bilinear(const float* src, std::int32_t, std::int32_t, std::ptrdiff_t row_stride,
              const Axis& y, const Axis& x, std::int32_t r0, std::int32_t r1, std::int32_t c0,
              std::int32_t c1, float* out, std::ptrdiff_t out_row_stride) {
#ifdef FASTPIPO_X86_DISPATCH
    const bool use_avx2 = avx2_usable() && masks_simd_enabled().load(std::memory_order_relaxed);
#endif
    for (std::int32_t r = r0; r < r1; ++r) {
        const float* p0 = src + static_cast<std::ptrdiff_t>(y.i0[r]) * row_stride;
        const float* p1 = src + static_cast<std::ptrdiff_t>(y.i1[r]) * row_stride;
        float* o = out + static_cast<std::ptrdiff_t>(r - r0) * out_row_stride;
#ifdef FASTPIPO_X86_DISPATCH
        if (use_avx2) {
            bilinear_row_avx2(p0, p1, y.l0[r], y.l1[r], x, c0, c1, o);
            continue;
        }
#endif
        bilinear_row_base(p0, p1, y.l0[r], y.l1[r], x, c0, c1, o);
    }
}

namespace {

// Stage 1 of one map: the (mid_h, mid_w) upsample, or the map itself when no resize is needed.
const float* stage_one(const float* map, const DecodeGeometry& g, std::vector<float>& scratch,
                       std::ptrdiff_t& stride) {
    if (g.mid_h == g.map_h && g.mid_w == g.map_w) {
        stride = g.map_w;
        return map;
    }
    const Axis y = resize_axis(g.map_h, g.mid_h, g.mode), x = resize_axis(g.map_w, g.mid_w, g.mode);
    scratch.resize(static_cast<std::size_t>(g.mid_h) * g.mid_w);
    bilinear(map, g.map_h, g.map_w, g.map_w, y, x, 0, g.mid_h, 0, g.mid_w, scratch.data(), g.mid_w);
    stride = g.mid_w;
    return scratch.data();
}

}  // namespace

void decode_argmax(const float* maps, std::int32_t n, const DecodeGeometry& g, std::int32_t* out,
                   std::int32_t fill) {
    const std::int32_t cvs_h = g.cvs_h(), cvs_w = g.cvs_w();
    std::fill(out, out + static_cast<std::size_t>(cvs_h) * cvs_w, fill);
    if (g.out_h == 0 || g.out_w == 0) return;
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    const std::size_t mid_px = static_cast<std::size_t>(g.mid_h) * g.mid_w;
    const bool resize1 = g.mid_h != g.map_h || g.mid_w != g.map_w;
    std::vector<float> stage;  // all classes at the model input size
    const float* base = maps;
    std::ptrdiff_t stride = g.map_w;
    if (resize1) {
        stage.resize(static_cast<std::size_t>(n) * mid_px);
        const Axis y = resize_axis(g.map_h, g.mid_h, g.mode),
                   x = resize_axis(g.map_w, g.mid_w, g.mode);
        detail::parallel_for(
            static_cast<std::size_t>(n), items_for(mid_px), [&](std::size_t lo, std::size_t hi) {
                for (std::size_t c = lo; c < hi; ++c)
                    bilinear(maps + c * map_px, g.map_h, g.map_w, g.map_w, y, x, 0, g.mid_h, 0,
                             g.mid_w, stage.data() + c * mid_px, g.mid_w);
            });
        base = stage.data();
        stride = g.mid_w;
    }
    const std::size_t plane = resize1 ? mid_px : map_px;
    const Axis y = resize_axis(g.win_h, g.out_h, g.mode), x = resize_axis(g.win_w, g.out_w, g.mode);
    // Output rows are independent: each chunk keeps its own row buffers.
    const std::size_t row_cost = static_cast<std::size_t>(g.out_w) * static_cast<std::size_t>(n);
    detail::parallel_for(
        static_cast<std::size_t>(g.out_h), items_for(row_cost),
        [&](std::size_t r_lo, std::size_t r_hi) {
            std::vector<float> row(g.out_w), best(g.out_w);
            for (auto r = static_cast<std::int32_t>(r_lo); r < static_cast<std::int32_t>(r_hi);
                 ++r) {
                std::int32_t* lab =
                    out + static_cast<std::size_t>(g.place_top + r) * cvs_w + g.place_left;
                for (std::int32_t c = 0; c < n; ++c) {
                    const float* src =
                        base + c * plane + static_cast<std::ptrdiff_t>(g.top) * stride + g.left;
                    float* dst = c == 0 ? best.data() : row.data();
                    bilinear(src, g.win_h, g.win_w, stride, y, x, r, r + 1, 0, g.out_w, dst,
                             g.out_w);
                    if (c == 0) {
                        std::fill(lab, lab + g.out_w, 0);
                    } else {
                        for (std::int32_t k = 0; k < g.out_w; ++k)
                            if (row[k] > best[k]) {
                                best[k] = row[k];
                                lab[k] = c;
                            }
                    }
                }
            }
        });
}

void decode_threshold(const float* maps, std::int32_t i0, std::int32_t i1, const DecodeGeometry& g,
                      float threshold, std::uint8_t* out, const std::int32_t* bounds,
                      std::uint8_t fill) {
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    const std::int32_t cvs_h = g.cvs_h(), cvs_w = g.cvs_w();
    const std::size_t out_px = static_cast<std::size_t>(cvs_h) * cvs_w;
    // The placed rectangle, in canvas coordinates: rows [pr0, pr1), columns [pc0, pc1).
    const std::int32_t pr0 = g.place_top, pr1 = g.place_top + g.out_h;
    const std::int32_t pc0 = g.place_left, pc1 = g.place_left + g.out_w;
    const bool empty = g.out_h == 0 || g.out_w == 0;
    Axis y, x;
    if (!empty) {
        y = resize_axis(g.win_h, g.out_h, g.mode);
        x = resize_axis(g.win_w, g.out_w, g.mode);
    }
    // Every mask is independent and writes only its own plane.
    const std::size_t count = i1 > i0 ? static_cast<std::size_t>(i1 - i0) : 0;
    detail::parallel_for(count, items_for(out_px), [&](std::size_t lo, std::size_t hi) {
        std::vector<float> scratch, row(static_cast<std::size_t>(g.out_w));
        for (std::int32_t i = i0 + static_cast<std::int32_t>(lo);
             i < i0 + static_cast<std::int32_t>(hi); ++i) {
            std::uint8_t* dst = out + static_cast<std::size_t>(i - i0) * out_px;
            std::int32_t c0 = 0, r0 = 0, c1 = cvs_w, r1 = cvs_h;
            if (bounds) {
                c0 = bounds[4 * i];
                r0 = bounds[4 * i + 1];
                c1 = bounds[4 * i + 2];
                r1 = bounds[4 * i + 3];
                std::memset(dst, 0, out_px);
                if (c1 <= c0 || r1 <= r0) continue;
            } else if (cvs_h != g.out_h || cvs_w != g.out_w) {
                std::memset(dst, fill, out_px);  // part of the canvas is not decoded
            }
            if (bounds && fill) {  // the fill stays inside the bounds
                for (std::int32_t r = r0; r < r1; ++r) {
                    std::uint8_t* d = dst + static_cast<std::size_t>(r) * cvs_w;
                    if (empty || r < pr0 || r >= pr1) {
                        std::memset(d + c0, fill, static_cast<std::size_t>(c1 - c0));
                        continue;
                    }
                    for (std::int32_t k = c0; k < std::min(c1, pc0); ++k) d[k] = fill;
                    for (std::int32_t k = std::max(c0, pc1); k < c1; ++k) d[k] = fill;
                }
            }
            if (empty) continue;
            // Only the part of the bounds inside the placed rectangle is decoded.
            const std::int32_t dr0 = std::max(r0, pr0), dr1 = std::min(r1, pr1);
            const std::int32_t dc0 = std::max(c0, pc0), dc1 = std::min(c1, pc1);
            if (dr1 <= dr0 || dc1 <= dc0) continue;
            std::ptrdiff_t stride = 0;
            const float* m = stage_one(maps + i * map_px, g, scratch, stride);
            const float* src = m + static_cast<std::ptrdiff_t>(g.top) * stride + g.left;
            for (std::int32_t r = dr0; r < dr1; ++r) {
                bilinear(src, g.win_h, g.win_w, stride, y, x, r - pr0, r - pr0 + 1, dc0 - pc0,
                         dc1 - pc0, row.data(), g.out_w);
                std::uint8_t* d = dst + static_cast<std::size_t>(r) * cvs_w;
                for (std::int32_t k = dc0; k < dc1; ++k) d[k] = row[k - dc0] > threshold;
            }
        }
    });
}

namespace {

// Conservative window of the placed result where `value > threshold` can hold, as output rows
// [r0, r1) and columns [c0, c1) of the (out_h, out_w) result.
//
// Output (r, c) reads the source window pixels (y.i0[r] | y.i1[r], x.i0[c] | x.i1[c]) of the mid
// map `src` (a 2 x 2 block, 1 x 1 for nearest). Let x be the largest of the four values. Every step
// of the kernel fma(h0, fma(w0, a, w1 * b), h1 * fma(w0, c, w1 * d)) is monotone in its inputs (the
// weights are >= 0 and rounding is monotone), so the result is at most the result for four copies
// of x. That is x times weights that sum to 1 within u = 2^-24 (each weight is a float32 rounding
// of a value in [0, 1]), through four roundings of relative size at most u, so it is below x + 8 u
// |x| = x + 2^-21 |x|. The block can only reach `value > threshold` when x + 2^-20 |x| > threshold
// (a factor 2 of slack), which is a condition on each source pixel alone: g(v) = v + 2^-20 |v|
// increases with v, so max g(v) over the block is g(x). A value far from the threshold in magnitude
// (a -1e9 sentinel) therefore does not widen the window. Nearest copies a source value (a + (+-0)),
// so its pixel is active exactly when `value > threshold`. The block of output (r, c) is the one at
// (y.i0[r], x.i0[c]) (i1 is i0 or i0 + 1), so an active source pixel p activates the blocks whose
// top-left corner is p, p - (0, 1), p - (1, 0) or p - (1, 1), and the window of each axis is the
// output indices whose i0 meets the range of those corners (the i0 of an axis is non-decreasing, so
// they form one range).
ThresholdWindow window_of(const float* src, std::ptrdiff_t stride, const DecodeGeometry& g,
                          const Axis& y, const Axis& x, float threshold) {
    const bool nearest = g.mode != Interp::Bilinear;
    const double thr = static_cast<double>(threshold);
    constexpr double kMargin = 1.0 / 1048576.0;  // 2^-20, exact
    std::int32_t ya0 = g.win_h, ya1 = -1, xa0 = g.win_w, xa1 = -1;
    for (std::int32_t r = 0; r < g.win_h; ++r) {
        const float* row = src + static_cast<std::ptrdiff_t>(r) * stride;
        std::int32_t first = -1, last = -1;
        for (std::int32_t c = 0; c < g.win_w; ++c) {
            const double v = static_cast<double>(row[c]);
            if ((nearest ? v : v + std::fabs(v) * kMargin) > thr) {
                if (first < 0) first = c;
                last = c;
            }
        }
        if (first < 0) continue;
        ya0 = std::min(ya0, r);
        ya1 = r;
        xa0 = std::min(xa0, first);
        xa1 = std::max(xa1, last);
    }
    ThresholdWindow w{0, 0, 0, 0};
    if (ya1 < 0) return w;
    // block corners: p, p - 1 in a bilinear axis, p alone for nearest
    const std::int32_t back = nearest ? 0 : 1;
    const std::int32_t by0 = std::max(ya0 - back, 0), by1 = ya1;
    const std::int32_t bx0 = std::max(xa0 - back, 0), bx1 = xa1;
    auto range = [](const Axis& a, std::int32_t n, std::int32_t lo, std::int32_t hi,
                    std::int32_t& first, std::int32_t& last) {
        first = n;
        last = -1;
        for (std::int32_t j = 0; j < n; ++j)
            if (a.i0[j] >= lo && a.i0[j] <= hi) {
                first = std::min(first, j);
                last = j;
            }
    };
    std::int32_t rl, cl;
    range(y, g.out_h, by0, by1, w.r0, rl);
    range(x, g.out_w, bx0, bx1, w.c0, cl);
    w.r1 = rl + 1;
    w.c1 = cl + 1;
    return w;
}

}  // namespace

ThresholdWindow decode_threshold_window(const float* map, const DecodeGeometry& g,
                                        float threshold) {
    if (g.out_h == 0 || g.out_w == 0) return ThresholdWindow{0, 0, 0, 0};
    const Axis y = resize_axis(g.win_h, g.out_h, g.mode), x = resize_axis(g.win_w, g.out_w, g.mode);
    std::vector<float> scratch;
    std::ptrdiff_t stride = 0;
    const float* m = stage_one(map, g, scratch, stride);
    const float* src = m + static_cast<std::ptrdiff_t>(g.top) * stride + g.left;
    return window_of(src, stride, g, y, x, threshold);
}

OwnedCrops decode_threshold_crops(const float* maps, std::int32_t n, const DecodeGeometry& g,
                                  float threshold, std::uint8_t fill) {
    const std::int32_t cvs_h = g.cvs_h(), cvs_w = g.cvs_w();
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    OwnedCrops out;
    out.indptr.assign(1, 0);
    out.offsets.reserve(static_cast<std::size_t>(n) * 2);
    out.shapes.reserve(static_cast<std::size_t>(n) * 2);
    const bool empty = g.out_h == 0 || g.out_w == 0;
    const bool whole = !empty && g.out_h == cvs_h && g.out_w == cvs_w;
    const std::size_t count = n > 0 ? static_cast<std::size_t>(n) : 0;
    std::vector<OwnedCrops> parts;
    if (fill && !whole) {
        // Everything outside the placed rectangle is set: decode the canvas in full.
        const std::size_t canvas = static_cast<std::size_t>(cvs_h) * cvs_w;
        detail::parallel_chunks(
            count, items_for(canvas), [&](std::size_t chunks) { parts.resize(chunks); },
            [&](std::size_t c, std::size_t lo, std::size_t hi) {
                OwnedCrops part;
                part.indptr.assign(1, 0);
                std::vector<std::uint8_t> plane(canvas);
                for (std::size_t i = lo; i < hi; ++i) {
                    const auto ii = static_cast<std::int32_t>(i);
                    decode_threshold(maps, ii, ii + 1, g, threshold, plane.data(), nullptr, fill);
                    append_tight(part, plane.data(), cvs_h, cvs_w, 0, 0);
                }
                parts[c] = std::move(part);
            });
        for (const OwnedCrops& part : parts) append_crops(out, part);
        return out;
    }
    Axis y, x;
    if (!empty) {
        y = resize_axis(g.win_h, g.out_h, g.mode);
        x = resize_axis(g.win_w, g.out_w, g.mode);
    }
    // A mask costs about its map plus its window; the window is not known before the decode.
    const std::size_t per_mask = static_cast<std::size_t>(g.mid_h) * g.mid_w + g.out_w;
    detail::parallel_chunks(
        count, items_for(4 * per_mask), [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t chunk, std::size_t lo, std::size_t hi) {
            OwnedCrops part;
            part.indptr.assign(1, 0);
            std::vector<std::uint8_t> plane;
            std::vector<float> scratch, row(static_cast<std::size_t>(g.out_w));
            for (auto i = static_cast<std::int32_t>(lo); i < static_cast<std::int32_t>(hi); ++i) {
                ThresholdWindow w{0, 0, 0, 0};
                std::ptrdiff_t stride = 0;
                const float* src = nullptr;
                if (!empty) {
                    const float* m = stage_one(maps + i * map_px, g, scratch, stride);
                    src = m + static_cast<std::ptrdiff_t>(g.top) * stride + g.left;
                    w = window_of(src, stride, g, y, x, threshold);
                }
                if (w.r1 <= w.r0 || w.c1 <= w.c0) {
                    append_tight(part, nullptr, 0, 0, 0, 0);
                    continue;
                }
                const std::int32_t wh = w.r1 - w.r0, ww = w.c1 - w.c0;
                plane.resize(static_cast<std::size_t>(wh) * ww);
                for (std::int32_t r = w.r0; r < w.r1; ++r) {
                    bilinear(src, g.win_h, g.win_w, stride, y, x, r, r + 1, w.c0, w.c1, row.data(),
                             g.out_w);
                    std::uint8_t* d = plane.data() + static_cast<std::size_t>(r - w.r0) * ww;
                    for (std::int32_t k = 0; k < ww; ++k) d[k] = row[k] > threshold;
                }
                append_tight(part, plane.data(), wh, ww, g.place_left + w.c0, g.place_top + w.r0);
            }
            parts[chunk] = std::move(part);
        });
    for (const OwnedCrops& part : parts) append_crops(out, part);
    return out;
}

void paste_threshold(const float* padded, std::int32_t size, const std::int64_t* boxes,
                     std::int32_t i0, std::int32_t i1, std::int32_t H, std::int32_t W,
                     float threshold, std::uint8_t* out) {
    const std::size_t out_px = static_cast<std::size_t>(H) * W;
    const std::size_t map_px = static_cast<std::size_t>(size) * size;
    const std::size_t count = i1 > i0 ? static_cast<std::size_t>(i1 - i0) : 0;
    detail::parallel_for(count, items_for(out_px), [&](std::size_t lo, std::size_t hi) {
        std::vector<float> row;
        for (std::int32_t i = i0 + static_cast<std::int32_t>(lo);
             i < i0 + static_cast<std::int32_t>(hi); ++i) {
            std::uint8_t* dst = out + static_cast<std::size_t>(i - i0) * out_px;
            std::memset(dst, 0, out_px);
            const std::int64_t bx1 = boxes[4 * i], by1 = boxes[4 * i + 1];
            const std::int64_t bx2 = boxes[4 * i + 2], by2 = boxes[4 * i + 3];
            const std::int64_t w = std::max<std::int64_t>(bx2 - bx1 + 1, 1);
            const std::int64_t h = std::max<std::int64_t>(by2 - by1 + 1, 1);
            const std::int64_t x0 = std::max<std::int64_t>(bx1, 0),
                               x1 = std::min<std::int64_t>(bx2 + 1, W);
            const std::int64_t y0 = std::max<std::int64_t>(by1, 0),
                               y1 = std::min<std::int64_t>(by2 + 1, H);
            if (x1 <= x0 || y1 <= y0) continue;
            const Axis ax = bilinear_axis(size, static_cast<std::int32_t>(w),
                                          static_cast<std::int32_t>(x0 - bx1),
                                          static_cast<std::int32_t>(x1 - bx1));
            const Axis ay = bilinear_axis(size, static_cast<std::int32_t>(h),
                                          static_cast<std::int32_t>(y0 - by1),
                                          static_cast<std::int32_t>(y1 - by1));
            const std::int32_t cols = static_cast<std::int32_t>(x1 - x0),
                               rows = static_cast<std::int32_t>(y1 - y0);
            row.resize(cols);
            const float* src = padded + static_cast<std::size_t>(i) * map_px;
            for (std::int32_t r = 0; r < rows; ++r) {
                bilinear(src, size, size, size, ay, ax, r, r + 1, 0, cols, row.data(), cols);
                std::uint8_t* d = dst + static_cast<std::size_t>(y0 + r) * W + x0;
                for (std::int32_t k = 0; k < cols; ++k) d[k] = row[k] > threshold;
            }
        }
    });
}

namespace {

struct CropRef {
    const std::uint8_t* data;
    std::int32_t x, y, h, w;
};

CropRef crop_ref(const CropSet& c, std::size_t i) {
    return CropRef{c.data + c.indptr[i], c.offsets[2 * i], c.offsets[2 * i + 1], c.shapes[2 * i],
                   c.shapes[2 * i + 1]};
}

// Number of positions where both rows are set. Mask bytes are 0 or 1, so eight at a time can be
// ANDed and the set bits counted.
std::int64_t and_count(const std::uint8_t* pa, const std::uint8_t* pb, std::int32_t len) {
    std::int64_t n = 0;
    std::int32_t k = 0;
    for (; k + 8 <= len; k += 8) {
        std::uint64_t wa, wb;
        std::memcpy(&wa, pa + k, 8);
        std::memcpy(&wb, pb + k, 8);
        const std::uint64_t w = wa & wb;
        if (!w) continue;
        n += static_cast<std::int64_t>((w * 0x0101010101010101ULL) >>
                                       56);  // sum of the eight 0/1 bytes
    }
    for (; k < len; ++k) n += (pa[k] & pb[k]) != 0;
    return n;
}

std::int64_t intersect_count(const CropRef& a, const CropRef& b) {
    const std::int32_t x0 = std::max(a.x, b.x), x1 = std::min(a.x + a.w, b.x + b.w);
    const std::int32_t y0 = std::max(a.y, b.y), y1 = std::min(a.y + a.h, b.y + b.h);
    if (x1 <= x0 || y1 <= y0) return 0;
    std::int64_t n = 0;
    for (std::int32_t y = y0; y < y1; ++y) {
        const std::uint8_t* pa = a.data + static_cast<std::int64_t>(y - a.y) * a.w + (x0 - a.x);
        const std::uint8_t* pb = b.data + static_cast<std::int64_t>(y - b.y) * b.w + (x0 - b.x);
        n += and_count(pa, pb, x1 - x0);
    }
    return n;
}

}  // namespace

double overlap_value(std::int64_t inter, std::int64_t area_a, std::int64_t area_b, Metric metric,
                     CountType type) {
    if (type == CountType::F32) {
        const float fa = static_cast<float>(area_a), fb = static_cast<float>(area_b);
        const float fi = static_cast<float>(inter);
        // supervision 0.33 subtracts first (a + (b - inter)): every term is an exact integer <=
        // 2**24; 0.32.3 rounded (a + b)
        const float denom = metric == Metric::IoU ? fa + (fb - fi) : std::min(fa, fb);
        if (denom == 0.0f) return 0.0;
        return static_cast<double>(fi / denom);
    }
    const double da = static_cast<double>(area_a), db = static_cast<double>(area_b);
    const double di = static_cast<double>(inter);
    const double denom = metric == Metric::IoU ? da + (db - di) : std::min(da, db);
    if (denom == 0.0) return 0.0;
    return di / denom;
}

double mask_overlap(const CropSet& c, std::size_t a, std::size_t b, Metric metric, CountType type) {
    const std::int64_t ia = crop_area(c, a), ib = a == b ? ia : crop_area(c, b);
    return overlap_value(intersect_count(crop_ref(c, a), crop_ref(c, b)), ia, ib, metric, type);
}

void cross_overlaps(const CropSet& a, const CropSet& b, Metric metric, CountType type,
                    double* out) {
    std::vector<std::int64_t> area_a(a.n), area_b(b.n);
    for (std::size_t k = 0; k < a.n; ++k) area_a[k] = crop_area(a, k);
    for (std::size_t k = 0; k < b.n; ++k) area_b[k] = crop_area(b, k);
    for (std::size_t i = 0; i < a.n; ++i) {
        const CropRef ra = crop_ref(a, i);
        for (std::size_t j = 0; j < b.n; ++j)
            out[i * b.n + j] = overlap_value(intersect_count(ra, crop_ref(b, j)), area_a[i],
                                             area_b[j], metric, type);
    }
}

std::vector<double> pair_overlaps(const CropSet& c, const std::int64_t* i, const std::int64_t* j,
                                  std::size_t e, Metric metric) {
    detail::require_indices(i, e, c.n, "i");
    detail::require_indices(j, e, c.n, "j");
    std::vector<std::int64_t> area(c.n);
    for (std::size_t k = 0; k < c.n; ++k) area[k] = crop_area(c, k);
    const CountType t = count_type(c.image_h, c.image_w);
    std::vector<double> out(e);
    for (std::size_t k = 0; k < e; ++k) {
        const auto a = static_cast<std::size_t>(i[k]), b = static_cast<std::size_t>(j[k]);
        out[k] = overlap_value(intersect_count(crop_ref(c, a), crop_ref(c, b)), area[a], area[b],
                               metric, t);
    }
    return out;
}

NmsClaims mask_nms_select(const CropSet& c, const std::int64_t* rank, const std::int64_t* pi,
                          const std::int64_t* pj, std::size_t e, Metric metric, double threshold) {
    const std::size_t n = c.n;
    detail::require_permutation(rank, n, "rank");
    detail::require_indices(pi, e, n, "pi");
    detail::require_indices(pj, e, n, "pj");
    detail::require_not_nan(threshold, "threshold");
    // later[r] lists the neighbours ranked after the mask of rank r
    std::vector<std::int64_t> by_rank(n);
    for (std::size_t k = 0; k < n; ++k)
        by_rank[static_cast<std::size_t>(rank[k])] = static_cast<std::int64_t>(k);
    std::vector<std::int64_t> start(n + 1, 0);
    for (std::size_t k = 0; k < e; ++k)
        ++start[static_cast<std::size_t>(std::min(rank[pi[k]], rank[pj[k]])) + 1];
    for (std::size_t r = 0; r < n; ++r) start[r + 1] += start[r];
    std::vector<std::int64_t> fill(start.begin(), start.end() - 1), nb(e);
    for (std::size_t k = 0; k < e; ++k) {
        const std::int64_t lo = rank[pi[k]] < rank[pj[k]] ? pi[k] : pj[k];
        const std::int64_t hi = rank[pi[k]] < rank[pj[k]] ? pj[k] : pi[k];
        nb[static_cast<std::size_t>(fill[static_cast<std::size_t>(rank[lo])]++)] = hi;
    }
    for (std::size_t r = 0; r < n; ++r)
        std::sort(nb.begin() + start[r], nb.begin() + start[r + 1],
                  [&](std::int64_t a, std::int64_t b) { return rank[a] < rank[b]; });
    std::vector<std::int64_t> area(n);
    for (std::size_t k = 0; k < n; ++k) area[k] = crop_area(c, k);
    const CountType t = count_type(c.image_h, c.image_w);
    std::vector<std::uint8_t> suppressed(n, 0);
    NmsClaims out;
    for (std::size_t r = 0; r < n; ++r) {
        const auto u = static_cast<std::size_t>(by_rank[r]);
        if (suppressed[u]) continue;
        const CropRef a = crop_ref(c, u);
        for (std::int64_t p = start[r]; p < start[r + 1]; ++p) {
            const auto v = static_cast<std::size_t>(nb[static_cast<std::size_t>(p)]);
            if (suppressed[v]) continue;
            const double ov =
                overlap_value(intersect_count(a, crop_ref(c, v)), area[u], area[v], metric, t);
            if (ov > threshold) {
                suppressed[v] = 1;
                out.keeper.push_back(static_cast<std::int64_t>(u));
                out.member.push_back(static_cast<std::int64_t>(v));
            }
        }
    }
    return out;
}

namespace {

// The OR of a group: a growing crop.
struct Candidate {
    std::int32_t x = 0, y = 0, h = 0, w = 0;
    std::vector<std::uint8_t> px;
    std::int64_t area = 0;

    void init(const CropRef& r) {
        x = r.x;
        y = r.y;
        h = r.h;
        w = r.w;
        px.assign(r.data, r.data + static_cast<std::size_t>(h) * w);
        area = 0;
        for (auto v : px) area += v != 0;
    }

    CropRef ref() const { return CropRef{px.data(), x, y, h, w}; }

    void merge(const CropRef& r) {
        if (r.h == 0 || r.w == 0) return;
        if (h == 0 || w == 0) {
            init(r);
            return;
        }
        const std::int32_t nx = std::min(x, r.x), ny = std::min(y, r.y);
        const std::int32_t nx2 = std::max(x + w, r.x + r.w), ny2 = std::max(y + h, r.y + r.h);
        if (nx != x || ny != y || nx2 != x + w || ny2 != y + h) {
            const std::int32_t nw = nx2 - nx, nh = ny2 - ny;
            std::vector<std::uint8_t> grown(static_cast<std::size_t>(nh) * nw, 0);
            for (std::int32_t r0 = 0; r0 < h; ++r0)
                std::memcpy(grown.data() + static_cast<std::size_t>(r0 + y - ny) * nw + (x - nx),
                            px.data() + static_cast<std::size_t>(r0) * w,
                            static_cast<std::size_t>(w));
            px.swap(grown);
            x = nx;
            y = ny;
            w = nw;
            h = nh;
        }
        for (std::int32_t r0 = 0; r0 < r.h; ++r0) {
            std::uint8_t* dst = px.data() + static_cast<std::size_t>(r0 + r.y - y) * w + (r.x - x);
            const std::uint8_t* src = r.data + static_cast<std::size_t>(r0) * r.w;
            for (std::int32_t k = 0; k < r.w; ++k) {
                if (src[k] && !dst[k]) ++area;
                dst[k] = static_cast<std::uint8_t>(dst[k] | (src[k] != 0));
            }
        }
    }
};

bool rects_overlap(const Candidate& a, const CropRef& b) {
    return a.h > 0 && a.w > 0 && b.h > 0 && b.w > 0 &&
           std::max(a.x, b.x) < std::min(a.x + a.w, b.x + b.w) &&
           std::max(a.y, b.y) < std::min(a.y + a.h, b.y + b.h);
}

void append_crop(OwnedCrops& out, const CropRef& r) {
    out.offsets.push_back(r.x);
    out.offsets.push_back(r.y);
    out.shapes.push_back(r.h);
    out.shapes.push_back(r.w);
    out.data.insert(out.data.end(), r.data, r.data + static_cast<std::size_t>(r.h) * r.w);
    out.indptr.push_back(static_cast<std::int64_t>(out.data.size()));
}

// Appends the tight crop of the candidate (an empty crop when it has no pixel).
void append_tight(OwnedCrops& out, const Candidate& cand) {
    std::int32_t y0 = cand.h, y1 = -1, x0 = cand.w, x1 = -1;
    for (std::int32_t r = 0; r < cand.h; ++r) {
        const std::uint8_t* row = cand.px.data() + static_cast<std::size_t>(r) * cand.w;
        for (std::int32_t k = 0; k < cand.w; ++k)
            if (row[k]) {
                y0 = std::min(y0, r);
                y1 = std::max(y1, r);
                x0 = std::min(x0, k);
                x1 = std::max(x1, k);
            }
    }
    if (y1 < 0) {
        append_crop(out, CropRef{nullptr, 0, 0, 0, 0});
        return;
    }
    const std::int32_t th = y1 - y0 + 1, tw = x1 - x0 + 1;
    out.offsets.push_back(cand.x + x0);
    out.offsets.push_back(cand.y + y0);
    out.shapes.push_back(th);
    out.shapes.push_back(tw);
    for (std::int32_t r = 0; r < th; ++r) {
        const std::uint8_t* row = cand.px.data() + static_cast<std::size_t>(y0 + r) * cand.w + x0;
        out.data.insert(out.data.end(), row, row + tw);
    }
    out.indptr.push_back(static_cast<std::int64_t>(out.data.size()));
}

}  // namespace

MaskGroups mask_nmm(const CropSet& c, const std::int64_t* rank, const std::int64_t* class_ids,
                    Metric metric, double threshold) {
    detail::require_permutation(rank, c.n, "rank");
    detail::require_not_nan(threshold, "threshold");
    MaskGroups g;
    g.indptr.push_back(0);
    g.unions.indptr.push_back(0);
    const CountType t = count_type(c.image_h, c.image_w);
    std::vector<std::int64_t> area(c.n);
    for (std::size_t k = 0; k < c.n; ++k) area[k] = crop_area(c, k);

    std::map<std::int64_t, std::vector<std::size_t>> buckets;  // ascending class id
    for (std::size_t k = 0; k < c.n; ++k) buckets[class_ids ? class_ids[k] : 0].push_back(k);
    for (auto& [cls, ids] : buckets) {
        std::sort(ids.begin(), ids.end(),
                  [&](std::size_t a, std::size_t b) { return rank[a] < rank[b]; });
        std::deque<std::size_t> order(ids.begin(), ids.end());  // remaining, best rank first
        while (!order.empty()) {
            const std::size_t leader = order.front();
            order.pop_front();
            const std::size_t first = g.indices.size();
            g.indices.push_back(static_cast<std::int64_t>(leader));
            Candidate cand;
            cand.init(crop_ref(c, leader));
            while (!order.empty()) {
                std::vector<std::size_t> joined;
                std::deque<std::size_t> rest;
                for (std::size_t m : order) {
                    const CropRef r = crop_ref(c, m);
                    bool above = false;
                    if (rects_overlap(cand, r)) {
                        const double ov = overlap_value(intersect_count(cand.ref(), r), area[m],
                                                        cand.area, metric, t);
                        above = ov >= threshold && ov > 0.0;
                    }
                    if (above)
                        joined.push_back(m);
                    else
                        rest.push_back(m);
                }
                if (joined.empty()) break;
                for (std::size_t m : joined) {
                    cand.merge(crop_ref(c, m));
                    g.indices.push_back(static_cast<std::int64_t>(m));
                }
                order.swap(rest);
            }
            g.indptr.push_back(static_cast<std::int64_t>(g.indices.size()));
            if (g.indices.size() - first == 1)
                append_crop(g.unions, crop_ref(c, leader));
            else
                append_tight(g.unions,
                             cand);  // supervision's union crop is the tight box of the union
        }
    }
    return g;
}

}  // namespace fastpipo::masks
