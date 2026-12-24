#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <utility>

#include "checks.hpp"
#include "fastpipo/decode/scores.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/masks/bilinear.hpp"
#include "fastpipo/masks/crops.hpp"
#include "fastpipo/masks/decode.hpp"
#include "fastpipo/masks/overlap.hpp"

// Runtime dispatch to the AVX2 + FMA row kernels on x86-64 (no ifunc: it does not exist on musl).
#include "bilinear_avx2.hpp"
#include "fastpipo/detail/cpu.hpp"

namespace fastpipo::masks {

namespace {

// v0.21: every mask (and every output row of the argmax) is independent, so the decoders split
// them over the pool. A chunk holds at least kChunkPixels output pixels; measured on the benchmark
// machine.
constexpr std::size_t kChunkPixels = std::size_t{1} << 20;

std::size_t items_for(std::size_t pixels_per_item) {
    return std::max<std::size_t>(1, kChunkPixels / std::max<std::size_t>(1, pixels_per_item));
}

// Concatenates per-chunk crops (each with its own indptr starting at 0) in chunk order. A single
// chunk is moved, not copied.
OwnedCrops join_crops(std::vector<OwnedCrops>&& parts) {
    if (parts.size() == 1) return std::move(parts.front());
    OwnedCrops out;
    out.indptr.assign(1, 0);
    std::size_t bytes = 0;
    for (const OwnedCrops& part : parts) bytes += part.data.size();
    out.data.reserve(bytes);
    for (const OwnedCrops& part : parts) {
        const auto base = static_cast<std::int64_t>(out.data.size());
        out.data.insert(out.data.end(), part.data.begin(), part.data.end());
        out.offsets.insert(out.offsets.end(), part.offsets.begin(), part.offsets.end());
        out.shapes.insert(out.shapes.end(), part.shapes.begin(), part.shapes.end());
        for (std::size_t k = 1; k < part.indptr.size(); ++k)
            out.indptr.push_back(base + part.indptr[k]);
    }
    return out;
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

// Room for a mask of up to `bytes` bytes, the next one of `left` masks after `done` others. When
// the data has to move, there is room for the masks to come at the mean size so far: moving large
// crops again and again took longer than computing them.
void make_room(OwnedCrops& out, std::size_t bytes, std::size_t done, std::size_t left) {
    const std::size_t need = out.data.size() + bytes;
    if (need <= out.data.capacity()) return;
    out.data.reserve(need + need / (done + 1) * (left - 1));
}

// Appends the tight crop of the h x w mask `m` to `out`, moved by (ox, oy); an empty mask gets a
// crop of shape {0, 0} at offset {0, 0}. `out.indptr` must hold the start of the first crop. With
// `is_01` the bytes of `m` are 0 or 1 already.
void append_tight(OwnedCrops& out, const std::uint8_t* m, std::int32_t h, std::int32_t w,
                  std::int32_t ox, std::int32_t oy, bool is_01 = true) {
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
        for (std::int32_t y = 0; y < ch; ++y) {
            const std::uint8_t* src = m + static_cast<std::size_t>(y0 + y) * w + x0;
            const auto row = out.data.insert(out.data.end(), src, src + cw);
            if (!is_01)
                for (std::int32_t x = 0; x < cw; ++x) row[x] = row[x] != 0;
        }
    }
    out.indptr.push_back(static_cast<std::int64_t>(out.data.size()));
}

}  // namespace

OwnedCrops dense_to_crops(const std::uint8_t* dense, std::size_t n, std::int32_t h,
                          std::int32_t w) {
    const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    std::vector<OwnedCrops> parts;
    detail::parallel_chunks(
        n, items_for(plane), [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t c, std::size_t lo, std::size_t hi) {
            OwnedCrops part;
            part.indptr.assign(1, 0);
            for (std::size_t i = lo; i < hi; ++i)
                append_tight(part, dense + i * plane, h, w, 0, 0, false);
            parts[c] = std::move(part);
        });
    return join_crops(std::move(parts));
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

// The scalar row kernels; bilinear_avx2.hpp has the vector ones and describes them. `std::fma` is
// the exactly rounded fused multiply-add, so a hardware instruction and the library routine give
// the same bits.
void row_across(const float* p, const Axis& x, std::int32_t c0, std::int32_t c1, float* o) {
    const std::int32_t* xi0 = x.i0.data();
    const std::int32_t* xi1 = x.i1.data();
    const float* xl0 = x.l0.data();
    const float* xl1 = x.l1.data();
    for (std::int32_t c = c0; c < c1; ++c)
        o[c - c0] = std::fma(xl0[c], p[xi0[c]], xl1[c] * p[xi1[c]]);
}

void row_down(const float* t, const float* b, float h0, float h1, std::int32_t n, float* o) {
    for (std::int32_t k = 0; k < n; ++k) o[k] = std::fma(h0, t[k], h1 * b[k]);
}

void row_above(const float* t, const float* b, float h0, float h1, std::int32_t n, float threshold,
               std::uint8_t* d) {
    for (std::int32_t k = 0; k < n; ++k) d[k] = std::fma(h0, t[k], h1 * b[k]) > threshold;
}

void row_argmax(const float* t, const float* b, float h0, float h1, std::int32_t n, float* best,
                std::int32_t* label, std::int32_t cls) {
    for (std::int32_t k = 0; k < n; ++k) {
        const float v = std::fma(h0, t[k], h1 * b[k]);
        if (v > best[k]) {
            best[k] = v;
            label[k] = cls;
        }
    }
}

struct RowKernels {
    decltype(&row_across) across;
    decltype(&row_down) down;
    decltype(&row_above) above;
    decltype(&row_argmax) argmax;
};

RowKernels row_kernels() {
#ifdef FASTPIPO_X86_DISPATCH
    if (masks_avx2_active())
        return {row_across_avx2, row_down_avx2, row_above_avx2, row_argmax_avx2};
#endif
    return {row_across, row_down, row_above, row_argmax};
}

// Neighbouring output rows of an upsample read the same two source rows, and the resize across a
// source row does not depend on the output row. So the two rows last resized across are kept
// (v0.24): an output row costs one `down`, `above` or `argmax`, and a source row one `across`.
struct RowPair {
    std::int32_t at[2] = {-1, -1};  // the source row each buffer holds
    float* row[2] = {nullptr, nullptr};

    // The rows i0 and i1 (i0 or i0 + 1) in t and b. `across(i, o)` writes source row i to o.
    template <typename Across>
    void get(std::int32_t i0, std::int32_t i1, const float*& t, const float*& b, Across&& across) {
        if (at[1] == i0) {
            std::swap(at[0], at[1]);
            std::swap(row[0], row[1]);
        }
        if (at[0] != i0) {
            across(i0, row[0]);
            at[0] = i0;
        }
        t = b = row[0];
        if (i1 == i0) return;
        if (at[1] != i1) {
            across(i1, row[1]);
            at[1] = i1;
        }
        b = row[1];
    }
};

}  // namespace

std::atomic<bool>& masks_simd_enabled() {
    static std::atomic<bool> on{true};
    return on;
}

bool masks_avx2_active() {
#ifdef FASTPIPO_X86_DISPATCH
    const auto& f = ::fastpipo::detail::cpu_features();
    return f.avx2 && f.fma && masks_simd_enabled().load(std::memory_order_relaxed);
#else
    return false;
#endif
}

void bilinear(const float* src, std::int32_t, std::int32_t, std::ptrdiff_t row_stride,
              const Axis& y, const Axis& x, std::int32_t r0, std::int32_t r1, std::int32_t c0,
              std::int32_t c1, float* out, std::ptrdiff_t out_row_stride) {
    const std::int32_t n = c1 - c0;
    if (n <= 0) return;
    const RowKernels kernels = row_kernels();
    std::vector<float> buffer(2 * static_cast<std::size_t>(n));
    RowPair rows;
    rows.row[0] = buffer.data();
    rows.row[1] = buffer.data() + n;
    for (std::int32_t r = r0; r < r1; ++r) {
        const float *t = nullptr, *b = nullptr;
        rows.get(y.i0[r], y.i1[r], t, b, [&](std::int32_t i, float* o) {
            kernels.across(src + static_cast<std::ptrdiff_t>(i) * row_stride, x, c0, c1, o);
        });
        kernels.down(t, b, y.l0[r], y.l1[r], n,
                     out + static_cast<std::ptrdiff_t>(r - r0) * out_row_stride);
    }
}

namespace {

// The axes of a geometry with a non-empty output: (win) -> (out), and (map) -> (mid) when the map
// is resized first. Read-only, shared by the threads.
struct Axes {
    Axis y, x, mid_y, mid_x;
    bool two_step;

    explicit Axes(const DecodeGeometry& g) : two_step(g.mid_h != g.map_h || g.mid_w != g.map_w) {
        y = resize_axis(g.win_h, g.out_h, g.mode);
        x = resize_axis(g.win_w, g.out_w, g.mode);
        if (!two_step) return;
        mid_y = resize_axis(g.map_h, g.mid_h, g.mode);
        mid_x = resize_axis(g.map_w, g.mid_w, g.mode);
    }
};

// The two rows behind every output row of one map, computed on demand: the map at the model input
// size is never stored, only the rows and columns that are read are computed. Ask for rows in
// ascending order.
class MapRows {
public:
    MapRows(const DecodeGeometry& g, const Axes& axes, const RowKernels& kernels)
        : g_(g),
          axes_(axes),
          kernels_(kernels),
          mid_w_(axes.two_step ? static_cast<std::size_t>(g.mid_w) : 0),
          buffer_(2 * static_cast<std::size_t>(g.out_w) + 4 * mid_w_) {}

    // Output columns [c0, c1) of `map`, c0 < c1.
    void start(const float* map, std::int32_t c0, std::int32_t c1) {
        map_ = map;
        c0_ = c0;
        c1_ = c1;
        // indices of an axis do not decrease, so the first and last column bound what is read
        m0_ = g_.left + axes_.x.i0[c0];
        m1_ = g_.left + axes_.x.i1[c1 - 1] + 1;
        float* p = buffer_.data();
        rows_ = pair(p, static_cast<std::size_t>(g_.out_w));
        p += 2 * static_cast<std::size_t>(g_.out_w);
        source_ = pair(p, mid_w_);
        mid_ = pair(p + 2 * mid_w_, mid_w_);
        next_ = 0;
    }

    // Output row r is fma(l0, t, l1 * b) with the weights of `axes.y` at r.
    void get(std::int32_t r, const float*& t, const float*& b) {
        rows_.get(axes_.y.i0[r], axes_.y.i1[r], t, b, [&](std::int32_t i, float* o) {
            kernels_.across(window_row(g_.top + i) + g_.left, axes_.x, c0_, c1_, o);
        });
    }

private:
    static RowPair pair(float* p, std::size_t width) {
        RowPair r;
        r.row[0] = p;
        r.row[1] = p + width;
        return r;
    }

    // Row r of the map at the model input size; valid in columns [m0, m1) until the next-but-one
    // call.
    const float* window_row(std::int32_t r) {
        if (!axes_.two_step) return map_ + static_cast<std::ptrdiff_t>(r) * g_.map_w;
        for (int k = 0; k < 2; ++k)
            if (mid_.at[k] == r) return mid_.row[k];
        const float *t = nullptr, *b = nullptr;
        source_.get(axes_.mid_y.i0[r], axes_.mid_y.i1[r], t, b, [&](std::int32_t i, float* o) {
            kernels_.across(map_ + static_cast<std::ptrdiff_t>(i) * g_.map_w, axes_.mid_x, m0_, m1_,
                            o);
        });
        const int slot = next_;
        next_ ^= 1;
        kernels_.down(t, b, axes_.mid_y.l0[r], axes_.mid_y.l1[r], m1_ - m0_, mid_.row[slot] + m0_);
        mid_.at[slot] = r;
        return mid_.row[slot];
    }

    const DecodeGeometry& g_;
    const Axes& axes_;
    RowKernels kernels_;
    std::size_t mid_w_;
    std::vector<float> buffer_;
    const float* map_ = nullptr;
    std::int32_t c0_ = 0, c1_ = 0, m0_ = 0, m1_ = 0;
    RowPair rows_, source_, mid_;
    int next_ = 0;
};

}  // namespace

namespace {

// Conservative window of the placed result where `value > threshold` can hold, as output rows
// [r0, r1) and columns [c0, c1) of the (out_h, out_w) result, found on the source map alone.
//
// One resize: output (r, c) reads the pixels (y.i0[r] | y.i1[r], x.i0[c] | x.i1[c]) of its source
// (a 2 x 2 block, 1 x 1 for nearest). Let x be the largest of the four values. Every step of the
// kernel fma(h0, fma(w0, a, w1 * b), h1 * fma(w0, c, w1 * d)) is monotone in its inputs (the
// weights are >= 0 and rounding is monotone), so the result is at most the result for four copies
// of x. That is x times weights that sum to 1 within u = 2^-24 (each weight is a float32 rounding
// of a value in [0, 1]), through four roundings of relative size at most u, so it is below x + 8 u
// |x| = x + 2^-21 |x|. Two resizes in a row are below x + 2^-20 (1 + 2^-21) |x|. So a result can
// only pass the threshold when a source pixel it reads, directly or through the first resize, has
// g(v) = v + 2^-19 |v| > threshold (a factor of about 2 of slack for two resizes): g increases with
// v, so max g(v) over the pixels is g(x). A value far from the threshold in magnitude (a -1e9
// sentinel) therefore does not widen the window. Nearest copies a source value (a + (+-0)), so its
// pixel is active exactly when `value > threshold`. The block of output (r, c) is the one at
// (y.i0[r], x.i0[c]) (i1 is i0 or i0 + 1), so an active source pixel p activates the blocks whose
// top-left corner is p, p - (0, 1), p - (1, 0) or p - (1, 1), and the window of each axis is the
// output indices whose i0 meets the range of those corners (the i0 of an axis is non-decreasing, so
// they form one range). With two resizes the window of the first one, cut to [top, top + win_h) x
// [left, left + win_w), is the range of active pixels of the second.
struct Span {
    std::int32_t lo, hi;  // inclusive, empty when hi < lo
    bool empty() const { return hi < lo; }
};

// The output indices whose block meets the active source indices `active`.
Span outputs_of(const Axis& a, Span active, bool nearest) {
    const std::int32_t lo = nearest ? active.lo : active.lo - 1;
    const auto first = std::lower_bound(a.i0.begin(), a.i0.end(), lo);
    const auto last = std::upper_bound(first, a.i0.end(), active.hi);
    return {static_cast<std::int32_t>(first - a.i0.begin()),
            static_cast<std::int32_t>(last - a.i0.begin()) - 1};
}

// The indices of `s` inside [start, start + size), counted from `start`.
Span cut(Span s, std::int32_t start, std::int32_t size) {
    return {std::max(s.lo - start, 0), std::min(s.hi - start, size - 1)};
}

ThresholdWindow window_of(const float* map, const DecodeGeometry& g, const Axes& axes,
                          float threshold) {
    const bool nearest = g.mode != Interp::Bilinear;
    const double thr = static_cast<double>(threshold);
    const double margin = nearest ? 0.0 : 1.0 / 524288.0;  // 2^-19, exact
    // The relative bound does not hold for subnormal values. It is not needed for a threshold of 0
    // (pixels <= 0 give a result <= 0); any other threshold that small gets an absolute margin.
    const double tiny = !nearest && thr != 0.0 && std::fabs(thr) < 1e-30 ? 1e-40 : 0.0;
    const auto active = [&](float f) {
        const double v = static_cast<double>(f);
        return v + std::fabs(v) * margin + tiny > thr;
    };
    // without a first resize only the window of the map is read
    const std::int32_t top = axes.two_step ? 0 : g.top, left = axes.two_step ? 0 : g.left;
    const std::int32_t h = axes.two_step ? g.map_h : g.win_h;
    const std::int32_t w = axes.two_step ? g.map_w : g.win_w;
    Span rows{h, -1}, cols{w, -1};
    for (std::int32_t r = 0; r < h; ++r) {
        const float* row = map + static_cast<std::ptrdiff_t>(top + r) * g.map_w + left;
        std::int32_t any = 0;  // no early exit: the compiler vectorizes this loop
        for (std::int32_t c = 0; c < w; ++c) any |= static_cast<std::int32_t>(active(row[c]));
        if (!any) continue;
        std::int32_t first = 0, last = w - 1;
        while (!active(row[first])) ++first;
        while (!active(row[last])) --last;
        rows = {std::min(rows.lo, r), r};
        cols = {std::min(cols.lo, first), std::max(cols.hi, last)};
    }
    if (rows.empty()) return {0, 0, 0, 0};
    if (axes.two_step) {
        rows = cut(outputs_of(axes.mid_y, rows, nearest), g.top, g.win_h);
        cols = cut(outputs_of(axes.mid_x, cols, nearest), g.left, g.win_w);
        if (rows.empty() || cols.empty()) return {0, 0, 0, 0};
    }
    rows = outputs_of(axes.y, rows, nearest);
    cols = outputs_of(axes.x, cols, nearest);
    if (rows.empty() || cols.empty()) return {0, 0, 0, 0};
    return {rows.lo, rows.hi + 1, cols.lo, cols.hi + 1};
}

}  // namespace

namespace {

// decode_argmax decides most of an image on the source maps (v0.24). The output is split into
// blocks of whole source cells. By the bound above, every value of class c in a block is at most
// g(largest source value the block reads), and by the same argument from below at least the
// smallest one minus that margin. A class whose upper bound is below the lower bound of another
// class cannot win, nor tie, anywhere in the block; when one class is left, it is the label of the
// block, and otherwise only the classes that are left are resized there.
struct Block {
    std::int32_t out0, out1;  // output indices [out0, out1)
    std::int32_t src0, src1;  // the source indices they read, inclusive
};

// Consecutive output indices of an axis as blocks of at least `smallest` indices (the last one may
// be shorter) and fewer than kLongest + smallest.
std::vector<Block> blocks_of(const Axis& outer, const Axis& mid, bool two_step, std::int32_t start,
                             std::int32_t smallest) {
    constexpr std::int32_t kLongest = 64;
    std::vector<Block> blocks;
    for (std::int32_t k = 0; k < static_cast<std::int32_t>(outer.i0.size()); ++k) {
        std::int32_t lo = outer.i0[k] + start, hi = outer.i1[k] + start;
        if (two_step) {
            lo = mid.i0[lo];
            hi = mid.i1[hi];
        }
        const std::int32_t size = blocks.empty() ? 0 : k - blocks.back().out0;
        const bool same = size > 0 && blocks.back().src0 == lo && blocks.back().src1 == hi;
        if (size > 0 && (size < smallest || (same && size < kLongest))) {
            blocks.back().out1 = k + 1;
            blocks.back().src1 = std::max(blocks.back().src1, hi);
        } else {
            blocks.push_back({k, k + 1, lo, hi});
        }
    }
    return blocks;
}

class ArgmaxDecoder {
public:
    ArgmaxDecoder(const float* maps, std::int32_t n, const DecodeGeometry& g, const Axes& axes,
                  const RowKernels& kernels, const std::vector<Block>& columns, std::int32_t* out)
        : maps_(maps),
          n_(n),
          g_(g),
          axes_(axes),
          kernels_(kernels),
          columns_(columns),
          out_(out),
          map_px_(static_cast<std::size_t>(g.map_h) * g.map_w) {}

    // Labels of the output rows [r0, r1), every class resized. Ask for rows in ascending order.
    void every_class(std::int32_t r0, std::int32_t r1) {
        if (whole_.empty()) {
            whole_.reserve(static_cast<std::size_t>(n_));
            for (std::int32_t c = 0; c < n_; ++c) {
                whole_.emplace_back(g_, axes_, kernels_);
                whole_.back().start(maps_ + c * map_px_, 0, g_.out_w);
            }
        }
        best_.resize(std::max(best_.size(), static_cast<std::size_t>(g_.out_w)));
        for (std::int32_t r = r0; r < r1; ++r) {
            std::int32_t* labels = label_row(r);
            std::fill(labels, labels + g_.out_w, 0);
            for (std::int32_t c = 0; c < n_; ++c) {
                const float *t = nullptr, *b = nullptr;
                whole_[c].get(r, t, b);
                if (c == 0)
                    kernels_.down(t, b, axes_.y.l0[r], axes_.y.l1[r], g_.out_w, best_.data());
                else
                    kernels_.argmax(t, b, axes_.y.l0[r], axes_.y.l1[r], g_.out_w, best_.data(),
                                    labels, c);
            }
        }
    }

    // Labels of a block of rows. Returns false when the bounds left too much open to be worth it.
    bool decide(const Block& rows) {
        const std::size_t open = find_candidates(rows);
        if (2 * open > columns_.size() * static_cast<std::size_t>(n_)) {
            every_class(rows.out0, rows.out1);
            return false;
        }
        // Decided blocks get their label, and an infinite value that no class can beat.
        constexpr float kInf = std::numeric_limits<float>::infinity();
        const std::size_t width = static_cast<std::size_t>(g_.out_w);
        best_.resize(std::max(best_.size(), width * (rows.out1 - rows.out0)));
        std::int32_t* first = label_row(rows.out0);
        for (std::size_t x = 0; x < columns_.size(); ++x) {
            const bool decided = left_[x] == 1;
            std::fill(first + columns_[x].out0, first + columns_[x].out1, decided ? last_[x] : 0);
            std::fill(best_.data() + columns_[x].out0, best_.data() + columns_[x].out1,
                      decided ? kInf : -kInf);
        }
        for (std::int32_t r = rows.out0 + 1; r < rows.out1; ++r) {
            std::copy(first, first + width, label_row(r));
            if (open > 0)
                std::copy(best_.data(), best_.data() + width,
                          best_.data() + width * (r - rows.out0));
        }
        if (open > 0)
            for (std::int32_t c = 0; c < n_; ++c) resize_candidates(rows, c);
        return true;
    }

private:
    std::int32_t* label_row(std::int32_t r) const {
        return out_ + static_cast<std::size_t>(g_.place_top + r) * g_.cvs_w() + g_.place_left;
    }

    bool is_candidate(std::int32_t c, std::size_t x) const {
        return upper_[static_cast<std::size_t>(c) * columns_.size() + x] >= lower_[x];
    }

    // Fills upper_, lower_ (the largest lower bound), left_ (classes that may win) and last_ (one
    // of them) of every column block; returns the (class, block) pairs that have to be resized.
    std::size_t find_candidates(const Block& rows) {
        const std::size_t blocks = columns_.size(), w = static_cast<std::size_t>(g_.map_w);
        high_.resize(w);
        low_.resize(w);
        upper_.resize(static_cast<std::size_t>(n_) * blocks);
        lower_.assign(blocks, -std::numeric_limits<float>::infinity());
        left_.assign(blocks, 0);
        last_.assign(blocks, 0);
        // 2^-18, twice the margin of the threshold windows: these sums are rounded to float. The
        // absolute part covers subnormal values, where the relative bound does not hold.
        constexpr float kMargin = 1.0f / 262144.0f, kTiny = 1e-37f;
        for (std::int32_t c = 0; c < n_; ++c) {
            const float* row = maps_ + c * map_px_ + static_cast<std::size_t>(rows.src0) * w;
            std::copy(row, row + w, high_.begin());
            std::copy(row, row + w, low_.begin());
            for (std::int32_t r = rows.src0 + 1; r <= rows.src1; ++r) {
                row += w;
                for (std::size_t k = 0; k < w; ++k) {
                    high_[k] = std::max(high_[k], row[k]);
                    low_[k] = std::min(low_[k], row[k]);
                }
            }
            float* upper = upper_.data() + static_cast<std::size_t>(c) * blocks;
            for (std::size_t x = 0; x < blocks; ++x) {
                float hi = high_[columns_[x].src0], lo = low_[columns_[x].src0];
                for (std::int32_t k = columns_[x].src0 + 1; k <= columns_[x].src1; ++k) {
                    hi = std::max(hi, high_[k]);
                    lo = std::min(lo, low_[k]);
                }
                upper[x] = hi + std::fabs(hi) * kMargin + kTiny;
                lower_[x] = std::max(lower_[x], lo - std::fabs(lo) * kMargin - kTiny);
            }
        }
        for (std::int32_t c = 0; c < n_; ++c)
            for (std::size_t x = 0; x < blocks; ++x) {
                const bool in = is_candidate(c, x);
                left_[x] += in;
                last_[x] = in ? c : last_[x];
            }
        std::size_t open = 0;
        for (const std::int32_t count : left_) open += count > 1 ? count : 0;
        return open;
    }

    // Class c against the best value so far, in the undecided blocks where it may win. The runs are
    // widened to whole vectors and joined over short gaps: more classes than needed never change a
    // label, because their values are computed as everywhere else.
    void resize_candidates(const Block& rows, std::int32_t c) {
        constexpr std::int32_t kGap = 32;
        runs_.clear();
        for (std::size_t x = 0; x < columns_.size(); ++x) {
            if (left_[x] == 1 || !is_candidate(c, x)) continue;
            const std::int32_t lo = columns_[x].out0 / 8 * 8;
            const std::int32_t hi = std::min((columns_[x].out1 + 7) / 8 * 8, g_.out_w);
            if (!runs_.empty() && lo <= runs_.back().second + kGap)
                runs_.back().second = hi;
            else
                runs_.emplace_back(lo, hi);
        }
        if (runs_.empty()) return;
        if (!part_) part_.emplace(g_, axes_, kernels_);
        const std::size_t width = static_cast<std::size_t>(g_.out_w);
        for (const auto& [lo, hi] : runs_) {
            part_->start(maps_ + c * map_px_, lo, hi);
            for (std::int32_t r = rows.out0; r < rows.out1; ++r) {
                const float *t = nullptr, *b = nullptr;
                part_->get(r, t, b);
                kernels_.argmax(t, b, axes_.y.l0[r], axes_.y.l1[r], hi - lo,
                                best_.data() + width * (r - rows.out0) + lo, label_row(r) + lo, c);
            }
        }
    }

    const float* maps_;
    std::int32_t n_;
    const DecodeGeometry& g_;
    const Axes& axes_;
    RowKernels kernels_;
    const std::vector<Block>& columns_;
    std::int32_t* out_;
    std::size_t map_px_;
    std::vector<MapRows> whole_;   // every class over whole rows
    std::optional<MapRows> part_;  // one class over a run of columns
    std::vector<float> best_, high_, low_, upper_, lower_;
    std::vector<std::int32_t> left_, last_;
    std::vector<std::pair<std::int32_t, std::int32_t>> runs_;
};

}  // namespace

void decode_argmax(const float* maps, std::int32_t n, const DecodeGeometry& g, std::int32_t* out,
                   std::int32_t fill) {
    const std::int32_t cvs_h = g.cvs_h(), cvs_w = g.cvs_w();
    std::fill(out, out + static_cast<std::size_t>(cvs_h) * cvs_w, fill);
    if (g.out_h == 0 || g.out_w == 0) return;
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    const std::size_t out_px = static_cast<std::size_t>(g.out_h) * g.out_w;
    const Axes axes(g);
    const RowKernels kernels = row_kernels();
    // The bounds read every source value once or twice, which pays off when the image is much
    // larger than the maps. They hold for finite maps and for the weights of a bilinear resize.
    constexpr std::size_t kMinUpscale = 8;
    const bool bounded = n > 1 && g.mode == Interp::Bilinear && out_px >= kMinUpscale * map_px &&
                         all_finite(maps, static_cast<std::size_t>(n) * map_px);
    constexpr std::int32_t kBlockRows = 8, kBlockColumns = 24;
    std::vector<Block> rows, columns;
    if (bounded) {
        rows = blocks_of(axes.y, axes.mid_y, axes.two_step, g.top, kBlockRows);
        columns = blocks_of(axes.x, axes.mid_x, axes.two_step, g.left, kBlockColumns);
    } else {
        for (std::int32_t r = 0; r < g.out_h; r += kBlockRows)
            rows.push_back({r, std::min(r + kBlockRows, g.out_h), 0, 0});
    }
    // Output rows are independent: each chunk keeps its own rows of every map.
    const std::size_t block_cost =
        out_px / std::max<std::size_t>(1, rows.size()) * static_cast<std::size_t>(n);
    detail::parallel_for(rows.size(), items_for(block_cost), [&](std::size_t lo, std::size_t hi) {
        ArgmaxDecoder decoder(maps, n, g, axes, kernels, columns, out);
        // On maps without clear regions the bounds are tried less and less often.
        std::size_t skip = bounded ? 0 : hi, wait = 1;
        for (std::size_t k = lo; k < hi; ++k) {
            if (skip > 0) {
                --skip;
                decoder.every_class(rows[k].out0, rows[k].out1);
            } else if (decoder.decide(rows[k])) {
                wait = 1;
            } else {
                skip = wait;
                wait = std::min<std::size_t>(2 * wait, 16);
            }
        }
    });
}

void decode_threshold(const float* maps, std::int32_t i0, std::int32_t i1, const DecodeGeometry& g,
                      float threshold, std::uint8_t* out, const std::int32_t* bounds,
                      std::uint8_t fill, bool out_is_zero) {
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    const std::int32_t cvs_h = g.cvs_h(), cvs_w = g.cvs_w();
    const std::size_t out_px = static_cast<std::size_t>(cvs_h) * cvs_w;
    // The placed rectangle, in canvas coordinates: rows [pr0, pr1), columns [pc0, pc1).
    const std::int32_t pr0 = g.place_top, pr1 = g.place_top + g.out_h;
    const std::int32_t pc0 = g.place_left, pc1 = g.place_left + g.out_w;
    const bool empty = g.out_h == 0 || g.out_w == 0;
    const bool whole = cvs_h == g.out_h && cvs_w == g.out_w;
    // The search of the window reads the whole map.
    constexpr std::size_t kMinUpscale = 4;
    std::optional<Axes> axes;
    if (!empty) axes.emplace(g);
    const RowKernels kernels = row_kernels();
    // Every mask is independent and writes only its own plane.
    const std::size_t count = i1 > i0 ? static_cast<std::size_t>(i1 - i0) : 0;
    detail::parallel_for(count, items_for(out_px), [&](std::size_t lo, std::size_t hi) {
        std::optional<MapRows> rows;
        if (!empty) rows.emplace(g, *axes, kernels);
        for (std::int32_t i = i0 + static_cast<std::int32_t>(lo);
             i < i0 + static_cast<std::int32_t>(hi); ++i) {
            std::uint8_t* dst = out + static_cast<std::size_t>(i - i0) * out_px;
            std::int32_t c0 = 0, r0 = 0, c1 = cvs_w, r1 = cvs_h;
            if (bounds) {
                c0 = bounds[4 * i];
                r0 = bounds[4 * i + 1];
                c1 = bounds[4 * i + 2];
                r1 = bounds[4 * i + 3];
                if (!out_is_zero) std::memset(dst, 0, out_px);
                if (c1 <= c0 || r1 <= r0) continue;
            } else if (!whole) {  // part of the canvas is not decoded
                if (fill || !out_is_zero) std::memset(dst, fill, out_px);
            }
            // whether the decoded pixels are 0 already
            const bool zeroed = bounds || (whole ? out_is_zero : fill == 0);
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
            std::int32_t dr0 = std::max(r0, pr0), dr1 = std::min(r1, pr1);
            std::int32_t dc0 = std::max(c0, pc0), dc1 = std::min(c1, pc1);
            if (dr1 <= dr0 || dc1 <= dc0) continue;
            if (static_cast<std::size_t>(dr1 - dr0) * (dc1 - dc0) >= kMinUpscale * map_px) {
                // and of that, only the window where a pixel can be set (v0.24)
                if (!zeroed)
                    for (std::int32_t r = dr0; r < dr1; ++r)
                        std::memset(dst + static_cast<std::size_t>(r) * cvs_w + dc0, 0,
                                    static_cast<std::size_t>(dc1 - dc0));
                const ThresholdWindow w = window_of(maps + i * map_px, g, *axes, threshold);
                dr0 = std::max(dr0, w.r0 + pr0);
                dr1 = std::min(dr1, w.r1 + pr0);
                dc0 = std::max(dc0, w.c0 + pc0);
                dc1 = std::min(dc1, w.c1 + pc0);
                if (dr1 <= dr0 || dc1 <= dc0) continue;
            }
            rows->start(maps + i * map_px, dc0 - pc0, dc1 - pc0);
            for (std::int32_t r = dr0; r < dr1; ++r) {
                const float *t = nullptr, *b = nullptr;
                rows->get(r - pr0, t, b);
                kernels.above(t, b, axes->y.l0[r - pr0], axes->y.l1[r - pr0], dc1 - dc0, threshold,
                              dst + static_cast<std::size_t>(r) * cvs_w + dc0);
            }
        }
    });
}

ThresholdWindow decode_threshold_window(const float* map, const DecodeGeometry& g,
                                        float threshold) {
    if (g.out_h == 0 || g.out_w == 0) return ThresholdWindow{0, 0, 0, 0};
    return window_of(map, g, Axes(g), threshold);
}

OwnedCrops decode_threshold_crops(const float* maps, std::int32_t n, const DecodeGeometry& g,
                                  float threshold, std::uint8_t fill, const std::int32_t* bounds) {
    const std::int32_t cvs_h = g.cvs_h(), cvs_w = g.cvs_w();
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    const bool empty = g.out_h == 0 || g.out_w == 0;
    const bool whole = !empty && g.out_h == cvs_h && g.out_w == cvs_w;
    const std::size_t count = n > 0 ? static_cast<std::size_t>(n) : 0;
    std::vector<OwnedCrops> parts;
    std::optional<Axes> axes;
    if (!empty) axes.emplace(g);
    const RowKernels kernels = row_kernels();
    if (bounds) {
        std::size_t area = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::int32_t* q = bounds + 4 * i;
            area += static_cast<std::size_t>(std::max(q[2] - q[0], 0)) * std::max(q[3] - q[1], 0);
        }
        detail::parallel_chunks(
            count, items_for(area / std::max<std::size_t>(1, count)),
            [&](std::size_t chunks) { parts.resize(chunks); },
            [&](std::size_t chunk, std::size_t lo, std::size_t hi) {
                OwnedCrops part;
                part.indptr.assign(1, 0);
                std::vector<std::uint8_t> plane;
                std::optional<MapRows> rows;
                if (!empty) rows.emplace(g, *axes, kernels);
                for (std::size_t i = lo; i < hi; ++i) {
                    const std::int32_t* q = bounds + 4 * i;
                    // the bounds, and the part of them that is decoded
                    std::int32_t c0 = q[0], r0 = q[1], c1 = q[2], r1 = q[3];
                    const std::int32_t dc0 = std::max(c0, g.place_left);
                    const std::int32_t dc1 = std::min(c1, g.place_left + g.out_w);
                    const std::int32_t dr0 = std::max(r0, g.place_top);
                    const std::int32_t dr1 = std::min(r1, g.place_top + g.out_h);
                    const bool decodes = dc0 < dc1 && dr0 < dr1;
                    if (!fill) {  // nothing is set outside the decoded part
                        c0 = dc0;
                        c1 = dc1;
                        r0 = dr0;
                        r1 = dr1;
                    }
                    if (c1 <= c0 || r1 <= r0) {
                        append_tight(part, nullptr, 0, 0, 0, 0);
                        continue;
                    }
                    const std::int32_t w = c1 - c0, h = r1 - r0;
                    plane.resize(static_cast<std::size_t>(w) * h);
                    if (fill) std::fill(plane.begin(), plane.end(), fill);
                    if (decodes) {
                        rows->start(maps + i * map_px, dc0 - g.place_left, dc1 - g.place_left);
                        for (std::int32_t r = dr0; r < dr1; ++r) {
                            const float *t = nullptr, *b = nullptr;
                            const std::int32_t y = r - g.place_top;
                            rows->get(y, t, b);
                            kernels.above(
                                t, b, axes->y.l0[y], axes->y.l1[y], dc1 - dc0, threshold,
                                plane.data() + static_cast<std::size_t>(r - r0) * w + (dc0 - c0));
                        }
                    }
                    append_tight(part, plane.data(), h, w, c0, r0);
                }
                parts[chunk] = std::move(part);
            });
        return join_crops(std::move(parts));
    }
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
        return join_crops(std::move(parts));
    }
    // A mask costs about its map plus its window; the window is not known before the decode.
    const std::size_t per_mask = static_cast<std::size_t>(g.mid_h) * g.mid_w + g.out_w;
    detail::parallel_chunks(
        count, items_for(4 * per_mask), [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t chunk, std::size_t lo, std::size_t hi) {
            OwnedCrops part;
            part.indptr.assign(1, 0);
            std::vector<std::uint8_t> plane;
            std::optional<MapRows> rows;
            if (!empty) rows.emplace(g, *axes, kernels);
            for (std::size_t i = lo; i < hi; ++i) {
                const float* map = maps + i * map_px;
                ThresholdWindow w{0, 0, 0, 0};
                if (!empty) w = window_of(map, g, *axes, threshold);
                if (w.r1 <= w.r0) {
                    append_tight(part, nullptr, 0, 0, 0, 0);
                    continue;
                }
                const std::int32_t wh = w.r1 - w.r0, ww = w.c1 - w.c0;
                plane.resize(static_cast<std::size_t>(wh) * ww);
                make_room(part, plane.size(), i - lo, hi - i);
                rows->start(map, w.c0, w.c1);
                for (std::int32_t r = w.r0; r < w.r1; ++r) {
                    const float *t = nullptr, *b = nullptr;
                    rows->get(r, t, b);
                    kernels.above(t, b, axes->y.l0[r], axes->y.l1[r], ww, threshold,
                                  plane.data() + static_cast<std::size_t>(r - w.r0) * ww);
                }
                append_tight(part, plane.data(), wh, ww, g.place_left + w.c0, g.place_top + w.r0);
            }
            parts[chunk] = std::move(part);
        });
    return join_crops(std::move(parts));
}

namespace {

// The part of an expanded box inside the (H, W) image, and the resize of its map to the box.
struct PastedMap {
    std::int64_t x0, y0;
    std::int32_t cols, rows;  // 0 when the box is outside the image
    Axis y, x;

    PastedMap(const std::int64_t* box, std::int32_t size, std::int32_t H, std::int32_t W)
        : x0(std::max<std::int64_t>(box[0], 0)), y0(std::max<std::int64_t>(box[1], 0)) {
        const std::int64_t w = std::max<std::int64_t>(box[2] - box[0] + 1, 1);
        const std::int64_t h = std::max<std::int64_t>(box[3] - box[1] + 1, 1);
        const std::int64_t x1 = std::min<std::int64_t>(box[2] + 1, W);
        const std::int64_t y1 = std::min<std::int64_t>(box[3] + 1, H);
        const bool inside = x1 > x0 && y1 > y0;
        cols = inside ? static_cast<std::int32_t>(x1 - x0) : 0;
        rows = inside ? static_cast<std::int32_t>(y1 - y0) : 0;
        if (!inside) return;
        x = bilinear_axis(size, static_cast<std::int32_t>(w),
                          static_cast<std::int32_t>(x0 - box[0]),
                          static_cast<std::int32_t>(x1 - box[0]));
        y = bilinear_axis(size, static_cast<std::int32_t>(h),
                          static_cast<std::int32_t>(y0 - box[1]),
                          static_cast<std::int32_t>(y1 - box[1]));
    }

    // Writes `value > threshold` of the (rows, cols) part to `out`.
    void decode(const float* map, std::int32_t size, float threshold, const RowKernels& kernels,
                std::vector<float>& buffer, std::uint8_t* out, std::size_t stride) const {
        buffer.resize(2 * static_cast<std::size_t>(cols));
        RowPair pair;
        pair.row[0] = buffer.data();
        pair.row[1] = buffer.data() + cols;
        for (std::int32_t r = 0; r < rows; ++r) {
            const float *t = nullptr, *b = nullptr;
            pair.get(y.i0[r], y.i1[r], t, b, [&](std::int32_t i, float* o) {
                kernels.across(map + static_cast<std::ptrdiff_t>(i) * size, x, 0, cols, o);
            });
            kernels.above(t, b, y.l0[r], y.l1[r], cols, threshold,
                          out + static_cast<std::size_t>(r) * stride);
        }
    }
};

}  // namespace

void paste_threshold(const float* padded, std::int32_t size, const std::int64_t* boxes,
                     std::int32_t i0, std::int32_t i1, std::int32_t H, std::int32_t W,
                     float threshold, std::uint8_t* out, bool out_is_zero) {
    const std::size_t out_px = static_cast<std::size_t>(H) * W;
    const std::size_t map_px = static_cast<std::size_t>(size) * size;
    const std::size_t count = i1 > i0 ? static_cast<std::size_t>(i1 - i0) : 0;
    const RowKernels kernels = row_kernels();
    detail::parallel_for(count, items_for(out_px), [&](std::size_t lo, std::size_t hi) {
        std::vector<float> buffer;
        for (std::size_t k = lo; k < hi; ++k) {
            const std::size_t i = static_cast<std::size_t>(i0) + k;
            std::uint8_t* dst = out + k * out_px;
            if (!out_is_zero) std::memset(dst, 0, out_px);
            const PastedMap m(boxes + 4 * i, size, H, W);
            if (m.rows == 0) continue;
            m.decode(padded + i * map_px, size, threshold, kernels, buffer,
                     dst + static_cast<std::size_t>(m.y0) * W + m.x0, static_cast<std::size_t>(W));
        }
    });
}

OwnedCrops paste_threshold_crops(const float* padded, std::int32_t size, const std::int64_t* boxes,
                                 std::int32_t n, std::int32_t H, std::int32_t W, float threshold) {
    const std::size_t map_px = static_cast<std::size_t>(size) * size;
    const std::size_t count = n > 0 ? static_cast<std::size_t>(n) : 0;
    const RowKernels kernels = row_kernels();
    std::size_t area = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::int64_t* q = boxes + 4 * i;
        const std::int64_t w =
            std::min<std::int64_t>(q[2] + 1, W) - std::max<std::int64_t>(q[0], 0);
        const std::int64_t h =
            std::min<std::int64_t>(q[3] + 1, H) - std::max<std::int64_t>(q[1], 0);
        if (w > 0 && h > 0) area += static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    }
    std::vector<OwnedCrops> parts;
    detail::parallel_chunks(
        count, items_for(area / std::max<std::size_t>(1, count)),
        [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t chunk, std::size_t lo, std::size_t hi) {
            OwnedCrops part;
            part.indptr.assign(1, 0);
            std::vector<float> buffer;
            std::vector<std::uint8_t> plane;
            for (std::size_t i = lo; i < hi; ++i) {
                const PastedMap m(boxes + 4 * i, size, H, W);
                plane.resize(static_cast<std::size_t>(m.rows) * m.cols);
                if (m.rows > 0)
                    m.decode(padded + i * map_px, size, threshold, kernels, buffer, plane.data(),
                             static_cast<std::size_t>(m.cols));
                append_tight(part, plane.data(), m.rows, m.cols, static_cast<std::int32_t>(m.x0),
                             static_cast<std::int32_t>(m.y0));
            }
            parts[chunk] = std::move(part);
        });
    return join_crops(std::move(parts));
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
