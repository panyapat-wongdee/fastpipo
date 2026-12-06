#include "fastpipo/masks/crops.hpp"

#include <algorithm>
#include <cstring>

namespace fastpipo::masks {

OwnedCrops dense_to_crops(const std::uint8_t* dense, std::size_t n, std::int32_t h,
                          std::int32_t w) {
    OwnedCrops out;
    out.indptr.assign(n + 1, 0);
    out.offsets.assign(n * 2, 0);
    out.shapes.assign(n * 2, 0);
    const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t* m = dense + i * plane;
        std::int32_t y0 = h, y1 = -1, x0 = w, x1 = -1;
        for (std::int32_t y = 0; y < h; ++y) {
            const std::uint8_t* row = m + static_cast<std::size_t>(y) * w;
            std::int32_t first = -1, last = -1;
            for (std::int32_t x = 0; x < w; ++x)
                if (row[x]) {
                    first = x;
                    break;
                }
            if (first < 0) continue;
            for (std::int32_t x = w - 1; x >= first; --x)
                if (row[x]) {
                    last = x;
                    break;
                }
            y0 = std::min(y0, y);
            y1 = y;
            x0 = std::min(x0, first);
            x1 = std::max(x1, last);
        }
        if (y1 >= 0) {
            const std::int32_t ch = y1 - y0 + 1, cw = x1 - x0 + 1;
            out.offsets[2 * i] = x0;
            out.offsets[2 * i + 1] = y0;
            out.shapes[2 * i] = ch;
            out.shapes[2 * i + 1] = cw;
            const std::size_t base = out.data.size();
            out.data.resize(base + static_cast<std::size_t>(ch) * cw);
            for (std::int32_t y = 0; y < ch; ++y) {
                const std::uint8_t* src = m + static_cast<std::size_t>(y0 + y) * w + x0;
                std::uint8_t* dst = out.data.data() + base + static_cast<std::size_t>(y) * cw;
                for (std::int32_t x = 0; x < cw; ++x) dst[x] = src[x] != 0;
            }
        }
        out.indptr[i + 1] = static_cast<std::int64_t>(out.data.size());
    }
    return out;
}

void crops_to_dense(const CropSet& c, std::uint8_t* out) {
    const std::size_t plane = static_cast<std::size_t>(c.image_h) * static_cast<std::size_t>(c.image_w);
    std::memset(out, 0, c.n * plane);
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

std::int64_t crop_area(const CropSet& c, std::size_t i) {
    std::int64_t a = 0;
    for (std::int64_t k = c.indptr[i]; k < c.indptr[i + 1]; ++k) a += c.data[k] != 0;
    return a;
}

}  // namespace fastpipo::masks

#include <cmath>

#include "fastpipo/masks/bilinear.hpp"

namespace fastpipo::masks {

Axis bilinear_axis(std::int32_t in, std::int32_t out) { return bilinear_axis(in, out, 0, out); }

Axis bilinear_axis(std::int32_t in, std::int32_t out, std::int32_t j0, std::int32_t j1) {
    Axis a;
    const std::size_t cnt = static_cast<std::size_t>(std::max(j1 - j0, 0));
    a.i0.resize(cnt);
    a.i1.resize(cnt);
    a.l0.resize(cnt);
    a.l1.resize(cnt);
    const float s = static_cast<float>(in) / static_cast<float>(out);
    for (std::int32_t j = j0; j < j1; ++j) {
        float src = std::fma(s, static_cast<float>(j) + 0.5f, -0.5f);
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

void bilinear(const float* src, std::int32_t, std::int32_t, std::ptrdiff_t row_stride,
              const Axis& y, const Axis& x, std::int32_t r0, std::int32_t r1, std::int32_t c0,
              std::int32_t c1, float* out, std::ptrdiff_t out_row_stride) {
    for (std::int32_t r = r0; r < r1; ++r) {
        const float* p0 = src + static_cast<std::ptrdiff_t>(y.i0[r]) * row_stride;
        const float* p1 = src + static_cast<std::ptrdiff_t>(y.i1[r]) * row_stride;
        const float h0 = y.l0[r], h1 = y.l1[r];
        float* o = out + static_cast<std::ptrdiff_t>(r - r0) * out_row_stride;
        for (std::int32_t c = c0; c < c1; ++c) {
            const std::int32_t xa = x.i0[c], xb = x.i1[c];
            const float w0 = x.l0[c], w1 = x.l1[c];
            const float top = std::fma(w0, p0[xa], w1 * p0[xb]);
            const float bot = std::fma(w0, p1[xa], w1 * p1[xb]);
            o[c - c0] = std::fma(h0, top, h1 * bot);
        }
    }
}

}  // namespace fastpipo::masks

#include <cstring>

#include "fastpipo/masks/decode.hpp"

namespace fastpipo::masks {

namespace {

// Stage 1 of one map: the (mid_h, mid_w) upsample, or the map itself when no resize is needed.
const float* stage_one(const float* map, const DecodeGeometry& g, std::vector<float>& scratch,
                       std::ptrdiff_t& stride) {
    if (g.mid_h == g.map_h && g.mid_w == g.map_w) {
        stride = g.map_w;
        return map;
    }
    const Axis y = bilinear_axis(g.map_h, g.mid_h), x = bilinear_axis(g.map_w, g.mid_w);
    scratch.resize(static_cast<std::size_t>(g.mid_h) * g.mid_w);
    bilinear(map, g.map_h, g.map_w, g.map_w, y, x, 0, g.mid_h, 0, g.mid_w, scratch.data(), g.mid_w);
    stride = g.mid_w;
    return scratch.data();
}

}  // namespace

void decode_argmax(const float* maps, std::int32_t n, const DecodeGeometry& g, std::int32_t* out) {
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    const std::size_t mid_px = static_cast<std::size_t>(g.mid_h) * g.mid_w;
    const bool resize1 = g.mid_h != g.map_h || g.mid_w != g.map_w;
    std::vector<float> stage;  // all classes at the model input size
    const float* base = maps;
    std::ptrdiff_t stride = g.map_w;
    if (resize1) {
        stage.resize(static_cast<std::size_t>(n) * mid_px);
        const Axis y = bilinear_axis(g.map_h, g.mid_h), x = bilinear_axis(g.map_w, g.mid_w);
        for (std::int32_t c = 0; c < n; ++c)
            bilinear(maps + c * map_px, g.map_h, g.map_w, g.map_w, y, x, 0, g.mid_h, 0, g.mid_w,
                     stage.data() + c * mid_px, g.mid_w);
        base = stage.data();
        stride = g.mid_w;
    }
    const std::size_t plane = resize1 ? mid_px : map_px;
    const Axis y = bilinear_axis(g.win_h, g.out_h), x = bilinear_axis(g.win_w, g.out_w);
    std::vector<float> row(g.out_w), best(g.out_w);
    for (std::int32_t r = 0; r < g.out_h; ++r) {
        std::int32_t* lab = out + static_cast<std::size_t>(r) * g.out_w;
        for (std::int32_t c = 0; c < n; ++c) {
            const float* src = base + c * plane + static_cast<std::ptrdiff_t>(g.top) * stride + g.left;
            float* dst = c == 0 ? best.data() : row.data();
            bilinear(src, g.win_h, g.win_w, stride, y, x, r, r + 1, 0, g.out_w, dst, g.out_w);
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
}

void decode_threshold(const float* maps, std::int32_t i0, std::int32_t i1, const DecodeGeometry& g,
                      float threshold, std::uint8_t* out, const std::int32_t* bounds) {
    const std::size_t map_px = static_cast<std::size_t>(g.map_h) * g.map_w;
    const std::size_t out_px = static_cast<std::size_t>(g.out_h) * g.out_w;
    const Axis y = bilinear_axis(g.win_h, g.out_h), x = bilinear_axis(g.win_w, g.out_w);
    std::vector<float> scratch, row(g.out_w);
    for (std::int32_t i = i0; i < i1; ++i) {
        std::ptrdiff_t stride = 0;
        const float* m = stage_one(maps + i * map_px, g, scratch, stride);
        const float* src = m + static_cast<std::ptrdiff_t>(g.top) * stride + g.left;
        std::uint8_t* dst = out + static_cast<std::size_t>(i - i0) * out_px;
        std::int32_t c0 = 0, r0 = 0, c1 = g.out_w, r1 = g.out_h;
        if (bounds) {
            c0 = bounds[4 * i];
            r0 = bounds[4 * i + 1];
            c1 = bounds[4 * i + 2];
            r1 = bounds[4 * i + 3];
            std::memset(dst, 0, out_px);
            if (c1 <= c0 || r1 <= r0) continue;
        }
        for (std::int32_t r = r0; r < r1; ++r) {
            bilinear(src, g.win_h, g.win_w, stride, y, x, r, r + 1, c0, c1, row.data(), g.out_w);
            std::uint8_t* d = dst + static_cast<std::size_t>(r) * g.out_w;
            for (std::int32_t k = c0; k < c1; ++k) d[k] = row[k - c0] > threshold;
        }
    }
}

void paste_threshold(const float* padded, std::int32_t size, const std::int64_t* boxes,
                     std::int32_t i0, std::int32_t i1, std::int32_t H, std::int32_t W,
                     float threshold, std::uint8_t* out) {
    const std::size_t out_px = static_cast<std::size_t>(H) * W;
    const std::size_t map_px = static_cast<std::size_t>(size) * size;
    std::vector<float> row;
    for (std::int32_t i = i0; i < i1; ++i) {
        std::uint8_t* dst = out + static_cast<std::size_t>(i - i0) * out_px;
        std::memset(dst, 0, out_px);
        const std::int64_t bx1 = boxes[4 * i], by1 = boxes[4 * i + 1];
        const std::int64_t bx2 = boxes[4 * i + 2], by2 = boxes[4 * i + 3];
        const std::int64_t w = std::max<std::int64_t>(bx2 - bx1 + 1, 1);
        const std::int64_t h = std::max<std::int64_t>(by2 - by1 + 1, 1);
        const std::int64_t x0 = std::max<std::int64_t>(bx1, 0), x1 = std::min<std::int64_t>(bx2 + 1, W);
        const std::int64_t y0 = std::max<std::int64_t>(by1, 0), y1 = std::min<std::int64_t>(by2 + 1, H);
        if (x1 <= x0 || y1 <= y0) continue;
        const Axis ax = bilinear_axis(size, static_cast<std::int32_t>(w),
                                      static_cast<std::int32_t>(x0 - bx1), static_cast<std::int32_t>(x1 - bx1));
        const Axis ay = bilinear_axis(size, static_cast<std::int32_t>(h),
                                      static_cast<std::int32_t>(y0 - by1), static_cast<std::int32_t>(y1 - by1));
        const std::int32_t cols = static_cast<std::int32_t>(x1 - x0), rows = static_cast<std::int32_t>(y1 - y0);
        row.resize(cols);
        const float* src = padded + static_cast<std::size_t>(i) * map_px;
        for (std::int32_t r = 0; r < rows; ++r) {
            bilinear(src, size, size, size, ay, ax, r, r + 1, 0, cols, row.data(), cols);
            std::uint8_t* d = dst + static_cast<std::size_t>(y0 + r) * W + x0;
            for (std::int32_t k = 0; k < cols; ++k) d[k] = row[k] > threshold;
        }
    }
}

}  // namespace fastpipo::masks
