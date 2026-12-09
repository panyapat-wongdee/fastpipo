#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastpipo::masks {

// Per-output-index sampling for one axis, following torch's float32 CPU bilinear interpolation
// (align_corners=False, no antialias), torch 2.15: s = f32(in) / f32(out), src = max(f32(f32(s * (j
// + 0.5)) - 0.5), 0) (two roundings; torch 2.12 to 2.14 fused them), i0 = min(floor(src), in - 1),
// i1 = min(i0 + 1, in - 1), l1 = src - i0, l0 = 1 - l1.
struct Axis {
    std::vector<std::int32_t> i0, i1;
    std::vector<float> l0, l1;
};

Axis bilinear_axis(std::int32_t in, std::int32_t out);
// Only output indices [j0, j1) of a resize to `out`; entry k describes output index j0 + k.
Axis bilinear_axis(std::int32_t in, std::int32_t out, std::int32_t j0, std::int32_t j1);

// How a map is resized. Bilinear is the torch rule above; Nearest is torch
// `interpolate(mode="nearest")` and NearestCv2 is `cv2.resize(..., INTER_NEAREST)`.
enum class Interp : std::int32_t { Bilinear = 0, Nearest = 1, NearestCv2 = 2 };

// Nearest-neighbour sampling written as a degenerate Axis (i1 = i0, l0 = 1, l1 = 0), so `bilinear`
// evaluates it with the same loops: for finite maps the value is a + (+-0), equal to a in every
// comparison. Source index of output j: Nearest min(floor(f32(j) * (f32(in) / f32(out))), in - 1);
// NearestCv2 min(floor(j * (1.0 / (double(out) / in))), in - 1). `rule` must not be Bilinear.
Axis nearest_axis(std::int32_t in, std::int32_t out, Interp rule, std::int32_t j0, std::int32_t j1);
// Axis of the given mode: bilinear_axis or nearest_axis (j0, j1 select output indices).
Axis resize_axis(std::int32_t in, std::int32_t out, Interp mode);
Axis resize_axis(std::int32_t in, std::int32_t out, Interp mode, std::int32_t j0, std::int32_t j1);

// Writes output rows [r0, r1) x columns [c0, c1) of the resized map. The value is
// fma(h0, fma(w0, a, w1 * b), h1 * fma(w0, c, w1 * d)) with a, b the row y.i0 samples at x.i0 and
// x.i1 and c, d the row y.i1 samples. The fused multiply-adds are std::fma, never contraction.
void bilinear(const float* src, std::int32_t in_h, std::int32_t in_w, std::ptrdiff_t row_stride,
              const Axis& y, const Axis& x, std::int32_t r0, std::int32_t r1, std::int32_t c0,
              std::int32_t c1, float* out, std::ptrdiff_t out_row_stride);

// Diagnostic switch: false forces the baseline loop (the AVX2 + FMA loop gives the same bits).
// Returns a reference to the flag.
std::atomic<bool>& masks_simd_enabled();
// True when the AVX2 + FMA resize loop is compiled in, usable on this CPU and not switched off.
bool masks_avx2_active();

}  // namespace fastpipo::masks
