#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "fastpipo/types.hpp"

namespace fastpipo {

// Oriented boxes: four corners per box, (x0, y0, ..., x3, y3), N x 8 contiguous. The overlap
// reproduces supervision 0.32.3 `oriented_box_iou_batch` bit for bit (see docs/semantics.md):
//
//  - Each box gets a local polygon: corners minus the envelope minimum (in T), cast to float.
//  - A pair is rebased to the smaller of the two origins (offset computed in T, cast to float,
//    added in float).
//  - The polygons are clipped by Sutherland-Hodgman in double (subject, then clip), and the
//    area follows cv2.contourArea term by term.
//
// The operation order is the contract; the build sets -ffp-contract=off so that no multiply-add
// is fused.
template <typename T>
class ObbGeometry {
public:
    static constexpr std::size_t kStride = 8;
    using Scalar = T;
    using SvMetric = double;
    static constexpr bool kOriented = true;

    // Polygons n .. n + extra - 1 are free slots for set() (the moving clusters of a fusion).
    explicit ObbGeometry(const T* corners, std::size_t n, std::size_t extra = 0)
        : c_(corners), env_(4 * (n + extra)), local_(8 * (n + extra)), area_(n + extra) {
        for (std::size_t i = 0; i < n; ++i) set(i, c_ + kStride * i);
    }

    // Polygon i becomes the one with the corners p (8 values).
    void set(std::size_t i, const T* p) {
        T mnx = p[0], mny = p[1], mxx = p[0], mxy = p[1];
        for (int k = 1; k < 4; ++k) {
            mnx = std::min(mnx, p[2 * k]);
            mxx = std::max(mxx, p[2 * k]);
            mny = std::min(mny, p[2 * k + 1]);
            mxy = std::max(mxy, p[2 * k + 1]);
        }
        T* e = env_.data() + 4 * i;
        e[0] = mnx;
        e[1] = mny;
        e[2] = mxx;
        e[3] = mxy;
        float* l = local_.data() + 8 * i;
        for (int k = 0; k < 4; ++k) {
            l[2 * k] = static_cast<float>(p[2 * k] - mnx);
            l[2 * k + 1] = static_cast<float>(p[2 * k + 1] - mny);
        }
        area_[i] = polygon_area(p);
    }

    const T* envelope(std::size_t i) const { return env_.data() + 4 * i; }

    // n * 4 envelopes (min x, min y, max x, max y), for the grid.
    const T* grid_boxes() const { return env_.data(); }

    // Strict envelope overlap: pairs that fail it have overlap 0.
    bool overlaps(std::size_t i, std::size_t j) const {
        const T* a = env_.data() + 4 * i;
        const T* c = env_.data() + 4 * j;
        return std::min(a[2], c[2]) > std::max(a[0], c[0]) &&
               std::min(a[3], c[3]) > std::max(a[1], c[1]);
    }

    double area(std::size_t i) const { return area_[i]; }

    // supervision overlap with `subject` as polygon i and `clip` as polygon j, clipped to [0, 1].
    // Clipping is not bit-symmetric, so callers choose the operand order of their reference.
    double metric_sv(std::size_t subject, std::size_t clip, Metric m) const {
        if (!overlaps(subject, clip)) return 0.0;
        const T* es = env_.data() + 4 * subject;
        const T* ec = env_.data() + 4 * clip;
        const T pox = std::min(es[0], ec[0]);
        const T poy = std::min(es[1], ec[1]);
        const float os[2] = {static_cast<float>(es[0] - pox), static_cast<float>(es[1] - poy)};
        const float oc[2] = {static_cast<float>(ec[0] - pox), static_cast<float>(ec[1] - poy)};
        float ps[8], pc[8];
        const float* ls = local_.data() + 8 * subject;
        const float* lc = local_.data() + 8 * clip;
        for (int k = 0; k < 4; ++k) {
            ps[2 * k] = ls[2 * k] + os[0];
            ps[2 * k + 1] = ls[2 * k + 1] + os[1];
            pc[2 * k] = lc[2 * k] + oc[0];
            pc[2 * k + 1] = lc[2 * k + 1] + oc[1];
        }
        const double inter = intersection_area(ps, pc);
        const double as = area_[subject];
        const double ac = area_[clip];
        const double den = (m == Metric::IoU) ? ((as + ac) - inter) : std::min(as, ac);
        if (!(inter > 0.0 && den > 0.0)) return 0.0;
        const double v = inter / den;
        return std::min(1.0, std::max(0.0, v));
    }

    // Envelope of one box (8 values) in T.
    static void tie_key(const T* box, T out[4]) {
        out[0] = box[0];
        out[1] = box[1];
        out[2] = box[0];
        out[3] = box[1];
        for (int k = 1; k < 4; ++k) {
            out[0] = std::min(out[0], box[2 * k]);
            out[2] = std::max(out[2], box[2 * k]);
            out[1] = std::min(out[1], box[2 * k + 1]);
            out[3] = std::max(out[3], box[2 * k + 1]);
        }
    }

private:
    // Each clip edge adds at most one point per input vertex (itself) and per input edge (a
    // crossing), so a polygon at most doubles per edge: 4 clips of a quad give at most 4 * 2^4
    // vertices. Convex quads stay at 8; the headroom keeps self-intersecting input (outside the
    // contract) from overrunning the buffers.
    static constexpr int kMaxVertices = 64;

    // supervision `_polygon_areas`: shoelace after translating to the first corner, in double.
    // The first and last terms are exactly 0, so the summation order cannot matter.
    static double polygon_area(const T* p) {
        double x[4], y[4];
        for (int k = 0; k < 4; ++k) {
            x[k] = static_cast<double>(p[2 * k]) - static_cast<double>(p[0]);
            y[k] = static_cast<double>(p[2 * k + 1]) - static_cast<double>(p[1]);
        }
        double sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            const int n = (k + 1) & 3;
            const double a = x[k] * y[n];
            const double b = x[n] * y[k];
            sum += (a - b);
        }
        return 0.5 * std::abs(sum);
    }

    // cv2.contourArea order: terms prev.x * y - prev.y * x from the last point, summed left to
    // right, times 0.5. Signed.
    static double contour_area(const double* pts, int count) {
        if (count < 3) return 0.0;
        double sum = 0.0;
        double px = pts[2 * (count - 1)], py = pts[2 * (count - 1) + 1];
        for (int k = 0; k < count; ++k) {
            const double x = pts[2 * k], y = pts[2 * k + 1];
            const double a = px * y;
            const double b = py * x;
            const double term = a - b;
            sum = (k == 0) ? term : (sum + term);
            px = x;
            py = y;
        }
        return sum * 0.5;
    }

    static double cross(double ex, double ey, double px, double py) {
        const double a = ex * py;
        const double b = ey * px;
        return a - b;
    }

    // supervision `_intersect_convex_convex` for two float32 quads (widened to double).
    static double intersection_area(const float* subject, const float* clip) {
        double buf_a[2 * kMaxVertices], buf_b[2 * kMaxVertices], cp[8];
        double* in = buf_a;
        double* out = buf_b;
        int count = 4;
        for (int k = 0; k < 8; ++k) {
            in[k] = static_cast<double>(subject[k]);
            cp[k] = static_cast<double>(clip[k]);
        }
        const double orientation = contour_area(cp, 4) >= 0.0 ? 1.0 : -1.0;
        for (int e = 0; e < 4; ++e) {
            const double sx = cp[2 * e], sy = cp[2 * e + 1];
            const int e2 = (e + 1) & 3;
            const double edge_x = cp[2 * e2] - sx;
            const double edge_y = cp[2 * e2 + 1] - sy;
            if (count == 0) break;
            int m = 0;
            double prev_x = in[2 * (count - 1)], prev_y = in[2 * (count - 1) + 1];
            bool prev_inside = orientation * cross(edge_x, edge_y, prev_x - sx, prev_y - sy) >= 0.0;
            for (int k = 0; k < count; ++k) {
                const double cx = in[2 * k], cy = in[2 * k + 1];
                const bool cur_inside =
                    orientation * cross(edge_x, edge_y, cx - sx, cy - sy) >= 0.0;
                if (cur_inside != prev_inside) {
                    const double dx = cx - prev_x;
                    const double dy = cy - prev_y;
                    const double den = cross(edge_x, edge_y, dx, dy);
                    if (den != 0.0) {
                        const double f = cross(edge_x, edge_y, sx - prev_x, sy - prev_y) / den;
                        const double fx = f * dx;
                        const double fy = f * dy;
                        out[2 * m] = prev_x + fx;
                        out[2 * m + 1] = prev_y + fy;
                        ++m;
                    }
                }
                if (cur_inside) {
                    out[2 * m] = cx;
                    out[2 * m + 1] = cy;
                    ++m;
                }
                prev_x = cx;
                prev_y = cy;
                prev_inside = cur_inside;
            }
            std::swap(in, out);
            count = m;
        }
        if (count == 0) return 0.0;
        // Drop consecutive duplicates (the first point always stays), then a closing duplicate.
        out[0] = in[0];
        out[1] = in[1];
        int m = 1;
        for (int k = 1; k < count; ++k) {
            if (in[2 * k] != in[2 * (k - 1)] || in[2 * k + 1] != in[2 * (k - 1) + 1]) {
                out[2 * m] = in[2 * k];
                out[2 * m + 1] = in[2 * k + 1];
                ++m;
            }
        }
        if (m > 1 && out[0] == out[2 * (m - 1)] && out[1] == out[2 * (m - 1) + 1]) --m;
        return std::abs(contour_area(out, m));
    }

    const T* c_;
    std::vector<T> env_;
    std::vector<float> local_;
    std::vector<double> area_;
};

}  // namespace fastpipo
