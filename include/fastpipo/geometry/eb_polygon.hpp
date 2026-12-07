#pragma once

// The polygon rule of ensemble-boxes 1.0.11 (`ensemble_boxes_wbf_rotated.py`,
// `ensemble_boxes_wbf_quadrangle.py`): determinant-form Sutherland-Hodgman clipping, shoelace area
// and the IoU built from them. It is a different arithmetic from the supervision/cv2 rule of
// `ObbGeometry`, so it has its own header. Every expression keeps the reference's operation order;
// the build sets -ffp-contract=off so no multiply-add is fused. The rule is documented in
// docs/semantics.md ("v0.5 reference rules").

#include <cmath>
#include <cstddef>
#include <vector>

namespace fastpipo::eb {

struct Pt {
    double x;
    double y;
};

// `polygon_clip(subject, clip)`: the subject polygon clipped by the edges of the clip polygon.
// `out` receives the result (possibly empty); `scratch` is a working buffer, so a call allocates
// only while the buffers grow.
inline void clip(const Pt* subject, std::size_t ns, const Pt* clip_poly, std::size_t nc,
                 std::vector<Pt>& out, std::vector<Pt>& scratch) {
    std::vector<Pt>* in = &out;
    std::vector<Pt>* next = &scratch;
    in->assign(subject, subject + ns);
    for (std::size_t i = 0; i < nc; ++i) {
        if (in->empty()) {
            out.clear();
            return;
        }
        const Pt A = clip_poly[i];
        const Pt B = clip_poly[(i + 1) % nc];
        const double ax = A.x;
        const double ay = A.y;
        const double edge_dx = B.x - ax;
        const double edge_dy = B.y - ay;
        auto inside = [&](const Pt& q) { return edge_dx * (q.y - ay) - edge_dy * (q.x - ax) >= 0; };
        auto crossing = [&](const Pt& p, const Pt& q) {
            const double a1 = edge_dy;
            const double b1 = ax - B.x;
            const double c1 = a1 * ax + b1 * ay;
            const double a2 = q.y - p.y;
            const double b2 = p.x - q.x;
            const double c2 = a2 * p.x + b2 * p.y;
            const double det = a1 * b2 - a2 * b1;
            if (std::fabs(det) < 1e-12) return p;
            return Pt{(b2 * c1 - b1 * c2) / det, (a1 * c2 - a2 * c1) / det};
        };
        const std::size_t m = in->size();
        const Pt first = (*in)[0];
        const bool first_inside = inside(first);
        Pt p = first;
        bool p_inside = first_inside;
        next->clear();
        for (std::size_t k = 1; k <= m; ++k) {
            const Pt q = k < m ? (*in)[k] : first;
            const bool q_inside = k < m ? inside(q) : first_inside;
            if (q_inside) {
                if (!p_inside) next->push_back(crossing(p, q));
                next->push_back(q);
            } else if (p_inside) {
                next->push_back(crossing(p, q));
            }
            p = q;
            p_inside = q_inside;
        }
        std::swap(in, next);
    }
    if (in != &out) out.swap(*in);
}

// `polygon_area`: shoelace, `abs(sum) / 2.0`; 0.0 for fewer than 3 points.
inline double polygon_area(const Pt* pts, std::size_t n) {
    if (n < 3) return 0.0;
    double area = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const Pt a = pts[i];
        const Pt b = pts[(i + 1) % n];
        area += a.x * b.y - b.x * a.y;
    }
    return std::fabs(area) / 2.0;
}

// `bb_intersection_over_union_rotated(cluster_box, new_box)`: `a` (corners, w_a x h_a) is the
// subject, `b` the clip.
inline double rotated_iou(const Pt* a, double wa, double ha, const Pt* b, double wb, double hb,
                          std::vector<Pt>& out, std::vector<Pt>& scratch) {
    clip(a, 4, b, 4, out, scratch);
    const double inter = polygon_area(out.data(), out.size());
    const double area_a = wa * ha;
    const double area_b = wb * hb;
    const double uni = area_a + area_b - inter;
    if (uni <= 0) return 0.0;
    return inter / uni;
}

// `bb_intersection_over_union_quadrangle(cluster_box, new_box)` on corners already put through
// `order_quadrangle`. The areas are the shoelace areas of the ordered corners.
inline double quad_iou(const Pt* a, double area_a, const Pt* b, double area_b, std::vector<Pt>& out,
                       std::vector<Pt>& scratch) {
    clip(a, 4, b, 4, out, scratch);
    const double inter = polygon_area(out.data(), out.size());
    const double uni = area_a + area_b - inter;
    if (uni <= 0) return 0.0;
    return inter / uni;
}

}  // namespace fastpipo::eb
