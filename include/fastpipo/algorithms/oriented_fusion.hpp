#pragma once

// Stepwise weighted box fusion of ensemble-boxes 1.0.11 for rotated boxes
// (`weighted_boxes_fusion_rotated`) and quadrangles (`weighted_boxes_fusion_quadrangle`), one label
// per instance (docs/semantics.md, "v0.5 reference rules"). Python drives the loop, one call per
// box, because the reference calls `np.cos`, `np.sin`, `np.log`, `np.arctan2` and `np.dot` between
// the steps and those must stay in NumPy to keep the bits. C++ does what is plain arithmetic: the
// candidate search with the reference prefilter, the polygon clipping, the member sums and the
// float32 rounding of the fused rows. Nothing here calls a transcendental function except `fmod`
// (exact).

#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "fastpipo/geometry/eb_polygon.hpp"
#include "fastpipo/spatial/envelope_index.hpp"
#include "fastpipo/types.hpp"

namespace fastpipo {

enum class EbShape { Rotated, Quadrangle };

struct EbOrientedResult {
    std::vector<double> rows;           // K * width, cluster rows in creation order
    std::vector<std::int64_t> indptr;   // K + 1
    std::vector<std::int64_t> indices;  // members (row indices of the visit order) in join order
};

// The reference's `order_quadrangle` of 4 points (8 values) when libm's atan2 decides it the same
// way as NumPy's: false (and `out` unspecified) when two angles are too close to call or a value is
// not finite. The output values are the input values, permuted.
bool eb_order_quadrangle(const double* pts, double* out);

class EbOrientedFusion {
public:
    // `rows`: n * width float64 rows in visit order, width 9 (label, score, weight, model, cx, cy,
    // w, h, angle) or 12 (label, score, weight, model, x1, y1, ..., x4, y4). `corners`: n * 8, the
    // corners the reference's IoU sees for each row (rotated: `rotated_box_corners`; quadrangle:
    // `order_quadrangle`). `radius`: n values of `np.hypot(w, h) / 2.0` (rotated only, may be null
    // for quadrangles). The data is copied.
    EbOrientedFusion(EbShape shape, const double* rows, std::size_t n, const double* corners,
                     const double* radius, bool conf_max, bool f32_division, PairSearch search);

    // The reference's `find_matching_box` for row `j` against the clusters so far. Returns the
    // cluster index when the best candidate has `iou > thr` (the caller then calls join_*),
    // otherwise opens a cluster with row `j` and returns `~index` (a negative number).
    std::int64_t step(std::size_t j, double thr);

    // Adds row `j` to cluster `k` and writes the fused row (9 values) as `get_weighted_box` returns
    // it. `bw`, `bh`, `bangle` are the member's `align_to_reference` values against the first
    // member (computed in NumPy).
    void join_rotated(std::size_t k, std::size_t j, double bw, double bh, double bangle,
                      double* fused);
    // Same for quadrangles (12 values). The cyclic shift against the first member is plain
    // arithmetic.
    void join_quad(std::size_t k, std::size_t j, double* fused);

    // The IoU geometry of cluster `k` after a join: corners (8 values, reference-ordered) and, for
    // rotated boxes, `np.hypot(w, h) / 2.0` of the fused row.
    void set_geometry(std::size_t k, const double* corners, double radius);

    // The totals a join divides by, for the warnings the reference's divisions raise: rotated
    // [sum_cx, sum_cy, sum_w, sum_h, sum_angle, conf] (6 values), quadrangle [acc32 x 8, conf] (9
    // values).
    std::vector<double> terms(std::size_t k) const;

    // Deferred geometry (v0.20). The NumPy calls of a join are the cost of the loop. The
    // alignment's only NumPy-dependent part is a choice between two parametrizations by comparing
    // two sums of logs; when C++'s logs put the two sums further apart than any rounding
    // difference, the choice is the reference's, so the join runs here. The fused corners (np.cos,
    // np.sin, a BLAS product, or np.arctan2 for quadrangles) are only needed when a later step can
    // match the cluster: its centre and radius (rotated, with a margin) or its box (quadrangle) are
    // known here, so a step that might match a cluster with outdated corners returns kFlush and
    // does nothing; the caller computes the corners of every pending cluster in one batch
    // (`pending_rows`, `finish_geometry`) and repeats the step. A step whose alignment is too close
    // to call returns kAlign and does nothing; the caller finishes the pending corners and runs
    // that step with `step` and the NumPy alignment. Results equal the stepwise loop. Needs
    // positive weighted scores and finite positive sizes (the caller checks).
    static constexpr std::int64_t kFlush = INT64_MIN;
    static constexpr std::int64_t kAlign = INT64_MIN + 1;
    std::int64_t step_deferred(std::size_t j, double thr);
    // The clusters with outdated corners, in join order.
    std::vector<std::int64_t> pending() const { return pending_; }
    std::size_t pending_count() const { return pending_.size(); }
    // The first row of cluster `k`.
    std::int64_t first(std::size_t k) const { return first_.at(k); }
    // The fused rows of the pending clusters (`width` values each).
    void pending_rows(double* fused) const;
    // The corners (8 values) and radii (rotated) of every pending cluster; clears the queue.
    void finish_geometry(const double* corners, const double* radius);

    std::size_t clusters() const { return count_.size(); }
    std::size_t width() const { return width_; }
    EbOrientedResult result() const;

    // Candidate search statistics, for tests: true when the envelope index is still in use.
    bool index_active() const { return index_ && index_ok_; }

private:
    EbShape shape_;
    std::size_t n_, width_;
    bool conf_max_, f32_division_;
    std::vector<double> rows_, corners_, radius_, env_, aabb_, rarea_;  // per input row
    std::vector<std::int64_t> next_;  // member list links, per input row

    // per cluster
    std::vector<double> crow_, ccorners_, cradius_, carea_, caabb_, conf_, wsum_, best_, acc_;
    std::vector<float> acc32_;
    std::vector<std::int64_t> first_, head_, tail_, count_;
    std::vector<std::uint8_t> used_;     // per input row: already in a cluster
    std::vector<std::uint8_t> stale_;    // per cluster: a deferred join is not finished
    std::vector<double> cmaxside_;       // per cluster (rotated): the largest member side
    std::vector<std::int64_t> pending_;  // clusters with outdated corners, in join order

    std::optional<EnvelopeIndex<double>> index_;
    bool index_ok_ = false;
    std::vector<std::size_t> cand_;
    std::vector<eb::Pt> out_, scratch_;

    std::size_t open(std::size_t j);
    bool prefilter(std::size_t k, std::size_t j) const;
    double iou(std::size_t k, std::size_t j);
    void update_envelope(std::size_t k, bool insert);
    void link(std::size_t k, std::size_t j);
};

}  // namespace fastpipo
