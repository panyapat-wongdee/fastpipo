#include "fastpipo/algorithms/oriented_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fastpipo {
namespace {

constexpr std::size_t kIndexMinRows = 64;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// `wrap_angle`: Python's floored `%`, `((angle + 90) % 180) - 90`.
double wrap_angle(double angle) {
    double m = std::fmod(angle + 90.0, 180.0);
    if (m == 0.0)
        m = 0.0;  // Python returns +0.0 (the sign of the divisor), fmod keeps the dividend's sign
    else if (m < 0.0)
        m += 180.0;
    return m - 90.0;
}

// `np.min` / `np.max` of four values: NaN if any is NaN.
double nan_min(const double* v, int stride) {
    double r = v[0];
    for (int k = 1; k < 4; ++k) {
        const double x = v[stride * k];
        if (std::isnan(x) || std::isnan(r)) return kNaN;
        r = std::min(r, x);
    }
    return std::isnan(r) ? kNaN : r;
}
double nan_max(const double* v, int stride) {
    double r = v[0];
    for (int k = 1; k < 4; ++k) {
        const double x = v[stride * k];
        if (std::isnan(x) || std::isnan(r)) return kNaN;
        r = std::max(r, x);
    }
    return std::isnan(r) ? kNaN : r;
}

void aabb_of(const double* corners, double* out) {
    out[0] = nan_min(corners, 2);
    out[1] = nan_min(corners + 1, 2);
    out[2] = nan_max(corners, 2);
    out[3] = nan_max(corners + 1, 2);
}

inline float f32(double x) {
    return static_cast<float>(x);
}

// `float32_array /= np.float64(conf)`. NumPy 2 divides in float64. NumPy 1.x casts the scalar to
// float32 by value and divides in float32, unless its magnitude exceeds the float32 range (inf and
// NaN count as fitting): then the loop is float64.
inline float divide_f32(float value, double conf, bool f32_division) {
    const bool fits = std::isnan(conf) || std::isinf(conf) ||
                      std::fabs(conf) <= static_cast<double>(std::numeric_limits<float>::max());
    return f32_division && fits ? value / f32(conf) : f32(static_cast<double>(value) / conf);
}
inline double rounded(double x) {
    return static_cast<double>(static_cast<float>(x));
}

// NumPy's pairwise sum of 8 float64 values (probe `sum8`).
inline double sum8(const double* a) {
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

constexpr double kRadiusSlack = 1e-9;
constexpr double kRadiusAbs = 1e-12;

}  // namespace

// `order_quadrangle` of the reference when C++'s atan2 decides it: the vertices sorted by the angle
// around their mean (offsets from `((p0 + p1) + p2) + p3) * 0.25`), then rotated to start at the
// lowest y (lowest x on ties, the first such vertex). Only the permutation depends on atan2, and
// atan2 differs from NumPy's by an ulp or two, so two angles closer than a wide margin (or any
// non-finite value) leave the order to NumPy (returns false). The output values are input values.
bool eb_order_quadrangle(const double* pts, double* out) {
    double cx = ((pts[0] + pts[2]) + pts[4]) + pts[6];
    double cy = ((pts[1] + pts[3]) + pts[5]) + pts[7];
    cx *= 0.25;
    cy *= 0.25;
    double ang[4];
    for (int v = 0; v < 4; ++v) {
        ang[v] = std::atan2(pts[2 * v + 1] - cy, pts[2 * v] - cx);
        if (!std::isfinite(ang[v]) || !std::isfinite(pts[2 * v]) || !std::isfinite(pts[2 * v + 1]))
            return false;
    }
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b)
            if (!(std::fabs(ang[a] - ang[b]) >
                  1e-12 * (1.0 + std::fabs(ang[a]) + std::fabs(ang[b]))))
                return false;
    int idx[4] = {0, 1, 2, 3};
    for (int a = 1; a < 4; ++a)  // insertion sort (the angles are distinct)
        for (int b = a; b > 0 && ang[idx[b]] < ang[idx[b - 1]]; --b) std::swap(idx[b], idx[b - 1]);
    double p[8];
    for (int v = 0; v < 4; ++v) {
        p[2 * v] = pts[2 * idx[v]];
        p[2 * v + 1] = pts[2 * idx[v] + 1];
    }
    int start = 0;
    if (!(p[1] < p[3] && p[1] < p[5] && p[1] < p[7])) {
        // np.lexsort(pts.T)[0]: the smallest (y, x), the first one on ties
        for (int v = 1; v < 4; ++v)
            if (p[2 * v + 1] < p[2 * start + 1] ||
                (p[2 * v + 1] == p[2 * start + 1] && p[2 * v] < p[2 * start]))
                start = v;
    }
    for (int v = 0; v < 4; ++v) {
        out[2 * v] = p[2 * ((v + start) & 3)];
        out[2 * v + 1] = p[2 * ((v + start) & 3) + 1];
    }
    return true;
}

EbOrientedFusion::EbOrientedFusion(EbShape shape, const double* rows, std::size_t n,
                                   const double* corners, const double* radius, bool conf_max,
                                   bool f32_division, PairSearch search)
    : shape_(shape),
      n_(n),
      width_(shape == EbShape::Rotated ? 9 : 12),
      conf_max_(conf_max),
      f32_division_(f32_division),
      rows_(rows, rows + n * width_),
      corners_(corners, corners + 8 * n),
      next_(n, -1),
      used_(n, 0) {
    if (shape == EbShape::Rotated) {
        if (radius == nullptr)
            throw std::invalid_argument("rotated fusion needs the radius of every row");
        radius_.assign(radius, radius + n);
    }
    env_.resize(4 * n);
    bool finite = true;
    if (shape == EbShape::Quadrangle) {
        aabb_.resize(4 * n);
        rarea_.resize(n);
        for (std::size_t j = 0; j < n; ++j) {
            aabb_of(&corners_[8 * j], &aabb_[4 * j]);
            rarea_[j] = eb::polygon_area(reinterpret_cast<const eb::Pt*>(&corners_[8 * j]), 4);
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (shape == EbShape::Rotated) {
            const double cx = rows_[9 * j + 4], cy = rows_[9 * j + 5];
            const double r = radius_[j] * (1.0 + kRadiusSlack) + kRadiusAbs;
            env_[4 * j + 0] = cx - r;
            env_[4 * j + 1] = cy - r;
            env_[4 * j + 2] = cx + r;
            env_[4 * j + 3] = cy + r;
        } else {
            std::copy(&aabb_[4 * j], &aabb_[4 * j] + 4, &env_[4 * j]);
        }
        for (int c = 0; c < 4; ++c) finite = finite && std::isfinite(env_[4 * j + c]);
    }
    const bool want =
        search == PairSearch::Grid || (search == PairSearch::Auto && n >= kIndexMinRows);
    if (want && finite && n > 0) {
        index_.emplace(env_.data(), n);
        index_ok_ = true;
    }
}

void EbOrientedFusion::update_envelope(std::size_t k, bool insert) {
    if (!index_ || !index_ok_) return;
    double e[4];
    if (shape_ == EbShape::Rotated) {
        const double* row = &crow_[9 * k];
        const double r = cradius_[k] * (1.0 + kRadiusSlack) + kRadiusAbs;
        e[0] = row[4] - r;
        e[1] = row[5] - r;
        e[2] = row[4] + r;
        e[3] = row[5] + r;
    } else {
        std::copy(&caabb_[4 * k], &caabb_[4 * k] + 4, e);
    }
    if (!(std::isfinite(e[0]) && std::isfinite(e[1]) && std::isfinite(e[2]) &&
          std::isfinite(e[3]))) {
        index_ok_ = false;  // a non-finite geometry: scan every cluster from now on
        return;
    }
    if (insert)
        index_->insert(k, e);
    else
        index_->grow(k, e);
}

std::size_t EbOrientedFusion::open(std::size_t j) {
    const std::size_t k = count_.size();
    used_[j] = 1;
    const double* row = &rows_[width_ * j];
    crow_.insert(crow_.end(), row, row + width_);
    ccorners_.insert(ccorners_.end(), &corners_[8 * j], &corners_[8 * j] + 8);
    cradius_.push_back(shape_ == EbShape::Rotated ? radius_[j] : 0.0);
    if (shape_ == EbShape::Quadrangle) {
        carea_.push_back(rarea_[j]);
        caabb_.insert(caabb_.end(), &aabb_[4 * j], &aabb_[4 * j] + 4);
    }
    const double b1 = row[1];
    const double b2 = row[2];
    conf_.push_back(0.0 + b1);
    wsum_.push_back(0.0 + b2);
    best_.push_back(b1);
    if (shape_ == EbShape::Rotated) {
        // The first member is aligned to itself: `align_to_reference` returns (w, h, angle + 0.0)
        // because its swap cost is at least 90 degrees in radians against 0 for the identity.
        acc_.push_back(0.0 + b1 * row[4]);
        acc_.push_back(0.0 + b1 * row[5]);
        acc_.push_back(0.0 + b1 * row[6]);
        acc_.push_back(0.0 + b1 * row[7]);
        acc_.push_back(0.0 + b1 * (row[8] + 0.0));
    } else {
        // aligned to itself: shift 0 (its cost is exactly 0, no other shift is strictly smaller)
        for (int c = 0; c < 8; ++c)
            acc32_.push_back(f32(static_cast<double>(0.0f) + b1 * row[4 + c]));
    }
    first_.push_back(static_cast<std::int64_t>(j));
    stale_.push_back(0);
    head_.push_back(static_cast<std::int64_t>(j));
    tail_.push_back(static_cast<std::int64_t>(j));
    count_.push_back(1);
    update_envelope(k, true);
    return k;
}

bool EbOrientedFusion::prefilter(std::size_t k, std::size_t j) const {
    if (shape_ == EbShape::Rotated) {
        const double dx = crow_[9 * k + 4] - rows_[9 * j + 4];
        const double dy = crow_[9 * k + 5] - rows_[9 * j + 5];
        const double reach = cradius_[k] + radius_[j];
        return dx * dx + dy * dy < reach * reach;
    }
    const double* c = &caabb_[4 * k];
    const double* q = &aabb_[4 * j];
    return (c[0] < q[2]) && (c[2] > q[0]) && (c[1] < q[3]) && (c[3] > q[1]);
}

double EbOrientedFusion::iou(std::size_t k, std::size_t j) {
    const auto* a = reinterpret_cast<const eb::Pt*>(&ccorners_[8 * k]);
    const auto* b = reinterpret_cast<const eb::Pt*>(&corners_[8 * j]);
    if (shape_ == EbShape::Rotated)
        return eb::rotated_iou(a, crow_[9 * k + 6], crow_[9 * k + 7], b, rows_[9 * j + 6],
                               rows_[9 * j + 7], out_, scratch_);
    return eb::quad_iou(a, carea_[k], b, rarea_[j], out_, scratch_);
}

std::int64_t EbOrientedFusion::step(std::size_t j, double thr) {
    if (j >= n_) throw std::out_of_range("row index out of range");
    if (used_[j]) throw std::invalid_argument("row is already in a cluster");
    double best = thr;
    std::int64_t best_k = -1;
    auto consider = [&](std::size_t k) {
        if (!prefilter(k, j)) return;
        // `box[0] != new_box[0]`: a joined cluster stores its label as float32, so a label that
        // float32 cannot hold never equals the label of a later box and that cluster stops matching
        if (crow_[width_ * k] != rows_[width_ * j]) return;
        const double v = iou(k, j);
        if (v > best) {
            best = v;
            best_k = static_cast<std::int64_t>(k);
        }
    };
    if (index_ && index_ok_) {
        cand_.clear();
        index_->for_each_candidate(&env_[4 * j], [&](std::size_t k) { cand_.push_back(k); });
        std::sort(cand_.begin(), cand_.end());
        for (std::size_t k : cand_) consider(k);
    } else {
        for (std::size_t k = 0; k < count_.size(); ++k) consider(k);
    }
    if (best_k >= 0) return best_k;
    return ~static_cast<std::int64_t>(open(j));
}

std::int64_t EbOrientedFusion::step_deferred(std::size_t j, double thr) {
    if (j >= n_) throw std::out_of_range("row index out of range");
    if (used_[j]) throw std::invalid_argument("row is already in a cluster");
    if (!(rows_[width_ * j + 1] > 0.0))
        throw std::invalid_argument("deferred joins need positive weighted scores");
    if (index_ && index_ok_) {
        cand_.clear();
        index_->for_each_candidate(&env_[4 * j], [&](std::size_t k) { cand_.push_back(k); });
        std::sort(cand_.begin(), cand_.end());
    } else {
        cand_.resize(count_.size());
        for (std::size_t k = 0; k < count_.size(); ++k) cand_[k] = k;
    }
    // A cluster with outdated corners that might match: its corners are needed first.
    for (std::size_t k : cand_)
        if (stale_[k] && prefilter(k, j) && crow_[width_ * k] == rows_[width_ * j]) return kFlush;
    double best = thr;
    std::int64_t best_k = -1;
    for (std::size_t k : cand_) {
        if (!prefilter(k, j)) continue;
        if (crow_[width_ * k] != rows_[width_ * j]) continue;
        const double v = iou(k, j);
        if (v > best) {
            best = v;
            best_k = static_cast<std::int64_t>(k);
        }
    }
    if (best_k < 0) return ~static_cast<std::int64_t>(open(j));
    const auto k = static_cast<std::size_t>(best_k);
    if (shape_ == EbShape::Quadrangle) {
        double fused[12], ordered[8];
        join_quad(k, j, fused);
        if (eb_order_quadrangle(fused + 4, ordered)) {
            set_geometry(k, ordered, 0.0);
            return best_k;
        }
        aabb_of(fused + 4, &caabb_[4 * k]);  // the corner order does not change the box
    } else {
        // align_to_reference: (w, h, ref_angle + d_same) unless the swapped cost is smaller.
        const double* m = &rows_[9 * j];
        const double* ref = &rows_[9 * static_cast<std::size_t>(first_[k])];
        const double d_same = wrap_angle(m[8] - ref[8]);
        const double d_swap = wrap_angle(m[8] + 90.0 - ref[8]);
        constexpr double kRad = 3.14159265358979323846 / 180.0;
        const double same = std::fabs(std::log(m[6] / ref[6])) +
                            std::fabs(std::log(m[7] / ref[7])) + std::fabs(d_same * kRad);
        const double swap = std::fabs(std::log(m[7] / ref[6])) +
                            std::fabs(std::log(m[6] / ref[7])) + std::fabs(d_swap * kRad);
        // libm and NumPy logs differ by an ulp or two: a margin of 1e-12 relative to the sums is
        // far beyond that, and far below any real difference between the two parametrizations.
        if (!(std::fabs(swap - same) > 1e-12 * (1.0 + same + swap))) return kAlign;
        double fused[9];
        if (swap < same)
            join_rotated(k, j, m[7], m[6], ref[8] + d_swap, fused);
        else
            join_rotated(k, j, m[6], m[7], ref[8] + d_same, fused);
        // np.hypot may differ from std::hypot in the last bit: a margin keeps the prefilter a
        // superset while the corners are outdated (finish_geometry stores NumPy's value).
        cradius_[k] = std::hypot(fused[6], fused[7]) / 2.0 * (1.0 + 1e-9) + 1e-12;
    }
    stale_[k] = 1;
    pending_.push_back(best_k);
    update_envelope(k, false);
    return best_k;
}

void EbOrientedFusion::pending_rows(double* fused) const {
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        const auto k = static_cast<std::size_t>(pending_[i]);
        std::copy(&crow_[width_ * k], &crow_[width_ * k] + width_, fused + width_ * i);
    }
}

void EbOrientedFusion::finish_geometry(const double* corners, const double* radius) {
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        const auto k = static_cast<std::size_t>(pending_[i]);
        stale_[k] = 0;
        set_geometry(k, corners + 8 * i, radius ? radius[i] : 0.0);
    }
    pending_.clear();
}

void EbOrientedFusion::link(std::size_t k, std::size_t j) {
    if (used_[j]) throw std::invalid_argument("row is already in a cluster");
    used_[j] = 1;
    next_[static_cast<std::size_t>(tail_[k])] = static_cast<std::int64_t>(j);
    tail_[k] = static_cast<std::int64_t>(j);
    ++count_[k];
}

void EbOrientedFusion::join_rotated(std::size_t k, std::size_t j, double bw, double bh,
                                    double bangle, double* fused) {
    if (shape_ != EbShape::Rotated) throw std::logic_error("join_rotated on a quadrangle state");
    if (k >= count_.size() || j >= n_) throw std::out_of_range("index out of range");
    link(k, j);
    const double* row = &rows_[9 * j];
    const double b1 = row[1];
    double* acc = &acc_[5 * k];
    acc[0] += b1 * row[4];
    acc[1] += b1 * row[5];
    acc[2] += b1 * bw;
    acc[3] += b1 * bh;
    acc[4] += b1 * bangle;
    conf_[k] += b1;
    wsum_[k] += row[2];
    best_[k] = std::max(best_[k], b1);
    const double conf = conf_[k];
    double fw = acc[2] / conf, fh = acc[3] / conf, fa = acc[4] / conf;
    if (fw < fh) {
        std::swap(fw, fh);
        fa = fa + 90.0;
    }
    double* out = &crow_[9 * k];
    out[0] = rounded(rows_[9 * static_cast<std::size_t>(first_[k])]);
    out[1] = rounded(conf_max_ ? best_[k] : conf / static_cast<double>(count_[k]));
    out[2] = rounded(wsum_[k]);
    out[3] = -1.0;
    out[4] = rounded(acc[0] / conf);
    out[5] = rounded(acc[1] / conf);
    out[6] = rounded(fw);
    out[7] = rounded(fh);
    out[8] = rounded(wrap_angle(fa));
    std::copy(out, out + 9, fused);
}

void EbOrientedFusion::join_quad(std::size_t k, std::size_t j, double* fused) {
    if (shape_ != EbShape::Quadrangle) throw std::logic_error("join_quad on a rotated state");
    if (k >= count_.size() || j >= n_) throw std::out_of_range("index out of range");
    link(k, j);
    const double* row = &rows_[12 * j];
    const double* ref = &rows_[12 * static_cast<std::size_t>(first_[k]) + 4];
    const double* pts = row + 4;
    // align_quadrangle_to_reference: the cyclic shift with the smallest squared distance (first
    // minimum wins)
    std::size_t shift = 0;
    double best_cost = 0.0;
    for (std::size_t s = 0; s < 4; ++s) {
        double terms[8];
        for (std::size_t v = 0; v < 4; ++v) {
            const std::size_t p = (v + s) & 3;
            const double dx = pts[2 * p] - ref[2 * v];
            const double dy = pts[2 * p + 1] - ref[2 * v + 1];
            terms[2 * v] = dx * dx;
            terms[2 * v + 1] = dy * dy;
        }
        const double cost = sum8(terms);
        if (s == 0 || cost < best_cost) {
            best_cost = cost;
            shift = s;
        }
    }
    const double b1 = row[1];
    float* acc = &acc32_[8 * k];
    for (std::size_t v = 0; v < 4; ++v) {
        const std::size_t p = (v + shift) & 3;
        acc[2 * v] = f32(static_cast<double>(acc[2 * v]) + b1 * pts[2 * p]);
        acc[2 * v + 1] = f32(static_cast<double>(acc[2 * v + 1]) + b1 * pts[2 * p + 1]);
    }
    conf_[k] += b1;
    wsum_[k] += row[2];
    best_[k] = std::max(best_[k], b1);
    const double conf = conf_[k];
    double* out = &crow_[12 * k];
    out[0] = rounded(rows_[12 * static_cast<std::size_t>(first_[k])]);
    out[1] = rounded(conf_max_ ? best_[k] : conf / static_cast<double>(count_[k]));
    out[2] = rounded(wsum_[k]);
    out[3] = -1.0;
    for (int c = 0; c < 8; ++c) {
        out[4 + c] = static_cast<double>(divide_f32(acc[c], conf, f32_division_));
    }
    std::copy(out, out + 12, fused);
}

std::vector<double> EbOrientedFusion::terms(std::size_t k) const {
    if (k >= count_.size()) throw std::out_of_range("cluster index out of range");
    std::vector<double> t;
    if (shape_ == EbShape::Rotated)
        t.assign(&acc_[5 * k], &acc_[5 * k] + 5);
    else
        for (int c = 0; c < 8; ++c)
            t.push_back(static_cast<double>(acc32_[8 * k + static_cast<std::size_t>(c)]));
    t.push_back(conf_[k]);
    return t;
}

void EbOrientedFusion::set_geometry(std::size_t k, const double* corners, double radius) {
    if (k >= count_.size()) throw std::out_of_range("cluster index out of range");
    std::copy(corners, corners + 8, &ccorners_[8 * k]);
    cradius_[k] = radius;
    if (shape_ == EbShape::Quadrangle) {
        carea_[k] = eb::polygon_area(reinterpret_cast<const eb::Pt*>(corners), 4);
        aabb_of(corners, &caabb_[4 * k]);
    }
    update_envelope(k, false);
}

EbOrientedResult EbOrientedFusion::result() const {
    EbOrientedResult r;
    r.rows = crow_;
    r.indptr.push_back(0);
    for (std::size_t k = 0; k < count_.size(); ++k) {
        for (std::int64_t j = head_[k]; j >= 0; j = next_[static_cast<std::size_t>(j)])
            r.indices.push_back(j);
        r.indptr.push_back(static_cast<std::int64_t>(r.indices.size()));
    }
    return r;
}

}  // namespace fastpipo
