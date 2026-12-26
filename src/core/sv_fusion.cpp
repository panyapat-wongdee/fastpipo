#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "buckets.hpp"
#include "checks.hpp"
#include "fastpipo/algorithms/fusion.hpp"
#include "fastpipo/geometry/obb.hpp"
#include "fastpipo/spatial/envelope_index.hpp"
#include "mask_rows.hpp"
#include "parallel_buckets.hpp"
#include "score_order.hpp"

namespace fastpipo {
namespace {

constexpr std::size_t kIndexMinBucket = 64;
// v0.21: class buckets run several at once from this many rows per call. The clustering of one
// bucket stays serial: every row is compared with the clusters the earlier rows formed.
constexpr std::size_t kParallelBoxes = 12000;
constexpr std::size_t kParallelOriented = 2000;
constexpr std::size_t kParallelMasks = 200;

// supervision `_box_overlap_float64` for one pair (fused box first): float64, areas unclamped,
// 0 where the denominator is not positive.
double box_overlap(const double* f, const double* b, Metric metric) {
    const double xa = std::max(f[0], b[0]);
    const double ya = std::max(f[1], b[1]);
    const double xb = std::min(f[2], b[2]);
    const double yb = std::min(f[3], b[3]);
    const double w = std::max(0.0, xb - xa);
    const double h = std::max(0.0, yb - ya);
    const double inter = w * h;
    const double area_f = (f[2] - f[0]) * (f[3] - f[1]);
    const double area_b = (b[2] - b[0]) * (b[3] - b[1]);
    const double norm =
        metric == Metric::IoU ? ((area_f + area_b) - inter) : std::min(area_f, area_b);
    return norm > 0.0 ? inter / norm : 0.0;
}

// Weighted mean of N numbers per member, as offsets from an origin: the weighted sums, and the
// plain sums for a cluster whose weights are all 0.
template <int N>
struct Mean {
    double weighted[N] = {};
    double plain[N] = {};

    void add(const double* offset, double weight) {
        for (int k = 0; k < N; ++k) {
            weighted[k] += weight * offset[k];
            plain[k] += offset[k];
        }
    }
    double at(int k, double weights, std::int64_t size) const {
        return weights > 0.0 ? weighted[k] / weights : plain[k] / static_cast<double>(size);
    }
};

// The clusters of one bucket that may overlap a row. Rows are addressed by their visit position.
class Candidates {
public:
    Candidates(const std::vector<double>& envelopes, std::size_t rows,
               const SvFusionOptions& options)
        : on_(options.thr >= 0.0 &&
              (options.search == PairSearch::Grid ||
               (options.search == PairSearch::Auto && rows >= kIndexMinBucket))),
          index_(on_ ? envelopes.data() : nullptr, on_ ? rows : 0) {}

    void insert(std::size_t cluster, const double* envelope) {
        if (on_) index_.insert(cluster, envelope);
    }
    void grow(std::size_t cluster, const double* envelope) {
        if (on_) index_.grow(cluster, envelope);
    }
    template <class F>
    void visit(const double* envelope, std::size_t clusters, F&& f) {
        if (on_)
            index_.for_each_candidate(envelope, f);
        else
            for (std::size_t c = 0; c < clusters; ++c) f(c);
    }

private:
    bool on_;
    EnvelopeIndex<double> index_;
};

// ---- the three geometries ----
//
// envelopes: rows * 4 boxes that contain the geometry of each row.
// overlap(c, v): cluster c against row v. open(c, v): row v starts cluster c. join(c, v, ...): row
// v (the first one too) is a member of c with the weight `w`; `weights` and `size` include it.
// emit(c,
// ...) appends the fused geometry.

class Boxes {
public:
    Boxes(const double* boxes, const std::vector<std::int64_t>& order, Metric metric)
        : metric_(metric), envelopes(4 * order.size()) {
        for (std::size_t v = 0; v < order.size(); ++v)
            std::copy_n(boxes + 4 * order[v], 4, &envelopes[4 * v]);
    }
    double overlap(std::size_t c, std::size_t v) const {
        return box_overlap(clusters_[c].fused, row(v), metric_);
    }
    const double* open(std::size_t, std::size_t v) {
        clusters_.emplace_back();
        std::copy_n(row(v), 4, clusters_.back().fused);
        std::copy_n(row(v), 4, clusters_.back().origin);
        return row(v);
    }
    const double* join(std::size_t c, std::size_t v, double w, double weights, std::int64_t size) {
        Cluster& cl = clusters_[c];
        double offset[4];
        for (int k = 0; k < 4; ++k) offset[k] = row(v)[k] - cl.origin[k];
        cl.mean.add(offset, w);
        if (size == 1) return nullptr;
        for (int k = 0; k < 4; ++k) cl.fused[k] = cl.origin[k] + cl.mean.at(k, weights, size);
        return cl.fused;
    }
    void emit(std::size_t c, SvFusion& out) const {
        out.boxes.insert(out.boxes.end(), clusters_[c].fused, clusters_[c].fused + 4);
    }

private:
    struct Cluster {
        double fused[4], origin[4];
        Mean<4> mean;
    };
    const double* row(std::size_t v) const { return &envelopes[4 * v]; }

    Metric metric_;
    std::vector<Cluster> clusters_;

public:
    std::vector<double> envelopes;
};

class Oriented {
public:
    Oriented(const double* corners, const double* frames, bool fma,
             const std::vector<std::int64_t>& order, Metric metric)
        : metric_(metric),
          fma_(fma),
          rows_(order.size()),
          corners_(gather(corners, order, 8)),
          frames_(gather(frames, order, 2)),
          polygons_(corners_.data(), rows_, rows_),
          envelopes(polygons_.grid_boxes(), polygons_.grid_boxes() + 4 * rows_) {}

    double overlap(std::size_t c, std::size_t v) const {
        return polygons_.metric_sv(rows_ + c, v, metric_);
    }
    const double* open(std::size_t c, std::size_t v) {
        clusters_.emplace_back();
        Cluster& cl = clusters_.back();
        std::copy_n(&corners_[8 * v], 8, cl.fused);
        cl.cos = frames_[2 * v];
        cl.sin = frames_[2 * v + 1];
        cl.x = cl.fused[0];
        cl.y = cl.fused[1];
        polygons_.set(rows_ + c, cl.fused);
        return polygons_.envelope(rows_ + c);
    }
    const double* join(std::size_t c, std::size_t v, double w, double weights, std::int64_t size) {
        Cluster& cl = clusters_[c];
        // `corners_to_frame`: offsets from the first corner of the seed, then turned back.
        const double to_local[4] = {cl.cos, -cl.sin, cl.sin, cl.cos};
        double extent[4];  // lowest x, lowest y, highest x, highest y
        for (int k = 0; k < 4; ++k) {
            const double* p = &corners_[8 * v + 2 * static_cast<std::size_t>(k)];
            const double offset[2] = {p[0] - cl.x, p[1] - cl.y};
            double local[2];
            sv_frame_product(offset, to_local, fma_, local);
            for (int a = 0; a < 2; ++a) {
                extent[a] = k == 0 ? local[a] : std::min(extent[a], local[a]);
                extent[2 + a] = k == 0 ? local[a] : std::max(extent[2 + a], local[a]);
            }
        }
        cl.mean.add(extent, w);
        if (size == 1) return nullptr;
        double m[4];
        for (int k = 0; k < 4; ++k) m[k] = cl.mean.at(k, weights, size);
        const double rectangle[4][2] = {{m[0], m[1]}, {m[2], m[1]}, {m[2], m[3]}, {m[0], m[3]}};
        const double to_world[4] = {cl.cos, cl.sin, -cl.sin, cl.cos};
        for (int k = 0; k < 4; ++k) {
            double turned[2];
            sv_frame_product(rectangle[k], to_world, fma_, turned);
            cl.fused[2 * k] = turned[0] + cl.x;
            cl.fused[2 * k + 1] = turned[1] + cl.y;
        }
        polygons_.set(rows_ + c, cl.fused);
        return polygons_.envelope(rows_ + c);
    }
    void emit(std::size_t c, SvFusion& out) const {
        out.boxes.insert(out.boxes.end(), clusters_[c].fused, clusters_[c].fused + 8);
    }

private:
    struct Cluster {
        double fused[8], cos, sin, x, y;
        Mean<4> mean;
    };
    static std::vector<double> gather(const double* from, const std::vector<std::int64_t>& order,
                                      std::size_t width) {
        std::vector<double> out(width * order.size());
        for (std::size_t v = 0; v < order.size(); ++v)
            std::copy_n(from + width * static_cast<std::size_t>(order[v]), width, &out[width * v]);
        return out;
    }

    Metric metric_;
    bool fma_;
    std::size_t rows_;
    std::vector<double> corners_, frames_;
    ObbGeometry<double> polygons_;  // the rows, then the clusters
    std::vector<Cluster> clusters_;

public:
    std::vector<double> envelopes;
};

// ---- exact votes ----

// An unsigned 128-bit integer (no compiler extension: MSVC has none).
struct Wide {
    std::uint64_t hi = 0, lo = 0;

    static Wide product(std::uint64_t a, std::uint64_t b) {
        const std::uint64_t mask = 0xffffffffULL;
        const std::uint64_t al = a & mask, ah = a >> 32, bl = b & mask, bh = b >> 32;
        const std::uint64_t ll = al * bl, lh = al * bh, hl = ah * bl;
        const std::uint64_t mid = (ll >> 32) + (lh & mask) + (hl & mask);
        return {ah * bh + (lh >> 32) + (hl >> 32) + (mid >> 32), (mid << 32) | (ll & mask)};
    }
    Wide shifted(int s) const {  // s in [0, 127]
        if (s == 0) return *this;
        if (s >= 64) return {lo << (s - 64), 0};
        return {(hi << s) | (lo >> (64 - s)), lo << s};
    }
    int bits() const {
        int n = 0;
        for (std::uint64_t v = hi ? hi : lo; v; v >>= 1) ++n;
        return hi ? n + 64 : n;
    }
    Wide& operator+=(const Wide& o) {
        lo += o.lo;
        hi += o.hi + (lo < o.lo ? 1 : 0);
        return *this;
    }
    bool operator>=(const Wide& o) const { return hi != o.hi ? hi > o.hi : lo >= o.lo; }
    // (this + 1) / 2, the least number of votes that is at least half of this total
    Wide half_up() const {
        Wide t = *this;
        t += Wide{0, 1};
        return {t.hi >> 1, (t.lo >> 1) | (t.hi << 63)};
    }
};

// A weight as an integer times a power of two, the integer odd (0 for the weight 0).
struct Dyadic {
    Wide mantissa;
    int exponent = 0;
};

void split(double v, std::uint64_t& mantissa, int& exponent) {
    const double fraction = std::frexp(v, &exponent);
    mantissa = static_cast<std::uint64_t>(std::ldexp(fraction, 53));
    exponent -= 53;
    while ((mantissa & 1) == 0) {
        mantissa >>= 1;
        ++exponent;
    }
}

Dyadic dyadic_product(double a, double b) {
    if (a == 0.0 || b == 0.0) return {};
    std::uint64_t ma, mb;
    int ea, eb;
    split(a, ma, ea);
    split(b, mb, eb);
    return {Wide::product(ma, mb), ea + eb};
}

std::int64_t narrow(const Wide& v, std::int64_t) {
    return static_cast<std::int64_t>(v.lo);
}
Wide narrow(const Wide& v, const Wide&) {
    return v;
}
std::int64_t half_up(std::int64_t v) {
    return (v + 1) / 2;
}
Wide half_up(const Wide& v) {
    return v.half_up();
}
bool is_zero(std::int64_t v) {
    return v == 0;
}
bool is_zero(const Wide& v) {
    return v.hi == 0 && v.lo == 0;
}
void add_votes(std::int64_t* votes, const std::uint8_t* on, std::int32_t n, std::int64_t vote) {
    for (std::int32_t k = 0; k < n; ++k) votes[k] += -static_cast<std::int64_t>(on[k]) & vote;
}
void add_votes(Wide* votes, const std::uint8_t* on, std::int32_t n, const Wide& vote) {
    for (std::int32_t k = 0; k < n; ++k)
        if (on[k]) votes[k] += vote;
}

// The tight rectangle of a mask inside its crop.
struct MaskView {
    const std::uint8_t* data = nullptr;
    std::int64_t stride = 0;
    std::int32_t x = 0, y = 0, h = 0, w = 0;
    std::int64_t area = 0;

    const std::uint8_t* at(std::int32_t row, std::int32_t col) const {
        return data + static_cast<std::int64_t>(row) * stride + col;
    }
};

MaskView tight_view(const masks::CropSet& c, std::size_t i) {
    MaskView m;
    const std::int32_t h = c.shapes[2 * i], w = c.shapes[2 * i + 1];
    const std::uint8_t* data = c.data + c.indptr[i];
    std::int32_t top = -1, bottom = -1, left = w, right = -1;
    for (std::int32_t y = 0; y < h; ++y) {
        const std::uint8_t* row = data + static_cast<std::int64_t>(y) * w;
        const std::int32_t first = masks::rows::first_nonzero(row, w);
        if (first < 0) continue;
        if (top < 0) top = y;
        bottom = y;
        left = std::min(left, first);
        right = std::max(right, masks::rows::last_nonzero(row, w));
    }
    if (top < 0) return m;
    m.stride = w;
    m.data = data + static_cast<std::int64_t>(top) * w + left;
    m.x = c.offsets[2 * i] + left;
    m.y = c.offsets[2 * i + 1] + top;
    m.h = bottom - top + 1;
    m.w = right - left + 1;
    for (std::int32_t y = 0; y < m.h; ++y)
        m.area += masks::rows::and_count(m.at(y, 0), m.at(y, 0), m.w);
    return m;
}

std::int64_t intersection(const MaskView& a, const MaskView& b) {
    const std::int32_t x0 = std::max(a.x, b.x), x1 = std::min(a.x + a.w, b.x + b.w);
    const std::int32_t y0 = std::max(a.y, b.y), y1 = std::min(a.y + a.h, b.y + b.h);
    if (x1 <= x0 || y1 <= y0) return 0;
    std::int64_t n = 0;
    for (std::int32_t y = y0; y < y1; ++y)
        n += masks::rows::and_count(a.at(y - a.y, x0 - a.x), b.at(y - b.y, x0 - b.x), x1 - x0);
    return n;
}

// `Votes` is std::int64_t or Wide: the integer that holds every total of the bucket.
template <class Votes>
class Masks {
public:
    // `weight[v]`: the votes of row v in a cluster whose seed has a positive score.
    Masks(std::vector<MaskView> views, const double* boxes, const std::vector<std::int64_t>& order,
          const double* scores, std::vector<Votes> weight, Metric metric)
        : metric_(metric),
          views_(std::move(views)),
          weight_(std::move(weight)),
          boxes_(4 * order.size()),
          positive_(order.size()),
          envelopes(4 * order.size()) {
        for (std::size_t v = 0; v < order.size(); ++v) {
            std::copy_n(boxes + 4 * order[v], 4, &boxes_[4 * v]);
            positive_[v] = scores[order[v]] > 0.0;
            rectangle(views_[v], &envelopes[4 * v]);
        }
    }
    double overlap(std::size_t c, std::size_t v) const {
        const MaskView &a = clusters_[c].view, &b = views_[v];
        const std::int64_t inter = intersection(a, b);
        if (inter == 0) return 0.0;
        const auto i = static_cast<double>(inter), fa = static_cast<double>(a.area),
                   fb = static_cast<double>(b.area);
        return i / (metric_ == Metric::IoU ? fa + (fb - i) : std::min(fa, fb));
    }
    const double* open(std::size_t, std::size_t v) {
        clusters_.emplace_back();
        Cluster& cl = clusters_.back();
        cl.seed = v;
        cl.view = views_[v];
        return &envelopes[4 * v];
    }
    const double* join(std::size_t c, std::size_t v, double w, double weights, std::int64_t size) {
        Cluster& cl = clusters_[c];
        double offset[4];
        for (int k = 0; k < 4; ++k) offset[k] = boxes_[4 * v + k] - boxes_[4 * cl.seed + k];
        cl.mean.add(offset, w);
        cl.weights = weights;
        cl.size = size;
        if (size == 1) return nullptr;
        vote(cl, v);
        rectangle(cl.view, cl.envelope);
        return cl.envelope;
    }
    void emit(std::size_t c, SvFusion& out) const {
        const Cluster& cl = clusters_[c];
        for (int k = 0; k < 4; ++k)
            out.boxes.push_back(boxes_[4 * cl.seed + k] + cl.mean.at(k, cl.weights, cl.size));
    }
    void emit_mask(std::size_t c, masks::OwnedCrops& out) const {
        const Cluster& cl = clusters_[c];
        const bool merged = cl.size > 1;
        out.offsets.push_back(merged ? cl.view.x : 0);
        out.offsets.push_back(merged ? cl.view.y : 0);
        out.shapes.push_back(merged ? cl.view.h : 0);
        out.shapes.push_back(merged ? cl.view.w : 0);
        if (merged) out.data.insert(out.data.end(), cl.fused.begin(), cl.fused.end());
        out.indptr.push_back(static_cast<std::int64_t>(out.data.size()));
    }

private:
    struct Cluster {
        std::size_t seed = 0;
        MaskView view;  // the seed's own mask until a second one joins, then `fused`
        std::vector<std::uint8_t> fused;
        std::vector<Votes> votes;
        Votes total{};
        double weights = 0.0;
        std::int64_t size = 0;
        double envelope[4] = {};
        Mean<4> mean;
    };

    static void rectangle(const MaskView& m, double* out) {
        out[0] = m.x;
        out[1] = m.y;
        out[2] = static_cast<double>(m.x) + m.w;
        out[3] = static_cast<double>(m.y) + m.h;
    }
    Votes votes_of(const Cluster& cl, std::size_t v) const {
        return positive_[cl.seed] ? weight_[v] : narrow(Wide{0, 1}, Votes{});
    }
    static void paste(std::vector<std::uint8_t>& to, const MaskView& frame, const MaskView& m) {
        for (std::int32_t y = 0; y < m.h; ++y)
            std::memcpy(&to[static_cast<std::size_t>(m.y - frame.y + y) *
                                static_cast<std::size_t>(frame.w) +
                            static_cast<std::size_t>(m.x - frame.x)],
                        m.at(y, 0), static_cast<std::size_t>(m.w));
    }
    // Room for rows [y, y + h) and columns [x, x + w); the votes counted so far move along.
    static void extend(Cluster& cl, std::int32_t x, std::int32_t y, std::int32_t h,
                       std::int32_t w) {
        MaskView& f = cl.view;
        if (x == f.x && y == f.y && h == f.h && w == f.w) return;
        std::vector<Votes> grown(static_cast<std::size_t>(h) * static_cast<std::size_t>(w));
        for (std::int32_t k = 0; k < f.h; ++k)
            std::copy_n(cl.votes.begin() + static_cast<std::ptrdiff_t>(k) * f.w, f.w,
                        grown.begin() + static_cast<std::ptrdiff_t>(k + f.y - y) * w + (f.x - x));
        cl.votes.swap(grown);
        f.x = x;
        f.y = y;
        f.h = h;
        f.w = w;
    }
    void count(Cluster& cl, const MaskView& m, const Votes& vote) {
        for (std::int32_t k = 0; k < m.h; ++k)
            add_votes(cl.votes.data() +
                          static_cast<std::ptrdiff_t>(k + m.y - cl.view.y) * cl.view.w +
                          (m.x - cl.view.x),
                      m.at(k, 0), m.w, vote);
        cl.total += vote;
    }
    void vote(Cluster& cl, std::size_t v) {
        const MaskView &seed = views_[cl.seed], &m = views_[v];
        MaskView& f = cl.view;
        if (cl.fused.empty()) {  // the second member
            cl.fused.assign(static_cast<std::size_t>(f.h) * static_cast<std::size_t>(f.w), 0);
            cl.votes.assign(cl.fused.size(), Votes{});
            paste(cl.fused, f, seed);
            count(cl, seed, votes_of(cl, cl.seed));
        }
        const Votes votes = votes_of(cl, v);
        if (!is_zero(votes)) {
            const std::int32_t x = std::min(f.x, m.x), y = std::min(f.y, m.y);
            extend(cl, x, y, std::max(f.y + f.h, m.y + m.h) - y,
                   std::max(f.x + f.w, m.x + m.w) - x);
            count(cl, m, votes);
            const Votes need = half_up(cl.total);
            cl.fused.resize(cl.votes.size());
            f.area = 0;
            for (std::size_t k = 0; k < cl.votes.size(); ++k) {
                const std::uint8_t on = cl.votes[k] >= need;
                cl.fused[k] = on;
                f.area += on;
            }
            if (f.area == 0) {  // no pixel has half of the votes: the seed's mask
                paste(cl.fused, f, seed);
                f.area = seed.area;
            }
        }
        f.data = cl.fused.data();
        f.stride = f.w;
    }

    Metric metric_;
    std::vector<MaskView> views_;
    std::vector<Votes> weight_;
    std::vector<double> boxes_;
    std::vector<std::uint8_t> positive_;
    std::vector<Cluster> clusters_;

public:
    std::vector<double> envelopes;
};

// ---- the clustering ----

struct Cluster {
    double weight_sum = 0.0;  // of the scores
    double weights = 0.0;     // of the geometry
    std::int64_t size = 0;
    std::int32_t exponent = 0;
    std::vector<std::int64_t> sources;
};

// Clusters the rows `order` (one bucket, in visit order) and appends them to `out`.
template <class Geometry>
void cluster(Geometry& geometry, const std::vector<std::int64_t>& order, const double* scores,
             std::int64_t class_id, const SvFusionOptions& options, SvFusion& out) {
    const std::size_t m = order.size();
    Candidates candidates(geometry.envelopes, m, options);
    std::vector<Cluster> clusters;
    std::vector<std::int64_t> cluster_of(m, -1);
    for (std::size_t v = 0; v < m; ++v) {
        const auto row = static_cast<std::size_t>(order[v]);
        std::int64_t best = -1;
        double best_overlap = -std::numeric_limits<double>::infinity();
        candidates.visit(&geometry.envelopes[4 * v], clusters.size(), [&](std::size_t c) {
            if (options.sources != nullptr) {
                const std::vector<std::int64_t>& held = clusters[c].sources;
                if (std::find(held.begin(), held.end(), options.sources[row]) != held.end()) return;
            }
            const double overlap = geometry.overlap(c, v);
            if (overlap > best_overlap ||
                (overlap == best_overlap && static_cast<std::int64_t>(c) < best)) {
                best_overlap = overlap;
                best = static_cast<std::int64_t>(c);
            }
        });
        const double score = scores[row];
        auto c = static_cast<std::size_t>(best);
        if (best < 0 || !(best_overlap > options.thr)) {
            if (options.can_seed != nullptr && !options.can_seed[row]) continue;
            c = clusters.size();
            clusters.emplace_back();
            int e = 0;
            std::frexp(score, &e);
            clusters.back().exponent = e;
            candidates.insert(c, geometry.open(c, v));
        }
        Cluster& cl = clusters[c];
        cluster_of[v] = static_cast<std::int64_t>(c);
        if (options.sources != nullptr) cl.sources.push_back(options.sources[row]);
        const double weight = std::ldexp(score, -cl.exponent);
        cl.weight_sum += weight;
        cl.size += 1;
        // The first member has the highest score: a total of 0 means that all members count
        // equally.
        const double factor =
            options.factors != nullptr && cl.weight_sum > 0.0 ? options.factors[row] : 1.0;
        const double w = options.uniform ? factor : weight * factor;
        cl.weights += w;
        if (const double* envelope = geometry.join(c, v, w, cl.weights, cl.size))
            candidates.grow(c, envelope);
    }

    // The clusters in creation order, their members in visit order.
    std::vector<std::int64_t> next;
    auto running = static_cast<std::int64_t>(out.indices.size());
    for (std::size_t c = 0; c < clusters.size(); ++c) {
        geometry.emit(c, out);
        out.weight_sums.push_back(clusters[c].weight_sum);
        out.sizes.push_back(clusters[c].size);
        out.exponents.push_back(clusters[c].exponent);
        out.class_ids.push_back(class_id);
        next.push_back(running);
        running += clusters[c].size;
        out.indptr.push_back(running);
    }
    out.indices.resize(static_cast<std::size_t>(running));
    for (std::size_t v = 0; v < m; ++v)
        if (cluster_of[v] >= 0)
            out.indices[static_cast<std::size_t>(next[static_cast<std::size_t>(cluster_of[v])]++)] =
                order[v];
}

template <class V>
void append(std::vector<V>& to, const std::vector<V>& from) {
    to.insert(to.end(), from.begin(), from.end());
}

void append_part(SvFusion& out, const SvFusion& part) {
    const auto base = static_cast<std::int64_t>(out.indices.size());
    append(out.boxes, part.boxes);
    append(out.weight_sums, part.weight_sums);
    append(out.sizes, part.sizes);
    append(out.exponents, part.exponents);
    append(out.class_ids, part.class_ids);
    append(out.indices, part.indices);
    for (std::size_t r = 1; r < part.indptr.size(); ++r)
        out.indptr.push_back(base + part.indptr[r]);
}

// run(b, order, class_id) fuses bucket b, whose rows `order` lists in visit order.
template <class Prepare, class Run>
void for_each_class(const double* scores, const std::int64_t* class_ids, std::size_t n,
                    std::size_t min_total, double thr, Prepare&& prepare, Run&& run) {
    detail::require_in_range(thr, 0.0, 1.0, "threshold");
    detail::require_finite(scores, n, "scores");
    const detail::Buckets bk = detail::make_buckets(class_ids, n);
    std::vector<std::size_t> sizes;
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b)
        sizes.push_back(bk.start[b + 1] - bk.start[b]);
    detail::for_each_bucket(sizes, min_total, prepare, [&](std::size_t b) {
        if (sizes[b] == 0) return;
        // argsort(-scores, kind="stable"): descending score, input order on ties.
        std::vector<std::int64_t> order(
            bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
            bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
        const auto rank = [&](std::int64_t x, std::int64_t y) {
            return scores[x] != scores[y] ? scores[x] > scores[y] : x < y;
        };
        detail::order_by_score(order, scores, rank, sizes[b]);
        run(b, order, class_ids != nullptr ? class_ids[order[0]] : 0);
    });
}

SvFusion join_parts(const std::vector<SvFusion>& parts) {
    SvFusion out;
    out.indptr.push_back(0);
    for (const SvFusion& part : parts) append_part(out, part);
    return out;
}

// Fuses one bucket of masks. False when its votes need more than 126 bits.
bool fuse_masks(const masks::CropSet& crops, const double* boxes, const double* scores,
                const std::vector<std::int64_t>& order, std::int64_t class_id,
                const double* source_weights, const SvFusionOptions& options, SvMaskFusion& out) {
    const std::size_t m = order.size();
    std::vector<Dyadic> weight(m);
    int lowest = std::numeric_limits<int>::max(), highest = 0;
    for (std::size_t v = 0; v < m; ++v) {
        const std::int64_t row = order[v];
        weight[v] = dyadic_product(options.uniform ? 1.0 : scores[row],
                                   source_weights != nullptr ? source_weights[row] : 1.0);
        if (is_zero(weight[v].mantissa)) continue;
        const int top = weight[v].exponent + weight[v].mantissa.bits();
        highest = lowest == std::numeric_limits<int>::max() ? top : std::max(highest, top);
        lowest = std::min(lowest, weight[v].exponent);
    }
    int bits = 1;  // of the largest total, the rows of a cluster without scores counting 1 each
    for (std::size_t k = m; k > 0; k >>= 1) ++bits;
    if (lowest != std::numeric_limits<int>::max()) bits += highest - lowest;
    if (bits > 126) return false;

    std::vector<MaskView> views(m);
    for (std::size_t v = 0; v < m; ++v)
        views[v] = tight_view(crops, static_cast<std::size_t>(order[v]));
    out.fused.indptr.push_back(0);
    const auto run = [&](auto zero) {
        using Votes = decltype(zero);
        std::vector<Votes> votes(m);
        for (std::size_t v = 0; v < m; ++v)
            if (!is_zero(weight[v].mantissa))
                votes[v] = narrow(weight[v].mantissa.shifted(weight[v].exponent - lowest), zero);
        Masks<Votes> geometry(std::move(views), boxes, order, scores, std::move(votes),
                              options.metric);
        cluster(geometry, order, scores, class_id, options, out.rows);
        for (std::size_t c = 0; c < out.rows.sizes.size(); ++c) geometry.emit_mask(c, out.fused);
    };
    if (bits <= 62)
        run(std::int64_t{0});
    else
        run(Wide{});
    return true;
}

}  // namespace

void sv_frame_product(const double* xy, const double* m, bool fma, double* out) {
    for (int k = 0; k < 2; ++k) {
        const double first = xy[0] * m[k];
        if (fma) {
            out[k] = std::fma(xy[1], m[2 + k], first);
        } else {
            const double second = xy[1] * m[2 + k];
            out[k] = first + second;
        }
    }
}

SvFusion sv_wbf(const double* boxes, const double* scores, const std::int64_t* class_ids,
                std::size_t n, const SvFusionOptions& options) {
    std::vector<SvFusion> parts;
    for_each_class(
        scores, class_ids, n, kParallelBoxes, options.thr,
        [&](std::size_t count) { parts.resize(count); },
        [&](std::size_t b, const std::vector<std::int64_t>& order, std::int64_t class_id) {
            Boxes geometry(boxes, order, options.metric);
            parts[b].indptr.push_back(0);
            cluster(geometry, order, scores, class_id, options, parts[b]);
        });
    return join_parts(parts);
}

SvFusion sv_wbf(const double* boxes, const double* scores, const std::int64_t* class_ids,
                std::size_t n, Metric metric, double thr, PairSearch search) {
    SvFusionOptions options;
    options.metric = metric;
    options.thr = thr;
    options.search = search;
    return sv_wbf(boxes, scores, class_ids, n, options);
}

SvFusion sv_wbf_oriented(const double* corners, const double* frames, bool fma,
                         const double* scores, const std::int64_t* class_ids, std::size_t n,
                         const SvFusionOptions& options) {
    std::vector<SvFusion> parts;
    for_each_class(
        scores, class_ids, n, kParallelOriented, options.thr,
        [&](std::size_t count) { parts.resize(count); },
        [&](std::size_t b, const std::vector<std::int64_t>& order, std::int64_t class_id) {
            Oriented geometry(corners, frames, fma, order, options.metric);
            parts[b].indptr.push_back(0);
            cluster(geometry, order, scores, class_id, options, parts[b]);
        });
    return join_parts(parts);
}

SvMaskFusion sv_wbf_masks(const masks::CropSet& crops, const double* boxes, const double* scores,
                          const std::int64_t* class_ids, const double* source_weights,
                          const SvFusionOptions& options) {
    std::vector<SvMaskFusion> parts;
    for_each_class(
        scores, class_ids, crops.n, kParallelMasks, options.thr,
        [&](std::size_t count) { parts.resize(count); },
        [&](std::size_t b, const std::vector<std::int64_t>& order, std::int64_t class_id) {
            parts[b].rows.indptr.push_back(0);
            parts[b].complete = fuse_masks(crops, boxes, scores, order, class_id, source_weights,
                                           options, parts[b]);
        });
    SvMaskFusion out;
    out.rows.indptr.push_back(0);
    out.fused.indptr.push_back(0);
    for (const SvMaskFusion& part : parts) {
        if (!part.complete) {
            SvMaskFusion incomplete;
            incomplete.complete = false;
            return incomplete;
        }
        append_part(out.rows, part.rows);
        const auto base = static_cast<std::int64_t>(out.fused.data.size());
        append(out.fused.data, part.fused.data);
        append(out.fused.offsets, part.fused.offsets);
        append(out.fused.shapes, part.fused.shapes);
        for (std::size_t r = 1; r < part.fused.indptr.size(); ++r)
            out.fused.indptr.push_back(base + part.fused.indptr[r]);
    }
    return out;
}

}  // namespace fastpipo
