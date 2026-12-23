#include "fastpipo/algorithms/fusion_nd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "checks.hpp"
#include "fastpipo/spatial/envelope_index.hpp"
#include "parallel_buckets.hpp"

namespace fastpipo {
namespace {

constexpr std::size_t kIndexMinBucket = 64;

// v0.21: runs (class buckets) of a call run several at once from kParallelTotal items; the
// clustering of one run stays serial.
constexpr std::size_t kParallelTotal = 12000;

// The parts of the runs in output order; a part's replay_cluster counts its own clusters.
EbFusionNd join_parts(const std::vector<EbFusionNd>& parts) {
    EbFusionNd out;
    out.indptr.push_back(0);
    for (const EbFusionNd& part : parts) {
        const auto base = static_cast<std::int64_t>(out.indices.size());
        const auto clusters = static_cast<std::int64_t>(out.class_ids.size());
        out.boxes.insert(out.boxes.end(), part.boxes.begin(), part.boxes.end());
        out.scores.insert(out.scores.end(), part.scores.begin(), part.scores.end());
        out.weights.insert(out.weights.end(), part.weights.begin(), part.weights.end());
        out.joined.insert(out.joined.end(), part.joined.begin(), part.joined.end());
        for (const std::int64_t c : part.replay_cluster) out.replay_cluster.push_back(clusters + c);
        out.replay_size.insert(out.replay_size.end(), part.replay_size.begin(),
                               part.replay_size.end());
        out.class_ids.insert(out.class_ids.end(), part.class_ids.begin(), part.class_ids.end());
        out.indices.insert(out.indices.end(), part.indices.begin(), part.indices.end());
        for (std::size_t r = 1; r < part.indptr.size(); ++r)
            out.indptr.push_back(base + part.indptr[r]);
    }
    return out;
}

// np.max of a float64 list: NaN propagates.
inline double max_nan(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return a > b ? a : b;
}

// `coords /= conf` on a float32 array with a float64 scalar, for both NumPy rules (the one of
// fusion.cpp).
inline float divide_f32(float value, double conf, bool f32_division) {
    const bool fits = std::isnan(conf) || std::isinf(conf) ||
                      std::fabs(conf) <= static_cast<double>(std::numeric_limits<float>::max());
    return f32_division && fits ? value / static_cast<float>(conf)
                                : static_cast<float>(static_cast<double>(value) / conf);
}

// A label stored in a float32 row: a joined cluster no longer equals the float64 label of a new box
// when the label is not representable in float32.
inline bool label_survives_float32(std::int64_t label) {
    const double d = static_cast<double>(label);
    return static_cast<double>(static_cast<float>(d)) == d;
}

// Running sums of `get_weighted_box`, which the reference redoes from all members after every join.
// It adds the members in join order, so keeping the sums and adding only the new member performs
// the same operations in the same order (bit-identical, linear in the members).
template <int D>
struct Acc {
    float c[2 * D];
    double conf = 0.0;
    double w = 0.0;
    double best = -std::numeric_limits<double>::infinity();
    Acc() {
        for (float& v : c) v = 0.0f;
    }
};

}  // namespace

// ---- 1D
// ---------------------------------------------------------------------------------------------

namespace {

struct Row1 {
    double x[2];
    double score;
    double weight;
    bool joined = false;
    bool label_ok =
        true;  // false: the stored float32 label differs from the float64 label of a new box
};

// bb_iou_array: `inter / ((la + lb) - inter)` in float64, NaN where the sum is 0.
inline double iou_1d(const double* a, const double* b) {
    const double xa = std::max(a[0], b[0]);
    const double xb = std::min(a[1], b[1]);
    const double inter = std::max(xb - xa, 0.0);
    const double la = a[1] - a[0];
    const double lb = b[1] - b[0];
    return inter / ((la + lb) - inter);
}

}  // namespace

EbFusionNd eb_fuse_1d(const double* boxes, const double* scores, const double* weights,
                      const std::int64_t* class_ids, const std::int64_t* order, std::size_t n,
                      double thr, bool conf_max, bool f32_division, PairSearch search,
                      bool float32_labels) {
    detail::require_permutation(order, n, "order");
    // null class ids: one class, like eb_fuse
    const auto class_of = [&](std::size_t k) -> std::int64_t {
        return class_ids ? class_ids[order[k]] : 0;
    };
    // `next` is indexed by input index, which a single run owns; everything else is per run.
    std::vector<std::int64_t> next(n, -1);
    std::vector<std::size_t> run_start{0}, sizes;
    for (std::size_t k = 1; k <= n; ++k)
        if (k == n || class_of(k) != class_of(k - 1)) {
            sizes.push_back(k - run_start.back());
            run_start.push_back(k);
        }
    if (n == 0) sizes.clear();
    std::vector<EbFusionNd> parts;
    detail::for_each_bucket(
        sizes, kParallelTotal, [&](std::size_t count_runs) { parts.resize(count_runs); },
        [&](std::size_t run) {
            EbFusionNd& out = parts[run];
            out.indptr.push_back(0);
            std::vector<Row1> rows;
            std::vector<std::int64_t> head, tail, count;
            std::vector<Acc<1>> accs;
            const std::size_t start = run_start[run], end = run_start[run + 1];
            const std::int64_t cls = class_of(start);
            const std::size_t m = end - start;
            const bool label_ok_after_join = !float32_labels || label_survives_float32(cls);

            // The index works on [x1, 0, x2, 1] boxes: a segment pair has IoU > 0 iff the intervals
            // overlap.
            bool use_index = thr >= 0.0 && (search == PairSearch::Grid ||
                                            (search == PairSearch::Auto && m >= kIndexMinBucket));
            std::vector<double> local;
            if (use_index) {
                local.resize(4 * m);
                for (std::size_t k = 0; k < m; ++k) {
                    const double* b = boxes + 2 * static_cast<std::size_t>(order[start + k]);
                    if (!(b[1] > b[0]))
                        use_index = false;  // zero or negative length: NaN IoUs are possible
                    local[4 * k] = b[0];
                    local[4 * k + 1] = 0.0;
                    local[4 * k + 2] = b[1];
                    local[4 * k + 3] = 1.0;
                }
            }
            EnvelopeIndex<double> index(use_index ? local.data() : nullptr, use_index ? m : 0);
            bool brute = !use_index;

            rows.clear();
            head.clear();
            tail.clear();
            count.clear();
            accs.clear();

            auto acc_add = [&](Acc<1>& a, std::int64_t b) {
                const double score = scores[b];
                const double* bx = boxes + 2 * static_cast<std::size_t>(b);
                for (int k = 0; k < 2; ++k)
                    a.c[k] = static_cast<float>(static_cast<double>(a.c[k]) + score * bx[k]);
                a.conf += score;
                a.best = max_nan(a.best, score);
                a.w += weights[b];
            };
            auto joined_row = [&](const Acc<1>& a, std::size_t size, Row1& row) {
                row.score = static_cast<double>(
                    static_cast<float>(conf_max ? a.best : a.conf / static_cast<double>(size)));
                row.weight = static_cast<double>(static_cast<float>(a.w));
                for (int k = 0; k < 2; ++k)
                    row.x[k] = static_cast<double>(divide_f32(a.c[k], a.conf, f32_division));
                row.joined = true;
                row.label_ok = label_ok_after_join;
            };

            for (std::size_t v = start; v < end; ++v) {
                const std::int64_t bi = order[v];
                const double* box = boxes + 2 * static_cast<std::size_t>(bi);
                std::int64_t join = -1;
                if (!rows.empty()) {
                    if (brute) {
                        // argmax of the IoU column: the first maximum wins, a NaN wins at its first
                        // index
                        double best_v = -std::numeric_limits<double>::infinity();
                        std::int64_t best = 0;
                        bool nan_hit = false;
                        for (std::size_t c = 0; c < rows.size(); ++c) {
                            const double val = rows[c].label_ok ? iou_1d(rows[c].x, box) : -1.0;
                            if (std::isnan(val)) {
                                best = static_cast<std::int64_t>(c);
                                nan_hit = true;
                                break;
                            }
                            if (val > best_v) {
                                best_v = val;
                                best = static_cast<std::int64_t>(c);
                            }
                        }
                        if (nan_hit || !(best_v <= thr)) join = best;
                    } else {
                        double best_v = -std::numeric_limits<double>::infinity();
                        std::int64_t best = -1;
                        const double q[4] = {box[0], 0.0, box[1], 1.0};
                        index.for_each_candidate(q, [&](std::size_t c) {
                            const double val = rows[c].label_ok ? iou_1d(rows[c].x, box) : -1.0;
                            if (val > best_v ||
                                (val == best_v && static_cast<std::int64_t>(c) < best)) {
                                best_v = val;
                                best = static_cast<std::int64_t>(c);
                            }
                        });
                        if (best >= 0 && best_v > thr) join = best;
                    }
                }
                if (join >= 0) {
                    const std::size_t c = static_cast<std::size_t>(join);
                    next[static_cast<std::size_t>(tail[c])] = bi;
                    tail[c] = bi;
                    ++count[c];
                    acc_add(accs[c], bi);
                    joined_row(accs[c], static_cast<std::size_t>(count[c]), rows[c]);
                    {
                        bool odd = accs[c].conf == 0.0 || !std::isfinite(accs[c].conf) ||
                                   !std::isfinite(rows[c].score) || !std::isfinite(rows[c].weight);
                        for (int k = 0; k < 2; ++k)
                            odd = odd || !std::isfinite(static_cast<double>(accs[c].c[k])) ||
                                  !std::isfinite(rows[c].x[k]);
                        if (odd) {
                            out.replay_cluster.push_back(static_cast<std::int64_t>(c));
                            out.replay_size.push_back(count[c]);
                        }
                    }
                    if (!brute) {
                        if (!(std::isfinite(rows[c].x[0]) && std::isfinite(rows[c].x[1]) &&
                              rows[c].x[0] <= rows[c].x[1]))
                            brute = true;  // NaN, inf or an inverted fused row: the plain scan
                        else {
                            const double e[4] = {rows[c].x[0], 0.0, rows[c].x[1], 1.0};
                            index.grow(c, e);
                        }
                    }
                } else {
                    Row1 row;
                    row.x[0] = box[0];
                    row.x[1] = box[1];
                    row.score = scores[bi];
                    row.weight = weights[bi];
                    rows.push_back(row);
                    head.push_back(bi);
                    tail.push_back(bi);
                    count.push_back(1);
                    accs.emplace_back();
                    acc_add(accs.back(), bi);
                    if (!brute) {
                        const double e[4] = {box[0], 0.0, box[1], 1.0};
                        index.insert(rows.size() - 1, e);
                    }
                }
            }

            for (std::size_t c = 0; c < rows.size(); ++c) {
                out.boxes.insert(out.boxes.end(), rows[c].x, rows[c].x + 2);
                out.scores.push_back(rows[c].score);
                out.weights.push_back(rows[c].weight);
                out.joined.push_back(rows[c].joined ? 1 : 0);
                out.class_ids.push_back(cls);
                for (std::int64_t i = head[c]; i >= 0; i = next[static_cast<std::size_t>(i)])
                    out.indices.push_back(i);
                out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
            }
        });
    return join_parts(parts);
}

// ---- 3D
// ---------------------------------------------------------------------------------------------

namespace {

// numba's `max(a, b)` and `min(a, b)` on floats: `b if b > a else a`, `b if b < a else a` (NaN rule
// per position).
inline double nb_max(double a, double b) {
    return b > a ? b : a;
}
inline double nb_min(double a, double b) {
    return b < a ? b : a;
}

struct Row3 {
    double x[6];
    double score;
    bool joined = false;
    bool label_ok = true;
};

// `bb_intersection_over_union_3d(A, B)` of ensemble-boxes (numba). `a_f32`: A is a float32 row, so
// its volume is computed in float32; everything else is float64.
inline double iou_3d(const double* a, const double* b, bool a_f32) {
    const double xa = nb_max(a[0], b[0]);
    const double ya = nb_max(a[1], b[1]);
    const double za = nb_max(a[2], b[2]);
    const double xb = nb_min(a[3], b[3]);
    const double yb = nb_min(a[4], b[4]);
    const double zb = nb_min(a[5], b[5]);
    const double inter = nb_max(0.0, xb - xa) * nb_max(0.0, yb - ya) * nb_max(0.0, zb - za);
    if (inter == 0.0) return 0.0;
    double vol_a;
    if (a_f32) {
        const float f0 = static_cast<float>(a[0]), f1 = static_cast<float>(a[1]),
                    f2 = static_cast<float>(a[2]);
        const float f3 = static_cast<float>(a[3]), f4 = static_cast<float>(a[4]),
                    f5 = static_cast<float>(a[5]);
        const float dx = f3 - f0;
        const float dy = f4 - f1;
        const float dz = f5 - f2;
        const float v = dx * dy;
        const float vol = v * dz;
        vol_a = static_cast<double>(vol);
    } else {
        vol_a = (a[3] - a[0]) * (a[4] - a[1]) * (a[5] - a[2]);
    }
    const double vol_b = (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]);
    return inter / ((vol_a + vol_b) - inter);
}

inline void xy_envelope(const double* b, double* e) {
    e[0] = b[0];
    e[1] = b[1];
    e[2] = b[3];
    e[3] = b[4];
}

}  // namespace

EbFusionNd eb_fuse_3d(const double* boxes, const double* scores, const std::int64_t* class_ids,
                      const std::int64_t* order, std::size_t n, double thr, bool conf_max,
                      bool f32_division, PairSearch search, bool float32_labels) {
    detail::require_permutation(order, n, "order");
    // null class ids: one class, like eb_fuse
    const auto class_of = [&](std::size_t k) -> std::int64_t {
        return class_ids ? class_ids[order[k]] : 0;
    };
    // `next` is indexed by input index, which a single run owns; everything else is per run.
    std::vector<std::int64_t> next(n, -1);
    std::vector<std::size_t> run_start{0}, sizes;
    for (std::size_t k = 1; k <= n; ++k)
        if (k == n || class_of(k) != class_of(k - 1)) {
            sizes.push_back(k - run_start.back());
            run_start.push_back(k);
        }
    if (n == 0) sizes.clear();
    std::vector<EbFusionNd> parts;
    detail::for_each_bucket(
        sizes, kParallelTotal, [&](std::size_t count_runs) { parts.resize(count_runs); },
        [&](std::size_t run) {
            EbFusionNd& out = parts[run];
            out.indptr.push_back(0);
            std::vector<Row3> rows;
            std::vector<std::int64_t> head, tail, count;
            std::vector<Acc<3>> accs;
            const std::size_t start = run_start[run], end = run_start[run + 1];
            const std::int64_t cls = class_of(start);
            const std::size_t m = end - start;
            const bool label_ok_after_join = !float32_labels || label_survives_float32(cls);

            bool use_index = thr >= 0.0 && (search == PairSearch::Grid ||
                                            (search == PairSearch::Auto && m >= kIndexMinBucket));
            std::vector<double> local;
            if (use_index) {
                local.resize(4 * m);
                for (std::size_t k = 0; k < m; ++k) {
                    const double* b = boxes + 6 * static_cast<std::size_t>(order[start + k]);
                    if (!(b[3] > b[0] && b[4] > b[1])) use_index = false;  // no positive x-y extent
                    xy_envelope(b, &local[4 * k]);
                }
            }
            EnvelopeIndex<double> index(use_index ? local.data() : nullptr, use_index ? m : 0);
            bool brute = !use_index;

            rows.clear();
            head.clear();
            tail.clear();
            count.clear();
            accs.clear();

            auto acc_add = [&](Acc<3>& a, std::int64_t b) {
                const double score = scores[b];
                const double* bx = boxes + 6 * static_cast<std::size_t>(b);
                for (int k = 0; k < 6; ++k)
                    a.c[k] = static_cast<float>(static_cast<double>(a.c[k]) + score * bx[k]);
                a.conf += score;
                a.best = max_nan(a.best, score);
            };
            auto joined_row = [&](const Acc<3>& a, std::size_t size, Row3& row) {
                row.score = static_cast<double>(
                    static_cast<float>(conf_max ? a.best : a.conf / static_cast<double>(size)));
                for (int k = 0; k < 6; ++k)
                    row.x[k] = static_cast<double>(divide_f32(a.c[k], a.conf, f32_division));
                row.joined = true;
                row.label_ok = label_ok_after_join;
            };

            for (std::size_t v = start; v < end; ++v) {
                const std::int64_t bi = order[v];
                const double* box = boxes + 6 * static_cast<std::size_t>(bi);
                std::int64_t join = -1;
                double best_v = thr;
                if (brute) {
                    for (std::size_t c = 0; c < rows.size(); ++c) {
                        if (!rows[c].label_ok) continue;
                        const double val = iou_3d(rows[c].x, box, rows[c].joined);
                        if (val > best_v) {  // strictly greater: a NaN never wins
                            best_v = val;
                            join = static_cast<std::int64_t>(c);
                        }
                    }
                } else {
                    double q[4];
                    xy_envelope(box, q);
                    index.for_each_candidate(q, [&](std::size_t c) {
                        if (!rows[c].label_ok) return;
                        const double val = iou_3d(rows[c].x, box, rows[c].joined);
                        if (val > best_v ||
                            (val == best_v && join >= 0 && static_cast<std::int64_t>(c) < join)) {
                            best_v = val;
                            join = static_cast<std::int64_t>(c);
                        }
                    });
                }
                if (join >= 0) {
                    const std::size_t c = static_cast<std::size_t>(join);
                    next[static_cast<std::size_t>(tail[c])] = bi;
                    tail[c] = bi;
                    ++count[c];
                    acc_add(accs[c], bi);
                    joined_row(accs[c], static_cast<std::size_t>(count[c]), rows[c]);
                    {
                        bool odd = accs[c].conf == 0.0 || !std::isfinite(accs[c].conf) ||
                                   !std::isfinite(rows[c].score);
                        for (int k = 0; k < 6; ++k)
                            odd = odd || !std::isfinite(static_cast<double>(accs[c].c[k])) ||
                                  !std::isfinite(rows[c].x[k]);
                        if (odd) {
                            out.replay_cluster.push_back(static_cast<std::int64_t>(c));
                            out.replay_size.push_back(count[c]);
                        }
                    }
                    if (!brute) {
                        bool finite = true;
                        for (int k = 0; k < 6; ++k) finite = finite && std::isfinite(rows[c].x[k]);
                        if (!finite) {
                            brute = true;  // NaN or inf in a fused row: the plain scan
                        } else {
                            double e[4];
                            xy_envelope(rows[c].x, e);
                            index.grow(c, e);
                        }
                    }
                } else {
                    Row3 row;
                    std::copy(box, box + 6, row.x);
                    row.score = scores[bi];
                    rows.push_back(row);
                    head.push_back(bi);
                    tail.push_back(bi);
                    count.push_back(1);
                    accs.emplace_back();
                    acc_add(accs.back(), bi);
                    if (!brute) {
                        double e[4];
                        xy_envelope(box, e);
                        index.insert(rows.size() - 1, e);
                    }
                }
            }

            for (std::size_t c = 0; c < rows.size(); ++c) {
                out.boxes.insert(out.boxes.end(), rows[c].x, rows[c].x + 6);
                out.scores.push_back(rows[c].score);
                out.weights.push_back(0.0);
                out.joined.push_back(rows[c].joined ? 1 : 0);
                out.class_ids.push_back(cls);
                for (std::int64_t i = head[c]; i >= 0; i = next[static_cast<std::size_t>(i)])
                    out.indices.push_back(i);
                out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
            }
        });
    return join_parts(parts);
}

}  // namespace fastpipo
