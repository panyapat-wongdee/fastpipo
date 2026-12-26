#include "fastpipo/algorithms/fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "buckets.hpp"
#include "checks.hpp"
#include "fastpipo/spatial/envelope_index.hpp"
#include "fastpipo/spatial/grid.hpp"
#include "pairwise_sum.hpp"
#include "parallel_buckets.hpp"
#include "score_order.hpp"

namespace fastpipo {
namespace {

constexpr std::size_t kIndexMinBucket = 64;
// v0.21: class buckets run several at once from kParallelTotal boxes per call. The clustering of
// one bucket stays serial: every box is compared with the clusters the earlier boxes formed.
constexpr std::size_t kParallelTotal = 12000;

// np.maximum on scalars: NaN propagates.
inline double max_nan(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return a > b ? a : b;
}
inline double min_nan(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return a < b ? a : b;
}

// `find_matching_box_fast` (numba, float64): `f` is a fused box, `nb` the new box.
double eb_wbf_iou(const double* f, const double* nb, double new_area) {
    const double xa = max_nan(f[0], nb[0]);
    const double ya = max_nan(f[1], nb[1]);
    const double xb = min_nan(f[2], nb[2]);
    const double yb = min_nan(f[3], nb[3]);
    const double inter = max_nan(xb - xa, 0.0) * max_nan(yb - ya, 0.0);
    const double area = (f[2] - f[0]) * (f[3] - f[1]);
    const double uni = (area + new_area) - inter;
    if (inter == 0.0 && uni > 0.0) return 0.0;
    return inter / uni;
}

// NMW `bb_intersection_over_union(A, B)` (numba).
double eb_nmw_iou(const double* a, const double* b) {
    const double xa = std::max(a[0], b[0]);
    const double ya = std::max(a[1], b[1]);
    const double xb = std::min(a[2], b[2]);
    const double yb = std::min(a[3], b[3]);
    const double inter = std::max(0.0, xb - xa) * std::max(0.0, yb - ya);
    if (inter == 0.0) return 0.0;
    const double area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const double area_b = (b[2] - b[0]) * (b[3] - b[1]);
    return inter / ((area_a + area_b) - inter);
}

// `coords /= conf` on a float32 array with a float64 scalar, for both NumPy rules.
inline float divide_f32(float value, double conf, bool f32_division) {
    // NumPy 1.x casts the scalar to float32 by value unless it exceeds the float32 range (inf and
    // NaN fit)
    const bool fits = std::isnan(conf) || std::isinf(conf) ||
                      std::fabs(conf) <= static_cast<double>(std::numeric_limits<float>::max());
    return f32_division && fits ? value / static_cast<float>(conf)
                                : static_cast<float>(static_cast<double>(value) / conf);
}

inline bool all_finite4(const double* b) {
    return std::isfinite(b[0]) && std::isfinite(b[1]) && std::isfinite(b[2]) && std::isfinite(b[3]);
}

struct EbRow {
    double box[4];
    double score;
    double weight;
    bool label_ok =
        true;  // false: the stored float32 label differs from the float64 label of a new box
};

}  // namespace

EbFusion eb_fuse(const double* boxes, const double* scores, const double* weights,
                 const std::int64_t* class_ids, const std::int64_t* order, std::size_t n,
                 double thr, EbMode mode, bool conf_max, bool f32_division, PairSearch search,
                 bool float32_labels) {
    detail::require_not_nan(thr, "threshold");
    detail::require_permutation(order, n, "order");
    // null class ids: one class, like the sibling entry points
    const auto class_of = [&](std::size_t k) -> std::int64_t {
        return class_ids ? class_ids[order[k]] : 0;
    };
    // Runs of equal class in `order` (the buckets, in output order); each fills its own part.
    std::vector<std::size_t> run_start{0}, sizes;
    for (std::size_t k = 1; k <= n; ++k)
        if (k == n || class_of(k) != class_of(k - 1)) {
            sizes.push_back(k - run_start.back());
            run_start.push_back(k);
        }
    if (n == 0) sizes.clear();
    std::vector<EbFusion> parts;
    detail::for_each_bucket(
        sizes, kParallelTotal, [&](std::size_t count) { parts.resize(count); },
        [&](std::size_t run) {
            EbFusion& out = parts[run];
            out.indptr.push_back(0);
            std::vector<EbRow> rows;
            std::vector<std::vector<std::int64_t>> members;
            const std::size_t start = run_start[run], end = run_start[run + 1];
            const std::int64_t cls = class_of(start);
            const std::size_t m = end - start;
            const bool label_ok_after_join =
                !float32_labels ||
                static_cast<double>(static_cast<float>(static_cast<double>(cls))) ==
                    static_cast<double>(cls);

            bool use_index = thr >= 0.0 && (search == PairSearch::Grid ||
                                            (search == PairSearch::Auto && m >= kIndexMinBucket));
            std::vector<double> local_boxes;
            if (use_index) {
                local_boxes.resize(4 * m);
                for (std::size_t k = 0; k < m; ++k)
                    for (std::size_t c = 0; c < 4; ++c)
                        local_boxes[4 * k + c] =
                            boxes[4 * static_cast<std::size_t>(order[start + k]) + c];
                // A box without positive width and height has IoU 0/0 = NaN against everything,
                // including boxes the index would never return; only the brute-force scan
                // reproduces that. The NMW overlap is 0 for such boxes, never NaN, so only WBF
                // needs the scan.
                for (std::size_t k = 0; k < m && use_index && mode == EbMode::Wbf; ++k) {
                    const double* b = &local_boxes[4 * k];
                    if (!(b[2] > b[0] && b[3] > b[1])) use_index = false;
                }
                if (!use_index) local_boxes.clear();
            }
            EnvelopeIndex<double> index(use_index ? local_boxes.data() : nullptr,
                                        use_index ? m : 0);
            bool brute = !use_index;

            rows.clear();
            members.clear();

            // The arithmetic of `get_weighted_box`, which the reference redoes from all members
            // after every join. It adds members in join order, so keeping the running sums and
            // adding only the new member performs the same operations in the same order
            // (bit-identical, linear in the members).
            struct Acc {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                double conf = 0.0;
                double w = 0.0;
                double best = -std::numeric_limits<double>::infinity();
            };
            std::vector<Acc> accs;
            auto acc_add = [&](Acc& a, std::int64_t b) {
                const double score = scores[b];
                const double* bx = boxes + 4 * static_cast<std::size_t>(b);
                for (int k = 0; k < 4; ++k)
                    a.c[k] = static_cast<float>(static_cast<double>(a.c[k]) + score * bx[k]);
                a.conf += score;
                a.best = max_nan(a.best, score);
                a.w += weights[b];
            };
            auto wbf_row = [&](const Acc& a, std::size_t size, EbRow& row) {
                row.score = static_cast<double>(
                    static_cast<float>(conf_max ? a.best : a.conf / static_cast<double>(size)));
                row.weight = static_cast<double>(static_cast<float>(a.w));
                for (int k = 0; k < 4; ++k)
                    row.box[k] = static_cast<double>(divide_f32(a.c[k], a.conf, f32_division));
            };

            for (std::size_t v = start; v < end; ++v) {
                const std::int64_t bi = order[v];
                const double* box = boxes + 4 * static_cast<std::size_t>(bi);
                std::int64_t join = -1;
                if (mode == EbMode::Wbf) {
                    const double new_area = (box[2] - box[0]) * (box[3] - box[1]);
                    if (!rows.empty()) {
                        if (brute) {
                            double best_v = -std::numeric_limits<double>::infinity();
                            std::int64_t best = 0;
                            bool nan_hit = false;
                            for (std::size_t c = 0; c < rows.size(); ++c) {
                                const double val = rows[c].label_ok
                                                       ? eb_wbf_iou(rows[c].box, box, new_area)
                                                       : -1.0;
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
                            index.for_each_candidate(box, [&](std::size_t c) {
                                const double val = rows[c].label_ok
                                                       ? eb_wbf_iou(rows[c].box, box, new_area)
                                                       : -1.0;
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
                        members[c].push_back(bi);
                        acc_add(accs[c], bi);
                        wbf_row(accs[c], members[c].size(), rows[c]);
                        rows[c].label_ok = label_ok_after_join;
                        if (!brute) {
                            if (!all_finite4(rows[c].box))
                                brute = true;  // NaN/inf IoUs need the plain scan
                            else
                                index.grow(c, rows[c].box);
                        }
                    } else {
                        EbRow row;
                        std::copy(box, box + 4, row.box);
                        row.score = scores[bi];
                        row.weight = weights[bi];
                        rows.push_back(row);
                        members.push_back({bi});
                        accs.emplace_back();
                        acc_add(accs.back(), bi);
                        if (!brute) index.insert(rows.size() - 1, box);
                    }
                } else {
                    // NMW: compare with the first box of every cluster, strictly greater than thr.
                    double best_v = thr;
                    std::int64_t best = -1;
                    if (brute) {
                        for (std::size_t c = 0; c < rows.size(); ++c) {
                            const double val = eb_nmw_iou(rows[c].box, box);
                            if (val > best_v) {
                                best_v = val;
                                best = static_cast<std::int64_t>(c);
                            }
                        }
                    } else {
                        index.for_each_candidate(box, [&](std::size_t c) {
                            const double val = eb_nmw_iou(rows[c].box, box);
                            if (val > best_v || (val == best_v && best >= 0 &&
                                                 static_cast<std::int64_t>(c) < best)) {
                                best_v = val;
                                best = static_cast<std::int64_t>(c);
                            }
                        });
                    }
                    if (best >= 0) {
                        members[static_cast<std::size_t>(best)].push_back(bi);
                    } else {
                        EbRow row;
                        std::copy(box, box + 4, row.box);
                        row.score = scores[bi];
                        row.weight = 0.0;
                        rows.push_back(row);
                        members.push_back({bi});
                        if (!brute) index.insert(rows.size() - 1, box);
                    }
                }
            }

            for (std::size_t c = 0; c < rows.size(); ++c) {
                EbRow row = rows[c];
                if (mode == EbMode::Nmw) {
                    // get_weighted_box of NMW: members weighted by score * IoU with the first box.
                    const double* first = boxes + 4 * static_cast<std::size_t>(members[c][0]);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    double conf = 0.0;
                    for (std::int64_t b : members[c]) {
                        const double* bx = boxes + 4 * static_cast<std::size_t>(b);
                        const double weight = scores[b] * eb_nmw_iou(bx, first);
                        for (int k = 0; k < 4; ++k)
                            acc[k] =
                                static_cast<float>(static_cast<double>(acc[k]) + weight * bx[k]);
                        conf += weight;
                    }
                    row.score = static_cast<double>(static_cast<float>(scores[members[c][0]]));
                    row.weight = 0.0;
                    for (int k = 0; k < 4; ++k)
                        row.box[k] = static_cast<double>(divide_f32(acc[k], conf, f32_division));
                }
                out.boxes.insert(out.boxes.end(), row.box, row.box + 4);
                out.scores.push_back(row.score);
                out.weights.push_back(row.weight);
                out.class_ids.push_back(cls);
                out.indices.insert(out.indices.end(), members[c].begin(), members[c].end());
                out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
            }
        });
    EbFusion out;
    out.indptr.push_back(0);
    for (const EbFusion& part : parts) {
        const auto base = static_cast<std::int64_t>(out.indices.size());
        out.boxes.insert(out.boxes.end(), part.boxes.begin(), part.boxes.end());
        out.scores.insert(out.scores.end(), part.scores.begin(), part.scores.end());
        out.weights.insert(out.weights.end(), part.weights.begin(), part.weights.end());
        out.class_ids.insert(out.class_ids.end(), part.class_ids.begin(), part.class_ids.end());
        out.indices.insert(out.indices.end(), part.indices.begin(), part.indices.end());
        for (std::size_t r = 1; r < part.indptr.size(); ++r)
            out.indptr.push_back(base + part.indptr[r]);
    }
    return out;
}

Csr seed_neighbors(const double* boxes, const std::int64_t* class_ids, std::size_t n, double thr,
                   PairSearch search) {
    Csr out;
    out.indptr.assign(n + 1, 0);
    std::vector<std::vector<std::int64_t>> rows(n);
    const detail::Buckets bk = detail::make_buckets(class_ids, n);

    // get_iou_matrix: inter / (sumArea - inter), no zero guard; NaN is never > thr.
    auto iou = [&](std::int64_t a, std::int64_t b) {
        const double* p = boxes + 4 * static_cast<std::size_t>(a);
        const double* q = boxes + 4 * static_cast<std::size_t>(b);
        const double xa = std::max(p[0], q[0]), ya = std::max(p[1], q[1]);
        const double xb = std::min(p[2], q[2]), yb = std::min(p[3], q[3]);
        const double inter = std::max(xb - xa, 0.0) * std::max(yb - ya, 0.0);
        const double area_p = (p[2] - p[0]) * (p[3] - p[1]);
        const double area_q = (q[2] - q[0]) * (q[3] - q[1]);
        return inter / ((area_q + area_p) - inter);
    };
    // Every row belongs to one bucket, so buckets fill their rows at once (v0.21).
    std::vector<std::size_t> sizes;
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b)
        sizes.push_back(bk.start[b + 1] - bk.start[b]);
    detail::for_each_bucket(
        sizes, kParallelTotal, [](std::size_t) {},
        [&](std::size_t b) {
            const std::size_t m = bk.start[b + 1] - bk.start[b];
            const std::int64_t* ids = bk.idx.data() + bk.start[b];
            const bool grid = thr >= 0.0 && (search == PairSearch::Grid ||
                                             (search == PairSearch::Auto && m >= kIndexMinBucket));
            if (!grid) {
                for (std::size_t p = 0; p < m; ++p)
                    for (std::size_t q = 0; q < m; ++q)
                        if (iou(ids[p], ids[q]) > thr)
                            rows[static_cast<std::size_t>(ids[p])].push_back(ids[q]);
                return;
            }
            // Pairs without positive overlap have IoU 0 (or NaN), never above thr >= 0.
            std::vector<double> local(4 * m);
            for (std::size_t k = 0; k < m; ++k)
                for (std::size_t c = 0; c < 4; ++c)
                    local[4 * k + c] = boxes[4 * static_cast<std::size_t>(ids[k]) + c];
            UniformGrid<double> g(local.data(), m);
            for (std::size_t p = 0; p < m; ++p) {
                if (iou(ids[p], ids[p]) > thr)
                    rows[static_cast<std::size_t>(ids[p])].push_back(ids[p]);
                g.for_each_candidate(p, [&](std::size_t q) {
                    if (iou(ids[p], ids[q]) > thr) {
                        rows[static_cast<std::size_t>(ids[p])].push_back(ids[q]);
                        rows[static_cast<std::size_t>(ids[q])].push_back(ids[p]);
                    }
                });
            }
            for (std::size_t p = 0; p < m; ++p)
                std::sort(rows[static_cast<std::size_t>(ids[p])].begin(),
                          rows[static_cast<std::size_t>(ids[p])].end());
        });
    for (std::size_t r = 0; r < n; ++r) {
        out.indptr[r + 1] = out.indptr[r] + static_cast<std::int64_t>(rows[r].size());
        out.indices.insert(out.indices.end(), rows[r].begin(), rows[r].end());
    }
    return out;
}

bool seed_fuse(const double* rows, std::size_t n, const std::int64_t* indptr,
               const std::int64_t* indices, std::size_t clusters, bool conf_max, bool f32_division,
               float* out) {
    bool ordinary = true;
    std::vector<double> score, weight;
    for (std::size_t c = 0; c < clusters; ++c) {
        const std::int64_t first = indptr[c], last = indptr[c + 1];
        if (first < 0 || last <= first) throw std::invalid_argument("seed_fuse: an empty cluster");
        const std::size_t count = static_cast<std::size_t>(last - first);
        score.resize(count);
        weight.resize(count);
        double sums[4] = {0.0, 0.0, 0.0, 0.0};  // np.sum starts at 0.0: a lone -0.0 becomes 0.0
        double label = 0.0;
        for (std::size_t m = 0; m < count; ++m) {
            const std::int64_t at = indices[static_cast<std::size_t>(first) + m];
            if (at < 0 || static_cast<std::size_t>(at) >= n)
                throw std::invalid_argument("seed_fuse: a member is out of range");
            const double* row = rows + 8 * static_cast<std::size_t>(at);
            if (m == 0) label = row[0];
            score[m] = row[1];
            weight[m] = row[2];
            for (std::size_t k = 0; k < 4; ++k) sums[k] += row[1] * row[4 + k];
        }
        const double conf = detail::pairwise_sum(score.data(), count);
        float* fused = out + 8 * c;
        fused[0] = static_cast<float>(label);
        fused[1] = static_cast<float>(conf_max ? *std::max_element(score.begin(), score.end())
                                               : conf / static_cast<double>(count));
        fused[2] = static_cast<float>(detail::pairwise_sum(weight.data(), count));
        fused[3] = -1.0f;
        for (std::size_t k = 0; k < 4; ++k)
            fused[4 + k] = divide_f32(static_cast<float>(sums[k]), conf, f32_division);
        ordinary = ordinary && conf != 0.0;
        for (std::size_t k = 0; k < 8; ++k) ordinary = ordinary && std::isfinite(fused[k]);
    }
    return ordinary;
}

}  // namespace fastpipo
