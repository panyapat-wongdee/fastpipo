#include "fastpipo/merge.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "checks.hpp"
#include "fastpipo/algorithms/greedy_nmm.hpp"
#include "fastpipo/algorithms/nmm.hpp"
#include "fastpipo/spatial/grid.hpp"

namespace fastpipo {
namespace {

// sahi phase 2 (greedy NMM and NMM): float64, each member re-checked against the grown box unless
// recheck_members is false. With phase 2 inputs the float64 values come from them, else from T.
template <class Geometry, typename T>
void sahi_phase2(const Phase1& ph, const std::vector<T>& rb, const std::vector<T>& rs,
                 const std::vector<std::int64_t>& rc, const std::vector<std::int64_t>& order,
                 const MergeOptions& opt, const Phase2Input& p2, MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;
    const bool exact = p2.boxes != nullptr;
    auto box64 = [&](std::size_t q, std::array<double, 4>& b) {
        if (exact) {
            const double* src = p2.boxes + 4 * static_cast<std::size_t>(order[q]);
            for (std::size_t c = 0; c < 4; ++c) b[c] = src[c];
        } else {
            for (std::size_t c = 0; c < 4; ++c) b[c] = static_cast<double>(rb[S * q + c]);
        }
    };
    auto score64 = [&](std::size_t q) {
        return exact ? p2.scores[static_cast<std::size_t>(order[q])] : static_cast<double>(rs[q]);
    };
    for (std::size_t k = 0; k < ph.keepers.size(); ++k) {
        const std::size_t p = ph.keepers[k];
        std::array<double, 4> grown;
        box64(p, grown);
        T score = rs[p];
        double score_d = score64(p);
        std::int64_t cls = rc[p];
        for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
            const std::size_t q = ph.members[i];
            std::array<double, 4> bq;
            box64(q, bq);
            const bool match =
                !opt.recheck_members ||
                Geometry::metric64(grown.data(), bq.data(), opt.metric) >= opt.threshold;
            if (match) {
                // SAHI: the class of the strictly higher score, else the member's (float64 scores).
                const double sq = score64(q);
                cls = (score_d > sq) ? cls : rc[q];
                Geometry::unite(grown.data(), bq.data());
                score = std::max(score, rs[q]);
                score_d = std::max(score_d, sq);
            }
            out.indices.push_back(order[q]);
            out.merged.push_back(match ? 1 : 0);
        }
        for (std::size_t c = 0; c < 4; ++c) out.boxes.push_back(static_cast<T>(grown[c]));
        out.scores.push_back(score);
        if (exact) {
            out.boxes64.insert(out.boxes64.end(), grown.begin(), grown.end());
            out.scores64.push_back(score_d);
        }
        out.class_ids.push_back(cls);
        out.keep.push_back(order[p]);
        out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
    }
}

// supervision phase 2 for greedy NMM: every member merges (no re-check). The box is the union in T,
// the score is the area-weighted mean in double rounded to float32, class comes from the keeper.
template <class Geometry, typename T>
void supervision_phase2(const Phase1& ph, const std::vector<T>& rb, const std::vector<T>& rs,
                        const std::vector<std::int64_t>& rc, const std::vector<std::int64_t>& order,
                        MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;
    auto area = [&](std::size_t i) {
        const T* b = &rb[S * i];
        return std::max(0.0, static_cast<double>(b[2]) - static_cast<double>(b[0])) *
               std::max(0.0, static_cast<double>(b[3]) - static_cast<double>(b[1]));
    };
    for (std::size_t k = 0; k < ph.keepers.size(); ++k) {
        const std::size_t p = ph.keepers[k];
        std::array<T, 4> box{rb[S * p], rb[S * p + 1], rb[S * p + 2], rb[S * p + 3]};
        T score = rs[p];
        if (ph.mptr[k] != ph.mptr[k + 1]) {
            double total = area(p);
            double dot = total * static_cast<double>(rs[p]);
            for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
                const std::size_t q = ph.members[i];
                box[0] = std::min(box[0], rb[S * q]);
                box[1] = std::min(box[1], rb[S * q + 1]);
                box[2] = std::max(box[2], rb[S * q + 2]);
                box[3] = std::max(box[3], rb[S * q + 3]);
                const double a = area(q);
                total += a;
                dot += a * static_cast<double>(rs[q]);
                out.indices.push_back(order[q]);
                out.merged.push_back(1);
            }
            if (total > 0.0) score = static_cast<T>(static_cast<float>(dot / total));
        }
        for (std::size_t c = 0; c < 4; ++c) out.boxes.push_back(box[c]);
        out.scores.push_back(score);
        out.class_ids.push_back(rc[p]);
        out.keep.push_back(order[p]);
        out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
    }
}

// OBB greedy NMM output: the keeper's own corners and score, members flagged merged. Merged
// corners, envelopes and scores are computed by the caller (python/fastpipo/_obb.py), which must
// call the same NumPy functions as supervision to stay bit-exact.
template <class Geometry, typename T>
void oriented_phase2(const Phase1& ph, const std::vector<T>& rb, const std::vector<T>& rs,
                     const std::vector<std::int64_t>& rc, const std::vector<std::int64_t>& order,
                     MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;
    for (std::size_t k = 0; k < ph.keepers.size(); ++k) {
        const std::size_t p = ph.keepers[k];
        for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
            out.indices.push_back(order[ph.members[i]]);
            out.merged.push_back(1);
        }
        for (std::size_t c = 0; c < S; ++c) out.boxes.push_back(rb[S * p + c]);
        out.scores.push_back(rs[p]);
        out.class_ids.push_back(rc[p]);
        out.keep.push_back(order[p]);
        out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
    }
}

// NMS output: the kept rows unchanged; members are the boxes the keeper suppressed.
template <class Geometry, typename T>
void nms_phase2(const Phase1& ph, const std::vector<T>& rb, const std::vector<T>& rs,
                const std::vector<std::int64_t>& rc, const std::vector<std::int64_t>& order,
                const Phase2Input& p2, MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;
    for (std::size_t k = 0; k < ph.keepers.size(); ++k) {
        const std::size_t p = ph.keepers[k];
        for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
            out.indices.push_back(order[ph.members[i]]);
            out.merged.push_back(0);
        }
        for (std::size_t c = 0; c < S; ++c) out.boxes.push_back(rb[S * p + c]);
        out.scores.push_back(rs[p]);
        if (p2.boxes) {
            const std::size_t src = static_cast<std::size_t>(order[p]);
            out.boxes64.insert(out.boxes64.end(), p2.boxes + 4 * src, p2.boxes + 4 * src + 4);
            out.scores64.push_back(p2.scores[src]);
        }
        out.class_ids.push_back(rc[p]);
        out.keep.push_back(order[p]);
        out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
    }
}

// Processes one class bucket: `order` holds input indices of the bucket's boxes.
template <class Geometry, typename T>
void process_bucket(const T* boxes, const T* scores, const std::int64_t* class_ids,
                    std::vector<std::int64_t>& order, const MergeOptions& opt,
                    const Phase2Input& p2, MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;

    // Rank: score desc, then the geometry's tie key (x1, y1, x2, y2 for HBB, the envelope for OBB)
    // asc, then input index asc.
    std::sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        const T sa = scores[a], sb = scores[b];
        if (sa != sb) return sa > sb;
        T ka[4], kb[4];
        Geometry::tie_key(boxes + S * static_cast<std::size_t>(a), ka);
        Geometry::tie_key(boxes + S * static_cast<std::size_t>(b), kb);
        for (std::size_t k = 0; k < 4; ++k)
            if (ka[k] != kb[k]) return ka[k] < kb[k];
        return a < b;
    });

    const std::size_t m = order.size();
    std::vector<T> rb(m * S), rs(m);
    std::vector<std::int64_t> rc(m, 0);
    for (std::size_t p = 0; p < m; ++p) {
        const std::size_t src = static_cast<std::size_t>(order[p]);
        std::copy(boxes + S * src, boxes + S * (src + 1),
                  rb.begin() + static_cast<std::ptrdiff_t>(S * p));
        rs[p] = scores[src];
        if (class_ids) rc[p] = class_ids[src];
    }

    const Geometry geom(rb.data(), m);
    const T thr = static_cast<T>(opt.threshold);
    const bool supervision = opt.semantics == Semantics::Supervision;
    // The grid is exact only when a match needs a positive intersection: every supervision rule
    // does (m32 > 0, or double(m32) > threshold >= 0); sahi does when the threshold *in T* is > 0.
    // A tiny positive threshold that rounds to 0 in float matches every pair, as SAHI's numpy
    // backend does, so it must not use the grid. Small buckets use brute force under Auto: results
    // are identical and the grid does not pay off.
    constexpr std::size_t kGridMinBoxes = 64;
    const bool grid_ok = thr > T(0) || supervision;
    const bool use_grid = grid_ok && (opt.pair_search == PairSearch::Grid ||
                                      (opt.pair_search == PairSearch::Auto && m >= kGridMinBoxes));
    std::optional<UniformGrid<T>> grid;
    if (use_grid) grid.emplace(geom.grid_boxes(), m);

    // IoU <= min(area) / max(area), so a pair whose area ratio is clearly below the threshold
    // cannot match. The margin keeps the filter safe against rounding in the metric. Large boxes
    // meet many candidates of very different size in mixed-scale inputs, and this skips the metric
    // for them.
    // The bound uses the smallest threshold any rule compares against (the double value, or its
    // rounding to T or to float), and is not used for thresholds so small that rounding of the
    // metric itself (subnormal results) could matter.
    std::vector<double> areas;
    const double effective = std::min({opt.threshold, static_cast<double>(thr),
                                       static_cast<double>(static_cast<float>(opt.threshold))});
    // Off for OBB: its overlap runs on float32 polygons, so the bound has no proven margin
    // (correctness first).
    const bool area_filter =
        !Geometry::kOriented && grid && opt.metric == Metric::IoU && effective >= 1e-6;
    const double ratio_floor = effective * 0.999;
    if (area_filter) {
        areas.resize(m);
        for (std::size_t i = 0; i < m; ++i) areas[i] = static_cast<double>(geom.area(i));
    }
    auto grid_candidates = [&](std::size_t p, auto&& visit) {
        if (!area_filter) {
            grid->for_each_candidate(p, visit);
            return;
        }
        const double ap = areas[p];
        // A match needs ratio_floor * max(area) <= min(area), so q's area lies in this range.
        grid->for_each_candidate(p, ap * ratio_floor, ap / ratio_floor, [&](std::size_t q) {
            const double aq = areas[q];
            if (std::min(ap, aq) >= std::max(ap, aq) * ratio_floor) visit(q);
        });
    };

    auto phase1 = [&](auto&& matches) {
        if (grid) {
            return greedy_nmm_phase1(
                m, grid_candidates,
                [&](std::size_t p, std::size_t q) { return geom.overlaps(p, q) && matches(p, q); },
                /*candidates_sorted=*/false);
        }
        return greedy_nmm_phase1(
            m,
            [&](std::size_t p, auto&& visit) {
                for (std::size_t q = p + 1; q < m; ++q) visit(q);
            },
            matches, /*candidates_sorted=*/true);
    };

    if constexpr (!Geometry::kOriented) {
        if (opt.method == Method::Nmm) {
            // SAHI dominance: c claims q when q has a lower score, or is an exact duplicate of c.
            // Equal scores with different boxes do not claim each other.
            //
            // Threshold <= 0 is SAHI's `nmm_match_all` shortcut, not its general loop: only the top
            // box of the bucket claims (every lower score and its own exact duplicates). Other
            // boxes with the top score stay keepers without members, even when they duplicate each
            // other, where the general loop would let the first of them claim the rest.
            const bool match_all = opt.threshold <= 0.0;
            auto claims = [&](std::size_t c, std::size_t q) {
                if (match_all && c != 0) return false;
                if (!(geom.metric(c, q, opt.metric) >= thr)) return false;
                if (rs[q] < rs[c]) return true;
                return rs[q] == rs[c] &&
                       std::equal(rb.begin() + static_cast<std::ptrdiff_t>(S * c),
                                  rb.begin() + static_cast<std::ptrdiff_t>(S * c + 4),
                                  rb.begin() + static_cast<std::ptrdiff_t>(S * q));
            };
            auto input_index = [&](std::size_t q) { return order[q]; };
            Phase1 ph;
            if (grid) {
                ph = nmm_phase1(
                    m, grid_candidates,
                    [&](std::size_t c, std::size_t q) {
                        return geom.overlaps(c, q) && claims(c, q);
                    },
                    input_index);
            } else {
                ph = nmm_phase1(
                    m,
                    [&](std::size_t c, auto&& visit) {
                        if (match_all && c != 0) return;  // only the top box claims (see above)
                        for (std::size_t q = c + 1; q < m; ++q) visit(q);
                    },
                    claims, input_index);
            }
            sahi_phase2<Geometry, T>(ph, rb, rs, rc, order, opt, p2, out);
            return;
        }
    }

    if (opt.method == Method::Nms) {
        // NMS and greedy NMM share phase 1; only the match rule and the output differ.
        Phase1 ph;
        if (supervision) {
            ph = phase1([&](std::size_t p, std::size_t q) {
                return static_cast<double>(geom.metric_sv(p, q, opt.metric)) > opt.threshold;
            });
        } else {
            if constexpr (!Geometry::kOriented) {
                ph = phase1([&](std::size_t p, std::size_t q) {
                    return geom.metric(p, q, opt.metric) >= thr;
                });
            }
        }
        nms_phase2<Geometry, T>(ph, rb, rs, rc, order, p2, out);
        return;
    }

    if (supervision) {
        // Match: metric >= thr and metric > 0, with the candidate q as the subject and the keeper
        // p as the clip (supervision's operand order; HBB is symmetric). No chaining and no
        // re-check against the grown box. HBB rounds the metric to float32 and compares against
        // float(thr); OBB stays in double.
        using Sv = typename Geometry::SvMetric;
        const Sv thr_sv = static_cast<Sv>(opt.threshold);
        Phase1 ph = phase1([&](std::size_t p, std::size_t q) {
            const Sv m_sv = geom.metric_sv(q, p, opt.metric);
            return m_sv >= thr_sv && m_sv > Sv(0);
        });
        if constexpr (Geometry::kOriented)
            oriented_phase2<Geometry, T>(ph, rb, rs, rc, order, out);
        else
            supervision_phase2<Geometry, T>(ph, rb, rs, rc, order, out);
        return;
    }

    if constexpr (!Geometry::kOriented) {
        Phase1 ph = phase1(
            [&](std::size_t p, std::size_t q) { return geom.metric(p, q, opt.metric) >= thr; });
        sahi_phase2<Geometry, T>(ph, rb, rs, rc, order, opt, p2, out);
    }
}

// Reorders the K output rows (and their CSR groups) by `perm` (new row r is old row perm[r]).
template <typename T>
void reorder_rows(MergeResult<T>& r, const std::vector<std::size_t>& perm, std::size_t stride) {
    const std::size_t k = perm.size();
    MergeResult<T> o;
    o.boxes.reserve(r.boxes.size());
    o.scores.reserve(k);
    o.class_ids.reserve(k);
    o.keep.reserve(k);
    o.indptr.reserve(k + 1);
    o.indices.reserve(r.indices.size());
    o.merged.reserve(r.merged.size());
    o.indptr.push_back(0);
    for (std::size_t row : perm) {
        o.boxes.insert(o.boxes.end(), r.boxes.begin() + static_cast<std::ptrdiff_t>(stride * row),
                       r.boxes.begin() + static_cast<std::ptrdiff_t>(stride * row + stride));
        o.scores.push_back(r.scores[row]);
        o.class_ids.push_back(r.class_ids[row]);
        o.keep.push_back(r.keep[row]);
        const auto lo = static_cast<std::ptrdiff_t>(r.indptr[row]);
        const auto hi = static_cast<std::ptrdiff_t>(r.indptr[row + 1]);
        o.indices.insert(o.indices.end(), r.indices.begin() + lo, r.indices.begin() + hi);
        o.merged.insert(o.merged.end(), r.merged.begin() + lo, r.merged.begin() + hi);
        o.indptr.push_back(static_cast<std::int64_t>(o.indices.size()));
        if (!r.boxes64.empty()) {
            o.boxes64.insert(o.boxes64.end(),
                             r.boxes64.begin() + static_cast<std::ptrdiff_t>(4 * row),
                             r.boxes64.begin() + static_cast<std::ptrdiff_t>(4 * row + 4));
            o.scores64.push_back(r.scores64[row]);
        }
    }
    r = std::move(o);
}

}  // namespace

template <class Geometry, typename T>
MergeResult<T> merge(const T* boxes, const T* scores, const std::int64_t* class_ids, std::size_t n,
                     const MergeOptions& options, const Phase2Input& phase2) {
    if constexpr (Geometry::kOriented) {
        if (options.semantics != Semantics::Supervision)
            throw std::invalid_argument(
                "oriented boxes support semantics='supervision' only (SAHI has no oriented-box "
                "geometry)");
        if (options.method == Method::Nmm)
            throw std::invalid_argument(
                "supervision has no transitive NMM, so neither do oriented boxes");
        if (phase2.boxes != nullptr || phase2.scores != nullptr)
            throw std::invalid_argument("phase 2 inputs are not defined for oriented boxes");
    }
    const bool implemented = options.method != Method::Nmm || options.semantics == Semantics::Sahi;
    if (!implemented)
        throw std::invalid_argument("this (method, semantics) combination is not implemented yet");
    if (!options.recheck_members &&
        !(options.method == Method::Nmm && options.semantics == Semantics::Sahi))
        throw std::invalid_argument("recheck_members = false is defined for sahi NMM only");
    if ((phase2.boxes == nullptr) != (phase2.scores == nullptr))
        throw std::invalid_argument("phase 2 inputs need both boxes and scores");
    if (phase2.boxes && options.semantics != Semantics::Sahi)
        throw std::invalid_argument("phase 2 inputs are defined for sahi semantics only");

    detail::require_not_nan(options.threshold, "threshold");
    if (options.semantics == Semantics::Supervision)
        detail::require_in_range(options.threshold, 0.0, 1.0, "threshold");
    detail::require_finite(scores, n, "scores");  // the rank sort needs a strict weak order
    detail::require_finite(boxes, n * Geometry::kStride, "boxes");

    MergeResult<T> out;
    out.indptr.push_back(0);
    if (n == 0) return out;

    std::vector<std::int64_t> idx(n);
    std::iota(idx.begin(), idx.end(), std::int64_t{0});
    const bool by_class = class_ids != nullptr && !options.class_agnostic;
    if (by_class) {
        std::stable_sort(idx.begin(), idx.end(), [&](std::int64_t a, std::int64_t b) {
            return class_ids[a] < class_ids[b];
        });
    }

    std::size_t start = 0;
    while (start < n) {
        std::size_t end = n;
        if (by_class) {
            end = start + 1;
            while (end < n && class_ids[idx[end]] == class_ids[idx[start]]) ++end;
        }
        std::vector<std::int64_t> order(idx.begin() + static_cast<std::ptrdiff_t>(start),
                                        idx.begin() + static_cast<std::ptrdiff_t>(end));
        process_bucket<Geometry, T>(boxes, scores, class_ids, order, options, phase2, out);
        start = end;
    }

    if (options.method == Method::Nms) {
        // Output order. sahi: all keepers by score descending, stable over (bucket, rank) order, as
        // torchvision batched_nms does. supervision: ascending input index (a boolean mask).
        const std::size_t k = out.keep.size();
        std::vector<std::size_t> perm(k);
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        if (options.semantics == Semantics::Sahi) {
            if (by_class)
                std::stable_sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
                    return out.scores[a] > out.scores[b];
                });
        } else {
            std::sort(perm.begin(), perm.end(),
                      [&](std::size_t a, std::size_t b) { return out.keep[a] < out.keep[b]; });
        }
        reorder_rows(out, perm, Geometry::kStride);
    }
    return out;
}

template MergeResult<float> merge<HbbGeometry<float>, float>(const float*, const float*,
                                                             const std::int64_t*, std::size_t,
                                                             const MergeOptions&,
                                                             const Phase2Input&);
template MergeResult<double> merge<HbbGeometry<double>, double>(const double*, const double*,
                                                                const std::int64_t*, std::size_t,
                                                                const MergeOptions&,
                                                                const Phase2Input&);

template MergeResult<float> merge<ObbGeometry<float>, float>(const float*, const float*,
                                                             const std::int64_t*, std::size_t,
                                                             const MergeOptions&,
                                                             const Phase2Input&);
template MergeResult<double> merge<ObbGeometry<double>, double>(const double*, const double*,
                                                                const std::int64_t*, std::size_t,
                                                                const MergeOptions&,
                                                                const Phase2Input&);

}  // namespace fastpipo
