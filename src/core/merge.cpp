#include "fastpipo/merge.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "buckets.hpp"
#include "checks.hpp"
#include "fastpipo/algorithms/greedy_nmm.hpp"
#include "fastpipo/algorithms/nmm.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/spatial/grid.hpp"
#include "parallel_sort.hpp"
#include "score_order.hpp"

namespace fastpipo {
namespace {

// v0.21 parallel sections of the driver, measured on the benchmark machine (2 x Xeon Gold 5218):
// - Class buckets run several at once when the call has at least kParallelBuckets boxes. Below
//   that, the boxes a bucket reads end up in other cores' caches and the serial grid search pays
//   more to read them back than the threads save (the 4 x 4 VisDrone mosaic, 8,457 boxes in ten
//   classes, was 0.72x at 8 threads).
// - Inside one bucket only the rank sort and the phase 2 rows run in parallel, from
//   kParallelBucket boxes. Phase 1 (the keeper sweep and its candidate search) stays serial: match
//   lists built ahead of the sweep on other threads gained at most 15% at 8 threads and lost up to
//   30% at 2 (each list costs about 0.2 us, too little to hand to another core).
constexpr std::size_t kParallelBuckets = 12000;
constexpr std::size_t kParallelBucket = 16384;
constexpr std::size_t kChunk = 512;
constexpr std::size_t kRowChunk = 4096;

// Keepers per chunk of the phase 2 rows of a bucket of m boxes: rows are parallel only in a bucket
// of at least kParallelBucket boxes (a huge chunk keeps a smaller one inline).
inline std::size_t row_chunk(std::size_t m) {
    return m >= kParallelBucket ? kRowChunk : static_cast<std::size_t>(-1) / 4;
}

// Rows of one bucket in `out`: phase 2 sizes every output array first and then writes keeper k's
// row at k0 + k and its members at i0 + mptr[k], so keepers can be written in any order.
struct Slots {
    std::size_t k0 = 0, i0 = 0;
};

template <typename T>
Slots grow_rows(MergeResult<T>& out, const Phase1& ph, std::size_t stride, bool exact) {
    Slots s{out.keep.size(), out.indices.size()};
    const std::size_t k = ph.keepers.size(), total = s.k0 + k;
    out.boxes.resize(total * stride);
    out.scores.resize(total);
    out.class_ids.resize(total);
    out.keep.resize(total);
    out.indices.resize(s.i0 + ph.members.size());
    out.merged.resize(s.i0 + ph.members.size());
    if (exact) {
        out.boxes64.resize(total * 4);
        out.scores64.resize(total);
    }
    out.indptr.reserve(total + 1);
    for (std::size_t r = 0; r < k; ++r)
        out.indptr.push_back(static_cast<std::int64_t>(s.i0 + ph.mptr[r + 1]));
    return s;
}

// Whether sahi phase 2 re-checks each member against the grown box (see Semantics).
bool rechecks_members(const MergeOptions& opt) {
    return opt.semantics == Semantics::Sahi0141 ||
           (opt.semantics == Semantics::Sahi015 && opt.method == Method::GreedyNmm);
}

// sahi phase 2 (greedy NMM and NMM): float64. With phase 2 inputs the values come from them, else
// from T.
template <class Geometry, typename T>
void sahi_phase2(const Phase1& ph, const std::vector<T>& rb, const std::vector<T>& rs,
                 const std::vector<std::int64_t>& rc, const std::vector<std::int64_t>& order,
                 const MergeOptions& opt, const Phase2Input& p2, MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;
    const bool exact = p2.boxes != nullptr;
    const bool recheck = rechecks_members(opt);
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
    const Slots slot = grow_rows(out, ph, 4, exact);
    detail::parallel_for(
        ph.keepers.size(), row_chunk(rb.size() / S), [&](std::size_t k_lo, std::size_t k_hi) {
            for (std::size_t k = k_lo; k < k_hi; ++k) {
                const std::size_t p = ph.keepers[k];
                std::array<double, 4> grown;
                box64(p, grown);
                T score = rs[p];
                double score_d = score64(p);
                std::int64_t cls = rc[p];
                std::size_t w = slot.i0 + ph.mptr[k];
                for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
                    const std::size_t q = ph.members[i];
                    std::array<double, 4> bq;
                    box64(q, bq);
                    const bool match = !recheck || Geometry::metric64(grown.data(), bq.data(),
                                                                      opt.metric) >= opt.threshold;
                    if (match) {
                        // SAHI: the class of the strictly higher score, else the member's (float64
                        // scores).
                        const double sq = score64(q);
                        cls = (score_d > sq) ? cls : rc[q];
                        Geometry::unite(grown.data(), bq.data());
                        score = std::max(score, rs[q]);
                        score_d = std::max(score_d, sq);
                    }
                    out.indices[w] = order[q];
                    out.merged[w++] = match ? 1 : 0;
                }
                const std::size_t r = slot.k0 + k;
                for (std::size_t c = 0; c < 4; ++c) out.boxes[4 * r + c] = static_cast<T>(grown[c]);
                out.scores[r] = score;
                if (exact) {
                    for (std::size_t c = 0; c < 4; ++c) out.boxes64[4 * r + c] = grown[c];
                    out.scores64[r] = score_d;
                }
                out.class_ids[r] = cls;
                out.keep[r] = order[p];
            }
        });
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
    const Slots slot = grow_rows(out, ph, 4, false);
    detail::parallel_for(
        ph.keepers.size(), row_chunk(rb.size() / S), [&](std::size_t k_lo, std::size_t k_hi) {
            for (std::size_t k = k_lo; k < k_hi; ++k) {
                const std::size_t p = ph.keepers[k];
                std::array<T, 4> box{rb[S * p], rb[S * p + 1], rb[S * p + 2], rb[S * p + 3]};
                T score = rs[p];
                if (ph.mptr[k] != ph.mptr[k + 1]) {
                    double total = area(p);
                    double dot = total * static_cast<double>(rs[p]);
                    std::size_t w = slot.i0 + ph.mptr[k];
                    for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
                        const std::size_t q = ph.members[i];
                        box[0] = std::min(box[0], rb[S * q]);
                        box[1] = std::min(box[1], rb[S * q + 1]);
                        box[2] = std::max(box[2], rb[S * q + 2]);
                        box[3] = std::max(box[3], rb[S * q + 3]);
                        const double a = area(q);
                        total += a;
                        dot += a * static_cast<double>(rs[q]);
                        out.indices[w] = order[q];
                        out.merged[w++] = 1;
                    }
                    if (total > 0.0) score = static_cast<T>(static_cast<float>(dot / total));
                }
                const std::size_t r = slot.k0 + k;
                for (std::size_t c = 0; c < 4; ++c) out.boxes[4 * r + c] = box[c];
                out.scores[r] = score;
                out.class_ids[r] = rc[p];
                out.keep[r] = order[p];
            }
        });
}

// OBB greedy NMM output: the keeper's own corners and score, members flagged merged. Merged
// corners, envelopes and scores are computed by the caller (python/fastpipo/_obb.py), which must
// call the same NumPy functions as supervision to stay bit-exact.
template <class Geometry, typename T>
void oriented_phase2(const Phase1& ph, const std::vector<T>& rb, const std::vector<T>& rs,
                     const std::vector<std::int64_t>& rc, const std::vector<std::int64_t>& order,
                     MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;
    const Slots slot = grow_rows(out, ph, S, false);
    detail::parallel_for(ph.keepers.size(), row_chunk(rb.size() / S),
                         [&](std::size_t k_lo, std::size_t k_hi) {
                             for (std::size_t k = k_lo; k < k_hi; ++k) {
                                 const std::size_t p = ph.keepers[k];
                                 for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
                                     out.indices[slot.i0 + i] = order[ph.members[i]];
                                     out.merged[slot.i0 + i] = 1;
                                 }
                                 const std::size_t r = slot.k0 + k;
                                 for (std::size_t c = 0; c < S; ++c)
                                     out.boxes[S * r + c] = rb[S * p + c];
                                 out.scores[r] = rs[p];
                                 out.class_ids[r] = rc[p];
                                 out.keep[r] = order[p];
                             }
                         });
}

// NMS output: the kept rows unchanged; members are the boxes the keeper suppressed.
template <class Geometry, typename T>
void nms_phase2(const Phase1& ph, const std::vector<T>& rb, const std::vector<T>& rs,
                const std::vector<std::int64_t>& rc, const std::vector<std::int64_t>& order,
                const Phase2Input& p2, MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;
    const bool exact = p2.boxes != nullptr;
    const Slots slot = grow_rows(out, ph, S, exact);
    detail::parallel_for(ph.keepers.size(), row_chunk(rb.size() / S),
                         [&](std::size_t k_lo, std::size_t k_hi) {
                             for (std::size_t k = k_lo; k < k_hi; ++k) {
                                 const std::size_t p = ph.keepers[k];
                                 for (std::size_t i = ph.mptr[k]; i < ph.mptr[k + 1]; ++i) {
                                     out.indices[slot.i0 + i] = order[ph.members[i]];
                                     out.merged[slot.i0 + i] = 0;
                                 }
                                 const std::size_t r = slot.k0 + k;
                                 for (std::size_t c = 0; c < S; ++c)
                                     out.boxes[S * r + c] = rb[S * p + c];
                                 out.scores[r] = rs[p];
                                 if (exact) {
                                     const std::size_t src = static_cast<std::size_t>(order[p]);
                                     for (std::size_t c = 0; c < 4; ++c)
                                         out.boxes64[4 * r + c] = p2.boxes[4 * src + c];
                                     out.scores64[r] = p2.scores[src];
                                 }
                                 out.class_ids[r] = rc[p];
                                 out.keep[r] = order[p];
                             }
                         });
}

// Processes one class bucket: `order` holds input indices of the bucket's boxes.
template <class Geometry, typename T>
void process_bucket(const T* boxes, const T* scores, const std::int64_t* class_ids,
                    std::vector<std::int64_t>& order, const MergeOptions& opt,
                    const Phase2Input& p2, MergeResult<T>& out) {
    constexpr std::size_t S = Geometry::kStride;

    // Rank: score desc, then the geometry's tie key (x1, y1, x2, y2 for HBB, the envelope for OBB)
    // asc, then input index asc.
    // The order is total (input index last), so both sorts return std::sort's order. One thread is
    // faster than the parallel comparison sort unless many scores are tied.
    const std::size_t m = order.size();
    const bool parallel = m >= kParallelBucket && detail::planned_threads(m, kChunk) > 1;
    const auto rank = [&](std::int64_t a, std::int64_t b) {
        const T sa = scores[a], sb = scores[b];
        if (sa != sb) return sa > sb;
        T ka[4], kb[4];
        Geometry::tie_key(boxes + S * static_cast<std::size_t>(a), ka);
        Geometry::tie_key(boxes + S * static_cast<std::size_t>(b), kb);
        for (std::size_t k = 0; k < 4; ++k)
            if (ka[k] != kb[k]) return ka[k] < kb[k];
        return a < b;
    };
    if (!detail::order_by_score(order, scores, rank, parallel ? m / 4 : m))
        detail::parallel_sort_total(order, rank, kChunk);

    std::vector<T> rb(m * S), rs(m);
    std::vector<std::int64_t> rc(m, 0);
    // Serial on purpose: the copy is cheap, and the grid build that follows reads rb from this
    // thread's cache (written by other threads, it was slower to build than the copy saves).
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
            // SAHI dominance: c claims a match q that sorts after it (lower score, or an equal
            // score and coordinates that are not smaller), and candidates are always after c.
            //
            // Before SAHI 0.16.0 an equal score was claimed by an exact duplicate only: boxes with
            // equal scores and different coordinates did not claim each other.
            //
            // Threshold <= 0 is SAHI's `nmm_match_all` shortcut, not its general loop: only the top
            // box of the bucket claims. That is every other box since 0.16.0; before, the other
            // boxes with the top score stayed keepers without members, even when they duplicated
            // each other, where the general loop would let the first of them claim the rest.
            const bool match_all = opt.threshold <= 0.0;
            const bool claims_ties = opt.semantics == Semantics::Sahi;
            auto claims = [&](std::size_t c, std::size_t q) {
                if (match_all && c != 0) return false;
                if (!(geom.metric(c, q, opt.metric) >= thr)) return false;
                if (claims_ties || rs[q] < rs[c]) return true;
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

// Appends the rows of one bucket's result (its indptr starts at 0) to `out`.
template <typename T>
void append_rows(MergeResult<T>& out, const MergeResult<T>& part) {
    const auto base = static_cast<std::int64_t>(out.indices.size());
    out.boxes.insert(out.boxes.end(), part.boxes.begin(), part.boxes.end());
    out.scores.insert(out.scores.end(), part.scores.begin(), part.scores.end());
    out.class_ids.insert(out.class_ids.end(), part.class_ids.begin(), part.class_ids.end());
    out.keep.insert(out.keep.end(), part.keep.begin(), part.keep.end());
    out.indices.insert(out.indices.end(), part.indices.begin(), part.indices.end());
    out.merged.insert(out.merged.end(), part.merged.begin(), part.merged.end());
    out.boxes64.insert(out.boxes64.end(), part.boxes64.begin(), part.boxes64.end());
    out.scores64.insert(out.scores64.end(), part.scores64.begin(), part.scores64.end());
    for (std::size_t r = 1; r < part.indptr.size(); ++r)
        out.indptr.push_back(base + part.indptr[r]);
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
    const bool implemented = options.method != Method::Nmm || is_sahi(options.semantics);
    if (!implemented)
        throw std::invalid_argument("this (method, semantics) combination is not implemented yet");
    if ((phase2.boxes == nullptr) != (phase2.scores == nullptr))
        throw std::invalid_argument("phase 2 inputs need both boxes and scores");
    if (phase2.boxes && !is_sahi(options.semantics))
        throw std::invalid_argument("phase 2 inputs are defined for sahi semantics only");

    detail::require_not_nan(options.threshold, "threshold");
    if (options.semantics == Semantics::Supervision)
        detail::require_in_range(options.threshold, 0.0, 1.0, "threshold");
    detail::require_finite(scores, n, "scores");  // the rank sort needs a strict weak order
    detail::require_finite(boxes, n * Geometry::kStride, "boxes");

    MergeResult<T> out;
    out.indptr.push_back(0);
    if (n == 0) return out;

    // Class buckets, in ascending class order.
    const bool by_class = class_ids != nullptr && !options.class_agnostic;
    const detail::Buckets grouped = detail::make_buckets(by_class ? class_ids : nullptr, n);
    const std::vector<std::int64_t>& idx = grouped.idx;
    const std::vector<std::size_t>& bounds = grouped.start;
    const std::size_t buckets = bounds.size() - 1;
    auto bucket_order = [&](std::size_t b) {
        return std::vector<std::int64_t>(idx.begin() + static_cast<std::ptrdiff_t>(bounds[b]),
                                         idx.begin() + static_cast<std::ptrdiff_t>(bounds[b + 1]));
    };
    const std::size_t threads =
        buckets > 1 && n >= kParallelBuckets ? detail::planned_threads(n, kChunk) : 1;
    if (threads <= 1) {
        for (std::size_t b = 0; b < buckets; ++b) {
            std::vector<std::int64_t> order = bucket_order(b);
            process_bucket<Geometry, T>(boxes, scores, class_ids, order, options, phase2, out);
        }
    } else {
        // v0.21: a bucket holding at least half of the boxes runs alone with its own parallel
        // sections (the others could not keep the threads busy next to it); the other buckets run
        // whole, several at once, largest first, each on one thread (nested sections run inline).
        // Each bucket fills its own result; they are appended in class order, so the output does
        // not depend on which thread ran which bucket.
        const std::size_t big = std::max(kParallelBucket, (n + 1) / 2);
        std::vector<MergeResult<T>> parts(buckets);
        std::vector<std::size_t> small;
        for (std::size_t b = 0; b < buckets; ++b) {
            parts[b].indptr.push_back(0);
            if (bounds[b + 1] - bounds[b] >= big) {
                std::vector<std::int64_t> order = bucket_order(b);
                process_bucket<Geometry, T>(boxes, scores, class_ids, order, options, phase2,
                                            parts[b]);
            } else {
                small.push_back(b);
            }
        }
        std::stable_sort(small.begin(), small.end(), [&](std::size_t a, std::size_t b) {
            return bounds[a + 1] - bounds[a] > bounds[b + 1] - bounds[b];
        });
        detail::parallel_for(small.size(), 1, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i) {
                std::vector<std::int64_t> order = bucket_order(small[i]);
                process_bucket<Geometry, T>(boxes, scores, class_ids, order, options, phase2,
                                            parts[small[i]]);
            }
        });
        for (const MergeResult<T>& part : parts) append_rows(out, part);
    }

    if (options.method == Method::Nms) {
        // Output order. sahi: all keepers by score descending, stable over (bucket, rank) order, as
        // torchvision batched_nms does. supervision: ascending input index (a boolean mask).
        const std::size_t k = out.keep.size();
        std::vector<std::size_t> perm;
        if (!is_sahi(options.semantics)) {
            constexpr std::size_t kNone = static_cast<std::size_t>(-1);
            std::vector<std::size_t> row_of(n, kNone);
            for (std::size_t r = 0; r < k; ++r) row_of[static_cast<std::size_t>(out.keep[r])] = r;
            perm.reserve(k);
            for (const std::size_t r : row_of)
                if (r != kNone) perm.push_back(r);
        } else if (by_class) {
            const auto order =
                detail::stable_score_order<T>(k, [&](std::size_t r) { return out.scores[r]; });
            perm.assign(order.begin(), order.end());
        } else {
            perm.resize(k);
            std::iota(perm.begin(), perm.end(), std::size_t{0});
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
