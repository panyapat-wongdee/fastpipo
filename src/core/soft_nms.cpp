#include "fastpipo/algorithms/soft_nms.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "buckets.hpp"
#include "checks.hpp"
#include "fastpipo/geometry/hbb.hpp"
#include "fastpipo/geometry/obb.hpp"
#include "fastpipo/spatial/grid.hpp"

namespace fastpipo {
namespace {

using detail::Buckets;
using detail::make_buckets;

constexpr std::size_t kGridMinBucket = 64;
constexpr std::size_t kHeapMinBucket = 32;

// Calls emit(p, q) for every local pair p < q whose boxes may overlap, q ascending for each p.
// `local` holds the bucket boxes (m * 4 values of type B).
template <typename B, typename F>
void for_each_local_pair(const std::vector<B>& local, std::size_t m, PairSearch search, F&& emit) {
    const bool grid =
        search == PairSearch::Grid || (search == PairSearch::Auto && m >= kGridMinBucket);
    if (!grid) {
        for (std::size_t p = 0; p < m; ++p)
            for (std::size_t q = p + 1; q < m; ++q) emit(p, q);
        return;
    }
    UniformGrid<B> g(local.data(), m);
    std::vector<std::size_t> cand;
    for (std::size_t p = 0; p < m; ++p) {
        cand.clear();
        g.for_each_candidate(p, [&](std::size_t q) { cand.push_back(q); });
        std::sort(cand.begin(), cand.end());
        for (std::size_t q : cand) emit(p, q);
    }
}

template <typename B, typename T>
std::vector<B> gather(const T* boxes, const std::int64_t* ids, std::size_t m) {
    std::vector<B> local(4 * m);
    for (std::size_t k = 0; k < m; ++k)
        for (std::size_t c = 0; c < 4; ++c)
            local[4 * k + c] = static_cast<B>(boxes[4 * static_cast<std::size_t>(ids[k]) + c]);
    return local;
}

// ensemble-boxes cpu_soft_nms_float IoU, float64: the y overlap times the x overlap, then
// inter / ((area_i + area_j) - inter).
double eb_soft_iou(const double* a, const double* c) {
    const double h = std::max(0.0, std::min(a[3], c[3]) - std::max(a[1], c[1]));
    const double w = std::max(0.0, std::min(a[2], c[2]) - std::max(a[0], c[0]));
    const double inter = h * w;
    if (!(inter > 0.0)) return 0.0;
    const double area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const double area_c = (c[2] - c[0]) * (c[3] - c[1]);
    return inter / ((area_a + area_c) - inter);
}

// nms_float_fast overlap with the numba typing of T: T areas and coordinate differences, widened
// to float64 by np.maximum(0.0, ...), float64 intersection, float64 denominator.
template <typename T>
double eb_nms_ovr(const T* a, const T* c) {
    const T xx1 = std::max(a[0], c[0]);
    const T yy1 = std::max(a[1], c[1]);
    const T xx2 = std::min(a[2], c[2]);
    const T yy2 = std::min(a[3], c[3]);
    const T dw = xx2 - xx1;
    const T dh = yy2 - yy1;
    const double w = std::max(0.0, static_cast<double>(dw));
    const double h = std::max(0.0, static_cast<double>(dh));
    const double inter = w * h;
    const T area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const T area_c = (c[2] - c[0]) * (c[3] - c[1]);
    const T total = area_a + area_c;
    return inter / (static_cast<double>(total) - inter);
}

// Symmetric adjacency in CSR form over input indices; `edge` is the pair index.
struct Adjacency {
    std::vector<std::size_t> start;
    std::vector<std::int64_t> other;
    std::vector<std::size_t> edge;
};

Adjacency make_adjacency(const PairList<double>& pairs, std::size_t n) {
    Adjacency a;
    a.start.assign(n + 1, 0);
    const std::size_t e = pairs.i.size();
    for (std::size_t k = 0; k < e; ++k) {
        ++a.start[static_cast<std::size_t>(pairs.i[k]) + 1];
        ++a.start[static_cast<std::size_t>(pairs.j[k]) + 1];
    }
    for (std::size_t x = 0; x < n; ++x) a.start[x + 1] += a.start[x];
    a.other.resize(2 * e);
    a.edge.resize(2 * e);
    std::vector<std::size_t> fill(a.start.begin(), a.start.end() - 1);
    for (std::size_t k = 0; k < e; ++k) {
        const std::size_t x = static_cast<std::size_t>(pairs.i[k]);
        const std::size_t y = static_cast<std::size_t>(pairs.j[k]);
        a.other[fill[x]] = pairs.j[k];
        a.edge[fill[x]++] = k;
        a.other[fill[y]] = pairs.i[k];
        a.edge[fill[y]++] = k;
    }
    return a;
}

// Reference loop for one bucket. `item_at[position]` holds input indices, `pos[item]` the position.
template <typename S>
void select_scan(std::vector<S>& sc, std::vector<std::int64_t>& item_at,
                 std::vector<std::int64_t>& pos, const Adjacency& adj, const double* weights,
                 std::vector<std::int64_t>& layout) {
    const std::size_t m = item_at.size();
    for (std::size_t i = 0; i < m; ++i) {
        const S tscore = sc[static_cast<std::size_t>(item_at[i])];
        S maxscore = tscore;
        std::size_t maxpos = i;
        if (i + 1 < m) {
            // np.argmax: the first NaN wins, otherwise the first maximum.
            std::size_t best = i + 1;
            S best_v = sc[static_cast<std::size_t>(item_at[best])];
            for (std::size_t p = i + 1; p < m && !std::isnan(best_v); ++p) {
                const S v = sc[static_cast<std::size_t>(item_at[p])];
                if (std::isnan(v) || v > best_v) {  // the first NaN wins, else the first maximum
                    best = p;
                    best_v = v;
                }
            }
            maxscore = best_v;
            maxpos = best;
        }
        if (tscore < maxscore) {
            std::swap(item_at[i], item_at[maxpos]);
            pos[static_cast<std::size_t>(item_at[i])] = static_cast<std::int64_t>(i);
            pos[static_cast<std::size_t>(item_at[maxpos])] = static_cast<std::int64_t>(maxpos);
        }
        const std::size_t x = static_cast<std::size_t>(item_at[i]);
        layout.push_back(item_at[i]);
        for (std::size_t k = adj.start[x]; k < adj.start[x + 1]; ++k) {
            const std::size_t z = static_cast<std::size_t>(adj.other[k]);
            if (pos[z] > static_cast<std::int64_t>(i))
                sc[z] = static_cast<S>(weights[adj.edge[k]] * static_cast<double>(sc[z]));
        }
    }
}

// The same loop with an indexed heap keyed on (score descending, position ascending). Returns false
// when a NaN score or weight shows up; the caller then redoes the bucket with the scan.
template <typename S>
bool select_heap(std::vector<S>& sc, std::vector<std::int64_t>& item_at,
                 std::vector<std::int64_t>& pos, const Adjacency& adj, const double* weights,
                 std::vector<std::int64_t>& layout, std::vector<std::int64_t>& where) {
    const std::size_t m = item_at.size();
    std::vector<std::int64_t> heap(item_at.begin(), item_at.end());
    for (std::size_t k = 0; k < m; ++k) {
        const S v = sc[static_cast<std::size_t>(item_at[k])];
        if (std::isnan(v)) return false;
    }
    auto better = [&](std::int64_t a, std::int64_t b) {
        const S sa = sc[static_cast<std::size_t>(a)];
        const S sb = sc[static_cast<std::size_t>(b)];
        return sa > sb ||
               (sa == sb && pos[static_cast<std::size_t>(a)] < pos[static_cast<std::size_t>(b)]);
    };
    auto place = [&](std::size_t slot, std::int64_t item) {
        heap[slot] = item;
        where[static_cast<std::size_t>(item)] = static_cast<std::int64_t>(slot);
    };
    auto sift_up = [&](std::size_t s) {
        const std::int64_t item = heap[s];
        while (s > 0) {
            const std::size_t parent = (s - 1) / 2;
            if (!better(item, heap[parent])) break;
            place(s, heap[parent]);
            s = parent;
        }
        place(s, item);
    };
    auto sift_down = [&](std::size_t s, std::size_t size) {
        const std::int64_t item = heap[s];
        for (;;) {
            std::size_t child = 2 * s + 1;
            if (child >= size) break;
            if (child + 1 < size && better(heap[child + 1], heap[child])) ++child;
            if (!better(heap[child], item)) break;
            place(s, heap[child]);
            s = child;
        }
        place(s, item);
    };
    for (std::size_t s = 0; s < m; ++s)
        where[static_cast<std::size_t>(heap[s])] = static_cast<std::int64_t>(s);
    for (std::size_t s = m / 2; s-- > 0;) sift_down(s, m);

    std::size_t size = m;
    for (std::size_t i = 0; i < m; ++i) {
        const std::int64_t x = heap[0];
        --size;
        if (size > 0) {
            place(0, heap[size]);
            sift_down(0, size);
        }
        where[static_cast<std::size_t>(x)] = -1;
        const std::int64_t px = pos[static_cast<std::size_t>(x)];
        if (px != static_cast<std::int64_t>(i)) {
            // The box at position i moves to x's old position; its tie-break key changes.
            const std::int64_t y = item_at[i];
            item_at[i] = x;
            item_at[static_cast<std::size_t>(px)] = y;
            pos[static_cast<std::size_t>(x)] = static_cast<std::int64_t>(i);
            pos[static_cast<std::size_t>(y)] = px;
            const std::size_t s = static_cast<std::size_t>(where[static_cast<std::size_t>(y)]);
            sift_up(s);
            sift_down(static_cast<std::size_t>(where[static_cast<std::size_t>(y)]), size);
        }
        layout.push_back(x);
        const std::size_t xs = static_cast<std::size_t>(x);
        for (std::size_t k = adj.start[xs]; k < adj.start[xs + 1]; ++k) {
            const std::size_t z = static_cast<std::size_t>(adj.other[k]);
            if (pos[z] <= static_cast<std::int64_t>(i)) continue;
            const S ns = static_cast<S>(weights[adj.edge[k]] * static_cast<double>(sc[z]));
            if (std::isnan(ns)) return false;
            sc[z] = ns;
            const std::size_t s = static_cast<std::size_t>(where[z]);
            sift_up(s);
            sift_down(static_cast<std::size_t>(where[z]), size);
        }
    }
    return true;
}

}  // namespace

template <typename T>
PairList<float> sv_overlap_pairs(const T* boxes, const std::int64_t* class_ids, std::size_t n,
                                 Metric metric, PairSearch search) {
    PairList<float> out;
    const Buckets bk = make_buckets(class_ids, n);
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b) {
        const std::size_t m = bk.start[b + 1] - bk.start[b];
        if (m < 2) continue;
        const std::int64_t* ids = bk.idx.data() + bk.start[b];
        const std::vector<T> local = gather<T, T>(boxes, ids, m);
        HbbGeometry<T> g(local.data(), m);
        for_each_local_pair(local, m, search, [&](std::size_t p, std::size_t q) {
            const float v = g.metric_sv(p, q, metric);
            if (v > 0.0f) {
                out.i.push_back(ids[p]);
                out.j.push_back(ids[q]);
                out.value.push_back(v);
            }
        });
    }
    return out;
}

template <typename T>
PairList<double> eb_overlap_pairs(const T* boxes, const std::int64_t* class_ids, std::size_t n,
                                  PairSearch search) {
    PairList<double> out;
    const Buckets bk = make_buckets(class_ids, n);
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b) {
        const std::size_t m = bk.start[b + 1] - bk.start[b];
        if (m < 2) continue;
        const std::int64_t* ids = bk.idx.data() + bk.start[b];
        const std::vector<double> local = gather<double, T>(boxes, ids, m);
        for_each_local_pair(local, m, search, [&](std::size_t p, std::size_t q) {
            const double v = eb_soft_iou(&local[4 * p], &local[4 * q]);
            if (v > 0.0) {
                out.i.push_back(ids[p]);
                out.j.push_back(ids[q]);
                out.value.push_back(v);
            }
        });
    }
    return out;
}

template <typename W>
std::vector<W> sv_decay_sum(const PairList<W>& pairs, const std::int64_t* rank, std::size_t n) {
    detail::require_permutation(rank, n, "rank");
    detail::require_indices(pairs.i.data(), pairs.i.size(), n, "pairs.i");
    detail::require_indices(pairs.j.data(), pairs.j.size(), n, "pairs.j");
    std::vector<W> s(n, W(0));
    const std::size_t e = pairs.i.size();
    // Counting sort of the pairs by the rank of their earlier box.
    std::vector<std::size_t> start(n + 1, 0);
    std::vector<std::int64_t> pred(e), target(e);
    for (std::size_t k = 0; k < e; ++k) {
        const bool i_first = rank[pairs.i[k]] < rank[pairs.j[k]];
        pred[k] = i_first ? pairs.i[k] : pairs.j[k];
        target[k] = i_first ? pairs.j[k] : pairs.i[k];
        ++start[static_cast<std::size_t>(rank[pred[k]]) + 1];
    }
    for (std::size_t r = 0; r < n; ++r) start[r + 1] += start[r];
    std::vector<std::size_t> order(e);
    std::vector<std::size_t> fill(start.begin(), start.end() - 1);
    for (std::size_t k = 0; k < e; ++k) order[fill[static_cast<std::size_t>(rank[pred[k]])]++] = k;
    for (std::size_t k : order) {
        const W v = pairs.value[k];
        const W sq = v * v;
        s[static_cast<std::size_t>(target[k])] += sq;
    }
    return s;
}

template <typename S>
std::vector<S> sv_reselect(const S* scores, const std::int64_t* rank, std::size_t n,
                           const std::int64_t* i, const std::int64_t* j, const double* factor,
                           std::size_t pairs) {
    detail::require_finite(scores, n, "scores");  // the heap needs a strict weak order
    detail::require_permutation(rank, n, "rank");
    detail::require_indices(i, pairs, n, "i");
    detail::require_indices(j, pairs, n, "j");
    std::vector<S> out(scores, scores + n);
    if (n < 2) return out;
    // CSR adjacency: the partners of x and the pair that joins them.
    std::vector<std::size_t> start(n + 1, 0);
    for (std::size_t k = 0; k < pairs; ++k) {
        ++start[static_cast<std::size_t>(i[k]) + 1];
        ++start[static_cast<std::size_t>(j[k]) + 1];
    }
    for (std::size_t x = 0; x < n; ++x) start[x + 1] += start[x];
    std::vector<std::int64_t> other(2 * pairs);
    std::vector<std::size_t> edge(2 * pairs);
    std::vector<std::size_t> fill(start.begin(), start.end() - 1);
    for (std::size_t k = 0; k < pairs; ++k) {
        const std::size_t a = static_cast<std::size_t>(i[k]), b = static_cast<std::size_t>(j[k]);
        other[fill[a]] = j[k];
        edge[fill[a]++] = k;
        other[fill[b]] = i[k];
        edge[fill[b]++] = k;
    }
    // Lazy max-heap of (score, rank, item, stamp): a decayed box is pushed again and its older
    // entry is skipped.
    struct Entry {
        S score;
        std::int64_t rank;
        std::size_t item;
        std::size_t stamp;
    };
    const auto lower = [](const Entry& a, const Entry& b) {
        return a.score < b.score || (a.score == b.score && a.rank > b.rank);
    };
    std::vector<Entry> heap;
    heap.reserve(n + pairs);
    std::vector<std::size_t> stamp(n, 0);
    std::vector<char> done(n, 0);
    for (std::size_t x = 0; x < n; ++x) heap.push_back({out[x], rank[x], x, 0});
    std::make_heap(heap.begin(), heap.end(), lower);
    for (std::size_t round = 0; round + 1 < n; ++round) {
        std::size_t x;
        for (;;) {
            std::pop_heap(heap.begin(), heap.end(), lower);
            const Entry e = heap.back();
            heap.pop_back();
            if (!done[e.item] && e.stamp == stamp[e.item]) {
                x = e.item;
                break;
            }
        }
        done[x] = 1;
        for (std::size_t p = start[x]; p < start[x + 1]; ++p) {
            const std::size_t y = static_cast<std::size_t>(other[p]);
            if (done[y]) continue;
            out[y] = static_cast<S>(static_cast<double>(out[y]) * factor[edge[p]]);
            ++stamp[y];
            heap.push_back({out[y], rank[y], y, stamp[y]});
            std::push_heap(heap.begin(), heap.end(), lower);
        }
    }
    return out;
}

template <typename T>
PairList<double> sv_obb_overlap_pairs(const T* corners, const std::int64_t* class_ids,
                                      std::size_t n, Metric metric, const std::int64_t* rank,
                                      PairSearch search) {
    PairList<double> out;
    const Buckets bk = make_buckets(class_ids, n);
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b) {
        const std::size_t m = bk.start[b + 1] - bk.start[b];
        if (m < 2) continue;
        const std::int64_t* ids = bk.idx.data() + bk.start[b];
        std::vector<T> local(8 * m);
        for (std::size_t k = 0; k < m; ++k)
            std::copy(corners + 8 * static_cast<std::size_t>(ids[k]),
                      corners + 8 * static_cast<std::size_t>(ids[k]) + 8, local.begin() + 8 * k);
        ObbGeometry<T> g(local.data(), m);
        const std::vector<T> env(g.grid_boxes(), g.grid_boxes() + 4 * m);
        for_each_local_pair(env, m, search, [&](std::size_t p, std::size_t q) {
            const bool p_first = rank[ids[p]] < rank[ids[q]];
            const double v = p_first ? g.metric_sv(p, q, metric) : g.metric_sv(q, p, metric);
            if (v > 0.0) {
                out.i.push_back(ids[p]);
                out.j.push_back(ids[q]);
                out.value.push_back(v);
            }
        });
    }
    return out;
}

template <typename S>
SelectResult<S> soft_select(const S* scores, const std::int64_t* class_ids, std::size_t n,
                            const PairList<double>& pairs, const double* weights, SelectMode mode) {
    // No finiteness check on purpose: the ensemble-boxes drop-in reproduces the reference for -inf
    // and NaN scores (tests/python/golden/test_ensemble_boxes_dropin.py), and the heap falls back
    // to the scan for them.
    SelectResult<S> out;
    out.scores.assign(scores, scores + n);
    out.layout.reserve(n);
    const Adjacency adj = make_adjacency(pairs, n);
    const Buckets bk = make_buckets(class_ids, n);
    std::vector<std::int64_t> pos(n, 0);
    std::vector<std::int64_t> where(
        n, -1);  // heap slots, shared by all buckets (each sets its own items)
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b) {
        const std::size_t m = bk.start[b + 1] - bk.start[b];
        std::vector<std::int64_t> item_at(
            bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
            bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
        for (std::size_t k = 0; k < m; ++k)
            pos[static_cast<std::size_t>(item_at[k])] = static_cast<std::int64_t>(k);
        const bool heap =
            mode == SelectMode::Heap || (mode == SelectMode::Auto && m >= kHeapMinBucket);
        const std::size_t layout_mark = out.layout.size();
        bool done = false;
        if (heap) {
            done = select_heap<S>(out.scores, item_at, pos, adj, weights, out.layout, where);
            if (!done) {
                // Restart this bucket from the original scores with the reference loop.
                out.layout.resize(layout_mark);
                item_at.assign(bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
                               bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
                for (std::size_t k = 0; k < m; ++k) {
                    const std::size_t it = static_cast<std::size_t>(item_at[k]);
                    pos[it] = static_cast<std::int64_t>(k);
                    out.scores[it] = scores[it];
                }
            }
        }
        if (!done) select_scan<S>(out.scores, item_at, pos, adj, weights, out.layout);
    }
    return out;
}

template <typename T>
std::vector<std::int64_t> eb_nms(const T* boxes, const double* scores,
                                 const std::int64_t* class_ids, std::size_t n, double iou_thr,
                                 PairSearch search, const std::int64_t* visit) {
    detail::require_not_nan(iou_thr, "iou_thr");
    if (visit != nullptr)
        detail::require_permutation(visit, n, "visit");
    else
        detail::require_finite(scores, n, "scores");  // the sort below needs a strict weak order
    std::vector<std::int64_t> keep;
    const Buckets bk = make_buckets(class_ids, n);
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b) {
        const std::size_t m = bk.start[b + 1] - bk.start[b];
        if (m == 0) continue;
        std::vector<std::int64_t> order(
            bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
            bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
        if (visit != nullptr) {
            order.assign(visit + bk.start[b], visit + bk.start[b + 1]);
        } else {
            std::stable_sort(order.begin(), order.end(), [&](std::int64_t x, std::int64_t y) {
                if (scores[x] != scores[y]) return scores[x] > scores[y];
                const T* a = boxes + 4 * static_cast<std::size_t>(x);
                const T* c = boxes + 4 * static_cast<std::size_t>(y);
                for (int k = 0; k < 4; ++k)
                    if (a[k] != c[k]) return a[k] < c[k];
                return false;
            });
        }
        // Boxes in rank order, so that local index == rank.
        const std::vector<T> local = gather<T, T>(boxes, order.data(), m);
        bool grid = iou_thr >= 0.0 && (search == PairSearch::Grid ||
                                       (search == PairSearch::Auto && m >= kGridMinBucket));
        if (grid)
            for (std::size_t k = 0; k < m && grid; ++k)
                grid = local[4 * k + 2] > local[4 * k] && local[4 * k + 3] > local[4 * k + 1];
        std::vector<std::uint8_t> suppressed(m, 0);
        if (!grid) {
            for (std::size_t p = 0; p < m; ++p) {
                if (suppressed[p]) continue;
                keep.push_back(order[p]);
                for (std::size_t q = p + 1; q < m; ++q)
                    if (!suppressed[q] && !(eb_nms_ovr<T>(&local[4 * p], &local[4 * q]) <= iou_thr))
                        suppressed[q] = 1;
            }
            continue;
        }
        // Pairs that do not overlap have ovr 0, which is <= iou_thr here, so only grid
        // neighbors can be suppressed.
        Adjacency adj;
        {
            PairList<double> pl;
            for_each_local_pair(local, m, PairSearch::Grid, [&](std::size_t p, std::size_t q) {
                pl.i.push_back(static_cast<std::int64_t>(p));
                pl.j.push_back(static_cast<std::int64_t>(q));
            });
            adj = make_adjacency(pl, m);
        }
        for (std::size_t p = 0; p < m; ++p) {
            if (suppressed[p]) continue;
            keep.push_back(order[p]);
            for (std::size_t k = adj.start[p]; k < adj.start[p + 1]; ++k) {
                const std::size_t q = static_cast<std::size_t>(adj.other[k]);
                if (q > p && !suppressed[q] &&
                    !(eb_nms_ovr<T>(&local[4 * p], &local[4 * q]) <= iou_thr))
                    suppressed[q] = 1;
            }
        }
    }
    return keep;
}

#define FASTPIPO_SOFT_NMS_INSTANTIATE(T)                                                       \
    template PairList<float> sv_overlap_pairs<T>(const T*, const std::int64_t*, std::size_t,   \
                                                 Metric, PairSearch);                          \
    template PairList<double> eb_overlap_pairs<T>(const T*, const std::int64_t*, std::size_t,  \
                                                  PairSearch);                                 \
    template std::vector<std::int64_t> eb_nms<T>(const T*, const double*, const std::int64_t*, \
                                                 std::size_t, double, PairSearch,              \
                                                 const std::int64_t*);
FASTPIPO_SOFT_NMS_INSTANTIATE(float)
FASTPIPO_SOFT_NMS_INSTANTIATE(double)
#undef FASTPIPO_SOFT_NMS_INSTANTIATE

template std::vector<float> sv_decay_sum<float>(const PairList<float>&, const std::int64_t*,
                                                std::size_t);
template std::vector<double> sv_decay_sum<double>(const PairList<double>&, const std::int64_t*,
                                                  std::size_t);
template std::vector<float> sv_reselect<float>(const float*, const std::int64_t*, std::size_t,
                                               const std::int64_t*, const std::int64_t*,
                                               const double*, std::size_t);
template std::vector<double> sv_reselect<double>(const double*, const std::int64_t*, std::size_t,
                                                 const std::int64_t*, const std::int64_t*,
                                                 const double*, std::size_t);
template PairList<double> sv_obb_overlap_pairs<float>(const float*, const std::int64_t*,
                                                      std::size_t, Metric, const std::int64_t*,
                                                      PairSearch);
template PairList<double> sv_obb_overlap_pairs<double>(const double*, const std::int64_t*,
                                                       std::size_t, Metric, const std::int64_t*,
                                                       PairSearch);

template SelectResult<float> soft_select<float>(const float*, const std::int64_t*, std::size_t,
                                                const PairList<double>&, const double*, SelectMode);
template SelectResult<double> soft_select<double>(const double*, const std::int64_t*, std::size_t,
                                                  const PairList<double>&, const double*,
                                                  SelectMode);

}  // namespace fastpipo
