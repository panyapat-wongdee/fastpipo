#include "fastpipo/algorithms/soft_nms.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "buckets.hpp"
#include "checks.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/geometry/hbb.hpp"
#include "fastpipo/geometry/obb.hpp"
#include "fastpipo/spatial/grid.hpp"
#include "overlap_avx2.hpp"
#include "parallel_buckets.hpp"
#include "score_order.hpp"

namespace fastpipo {
namespace {

using detail::Buckets;
using detail::make_buckets;

constexpr std::size_t kGridMinBucket = 64;
constexpr std::size_t kHeapMinBucket = 32;
// v0.21 parallel sections, measured on the benchmark machine: buckets run several at once from
// kParallelTotal boxes per call, and the pair search of a bucket of at least kParallelTotal boxes
// splits into chunks of kPairChunk boxes. The selection loops (the heaps) stay serial within a
// bucket or component.
constexpr std::size_t kParallelTotal = 12000;
constexpr std::size_t kPairChunk = 1024;

// Calls emit(out, p, q) for every local pair p < q whose boxes may overlap, p ascending and q
// ascending for each p, where `out` is the Out of the chunk holding p. Returns the chunk outputs in
// chunk order, so concatenating them gives the serial order at every thread count. The grid also
// finds boxes that only share a cell with p; those are dropped before the sort.
// `local` holds the bucket boxes (m * 4 values of type B).
//
// local_pair_rows hands over the q of one p together: emit(out, p, first, count) with `count`
// ascending indices at `first`.
template <class Out, typename B, typename F>
std::vector<Out> local_pair_rows(const std::vector<B>& local, std::size_t m, PairSearch search,
                                 F&& emit) {
    std::vector<Out> parts;
    const bool grid =
        search == PairSearch::Grid || (search == PairSearch::Auto && m >= kGridMinBucket);
    if (!grid) {
        parts.resize(1);
        std::vector<std::size_t> all(m);
        std::iota(all.begin(), all.end(), std::size_t{0});
        for (std::size_t p = 0; p + 1 < m; ++p) emit(parts[0], p, all.data() + p + 1, m - p - 1);
        return parts;
    }
    const UniformGrid<B> g(local.data(), m);
    // Chunks only in a bucket of at least kParallelTotal boxes (smaller ones lost time at 5,000).
    const std::size_t chunk = m >= kParallelTotal ? kPairChunk : static_cast<std::size_t>(-1) / 4;
    detail::parallel_chunks(
        m, chunk, [&](std::size_t chunks) { parts.resize(chunks); },
        [&](std::size_t c, std::size_t lo, std::size_t hi) {
            Out out;
            std::vector<std::size_t> cand;
            for (std::size_t p = lo; p < hi; ++p) {
                cand.clear();
                const B* a = &local[4 * p];
                g.for_each_candidate_shared(p, [&](std::size_t q) {
                    const B* c = &local[4 * q];
                    if (a[0] <= c[2] && c[0] <= a[2] && a[1] <= c[3] && c[1] <= a[3])
                        cand.push_back(q);
                });
                std::sort(cand.begin(), cand.end());
                if (!cand.empty()) emit(out, p, cand.data(), cand.size());
            }
            parts[c] = std::move(out);
            release_grid_stamps();
        });
    return parts;
}

template <class Out, typename B, typename F>
std::vector<Out> local_pairs(const std::vector<B>& local, std::size_t m, PairSearch search,
                             F&& emit) {
    return local_pair_rows<Out>(
        local, m, search,
        [&](Out& out, std::size_t p, const std::size_t* first, std::size_t count) {
            for (std::size_t k = 0; k < count; ++k) emit(out, p, first[k]);
        });
}

#ifdef FASTPIPO_X86_DISPATCH
FASTPIPO_TARGET("avx2")
inline __m256d load_box(const double* box) {
    return _mm256_loadu_pd(box);
}
FASTPIPO_TARGET("avx2")
inline __m256d load_box(const float* box) {
    return _mm256_cvtps_pd(_mm_loadu_ps(box));
}

// HbbGeometry::metric_sv of box p with the boxes q[0, 4 * (count / 4)), four at a time, to `value`;
// returns how many it did. `area` holds the clamped areas of the boxes.
template <typename T>
FASTPIPO_TARGET("avx2")
FASTPIPO_NOINLINE std::size_t
    metric_sv_avx2(const T* boxes, const double* area, std::size_t p, const std::size_t* q,
                   std::size_t count, bool iou, float* value) {
    const T* a = boxes + 4 * p;
    const detail::Boxes4 one{_mm256_set1_pd(a[0]), _mm256_set1_pd(a[1]), _mm256_set1_pd(a[2]),
                             _mm256_set1_pd(a[3]), _mm256_set1_pd(area[p])};
    std::size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m256d r0 = load_box(boxes + 4 * q[k]), r1 = load_box(boxes + 4 * q[k + 1]);
        const __m256d r2 = load_box(boxes + 4 * q[k + 2]), r3 = load_box(boxes + 4 * q[k + 3]);
        const __m256d x01 = _mm256_unpacklo_pd(r0, r1), y01 = _mm256_unpackhi_pd(r0, r1);
        const __m256d x23 = _mm256_unpacklo_pd(r2, r3), y23 = _mm256_unpackhi_pd(r2, r3);
        const detail::Boxes4 four{
            _mm256_permute2f128_pd(x01, x23, 0x20), _mm256_permute2f128_pd(y01, y23, 0x20),
            _mm256_permute2f128_pd(x01, x23, 0x31), _mm256_permute2f128_pd(y01, y23, 0x31),
            _mm256_setr_pd(area[q[k]], area[q[k + 1]], area[q[k + 2]], area[q[k + 3]])};
        _mm_storeu_ps(value + k, _mm256_cvtpd_ps(detail::overlap4(one, four, iou)));
    }
    return k;
}
#endif

// HbbGeometry::metric_sv of box p with `count` boxes q, for the boxes of one bucket.
template <typename T>
class RowMetric {
public:
    RowMetric(const std::vector<T>& boxes, std::size_t m, Metric metric)
        : boxes_(boxes.data()), geometry_(boxes.data(), m), metric_(metric) {
#ifdef FASTPIPO_X86_DISPATCH
        if (!detail::cpu_features().avx2) return;
        area_.resize(m);
        for (std::size_t k = 0; k < m; ++k) {
            const T* b = boxes_ + 4 * k;
            area_[k] = std::max(0.0, static_cast<double>(b[2]) - b[0]) *
                       std::max(0.0, static_cast<double>(b[3]) - b[1]);
        }
#endif
    }

    void operator()(std::size_t p, const std::size_t* q, std::size_t count, float* value) const {
        std::size_t k = 0;
#ifdef FASTPIPO_X86_DISPATCH
        if (!area_.empty())
            k = metric_sv_avx2(boxes_, area_.data(), p, q, count, metric_ == Metric::IoU, value);
#endif
        for (; k < count; ++k) value[k] = geometry_.metric_sv(p, q[k], metric_);
    }

private:
    const T* boxes_;
    HbbGeometry<T> geometry_;
    Metric metric_;
    std::vector<double> area_;  // with AVX2 only
};

template <typename W>
void append_pairs(PairList<W>& out, const PairList<W>& part) {
    out.i.insert(out.i.end(), part.i.begin(), part.i.end());
    out.j.insert(out.j.end(), part.j.begin(), part.j.end());
    out.value.insert(out.value.end(), part.value.begin(), part.value.end());
}

template <typename W>
PairList<W> join_pairs(std::vector<PairList<W>> parts) {
    const auto filled = [](const PairList<W>& p) { return !p.i.empty(); };
    const auto first = std::find_if(parts.begin(), parts.end(), filled);
    if (first == parts.end()) return {};
    if (std::none_of(first + 1, parts.end(), filled)) return std::move(*first);
    PairList<W> out;
    std::size_t total = 0;
    for (const auto& p : parts) total += p.i.size();
    out.i.reserve(total);
    out.j.reserve(total);
    out.value.reserve(total);
    for (const auto& p : parts) append_pairs(out, p);
    return out;
}

// Sizes of the buckets of `bk`, for detail::for_each_bucket.
std::vector<std::size_t> bucket_sizes(const Buckets& bk) {
    std::vector<std::size_t> sizes;
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b)
        sizes.push_back(bk.start[b + 1] - bk.start[b]);
    return sizes;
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

// True when every pair joins two items of one bucket (what the pair searches produce).
bool pairs_within_buckets(const PairList<double>& pairs, std::size_t n, const Buckets& bk) {
    std::vector<std::size_t> bucket_of(n, 0);
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b)
        for (std::size_t k = bk.start[b]; k < bk.start[b + 1]; ++k)
            bucket_of[static_cast<std::size_t>(bk.idx[k])] = b;
    for (std::size_t k = 0; k < pairs.i.size(); ++k)
        if (bucket_of[static_cast<std::size_t>(pairs.i[k])] !=
            bucket_of[static_cast<std::size_t>(pairs.j[k])])
            return false;
    return true;
}

// make_adjacency built bucket by bucket on the pool (v0.21), the same arrays: an item belongs to
// one bucket, a pair joins two items of one bucket, and each bucket visits its pairs in ascending
// pair order, so every item's list fills in the order of the serial loop. Only for pairs within
// buckets (pairs_within_buckets).
Adjacency make_adjacency_by_bucket(const PairList<double>& pairs, std::size_t n, const Buckets& bk,
                                   std::size_t min_total) {
    const std::size_t e = pairs.i.size();
    const std::size_t buckets = bk.start.size() - 1;
    // The same limit as the buckets: boxes, not pairs (the build is memory-bound, and at 5,000
    // boxes with 200,000 pairs it was slower on the pool).
    if (buckets < 2 || n < min_total || detail::planned_threads(n, min_total / 2) <= 1)
        return make_adjacency(pairs, n);
    std::vector<std::size_t> bucket_of(n, 0);
    for (std::size_t b = 0; b < buckets; ++b)
        for (std::size_t k = bk.start[b]; k < bk.start[b + 1]; ++k)
            bucket_of[static_cast<std::size_t>(bk.idx[k])] = b;
    // Pair indices grouped by bucket, ascending within a bucket.
    std::vector<std::size_t> pstart(buckets + 1, 0);
    for (std::size_t k = 0; k < e; ++k)
        ++pstart[bucket_of[static_cast<std::size_t>(pairs.i[k])] + 1];
    for (std::size_t b = 0; b < buckets; ++b) pstart[b + 1] += pstart[b];
    std::vector<std::size_t> by_bucket(e);
    {
        std::vector<std::size_t> pfill(pstart.begin(), pstart.end() - 1);
        for (std::size_t k = 0; k < e; ++k)
            by_bucket[pfill[bucket_of[static_cast<std::size_t>(pairs.i[k])]]++] = k;
    }
    std::vector<std::size_t> psizes(buckets);
    for (std::size_t b = 0; b < buckets; ++b) psizes[b] = pstart[b + 1] - pstart[b];
    Adjacency a;
    a.start.assign(n + 1, 0);
    detail::for_each_bucket(
        psizes, min_total, [](std::size_t) {},
        [&](std::size_t b) {
            for (std::size_t t = pstart[b]; t < pstart[b + 1]; ++t) {
                const std::size_t k = by_bucket[t];
                ++a.start[static_cast<std::size_t>(pairs.i[k]) + 1];
                ++a.start[static_cast<std::size_t>(pairs.j[k]) + 1];
            }
        });
    for (std::size_t x = 0; x < n; ++x) a.start[x + 1] += a.start[x];
    a.other.resize(2 * e);
    a.edge.resize(2 * e);
    std::vector<std::size_t> fill(a.start.begin(), a.start.end() - 1);
    detail::for_each_bucket(
        psizes, min_total, [](std::size_t) {},
        [&](std::size_t b) {
            for (std::size_t t = pstart[b]; t < pstart[b + 1]; ++t) {
                const std::size_t k = by_bucket[t];
                const std::size_t x = static_cast<std::size_t>(pairs.i[k]);
                const std::size_t y = static_cast<std::size_t>(pairs.j[k]);
                a.other[fill[x]] = pairs.j[k];
                a.edge[fill[x]++] = k;
                a.other[fill[y]] = pairs.i[k];
                a.edge[fill[y]++] = k;
            }
        });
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
    const Buckets bk = make_buckets(class_ids, n);
    std::vector<PairList<float>> parts;
    detail::for_each_bucket(
        bucket_sizes(bk), kParallelTotal, [&](std::size_t count) { parts.resize(count); },
        [&](std::size_t b) {
            const std::size_t m = bk.start[b + 1] - bk.start[b];
            if (m < 2) return;
            const std::int64_t* ids = bk.idx.data() + bk.start[b];
            const std::vector<T> local = gather<T, T>(boxes, ids, m);
            const RowMetric<T> overlaps(local, m, metric);
            parts[b] = join_pairs(local_pair_rows<PairList<float>>(
                local, m, search,
                [&](PairList<float>& out, std::size_t p, const std::size_t* q, std::size_t count) {
                    // the values go in after the pairs found so far and are then compacted
                    const std::size_t before = out.value.size();
                    out.value.resize(before + count);
                    float* value = out.value.data() + before;
                    overlaps(p, q, count, value);
                    std::size_t kept = 0;
                    for (std::size_t k = 0; k < count; ++k) {
                        const float v = value[k];
                        if (!(v > 0.0f)) continue;
                        value[kept++] = v;
                        out.i.push_back(ids[p]);
                        out.j.push_back(ids[q[k]]);
                    }
                    out.value.resize(before + kept);
                }));
        });
    return join_pairs(std::move(parts));
}

template <typename T>
PairList<double> eb_overlap_pairs(const T* boxes, const std::int64_t* class_ids, std::size_t n,
                                  PairSearch search) {
    const Buckets bk = make_buckets(class_ids, n);
    std::vector<PairList<double>> parts;
    detail::for_each_bucket(
        bucket_sizes(bk), kParallelTotal, [&](std::size_t count) { parts.resize(count); },
        [&](std::size_t b) {
            const std::size_t m = bk.start[b + 1] - bk.start[b];
            if (m < 2) return;
            const std::int64_t* ids = bk.idx.data() + bk.start[b];
            const std::vector<double> local = gather<double, T>(boxes, ids, m);
            parts[b] = join_pairs(local_pairs<PairList<double>>(
                local, m, search, [&](PairList<double>& out, std::size_t p, std::size_t q) {
                    const double v = eb_soft_iou(&local[4 * p], &local[4 * q]);
                    if (v > 0.0) {
                        out.i.push_back(ids[p]);
                        out.j.push_back(ids[q]);
                        out.value.push_back(v);
                    }
                }));
        });
    return join_pairs(std::move(parts));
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
    struct Link {
        double factor;
        std::size_t other;
    };
    std::vector<Link> links(2 * pairs);
    std::vector<std::size_t> fill(start.begin(), start.end() - 1);
    // No decay can raise a score: scores of at least 0 and factors in [0, 1].
    bool falling = std::all_of(scores, scores + n, [](S v) { return v >= S(0); });
    for (std::size_t k = 0; k < pairs; ++k) {
        const std::size_t a = static_cast<std::size_t>(i[k]), b = static_cast<std::size_t>(j[k]);
        links[fill[a]++] = {factor[k], b};
        links[fill[b]++] = {factor[k], a};
        falling = falling && factor[k] >= 0.0 && factor[k] <= 1.0;
    }

    // The selection loop over the `size` boxes items[0], items[1], ... with a max-heap of (score,
    // rank, item).
    struct Entry {
        S score;
        std::int64_t rank;
        std::size_t item;
    };
    const auto lower = [](const Entry& a, const Entry& b) {
        return a.score < b.score || (a.score == b.score && a.rank > b.rank);
    };
    std::vector<char> done(n, 0);
    const auto sweep = [&](const std::size_t* items, std::size_t size) {
        std::vector<Entry> heap;
        heap.reserve(falling ? size : 2 * size);
        for (std::size_t k = 0; k < size; ++k)
            heap.push_back({out[items[k]], rank[items[k]], items[k]});
        std::make_heap(heap.begin(), heap.end(), lower);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), lower);
            const Entry e = heap.back();
            const std::size_t x = e.item;
            if (falling && e.score != out[x]) {
                // Scores only fall, so the entry of a box is an upper bound of its score: a decay
                // leaves the heap alone, and an outdated entry goes back when it reaches the top.
                heap.back().score = out[x];
                std::push_heap(heap.begin(), heap.end(), lower);
                continue;
            }
            heap.pop_back();
            if (done[x] || e.score != out[x]) continue;  // an entry from before a decay
            done[x] = 1;
            for (std::size_t p = start[x]; p < start[x + 1]; ++p) {
                const std::size_t y = links[p].other;
                if (done[y]) continue;
                out[y] = static_cast<S>(static_cast<double>(out[y]) * links[p].factor);
                if (!falling) {
                    heap.push_back({out[y], rank[y], y});
                    std::push_heap(heap.begin(), heap.end(), lower);
                }
            }
        }
    };

    // Connected components of the pair graph. A decay only travels along a pair, and the heap
    // order (score, then rank) restricted to one component is the order that component's own heap
    // gives, so every component runs alone with the same result as one heap over all boxes; the
    // components share the arrays below, each touching only its own items (v0.21).
    std::vector<std::size_t> comp(n);
    std::iota(comp.begin(), comp.end(), std::size_t{0});
    const auto find = [&](std::size_t x) {
        while (comp[x] != x) {
            comp[x] = comp[comp[x]];
            x = comp[x];
        }
        return x;
    };
    for (std::size_t k = 0; k < pairs; ++k) {
        const std::size_t a = find(static_cast<std::size_t>(i[k]));
        const std::size_t b = find(static_cast<std::size_t>(j[k]));
        if (a != b) comp[std::max(a, b)] = std::min(a, b);
    }
    // Items grouped by component (components by their smallest item, items ascending), only
    // components of at least two items: a single box keeps its score.
    std::vector<std::size_t> cstart(n + 1, 0);
    for (std::size_t x = 0; x < n; ++x) ++cstart[find(x) + 1];
    for (std::size_t x = 0; x < n; ++x) cstart[x + 1] += cstart[x];
    std::vector<std::size_t> citems(n);
    {
        std::vector<std::size_t> cfill(cstart.begin(), cstart.end() - 1);
        for (std::size_t x = 0; x < n; ++x) citems[cfill[comp[x]]++] = x;
    }
    std::vector<std::size_t> roots, sizes;
    for (std::size_t r = 0; r < n; ++r) {
        const std::size_t size = cstart[r + 1] - cstart[r];
        if (size >= 2) {
            roots.push_back(r);
            sizes.push_back(size);
        }
    }

    detail::for_each_bucket(
        sizes, kParallelTotal, [](std::size_t) {},
        [&](std::size_t c) { sweep(citems.data() + cstart[roots[c]], sizes[c]); });
    return out;
}

template <typename T>
PairList<double> sv_obb_overlap_pairs(const T* corners, const std::int64_t* class_ids,
                                      std::size_t n, Metric metric, const std::int64_t* rank,
                                      PairSearch search) {
    const Buckets bk = make_buckets(class_ids, n);
    std::vector<PairList<double>> parts;
    detail::for_each_bucket(
        bucket_sizes(bk), kParallelTotal, [&](std::size_t count) { parts.resize(count); },
        [&](std::size_t b) {
            const std::size_t m = bk.start[b + 1] - bk.start[b];
            if (m < 2) return;
            const std::int64_t* ids = bk.idx.data() + bk.start[b];
            std::vector<T> local(8 * m);
            for (std::size_t k = 0; k < m; ++k)
                std::copy(corners + 8 * static_cast<std::size_t>(ids[k]),
                          corners + 8 * static_cast<std::size_t>(ids[k]) + 8,
                          local.begin() + static_cast<std::ptrdiff_t>(8 * k));
            const ObbGeometry<T> g(local.data(), m);
            const std::vector<T> env(g.grid_boxes(), g.grid_boxes() + 4 * m);
            parts[b] = join_pairs(local_pairs<PairList<double>>(
                env, m, search, [&](PairList<double>& out, std::size_t p, std::size_t q) {
                    const bool p_first = rank[ids[p]] < rank[ids[q]];
                    const double v =
                        p_first ? g.metric_sv(p, q, metric) : g.metric_sv(q, p, metric);
                    if (v > 0.0) {
                        out.i.push_back(ids[p]);
                        out.j.push_back(ids[q]);
                        out.value.push_back(v);
                    }
                }));
        });
    return join_pairs(std::move(parts));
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
    const Buckets bk = make_buckets(class_ids, n);
    // A pair across buckets has no defined result (the heap of one bucket would look up a box of
    // another one), and the pair searches never produce one.
    if (!pairs_within_buckets(pairs, n, bk))
        throw std::invalid_argument("soft_select: every pair must join two boxes of one class");
    const Adjacency adj = make_adjacency_by_bucket(pairs, n, bk, kParallelTotal);
    // pos and where are indexed by item, and a bucket touches only its own items (pairs join boxes
    // of one class), so buckets can run at once; each has its own layout, appended in bucket
    // order.
    std::vector<std::int64_t> pos(n, 0);
    std::vector<std::int64_t> where(n, -1);
    std::vector<std::vector<std::int64_t>> layouts;
    detail::for_each_bucket(
        bucket_sizes(bk), kParallelTotal, [&](std::size_t count) { layouts.resize(count); },
        [&](std::size_t b) {
            const std::size_t m = bk.start[b + 1] - bk.start[b];
            std::vector<std::int64_t>& layout = layouts[b];
            layout.reserve(m);
            std::vector<std::int64_t> item_at(
                bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
                bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
            for (std::size_t k = 0; k < m; ++k)
                pos[static_cast<std::size_t>(item_at[k])] = static_cast<std::int64_t>(k);
            const bool heap =
                mode == SelectMode::Heap || (mode == SelectMode::Auto && m >= kHeapMinBucket);
            bool done = false;
            if (heap) {
                done = select_heap<S>(out.scores, item_at, pos, adj, weights, layout, where);
                if (!done) {
                    // Restart this bucket from the original scores with the reference loop.
                    layout.clear();
                    item_at.assign(bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
                                   bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
                    for (std::size_t k = 0; k < m; ++k) {
                        const std::size_t it = static_cast<std::size_t>(item_at[k]);
                        pos[it] = static_cast<std::int64_t>(k);
                        out.scores[it] = scores[it];
                    }
                }
            }
            if (!done) select_scan<S>(out.scores, item_at, pos, adj, weights, layout);
        });
    for (const auto& layout : layouts)
        out.layout.insert(out.layout.end(), layout.begin(), layout.end());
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
    const Buckets bk = make_buckets(class_ids, n);
    std::vector<std::vector<std::int64_t>> keeps;
    detail::for_each_bucket(
        bucket_sizes(bk), kParallelTotal, [&](std::size_t count) { keeps.resize(count); },
        [&](std::size_t b) {
            std::vector<std::int64_t>& keep = keeps[b];
            const std::size_t m = bk.start[b + 1] - bk.start[b];
            if (m == 0) return;
            std::vector<std::int64_t> order(
                bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
                bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
            if (visit != nullptr) {
                order.assign(visit + bk.start[b], visit + bk.start[b + 1]);
            } else {
                const auto rank = [&](std::int64_t x, std::int64_t y) {
                    if (scores[x] != scores[y]) return scores[x] > scores[y];
                    const T* a = boxes + 4 * static_cast<std::size_t>(x);
                    const T* c = boxes + 4 * static_cast<std::size_t>(y);
                    for (int k = 0; k < 4; ++k)
                        if (a[k] != c[k]) return a[k] < c[k];
                    return x < y;
                };
                detail::order_by_score(order, scores, rank, m);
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
                        if (!suppressed[q] &&
                            !(eb_nms_ovr<T>(&local[4 * p], &local[4 * q]) <= iou_thr))
                            suppressed[q] = 1;
                }
                return;
            }
            // Pairs that do not overlap have ovr 0, which is <= iou_thr here, so only grid
            // neighbors can be suppressed. Only kept boxes are looked up: many copies of one box
            // cost one lookup, not every pair.
            UniformGrid<T> index(local.data(), m);
            for (std::size_t p = 0; p < m; ++p) {
                if (suppressed[p]) continue;
                keep.push_back(order[p]);
                index.for_each_candidate(p, [&](std::size_t q) {
                    if (!suppressed[q] && !(eb_nms_ovr<T>(&local[4 * p], &local[4 * q]) <= iou_thr))
                        suppressed[q] = 1;
                });
            }
        });
    std::vector<std::int64_t> keep;
    for (const auto& k : keeps) keep.insert(keep.end(), k.begin(), k.end());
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
