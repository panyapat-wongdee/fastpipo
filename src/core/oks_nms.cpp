#include "fastpipo/algorithms/oks_nms.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "checks.hpp"
#include "fastpipo/detail/parallel.hpp"

namespace fastpipo {
namespace {

// NumPy's float64 `add.reduce` over a contiguous array: below 8 elements left to right, up to 128
// eight accumulators combined as ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)) then the tail, above 128 two
// halves split at n/2 rounded down to a multiple of 8 (docs/semantics.md, "Where NumPy stays in
// charge").
double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double r = 0.0;
        for (std::size_t i = 0; i < n; ++i) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        std::size_t i = 8;
        const std::size_t end = n - (n % 8);
        for (; i < end; i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

constexpr double kSpacing1 = std::numeric_limits<double>::epsilon();  // np.spacing(1)
// v0.21: the OKS of the head against every queued instance is independent; a queue of at least
// 2 * kOksChunk instances computes them on the pool, then the queue is filtered in order.
constexpr std::size_t kOksChunk = 256;

}  // namespace

namespace {

// `terms` is scratch for `p.k` doubles (the caller owns it so the O(N^2) loops allocate once).
template <typename T>
double oks_scratch(const T* g, const T* x, double area_g, double area_x, const OksParams& p,
                   double* terms) {
    double sum_area;
    if (p.area_f32)
        sum_area = static_cast<double>(
            static_cast<float>(static_cast<float>(area_g) + static_cast<float>(area_x)));
    else
        sum_area = area_g + area_x;
    const double denom = sum_area / 2 + kSpacing1;
    const T vt = static_cast<T>(p.visibility_threshold);
    std::size_t count = 0;
    for (std::size_t j = 0; j < p.k; ++j) {
        const T* gj = g + j * p.d;
        const T* xj = x + j * p.d;
        if (p.use_visibility && !(gj[2] > vt && xj[2] > vt)) continue;
        const T dx = xj[0] - gj[0];
        const T dy = xj[1] - gj[1];
        const T sq = static_cast<T>(static_cast<T>(dx * dx) + static_cast<T>(dy * dy));
        const double e = static_cast<double>(sq) / p.vars[j] / denom / 2;
        terms[count++] = std::exp(-e);
    }
    if (count == 0) return 0.0;
    const double mean = pairwise_sum(terms, count) / static_cast<double>(count);
    return static_cast<double>(static_cast<float>(mean));
}

// Skips pairs of poses whose OKS cannot be above the threshold. Every counted term is
// exp(-sq / var / denom / 2) with sq at least the squared gap between the bounding boxes of the two
// poses, so the mean is at most exp(-gap^2 / max(var) / denom / 2). The margins below are far
// larger than the rounding of the similarity (float32 squares and area sums included).
class DistantPoses {
public:
    template <typename T>
    DistantPoses(const T* kpts, const double* areas, std::size_t n, float thr, const OksParams& p)
        : areas_(areas) {
        if (!(thr > 0.0f && thr <= 1.0f)) return;
        double widest = 0.0;
        for (std::size_t j = 0; j < p.k; ++j) {
            if (!(p.vars[j] >= 0.0 && p.vars[j] < kLargest)) return;
            widest = std::max(widest, p.vars[j]);
        }
        scale_ = 2.0 * widest * 1.001 * (1e-3 - std::log(static_cast<double>(thr)));
        box_.resize(4 * n);
        for (std::size_t i = 0; i < n; ++i) {
            double* b = &box_[4 * i];
            bool plain = areas[i] >= 0.0 && areas[i] < kLargest;
            for (std::size_t j = 0; j < p.k && plain; ++j) {
                const T* q = kpts + (i * p.k + j) * p.d;
                const double x = static_cast<double>(q[0]), y = static_cast<double>(q[1]);
                plain = std::abs(x) < kFarthest && std::abs(y) < kFarthest;
                b[0] = j == 0 ? x : std::min(b[0], x);
                b[1] = j == 0 ? y : std::min(b[1], y);
                b[2] = j == 0 ? x : std::max(b[2], x);
                b[3] = j == 0 ? y : std::max(b[3], y);
            }
            // A pose with NaN, infinite, negative or huge values is near everything.
            if (!plain || p.k == 0) {
                b[0] = b[1] = -std::numeric_limits<double>::infinity();
                b[2] = b[3] = std::numeric_limits<double>::infinity();
            }
        }
    }

    bool operator()(std::size_t i, std::size_t j) const {
        if (box_.empty()) return false;
        const double* a = &box_[4 * i];
        const double* b = &box_[4 * j];
        const double gx = std::max(0.0, std::max(a[0] - b[2], b[0] - a[2]));
        const double gy = std::max(0.0, std::max(a[1] - b[3], b[1] - a[3]));
        const double gap = gx * gx + gy * gy;
        // Below 1e-20 a float32 square may round to 0.
        return gap > 1e-20 && gap > scale_ * ((areas_[i] + areas_[j]) / 2 * 1.001 + 1e-9);
    }

private:
    static constexpr double kLargest = 1e30;   // the float32 sum of two areas stays finite
    static constexpr double kFarthest = 1e15;  // and so do float32 squares
    const double* areas_;
    double scale_ = 0.0;
    std::vector<double> box_;  // (x1, y1, x2, y2) per pose; empty: nothing is skipped
};

}  // namespace

template <typename T>
double oks(const T* g, const T* x, double area_g, double area_x, const OksParams& p) {
    std::vector<double> terms(p.k);
    return oks_scratch<T>(g, x, area_g, area_x, p, terms.data());
}

template <typename T>
std::vector<std::int64_t> oks_nms(const T* kpts, const std::int64_t* order, const double* areas,
                                  std::size_t n, double threshold, const OksParams& p,
                                  std::vector<std::int64_t>* suppressed_by, PairSearch search) {
    detail::require_permutation(order, n, "order");
    if (suppressed_by) suppressed_by->assign(n, -1);
    std::vector<std::int64_t> keep;
    std::vector<std::int64_t> queue(order, order + n), next;
    const float thr = static_cast<float>(threshold);
    const std::size_t stride = p.k * p.d;
    std::vector<float> value(n);
    const DistantPoses distant(kpts, areas, search == PairSearch::BruteForce ? 0 : n,
                               search == PairSearch::BruteForce ? 0.0f : thr, p);
    while (!queue.empty()) {
        const std::size_t i = static_cast<std::size_t>(queue[0]);
        keep.push_back(queue[0]);
        next.clear();
        detail::parallel_for(queue.size() - 1, kOksChunk, [&](std::size_t lo, std::size_t hi) {
            std::vector<double> terms(p.k);
            for (std::size_t q = lo + 1; q < hi + 1; ++q) {
                const std::size_t j = static_cast<std::size_t>(queue[q]);
                if (distant(i, j)) {
                    value[q] = 0.0f;  // not above the threshold, like the exact value
                    continue;
                }
                value[q] = static_cast<float>(oks_scratch<T>(kpts + i * stride, kpts + j * stride,
                                                             areas[i], areas[j], p, terms.data()));
            }
        });
        for (std::size_t q = 1; q < queue.size(); ++q) {
            const std::size_t j = static_cast<std::size_t>(queue[q]);
            const float v = value[q];
            if (v <= thr)
                next.push_back(queue[q]);
            else if (suppressed_by)
                (*suppressed_by)[j] = static_cast<std::int64_t>(i);
        }
        queue.swap(next);
    }
    return keep;
}

template <typename T>
std::vector<std::int64_t> soft_oks_nms(const T* kpts, const std::int64_t* order,
                                       const double* scores, bool score_f32, const double* areas,
                                       std::size_t n, double sigma, std::int64_t max_det,
                                       const OksParams& p, std::vector<double>* kept_scores,
                                       std::vector<std::int64_t>* rest,
                                       std::vector<double>* rest_scores) {
    detail::require_permutation(order, n, "order");
    std::vector<std::int64_t> keep;
    std::vector<std::int64_t> queue(order, order + n);
    std::vector<double> sc(n);
    for (std::size_t q = 0; q < n; ++q) sc[q] = scores[queue[q]];
    const float sig = static_cast<float>(sigma);
    const std::size_t stride = p.k * p.d;
    std::vector<std::size_t> idx;
    std::vector<std::int64_t> next_queue;
    std::vector<double> next_scores, rescored;
    while (!queue.empty() && (max_det < 0 || static_cast<std::int64_t>(keep.size()) < max_det)) {
        const std::size_t i = static_cast<std::size_t>(queue[0]);
        keep.push_back(queue[0]);
        if (kept_scores) kept_scores->push_back(sc[0]);
        const std::size_t m = queue.size() - 1;
        rescored.resize(m);
        detail::parallel_for(m, kOksChunk, [&](std::size_t lo, std::size_t hi) {
            std::vector<double> terms(p.k);
            for (std::size_t q = lo; q < hi; ++q) {
                const std::size_t j = static_cast<std::size_t>(queue[q + 1]);
                const float ov = static_cast<float>(oks_scratch<T>(
                    kpts + i * stride, kpts + j * stride, areas[i], areas[j], p, terms.data()));
                const float w = std::exp(-(ov * ov) / sig);
                rescored[q] = score_f32 ? static_cast<double>(static_cast<float>(sc[q + 1]) * w)
                                        : sc[q + 1] * static_cast<double>(w);
            }
        });
        idx.resize(m);
        std::iota(idx.begin(), idx.end(), std::size_t{0});
        // descending score, NaN first (NumPy sorts NaN last ascending), ties by descending
        // position: a strict weak order even with NaN, which a plain `!=` / `>` comparison is not
        std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
            const bool na = std::isnan(rescored[a]), nb = std::isnan(rescored[b]);
            if (na != nb) return na;
            if (!na && rescored[a] != rescored[b]) return rescored[a] > rescored[b];
            return a > b;
        });
        next_queue.resize(m);
        next_scores.resize(m);
        for (std::size_t q = 0; q < m; ++q) {
            next_queue[q] = queue[idx[q] + 1];
            next_scores[q] = rescored[idx[q]];
        }
        queue.swap(next_queue);
        sc.swap(next_scores);
    }
    if (rest) rest->assign(queue.begin(), queue.end());
    if (rest_scores) rest_scores->assign(sc.begin(), sc.end());
    return keep;
}

template double oks<float>(const float*, const float*, double, double, const OksParams&);
template double oks<double>(const double*, const double*, double, double, const OksParams&);
template std::vector<std::int64_t> oks_nms<float>(const float*, const std::int64_t*, const double*,
                                                  std::size_t, double, const OksParams&,
                                                  std::vector<std::int64_t>*, PairSearch);
template std::vector<std::int64_t> oks_nms<double>(const double*, const std::int64_t*,
                                                   const double*, std::size_t, double,
                                                   const OksParams&, std::vector<std::int64_t>*,
                                                   PairSearch);

template std::vector<std::int64_t> soft_oks_nms<float>(const float*, const std::int64_t*,
                                                       const double*, bool, const double*,
                                                       std::size_t, double, std::int64_t,
                                                       const OksParams&, std::vector<double>*,
                                                       std::vector<std::int64_t>*,
                                                       std::vector<double>*);
template std::vector<std::int64_t> soft_oks_nms<double>(const double*, const std::int64_t*,
                                                        const double*, bool, const double*,
                                                        std::size_t, double, std::int64_t,
                                                        const OksParams&, std::vector<double>*,
                                                        std::vector<std::int64_t>*,
                                                        std::vector<double>*);

}  // namespace fastpipo
