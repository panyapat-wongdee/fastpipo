#include "fastpipo/algorithms/tv_nms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

#include "buckets.hpp"
#include "fastpipo/spatial/grid.hpp"
#include "parallel_buckets.hpp"
#include "score_order.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define FASTPIPO_TV_RESTRICT __restrict__
#define FASTPIPO_TV_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define FASTPIPO_TV_RESTRICT __restrict
#define FASTPIPO_TV_NOINLINE __declspec(noinline)
#else
#define FASTPIPO_TV_RESTRICT
#define FASTPIPO_TV_NOINLINE
#endif

namespace fastpipo {
namespace {

// Auto splits the rows into strips from kStripMinRows rows and searches a strip of at least
// kGridMinRows rows with the grid; below, the vectorized scan of every pair is faster (measured on
// the benchmark machine).
constexpr std::size_t kStripMinRows = 64;
constexpr std::size_t kGridMinRows = 512;

// IoU of two boxes > limit, the arithmetic of torchvision's kernel.
template <typename T>
inline bool tv_overlap(T ax1, T ay1, T ax2, T ay2, T a_area, T bx1, T by1, T bx2, T by2, T b_area,
                       T limit) {
    const T w = std::max(T(0), std::min(ax2, bx2) - std::max(ax1, bx1));
    const T h = std::max(T(0), std::min(ay2, by2) - std::max(ay1, by1));
    const T inter = w * h;
    return (inter / (a_area + b_area - inter)) > limit;
}

// over[q] = tv_overlap(i, q) for q in [first, n). Restrict pointers: the byte stores would
// otherwise be assumed to alias the coordinates. Never inlined: GCC drops the restrict then, and
// the loop stays scalar (2x slower on 300 boxes).
template <typename T>
FASTPIPO_TV_NOINLINE void tv_overlaps(const T* FASTPIPO_TV_RESTRICT x1,
                                      const T* FASTPIPO_TV_RESTRICT y1,
                                      const T* FASTPIPO_TV_RESTRICT x2,
                                      const T* FASTPIPO_TV_RESTRICT y2,
                                      const T* FASTPIPO_TV_RESTRICT area,
                                      unsigned char* FASTPIPO_TV_RESTRICT over, std::size_t first,
                                      std::size_t n, T ix1, T iy1, T ix2, T iy2, T iarea, T limit) {
    for (std::size_t q = first; q < n; ++q)
        over[q] = static_cast<unsigned char>(
            tv_overlap<T>(ix1, iy1, ix2, iy2, iarea, x1[q], y1[q], x2[q], y2[q], area[q], limit));
}

// The rows in slots, one array per field: the pair loop then runs over contiguous memory. Slots
// are in rank order, or grouped by strip with ascending ranks in each strip.
template <typename T>
struct Slots {
    std::vector<T> x1, y1, x2, y2, area;
    std::vector<std::int64_t> row;    // input row of the slot
    std::vector<unsigned char> dead;  // suppressed
    std::vector<std::int64_t> by;     // input row of the first keeper that suppressed the slot
    std::vector<unsigned char> over;  // scratch of scan()

    Slots(const T* boxes, std::vector<std::int64_t> rows)
        : x1(rows.size()),
          y1(rows.size()),
          x2(rows.size()),
          y2(rows.size()),
          area(rows.size()),
          row(std::move(rows)),
          dead(row.size(), 0),
          by(row.size(), -1),
          over(row.size(), 0) {
        for (std::size_t s = 0; s < row.size(); ++s) {
            const T* b = boxes + 4 * static_cast<std::size_t>(row[s]);
            x1[s] = b[0];
            y1[s] = b[1];
            x2[s] = b[2];
            y2[s] = b[3];
            area[s] = (b[2] - b[0]) * (b[3] - b[1]);
        }
    }

    void suppress(std::size_t q, std::size_t p) {
        dead[q] = 1;
        by[q] = row[p];
    }

    // NMS of the slots [first, last), comparing every pair.
    void scan(std::size_t first, std::size_t last, T limit) {
        for (std::size_t p = first; p < last; ++p) {
            if (dead[p]) continue;
            tv_overlaps<T>(x1.data(), y1.data(), x2.data(), y2.data(), area.data(), over.data(),
                           p + 1, last, x1[p], y1[p], x2[p], y2[p], area[p], limit);
            for (std::size_t q = p + 1; q < last; ++q)
                if (over[q] && !dead[q]) suppress(q, p);
        }
    }

    // NMS of the slots [first, last), comparing the pairs the grid finds.
    void search(std::size_t first, std::size_t last, T limit) {
        const std::size_t m = last - first;
        std::vector<T> local(4 * m);
        for (std::size_t k = 0; k < m; ++k) {
            local[4 * k] = x1[first + k];
            local[4 * k + 1] = y1[first + k];
            local[4 * k + 2] = x2[first + k];
            local[4 * k + 3] = y2[first + k];
        }
        UniformGrid<T> grid(local.data(), m);
        for (std::size_t k = 0; k < m; ++k) {
            const std::size_t p = first + k;
            if (dead[p]) continue;
            grid.for_each_candidate(k, [&](std::size_t c) {
                const std::size_t q = first + c;
                if (dead[q]) return;
                if (tv_overlap<T>(x1[p], y1[p], x2[p], y2[p], area[p], x1[q], y1[q], x2[q], y2[q],
                                  area[q], limit))
                    suppress(q, p);
            });
        }
    }
};

// Groups rows[first, last), which are in rank order, into strips: maximal sets of boxes whose x
// ranges touch each other in a chain (the class offset of the decoders puts every class in its own
// strips). The rows of a strip become consecutive and keep their order; the end of every strip is
// appended to `ends`.
template <typename T>
void split_into_strips(const T* boxes, std::vector<std::int64_t>& rows, std::size_t first,
                       std::size_t last, std::vector<std::size_t>& ends) {
    const std::size_t n = last - first;
    const std::vector<std::int64_t> order(rows.begin() + static_cast<std::ptrdiff_t>(first),
                                          rows.begin() + static_cast<std::ptrdiff_t>(last));
    const auto left_edge = [&](std::size_t p) {
        return boxes[4 * static_cast<std::size_t>(order[p])];
    };
    const std::vector<std::uint32_t> by_left =
        detail::stable_score_order<T>(n, left_edge, /*ascending=*/true);
    std::vector<std::size_t> strip(n);
    std::size_t count = 0;
    T reach = left_edge(by_left[0]);
    for (const std::size_t p : by_left) {
        if (left_edge(p) > reach) ++count;
        reach = std::max(reach, boxes[4 * static_cast<std::size_t>(order[p]) + 2]);
        strip[p] = count;
    }
    ++count;
    std::vector<std::size_t> fill(count + 1, first);
    for (std::size_t p = 0; p < n; ++p) ++fill[strip[p] + 1];
    for (std::size_t c = 0; c < count; ++c) fill[c + 1] += fill[c] - first;
    ends.insert(ends.end(), fill.begin() + 1, fill.end());
    for (std::size_t p = 0; p < n; ++p) rows[fill[strip[p]]++] = order[p];
}

template <typename T>
bool all_have_extent(const T* boxes, const std::vector<std::int64_t>& rows, std::size_t first,
                     std::size_t last) {
    for (std::size_t s = first; s < last; ++s) {
        const T* b = boxes + 4 * static_cast<std::size_t>(rows[s]);
        if (!(b[2] > b[0] && b[3] > b[1])) return false;
    }
    return true;
}

}  // namespace

template <typename T>
std::vector<std::int64_t> tv_nms(const T* boxes, const T* scores, std::size_t n, double threshold,
                                 std::vector<std::int64_t>* suppressed_by, PairSearch search) {
    return tv_nms_by_class<T>(boxes, scores, nullptr, n, threshold, suppressed_by, search);
}

template <typename T>
std::vector<std::int64_t> tv_nms_by_class(const T* boxes, const T* scores,
                                          const std::int64_t* class_ids, std::size_t n,
                                          double threshold,
                                          std::vector<std::int64_t>* suppressed_by,
                                          PairSearch search) {
    std::vector<std::int64_t> keep;
    if (suppressed_by) suppressed_by->assign(n, -1);
    if (n == 0) return keep;
    std::vector<std::int64_t> order(n);
    std::iota(order.begin(), order.end(), std::int64_t{0});
    const auto rank = [scores](std::int64_t a, std::int64_t b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    };
    detail::order_by_score(order, scores, rank, n);
    // double(ovr) > threshold for a T-valued ovr is the same as ovr > the largest T not above the
    // threshold.
    T limit = static_cast<T>(threshold);
    if (static_cast<double>(limit) > threshold)
        limit = std::nextafter(limit, -std::numeric_limits<T>::infinity());

    // The rows class by class, each class in rank order.
    std::vector<std::int64_t> rows = order;
    std::vector<std::size_t> class_start{0, n};
    if (class_ids != nullptr) {
        std::vector<std::int64_t> class_of_rank(n);
        for (std::size_t p = 0; p < n; ++p)
            class_of_rank[p] = class_ids[static_cast<std::size_t>(order[p])];
        detail::Buckets classes = detail::make_buckets(class_of_rank.data(), n);
        for (std::size_t s = 0; s < n; ++s)
            rows[s] = order[static_cast<std::size_t>(classes.idx[s])];
        class_start = std::move(classes.start);
    }

    // Two boxes of positive width and height that do not overlap have intersection 0, so their IoU
    // is 0 or NaN and never above a limit of at least 0: only neighbors need the comparison.
    struct Set {  // the slots up to `end` that are compared with each other
        std::size_t end;
        bool neighbors;
    };
    std::vector<Set> sets;
    std::vector<std::size_t> ends;
    for (std::size_t c = 0; c + 1 < class_start.size(); ++c) {
        const std::size_t first = class_start[c], last = class_start[c + 1];
        const bool split = limit >= T(0) &&
                           (search == PairSearch::Grid ||
                            (search == PairSearch::Auto && last - first >= kStripMinRows)) &&
                           all_have_extent(boxes, rows, first, last);
        if (!split) {
            sets.push_back({last, false});
            continue;
        }
        ends.clear();
        split_into_strips(boxes, rows, first, last, ends);
        for (const std::size_t end : ends) sets.push_back({end, true});
    }
    Slots<T> slots(boxes, std::move(rows));
    const std::size_t grid_min = search == PairSearch::Grid ? 2 : kGridMinRows;
    std::size_t first = 0;
    for (const Set& set : sets) {
        if (set.neighbors && set.end - first >= grid_min)
            slots.search(first, set.end, limit);
        else
            slots.scan(first, set.end, limit);
        first = set.end;
    }
    std::vector<unsigned char> dead(n);  // by input row
    for (std::size_t s = 0; s < n; ++s) {
        const std::size_t row = static_cast<std::size_t>(slots.row[s]);
        dead[row] = slots.dead[s];
        if (suppressed_by) (*suppressed_by)[row] = slots.by[s];
    }
    for (const std::int64_t row : order)
        if (!dead[static_cast<std::size_t>(row)]) keep.push_back(row);
    return keep;
}

template std::vector<std::int64_t> tv_nms<float>(const float*, const float*, std::size_t, double,
                                                 std::vector<std::int64_t>*, PairSearch);
template std::vector<std::int64_t> tv_nms<double>(const double*, const double*, std::size_t, double,
                                                  std::vector<std::int64_t>*, PairSearch);

template std::vector<std::int64_t> tv_nms_by_class<float>(const float*, const float*,
                                                          const std::int64_t*, std::size_t, double,
                                                          std::vector<std::int64_t>*, PairSearch);
template std::vector<std::int64_t> tv_nms_by_class<double>(const double*, const double*,
                                                           const std::int64_t*, std::size_t, double,
                                                           std::vector<std::int64_t>*, PairSearch);

template <typename T>
std::vector<std::vector<std::int64_t>> tv_nms_many(const T* const* boxes, const T* const* scores,
                                                   const std::size_t* n, std::size_t count,
                                                   double threshold) {
    std::vector<std::vector<std::int64_t>> keep(count);
    const std::vector<std::size_t> sizes(n, n + count);
    detail::for_each_bucket(
        sizes, 4096, [](std::size_t) {},
        [&](std::size_t b) { keep[b] = tv_nms<T>(boxes[b], scores[b], n[b], threshold); });
    return keep;
}

template std::vector<std::vector<std::int64_t>> tv_nms_many<float>(const float* const*,
                                                                   const float* const*,
                                                                   const std::size_t*, std::size_t,
                                                                   double);
template std::vector<std::vector<std::int64_t>> tv_nms_many<double>(const double* const*,
                                                                    const double* const*,
                                                                    const std::size_t*, std::size_t,
                                                                    double);

}  // namespace fastpipo
