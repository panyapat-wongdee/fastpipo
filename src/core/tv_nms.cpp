#include "fastpipo/algorithms/tv_nms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

#include "fastpipo/spatial/grid.hpp"
#include "parallel_buckets.hpp"
#include "score_order.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define FASTPIPO_TV_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define FASTPIPO_TV_RESTRICT __restrict
#else
#define FASTPIPO_TV_RESTRICT
#endif

namespace fastpipo {
namespace {

// Auto splits the rows into strips from kStripMinRows rows and searches a strip of at least
// kGridMinRows rows with the grid; below, the vectorized scan of every pair is faster (measured on
// the benchmark machine).
constexpr std::size_t kStripMinRows = 64;
constexpr std::size_t kGridMinRows = 512;

// over[q] = double(IoU(i, q)) > threshold for q in [first, n), the arithmetic of torchvision's
// kernel. A free function with restrict pointers: the byte stores would otherwise be assumed to
// alias the coordinates and the loop would stay scalar.
template <typename T>
void tv_overlaps(const T* FASTPIPO_TV_RESTRICT x1, const T* FASTPIPO_TV_RESTRICT y1,
                 const T* FASTPIPO_TV_RESTRICT x2, const T* FASTPIPO_TV_RESTRICT y2,
                 const T* FASTPIPO_TV_RESTRICT area, unsigned char* FASTPIPO_TV_RESTRICT over,
                 std::size_t first, std::size_t n, T ix1, T iy1, T ix2, T iy2, T iarea, T limit) {
    for (std::size_t q = first; q < n; ++q) {
        const T xx1 = std::max(ix1, x1[q]);
        const T yy1 = std::max(iy1, y1[q]);
        const T xx2 = std::min(ix2, x2[q]);
        const T yy2 = std::min(iy2, y2[q]);
        const T w = std::max(T(0), xx2 - xx1);
        const T h = std::max(T(0), yy2 - yy1);
        const T inter = w * h;
        over[q] = static_cast<unsigned char>((inter / (iarea + area[q] - inter)) > limit);
    }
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
                unsigned char hit = 0;
                tv_overlaps<T>(&x1[q], &y1[q], &x2[q], &y2[q], &area[q], &hit, 0, 1, x1[p], y1[p],
                               x2[p], y2[p], area[p], limit);
                if (hit) suppress(q, p);
            });
        }
    }
};

// Groups the rows of `order` into strips: maximal sets of boxes whose x ranges touch each other in
// a chain (the class offset of the decoders puts every class in its own strips). The rows of a
// strip become consecutive and keep their order; `start` receives the strip boundaries.
template <typename T>
std::vector<std::int64_t> split_into_strips(const T* boxes, const std::vector<std::int64_t>& order,
                                            std::vector<std::size_t>& start) {
    const std::size_t n = order.size();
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
    start.assign(count + 1, 0);
    for (std::size_t p = 0; p < n; ++p) ++start[strip[p] + 1];
    for (std::size_t c = 0; c < count; ++c) start[c + 1] += start[c];
    std::vector<std::size_t> fill(start.begin(), start.end() - 1);
    std::vector<std::int64_t> rows(n);
    for (std::size_t p = 0; p < n; ++p) rows[fill[strip[p]]++] = order[p];
    return rows;
}

template <typename T>
bool all_have_extent(const T* boxes, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        const T* b = boxes + 4 * i;
        if (!(b[2] > b[0] && b[3] > b[1])) return false;
    }
    return true;
}

}  // namespace

template <typename T>
std::vector<std::int64_t> tv_nms(const T* boxes, const T* scores, std::size_t n, double threshold,
                                 std::vector<std::int64_t>* suppressed_by, PairSearch search) {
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

    // Two boxes of positive width and height that do not overlap have intersection 0, so their IoU
    // is 0 or NaN and never above a limit of at least 0: only neighbors need the comparison.
    const bool neighbors =
        limit >= T(0) &&
        (search == PairSearch::Grid || (search == PairSearch::Auto && n >= kStripMinRows)) &&
        all_have_extent(boxes, n);
    if (!neighbors) {
        Slots<T> slots(boxes, std::move(order));
        slots.scan(0, n, limit);
        for (std::size_t p = 0; p < n; ++p) {
            if (!slots.dead[p]) keep.push_back(slots.row[p]);
            if (suppressed_by)
                (*suppressed_by)[static_cast<std::size_t>(slots.row[p])] = slots.by[p];
        }
        return keep;
    }
    std::vector<std::size_t> start;
    Slots<T> slots(boxes, split_into_strips(boxes, order, start));
    const std::size_t grid_min = search == PairSearch::Grid ? 2 : kGridMinRows;
    for (std::size_t c = 0; c + 1 < start.size(); ++c) {
        if (start[c + 1] - start[c] >= grid_min)
            slots.search(start[c], start[c + 1], limit);
        else
            slots.scan(start[c], start[c + 1], limit);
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
