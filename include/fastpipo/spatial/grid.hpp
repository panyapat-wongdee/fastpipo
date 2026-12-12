#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace fastpipo {

// Per-thread scratch of UniformGrid::for_each_candidate_shared: every query takes a new key, so
// stamps left by earlier queries or other grids never match.
struct GridStamps {
    std::vector<std::uint64_t> seen;
    std::uint64_t epoch = 0;
};

inline GridStamps& thread_grid_stamps() {
    thread_local GridStamps stamps;
    return stamps;
}

// Stamps a thread keeps between queries; a caller that queried a larger grid calls
// release_grid_stamps() when done, so a pool worker does not hold 8 bytes per box of the largest
// call for the rest of the process.
constexpr std::size_t kGridStampsKept = std::size_t{1} << 16;

inline void release_grid_stamps() {
    GridStamps& st = thread_grid_stamps();
    if (st.seen.capacity() > kGridStampsKept) std::vector<std::uint64_t>().swap(st.seen);
}

// Multi-level uniform grid over HBB boxes (N x 4, xyxy), indexed by position 0..m-1.
//
// Level l has cells of size s0 * 4^l on a shared origin. A box is stored at the finest level where
// it covers at most kMaxCellsPerBox cells. A query visits, at every non-empty level, the cells
// its own box covers. If two boxes share an interior point, the
// cell holding that point at the second box's level lies in both cell ranges at that level, so the
// pair is found. The result is a superset of all positive-overlap pairs (q > p); callers evaluate
// the real metric.
//
// Only boxes with positive width and height are indexed. Others can never have a positive
// intersection, so they are never returned as candidates. `boxes` must outlive the grid.
template <typename T>
class UniformGrid {
public:
    static constexpr int kMaxLevels = 40;
    static constexpr double kLevelFactor = 4.0;  // cell size ratio between consecutive levels
    static constexpr std::int64_t kMaxCellsPerBox = 36;

    UniformGrid(const T* boxes, std::size_t m)
        : boxes_(boxes), level_(m, kIneligible), range_(4 * m, 0), stamp_(m, -1) {
        std::vector<double> ws, hs;
        double minx = 0, miny = 0, maxx = 0, maxy = 0;
        bool any = false;
        for (std::size_t i = 0; i < m; ++i) {
            const T* b = boxes + 4 * i;
            if (!(b[2] > b[0] && b[3] > b[1])) continue;
            level_[i] = 0;
            ws.push_back(static_cast<double>(b[2]) - static_cast<double>(b[0]));
            hs.push_back(static_cast<double>(b[3]) - static_cast<double>(b[1]));
            if (!any) {
                minx = b[0];
                miny = b[1];
                maxx = b[2];
                maxy = b[3];
                any = true;
            } else {
                minx = std::min(minx, static_cast<double>(b[0]));
                miny = std::min(miny, static_cast<double>(b[1]));
                maxx = std::max(maxx, static_cast<double>(b[2]));
                maxy = std::max(maxy, static_cast<double>(b[3]));
            }
        }
        if (!any) return;

        const std::size_t k = ws.size() / 2;
        std::nth_element(ws.begin(), ws.begin() + static_cast<std::ptrdiff_t>(k), ws.end());
        std::nth_element(hs.begin(), hs.begin() + static_cast<std::ptrdiff_t>(k), hs.end());
        double s = std::max(ws[k], hs[k]);
        ox_ = minx;
        oy_ = miny;

        const double ex = maxx - ox_;
        const double ey = maxy - oy_;
        if (!(std::isfinite(ex) && std::isfinite(ey) && std::isfinite(s) && s > 0.0)) {
            // Extents or box sizes beyond the double range: one cell that holds every box, which
            // makes the queries a plain scan. The cell-size loop below would never end here
            // (inf / inf is NaN).
            Level lv;
            lv.size = std::numeric_limits<double>::infinity();
            lv.inv = 0.0;
            levels_.push_back(std::move(lv));
        } else {
            // Level 0: grow the cell size until the grid has at most max(1, 4m) cells.
            const double limit = static_cast<double>(std::max<std::size_t>(1, 4 * m));
            for (;;) {
                const double cd = std::floor(ex / s) + 1.0;
                const double rd = std::floor(ey / s) + 1.0;
                if (cd * rd <= limit) break;
                s *= 2.0;
            }

            // Levels until one cell covers the whole extent.
            for (int l = 0; l < kMaxLevels; ++l) {
                Level lv;
                lv.size = s;
                lv.inv = 1.0 / s;
                lv.cols = static_cast<std::int64_t>(std::floor(ex * lv.inv)) + 1;
                lv.rows = static_cast<std::int64_t>(std::floor(ey * lv.inv)) + 1;
                const bool top = lv.cols == 1 && lv.rows == 1;
                levels_.push_back(std::move(lv));
                if (top) break;
                s *= kLevelFactor;
            }
        }
        const int top_level = static_cast<int>(levels_.size()) - 1;

        // Assign every eligible box to the finest level where it covers at most kMaxCellsPerBox
        // cells.
        for (std::size_t i = 0; i < m; ++i) {
            if (level_[i] == kIneligible) continue;
            int l = 0;
            for (; l < top_level; ++l) {
                std::int32_t* r = &range_[4 * i];
                range(i, levels_[static_cast<std::size_t>(l)], r);
                const std::int64_t ncells = static_cast<std::int64_t>(r[2] - r[0] + 1) *
                                            static_cast<std::int64_t>(r[3] - r[1] + 1);
                if (ncells <= kMaxCellsPerBox) break;
            }
            if (l == top_level) range(i, levels_.back(), &range_[4 * i]);
            level_[i] = static_cast<std::uint8_t>(l);
        }

        // Per level CSR: counting pass, prefix sum, fill in ascending position order.
        for (std::size_t l = 0; l < levels_.size(); ++l) {
            Level& lv = levels_[l];
            std::vector<std::int64_t> start(static_cast<std::size_t>(lv.cols * lv.rows) + 1, 0);
            std::size_t count = 0;
            lv.min_area = std::numeric_limits<double>::infinity();
            lv.max_area = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                if (level_[i] != l) continue;
                ++count;
                const T* b = boxes + 4 * i;
                const double area = (static_cast<double>(b[2]) - static_cast<double>(b[0])) *
                                    (static_cast<double>(b[3]) - static_cast<double>(b[1]));
                lv.min_area = std::min(lv.min_area, area);
                lv.max_area = std::max(lv.max_area, area);
                const std::int32_t* r = &range_[4 * i];
                for (std::int32_t cy = r[1]; cy <= r[3]; ++cy)
                    for (std::int32_t cx = r[0]; cx <= r[2]; ++cx)
                        ++start[static_cast<std::size_t>(cy * lv.cols + cx) + 1];
            }
            if (count == 0) continue;
            for (std::size_t c = 0; c + 1 < start.size(); ++c) start[c + 1] += start[c];
            lv.items.resize(static_cast<std::size_t>(start.back()));
            std::vector<std::int64_t> fill(start.begin(), start.end() - 1);
            for (std::size_t i = 0; i < m; ++i) {
                if (level_[i] != l) continue;
                const std::int32_t* r = &range_[4 * i];
                for (std::int32_t cy = r[1]; cy <= r[3]; ++cy)
                    for (std::int32_t cx = r[0]; cx <= r[2]; ++cx)
                        lv.items[static_cast<std::size_t>(
                            fill[static_cast<std::size_t>(cy * lv.cols + cx)]++)] =
                            static_cast<std::int64_t>(i);
            }
            lv.start = std::move(start);
        }
    }

    // Calls f(q) once for every candidate q > p. Candidates may or may not
    // overlap p; f must check.
    template <typename F>
    void for_each_candidate(std::size_t p, F&& f) {
        for_each_candidate(p, 0.0, std::numeric_limits<double>::infinity(), f);
    }

    // Same, but skips levels that hold no box with area in [min_area, max_area]. A caller that can
    // bound the area of any matching box (IoU needs a similar area) saves the scan of whole levels.
    template <typename F>
    void for_each_candidate(std::size_t p, double min_area, double max_area, F&& f) {
        if (level_[p] == kIneligible) return;
        const std::int64_t pi = static_cast<std::int64_t>(p);
        for (const Level& lv : levels_) {
            if (lv.items.empty() || lv.max_area < min_area || lv.min_area > max_area) continue;
            std::int32_t tmp[4];
            const std::int32_t* r = tmp;
            if (&lv == &levels_[level_[p]])
                r = &range_[4 * p];
            else
                range(p, lv, tmp);
            for (std::int32_t cy = r[1]; cy <= r[3]; ++cy) {
                for (std::int32_t cx = r[0]; cx <= r[2]; ++cx) {
                    const std::size_t c = static_cast<std::size_t>(cy * lv.cols + cx);
                    visit(lv.items.begin() + lv.start[c], lv.items.begin() + lv.start[c + 1], pi,
                          f);
                }
            }
        }
    }

    // Thread-safe form of the query above (v0.21): the grid is only read, and duplicates are found
    // with the calling thread's own stamps (thread_grid_stamps), so several threads may query one
    // grid at once. Visits the same candidates in the same order.
    template <typename F>
    void for_each_candidate_shared(std::size_t p, F&& f) const {
        if (level_[p] == kIneligible) return;
        GridStamps& st = thread_grid_stamps();
        if (st.seen.size() < level_.size()) st.seen.resize(level_.size(), 0);
        const std::uint64_t key = ++st.epoch;
        std::uint64_t* seen = st.seen.data();
        const std::int64_t pi = static_cast<std::int64_t>(p);
        for (const Level& lv : levels_) {
            if (lv.items.empty()) continue;
            std::int32_t tmp[4];
            const std::int32_t* r = tmp;
            if (&lv == &levels_[level_[p]])
                r = &range_[4 * p];
            else
                range(p, lv, tmp);
            for (std::int32_t cy = r[1]; cy <= r[3]; ++cy) {
                for (std::int32_t cx = r[0]; cx <= r[2]; ++cx) {
                    const std::size_t c = static_cast<std::size_t>(cy * lv.cols + cx);
                    const auto last = lv.items.begin() + lv.start[c + 1];
                    for (auto it = std::upper_bound(lv.items.begin() + lv.start[c], last, pi);
                         it != last; ++it) {
                        const std::size_t q = static_cast<std::size_t>(*it);
                        if (seen[q] == key) continue;
                        seen[q] = key;
                        f(q);
                    }
                }
            }
        }
    }

private:
    static constexpr std::uint8_t kIneligible = 255;
    using Iter = std::vector<std::int64_t>::const_iterator;

    struct Level {
        double size = 1.0;
        double inv = 1.0;  // 1 / size
        std::int64_t cols = 1, rows = 1;
        std::vector<std::int64_t> start;        // CSR cell offsets
        std::vector<std::int64_t> items;        // CSR cell contents, ascending within a cell
        double min_area = 0.0, max_area = 0.0;  // over the boxes stored at this level
    };

    template <typename F>
    void visit(Iter first, Iter last, std::int64_t p, F& f) {
        for (auto it = std::upper_bound(first, last, p); it != last; ++it) {
            const std::int64_t q = *it;
            if (stamp_[static_cast<std::size_t>(q)] == p) continue;
            stamp_[static_cast<std::size_t>(q)] = p;
            f(static_cast<std::size_t>(q));
        }
    }

    // Cell range (cx1, cy1, cx2, cy2) of box i at a level.
    void range(std::size_t i, const Level& lv, std::int32_t* r) const {
        const T* b = boxes_ + 4 * i;
        r[0] = cell(b[0], ox_, lv.inv, lv.cols);
        r[1] = cell(b[1], oy_, lv.inv, lv.rows);
        r[2] = cell(b[2], ox_, lv.inv, lv.cols);
        r[3] = cell(b[3], oy_, lv.inv, lv.rows);
    }

    static std::int32_t cell(T x, double origin, double inv, std::int64_t n) {
        const double v = std::floor((static_cast<double>(x) - origin) * inv);
        if (!(v > 0.0)) return 0;
        if (v >= static_cast<double>(n - 1)) return static_cast<std::int32_t>(n - 1);
        return static_cast<std::int32_t>(v);
    }

    const T* boxes_;
    std::vector<std::uint8_t> level_;  // per box: level, or kIneligible
    std::vector<std::int32_t> range_;  // per box: cell range at its own level (cx1, cy1, cx2, cy2)
    std::vector<std::int64_t> stamp_;
    std::vector<Level> levels_;
    double ox_ = 0.0, oy_ = 0.0;
};

}  // namespace fastpipo
