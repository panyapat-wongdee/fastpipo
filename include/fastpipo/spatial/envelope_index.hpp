#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace fastpipo {

// Dynamic multi-level uniform grid over cluster envelopes, for weighted box fusion, where the fused
// box of a cluster moves as members join. The envelope of a cluster only grows (the union of
// every box it has been given), so it contains the current fused box, and a re-insertion happens
// only when the envelope's cell range or level changes.
//
// `for_each_candidate(q, f)` calls f(cluster) once for every cluster whose envelope intersects the
// query box with positive area. A fused box that shares positive area with the query lies inside
// its envelope, so the result is a superset of the clusters a metric > 0 can match.
//
// Cluster ids are 0..m-1 (m is the number of boxes of the bucket, the most clusters there can be).
// `boxes` (m * 4, xyxy) only sizes the grid: cell size from the median box, extent from all boxes.
// Coordinates outside the extent clamp to the border cells on insert and query alike, which keeps
// overlapping boxes in a shared cell.
template <typename T>
class EnvelopeIndex {
public:
    static constexpr int kMaxLevels = 40;
    static constexpr double kLevelFactor = 4.0;
    static constexpr std::int64_t kMaxCellsPerBox = 36;

    EnvelopeIndex(const T* boxes, std::size_t m)
        : level_(m, kNone), range_(4 * m, 0), env_(4 * m, T(0)), stamp_(m, 0) {
        std::vector<double> ws, hs, lo_x, lo_y, hi_x, hi_y;
        for (std::size_t i = 0; i < m; ++i) {
            const T* b = boxes + 4 * i;
            const double w = static_cast<double>(b[2]) - static_cast<double>(b[0]);
            const double h = static_cast<double>(b[3]) - static_cast<double>(b[1]);
            if (!(w > 0.0 && h > 0.0)) continue;
            ws.push_back(w);
            hs.push_back(h);
            lo_x.push_back(b[0]);
            lo_y.push_back(b[1]);
            hi_x.push_back(b[2]);
            hi_y.push_back(b[3]);
        }
        const bool any = !ws.empty();
        // The extent only places the cells. Boxes outside it clamp to the border cells on insert
        // and query alike, which keeps overlapping boxes in a shared cell, so a few outliers (one
        // box spanning the image) must not stretch the grid: with many boxes the extent is the 0.5%
        // to 99.5% range of the corners instead of the minimum and maximum.
        double minx = 0, miny = 0, maxx = 0, maxy = 0;
        if (any) {
            auto pick = [](std::vector<double>& v, double q) {
                const std::size_t k =
                    static_cast<std::size_t>(q * static_cast<double>(v.size() - 1));
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
                return v[k];
            };
            const bool robust = ws.size() >= 200;
            minx = pick(lo_x, robust ? 0.005 : 0.0);
            miny = pick(lo_y, robust ? 0.005 : 0.0);
            maxx = pick(hi_x, robust ? 0.995 : 1.0);
            maxy = pick(hi_y, robust ? 0.995 : 1.0);
            if (!(maxx > minx && maxy > miny)) {  // degenerate quantiles: use the full range
                minx = pick(lo_x, 0.0);
                miny = pick(lo_y, 0.0);
                maxx = pick(hi_x, 1.0);
                maxy = pick(hi_y, 1.0);
            }
        }
        double s = 0.0;
        if (any) {
            const std::size_t k = ws.size() / 2;
            std::nth_element(ws.begin(), ws.begin() + static_cast<std::ptrdiff_t>(k), ws.end());
            std::nth_element(hs.begin(), hs.begin() + static_cast<std::ptrdiff_t>(k), hs.end());
            s = std::max(ws[k], hs[k]);
        }
        ox_ = minx;
        oy_ = miny;
        const double ex = maxx - ox_;
        const double ey = maxy - oy_;
        if (!(any && std::isfinite(ex) && std::isfinite(ey) && std::isfinite(s) && s > 0.0)) {
            levels_.emplace_back();  // one cell holds everything
            levels_.back().inv = 0.0;
            return;
        }
        const double limit = static_cast<double>(std::max<std::size_t>(1, 4 * m));
        for (;;) {
            if ((std::floor(ex / s) + 1.0) * (std::floor(ey / s) + 1.0) <= limit) break;
            s *= 2.0;
        }
        for (int l = 0; l < kMaxLevels; ++l) {
            Level lv;
            lv.inv = 1.0 / s;
            lv.cols = static_cast<std::int64_t>(std::floor(ex * lv.inv)) + 1;
            lv.rows = static_cast<std::int64_t>(std::floor(ey * lv.inv)) + 1;
            const bool top = lv.cols == 1 && lv.rows == 1;
            levels_.push_back(std::move(lv));
            if (top) break;
            s *= kLevelFactor;
        }
    }

    // Adds `cluster` with the envelope `box`.
    void insert(std::size_t cluster, const T* box) {
        for (int k = 0; k < 4; ++k) env_[4 * cluster + k] = box[k];
        place(cluster);
    }

    // Grows the envelope of `cluster` to contain `box`.
    void grow(std::size_t cluster, const T* box) {
        T* e = &env_[4 * cluster];
        const T before[4] = {e[0], e[1], e[2], e[3]};
        e[0] = std::min(e[0], box[0]);
        e[1] = std::min(e[1], box[1]);
        e[2] = std::max(e[2], box[2]);
        e[3] = std::max(e[3], box[3]);
        if (before[0] == e[0] && before[1] == e[1] && before[2] == e[2] && before[3] == e[3])
            return;
        const std::uint8_t old_level = level_[cluster];
        std::int32_t old_range[4];
        std::copy(&range_[4 * cluster], &range_[4 * cluster] + 4, old_range);
        std::uint8_t new_level;
        std::int32_t new_range[4];
        assign(cluster, new_level, new_range);
        if (new_level == old_level && std::equal(old_range, old_range + 4, new_range)) return;
        remove(cluster, old_level, old_range);
        level_[cluster] = new_level;
        std::copy(new_range, new_range + 4, &range_[4 * cluster]);
        add(cluster);
    }

    // Calls f(cluster) once per cluster whose envelope shares positive area with `q`.
    template <typename F>
    void for_each_candidate(const T* q, F&& f) {
        ++query_;
        for (Level& lv : levels_) {
            if (lv.count == 0) continue;
            std::int32_t r[4];
            range_of(q, lv, r);
            for (std::int32_t cy = r[1]; cy <= r[3]; ++cy) {
                for (std::int32_t cx = r[0]; cx <= r[2]; ++cx) {
                    for (std::int32_t c : lv.cells[static_cast<std::size_t>(cy * lv.cols + cx)]) {
                        const std::size_t cl = static_cast<std::size_t>(c);
                        if (stamp_[cl] == query_) continue;
                        stamp_[cl] = query_;
                        const T* e = &env_[4 * cl];
                        if (std::min(e[2], q[2]) > std::max(e[0], q[0]) &&
                            std::min(e[3], q[3]) > std::max(e[1], q[1]))
                            f(cl);
                    }
                }
            }
        }
    }

    std::size_t levels() const { return levels_.size(); }

private:
    static constexpr std::uint8_t kNone = 255;

    struct Level {
        double inv = 1.0;
        std::int64_t cols = 1, rows = 1;
        std::size_t count = 0;
        std::vector<std::vector<std::int32_t>> cells;  // allocated on first use
    };

    static std::int32_t cell(double x, double origin, double inv, std::int64_t n) {
        const double v = std::floor((x - origin) * inv);
        if (!(v > 0.0)) return 0;
        if (v >= static_cast<double>(n - 1)) return static_cast<std::int32_t>(n - 1);
        return static_cast<std::int32_t>(v);
    }

    void range_of(const T* b, const Level& lv, std::int32_t* r) const {
        r[0] = cell(static_cast<double>(b[0]), ox_, lv.inv, lv.cols);
        r[1] = cell(static_cast<double>(b[1]), oy_, lv.inv, lv.rows);
        r[2] = cell(static_cast<double>(b[2]), ox_, lv.inv, lv.cols);
        r[3] = cell(static_cast<double>(b[3]), oy_, lv.inv, lv.rows);
    }

    // Finest level where the envelope of `cluster` covers at most kMaxCellsPerBox cells.
    void assign(std::size_t cluster, std::uint8_t& level, std::int32_t* r) const {
        const int top = static_cast<int>(levels_.size()) - 1;
        int l = 0;
        for (; l < top; ++l) {
            range_of(&env_[4 * cluster], levels_[static_cast<std::size_t>(l)], r);
            const std::int64_t cells = static_cast<std::int64_t>(r[2] - r[0] + 1) *
                                       static_cast<std::int64_t>(r[3] - r[1] + 1);
            if (cells <= kMaxCellsPerBox) break;
        }
        if (l == top) range_of(&env_[4 * cluster], levels_.back(), r);
        level = static_cast<std::uint8_t>(l);
    }

    void place(std::size_t cluster) {
        assign(cluster, level_[cluster], &range_[4 * cluster]);
        add(cluster);
    }

    void add(std::size_t cluster) {
        Level& lv = levels_[level_[cluster]];
        if (lv.cells.empty()) lv.cells.resize(static_cast<std::size_t>(lv.cols * lv.rows));
        const std::int32_t* r = &range_[4 * cluster];
        for (std::int32_t cy = r[1]; cy <= r[3]; ++cy)
            for (std::int32_t cx = r[0]; cx <= r[2]; ++cx)
                lv.cells[static_cast<std::size_t>(cy * lv.cols + cx)].push_back(
                    static_cast<std::int32_t>(cluster));
        ++lv.count;
    }

    void remove(std::size_t cluster, std::uint8_t level, const std::int32_t* r) {
        Level& lv = levels_[level];
        for (std::int32_t cy = r[1]; cy <= r[3]; ++cy)
            for (std::int32_t cx = r[0]; cx <= r[2]; ++cx) {
                auto& v = lv.cells[static_cast<std::size_t>(cy * lv.cols + cx)];
                auto it = std::find(v.begin(), v.end(), static_cast<std::int32_t>(cluster));
                *it = v.back();
                v.pop_back();
            }
        --lv.count;
    }

    std::vector<std::uint8_t> level_;
    std::vector<std::int32_t> range_;
    std::vector<T> env_;
    std::vector<std::int64_t> stamp_;
    std::int64_t query_ = 0;
    std::vector<Level> levels_;
    double ox_ = 0.0, oy_ = 0.0;
};

}  // namespace fastpipo
