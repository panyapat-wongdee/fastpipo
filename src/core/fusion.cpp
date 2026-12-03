#include "fastpipo/algorithms/fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "buckets.hpp"
#include "fastpipo/spatial/envelope_index.hpp"

namespace fastpipo {
namespace {

constexpr std::size_t kIndexMinBucket = 64;

// supervision `_box_overlap_float64` for one pair (fused box first): float64, areas unclamped,
// 0 where the denominator is not positive.
double sv_overlap(const double* f, const double* b, Metric metric) {
    const double xa = std::max(f[0], b[0]);
    const double ya = std::max(f[1], b[1]);
    const double xb = std::min(f[2], b[2]);
    const double yb = std::min(f[3], b[3]);
    const double w = std::max(0.0, xb - xa);
    const double h = std::max(0.0, yb - ya);
    const double inter = w * h;
    const double area_f = (f[2] - f[0]) * (f[3] - f[1]);
    const double area_b = (b[2] - b[0]) * (b[3] - b[1]);
    const double norm = metric == Metric::IoU ? ((area_f + area_b) - inter) : std::min(area_f, area_b);
    return norm > 0.0 ? inter / norm : 0.0;
}

struct Cluster {
    double fused[4];
    double origin[4];
    double weighted_offsets[4] = {0, 0, 0, 0};
    double offsets[4] = {0, 0, 0, 0};
    double weight_sum = 0.0;
    std::int64_t size = 0;
    std::int32_t exponent = 0;
};

}  // namespace

SvFusion sv_wbf(const double* boxes, const double* scores, const std::int64_t* class_ids,
                std::size_t n, Metric metric, double thr, PairSearch search) {
    SvFusion out;
    out.indptr.push_back(0);
    const detail::Buckets bk = detail::make_buckets(class_ids, n);
    std::vector<std::int64_t> order;
    std::vector<std::int64_t> cluster_of;
    std::vector<Cluster> clusters;
    for (std::size_t b = 0; b + 1 < bk.start.size(); ++b) {
        const std::size_t m = bk.start[b + 1] - bk.start[b];
        if (m == 0) continue;
        // argsort(-scores, kind="stable"): descending score, input order on ties.
        order.assign(bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b]),
                     bk.idx.begin() + static_cast<std::ptrdiff_t>(bk.start[b + 1]));
        std::stable_sort(order.begin(), order.end(),
                         [&](std::int64_t x, std::int64_t y) { return scores[x] > scores[y]; });

        const bool use_index = thr >= 0.0 && (search == PairSearch::Grid ||
                                              (search == PairSearch::Auto && m >= kIndexMinBucket));
        std::vector<double> local;
        if (use_index) {
            local.resize(4 * m);
            for (std::size_t k = 0; k < m; ++k)
                for (std::size_t c = 0; c < 4; ++c)
                    local[4 * k + c] = boxes[4 * static_cast<std::size_t>(bk.idx[bk.start[b] + k]) + c];
        }
        EnvelopeIndex<double> index(use_index ? local.data() : nullptr, use_index ? m : 0);

        clusters.clear();
        cluster_of.assign(m, 0);
        for (std::size_t v = 0; v < m; ++v) {
            const std::size_t bi = static_cast<std::size_t>(order[v]);
            const double* box = boxes + 4 * bi;
            const double score = scores[bi];

            std::int64_t best = -1;
            double best_v = -std::numeric_limits<double>::infinity();
            if (use_index) {
                index.for_each_candidate(box, [&](std::size_t c) {
                    const double o = sv_overlap(clusters[c].fused, box, metric);
                    if (o > best_v || (o == best_v && static_cast<std::int64_t>(c) < best)) {
                        best_v = o;
                        best = static_cast<std::int64_t>(c);
                    }
                });
            } else {
                for (std::size_t c = 0; c < clusters.size(); ++c) {
                    const double o = sv_overlap(clusters[c].fused, box, metric);
                    if (o > best_v) {
                        best_v = o;
                        best = static_cast<std::int64_t>(c);
                    }
                }
            }
            std::size_t c;
            const bool join = best >= 0 && best_v > thr;
            if (join) {
                c = static_cast<std::size_t>(best);
            } else {
                c = clusters.size();
                clusters.emplace_back();
                Cluster& nc = clusters.back();
                for (int k = 0; k < 4; ++k) nc.fused[k] = nc.origin[k] = box[k];
                int e = 0;
                std::frexp(score, &e);
                nc.exponent = e;
                if (use_index) index.insert(c, box);
            }
            Cluster& cl = clusters[c];
            cluster_of[v] = static_cast<std::int64_t>(c);
            const double weight = std::ldexp(score, -cl.exponent);
            cl.weight_sum += weight;
            cl.size += 1;
            double offset[4];
            for (int k = 0; k < 4; ++k) {
                offset[k] = box[k] - cl.origin[k];
                cl.weighted_offsets[k] += weight * offset[k];
                cl.offsets[k] += offset[k];
            }
            if (cl.size == 1) continue;
            for (int k = 0; k < 4; ++k) {
                const double mean = cl.weight_sum > 0.0
                                        ? cl.weighted_offsets[k] / cl.weight_sum
                                        : cl.offsets[k] / static_cast<double>(cl.size);
                cl.fused[k] = cl.origin[k] + mean;
            }
            if (use_index) index.grow(c, cl.fused);
        }

        // Emit the bucket's clusters in creation order, members in visit order.
        for (const Cluster& cl : clusters) {
            out.boxes.insert(out.boxes.end(), cl.fused, cl.fused + 4);
            out.weight_sums.push_back(cl.weight_sum);
            out.sizes.push_back(cl.size);
            out.exponents.push_back(cl.exponent);
            out.class_ids.push_back(class_ids != nullptr ? class_ids[order[0]] : 0);
        }
        std::vector<std::int64_t> fill(clusters.size(), 0);
        const std::size_t base = out.indices.size();
        std::int64_t running = static_cast<std::int64_t>(base);
        for (std::size_t c = 0; c < clusters.size(); ++c) {
            fill[c] = running;
            running += clusters[c].size;
            out.indptr.push_back(running);
        }
        out.indices.resize(static_cast<std::size_t>(running));
        for (std::size_t v = 0; v < m; ++v)
            out.indices[static_cast<std::size_t>(fill[static_cast<std::size_t>(cluster_of[v])]++)] = order[v];
    }
    return out;
}

}  // namespace fastpipo
