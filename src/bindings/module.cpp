#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fastpipo/algorithms/fusion.hpp"
#include "fastpipo/algorithms/fusion_nd.hpp"
#include "fastpipo/algorithms/near_pairs.hpp"
#include "fastpipo/algorithms/oks_nms.hpp"
#include "fastpipo/algorithms/oriented_fusion.hpp"
#include "fastpipo/algorithms/pairwise.hpp"
#include "fastpipo/algorithms/row_tools.hpp"
#include "fastpipo/algorithms/rtmlib_nms.hpp"
#include "fastpipo/algorithms/soft_nms.hpp"
#include "fastpipo/algorithms/tile_fragments.hpp"
#include "fastpipo/algorithms/tile_maps.hpp"
#include "fastpipo/algorithms/tv_nms.hpp"
#include "fastpipo/decode/heatmaps.hpp"
#include "fastpipo/decode/pose.hpp"
#include "fastpipo/decode/scores.hpp"
#include "fastpipo/detail/parallel.hpp"
#include "fastpipo/geometry/eb_polygon.hpp"
#include "fastpipo/geometry/obb.hpp"
#include "fastpipo/masks/bilinear.hpp"
#include "fastpipo/masks/crops.hpp"
#include "fastpipo/masks/decode.hpp"
#include "fastpipo/masks/overlap.hpp"
#include "fastpipo/merge.hpp"
#include "fastpipo/preprocess/pack.hpp"

namespace nb = nanobind;
using namespace fastpipo;

namespace {

// The core kernels use 32-bit sizes; a larger Python int must be an error, not a silent wrap.
std::int32_t checked_i32(std::int64_t v, const char* name) {
    if (v > std::numeric_limits<std::int32_t>::max() ||
        v < std::numeric_limits<std::int32_t>::min())
        throw std::invalid_argument(std::string(name) + " exceeds 2**31 - 1");
    return static_cast<std::int32_t>(v);
}

// An (n, h, w) uint8 result of zeros. calloc: a large block comes from fresh pages the OS zeroes on
// first touch, so a mostly empty mask result costs only the rows that are written.
struct ZeroedMasks {
    std::size_t shape[3];
    std::uint8_t* data = nullptr;
    nb::capsule owner;

    ZeroedMasks(std::size_t n, std::size_t h, std::size_t w) : shape{n, h, w} {
        const std::size_t plane = h * w;  // both fit in 32 bits
        if (plane != 0 && n > std::numeric_limits<std::size_t>::max() / plane)
            throw std::invalid_argument("n * h * w masks do not fit in memory");
        data = static_cast<std::uint8_t*>(std::calloc(std::max<std::size_t>(n * plane, 1), 1));
        if (data == nullptr) throw std::bad_alloc();
        try {
            owner = nb::capsule(data, [](void* p) noexcept { std::free(p); });
        } catch (...) {
            std::free(data);
            throw;
        }
    }

    nb::ndarray<nb::numpy, std::uint8_t> array() const {
        return nb::ndarray<nb::numpy, std::uint8_t>(data, 3, shape, owner);
    }
};

// Moves a vector to the heap and returns a NumPy array that owns it (no copy).
template <typename V>
nb::ndarray<nb::numpy, typename V::value_type> wrap(V&& vec,
                                                    std::initializer_list<std::size_t> shape) {
    using T = typename V::value_type;
    if (vec.empty()) vec.reserve(1);  // keep data() non-null for empty results
    // Every caller passes an rvalue vector, so the forwarding reference is only ever an rvalue.
    auto* owned = new V(std::move(vec));  // NOLINT(bugprone-move-forwarding-reference)
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<V*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape.size(), shape.begin(), owner);
}

template <typename T>
using Mat = nb::ndarray<const T, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Vec = nb::ndarray<const T, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using ClassVec = Vec<std::int64_t>;

// The public group layout (python/fastpipo/_result.py, `Groups`): each row lists its keeper first,
// flagged as merged, then the core's members. Done here so Python builds no index arrays per call.
template <typename T>
void keeper_first(MergeResult<T>& r) {
    const std::size_t k = r.keep.size();
    std::vector<std::int64_t> indices;
    std::vector<std::uint8_t> merged;
    indices.reserve(r.indices.size() + k);
    merged.reserve(r.indices.size() + k);
    for (std::size_t row = 0; row < k; ++row) {
        indices.push_back(r.keep[row]);
        merged.push_back(1);
        const auto lo = static_cast<std::ptrdiff_t>(r.indptr[row]);
        const auto hi = static_cast<std::ptrdiff_t>(r.indptr[row + 1]);
        indices.insert(indices.end(), r.indices.begin() + lo, r.indices.begin() + hi);
        merged.insert(merged.end(), r.merged.begin() + lo, r.merged.begin() + hi);
    }
    for (std::size_t row = 0; row <= k; ++row) r.indptr[row] += static_cast<std::int64_t>(row);
    r.indices = std::move(indices);
    r.merged = std::move(merged);
}

template <typename T>
nb::tuple run_py(int method, int semantics, Mat<T> boxes, Vec<T> scores,
                 std::optional<ClassVec> class_ids, int metric, double threshold,
                 bool class_agnostic, int pair_search, std::optional<Mat<double>> phase2_boxes,
                 std::optional<Vec<double>> phase2_scores, bool public_groups, bool check_finite) {
    const std::size_t n = boxes.shape(0);
    if (scores.shape(0) != n || (class_ids && class_ids->shape(0) != n))
        throw std::invalid_argument("boxes, scores and class_ids must have the same length");
    if (method < 0 || method > 2) throw std::invalid_argument("invalid method code");
    if (semantics < 0 || semantics > 3) throw std::invalid_argument("invalid semantics code");
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    if (pair_search < 0 || pair_search > 2) throw std::invalid_argument("invalid pair_search code");

    MergeOptions opt;
    opt.method = static_cast<Method>(method);
    opt.semantics = static_cast<Semantics>(semantics);
    opt.metric = metric == 0 ? Metric::IoU : Metric::IoS;
    opt.threshold = threshold;
    opt.class_agnostic = class_agnostic;
    opt.pair_search = static_cast<PairSearch>(pair_search);
    if (phase2_boxes.has_value() != phase2_scores.has_value())
        throw std::invalid_argument("phase2_boxes and phase2_scores must be given together");
    if (phase2_boxes && (phase2_boxes->shape(0) != n || phase2_scores->shape(0) != n))
        throw std::invalid_argument("phase 2 inputs must have the same length as boxes");
    Phase2Input p2;
    if (phase2_boxes) {
        p2.boxes = phase2_boxes->data();
        p2.scores = phase2_scores->data();
    }

    const T* b = boxes.data();
    const T* s = scores.data();
    const std::int64_t* c = class_ids ? class_ids->data() : nullptr;

    MergeResult<T> r;
    {
        nb::gil_scoped_release release;
        if (check_finite) {
            if (!all_finite(b, 4 * n)) throw std::invalid_argument("boxes contain NaN or inf");
            if (!all_finite(s, n)) throw std::invalid_argument("scores contain NaN or inf");
        }
        r = merge<HbbGeometry<T>, T>(b, s, c, n, opt, p2);
        if (public_groups) keeper_first(r);
    }

    const std::size_t k = r.keep.size();
    const std::size_t m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.boxes), {k, 4}), wrap(std::move(r.scores), {k}),
                          wrap(std::move(r.class_ids), {k}), wrap(std::move(r.keep), {k}),
                          wrap(std::move(r.indptr), {k + 1}), wrap(std::move(r.indices), {m}),
                          wrap(std::move(r.merged), {m}),
                          wrap(std::move(r.boxes64), {r.boxes64.size() / 4, 4}),
                          wrap(std::move(r.scores64), {r.scores64.size()}));
}

// SAHI's (N, 6) postprocess array [x1, y1, x2, y2, score, class_id] in any strides: the columns are
// copied and checked here in one pass (class ids first, then boxes, then scores, the order and the
// messages of the Python validation in python/fastpipo/_api.py), then merged with sahi semantics.
template <typename T>
using SahiMat = nb::ndarray<const T, nb::shape<-1, 6>, nb::device::cpu>;

template <typename T>
nb::tuple run_sahi_py(int method, int semantics, SahiMat<T> pred, int metric, double threshold,
                      bool class_agnostic) {
    if (method < 0 || method > 2) throw std::invalid_argument("invalid method code");
    if (semantics < 0 || semantics > 3 || !is_sahi(static_cast<Semantics>(semantics)))
        throw std::invalid_argument("invalid semantics code");
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    const std::size_t n = pred.shape(0);
    const std::int64_t rs = pred.stride(0), cs = pred.stride(1);
    const T* base = pred.data();
    auto at = [&](std::size_t i, std::int64_t j) {
        return base[static_cast<std::int64_t>(i) * rs + j * cs];
    };
    MergeOptions opt;
    opt.method = static_cast<Method>(method);
    opt.semantics = static_cast<Semantics>(semantics);
    opt.metric = metric == 0 ? Metric::IoU : Metric::IoS;
    opt.threshold = threshold;
    opt.class_agnostic = class_agnostic;
    opt.pair_search = PairSearch::Auto;
    MergeResult<T> r;
    {
        nb::gil_scoped_release release;
        std::vector<T> boxes(4 * n), scores(n);
        std::vector<std::int64_t> classes(n);
        bool integral = true, in_range = true;
        for (std::size_t i = 0; i < n; ++i) {
            const T v = at(i, 5);
            // np.round is exact on integers, so "v == round(v)" is "v is an integer"; NaN and inf
            // fail.
            integral &= std::isfinite(v) && v == std::nearbyint(v);
            in_range &= static_cast<double>(v) >= -9223372036854775808.0 &&
                        static_cast<double>(v) < 9223372036854775808.0;
        }
        if (!integral) throw std::invalid_argument("class_ids must be integer-valued");
        if (!in_range) throw std::invalid_argument("class_ids must fit in int64");
        for (std::size_t i = 0; i < n; ++i) {
            for (std::int64_t j = 0; j < 4; ++j)
                boxes[4 * i + static_cast<std::size_t>(j)] = at(i, j);
            scores[i] = at(i, 4);
            classes[i] = static_cast<std::int64_t>(at(i, 5));
        }
        if (!all_finite(boxes.data(), boxes.size()))
            throw std::invalid_argument("boxes contain NaN or inf");
        if (!all_finite(scores.data(), n)) throw std::invalid_argument("scores contain NaN or inf");
        r = merge<HbbGeometry<T>, T>(boxes.data(), scores.data(), classes.data(), n, opt,
                                     Phase2Input{});
        keeper_first(r);
    }
    const std::size_t k = r.keep.size();
    const std::size_t m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.boxes), {k, 4}), wrap(std::move(r.scores), {k}),
                          wrap(std::move(r.class_ids), {k}), wrap(std::move(r.keep), {k}),
                          wrap(std::move(r.indptr), {k + 1}), wrap(std::move(r.indices), {m}),
                          wrap(std::move(r.merged), {m}));
}

template <typename T>
using ObbMat = nb::ndarray<const T, nb::shape<-1, 4, 2>, nb::c_contig, nb::device::cpu>;

template <typename T>
nb::tuple run_obb_py(int method, int semantics, ObbMat<T> boxes, Vec<T> scores,
                     std::optional<ClassVec> class_ids, int metric, double threshold,
                     bool class_agnostic, int pair_search) {
    const std::size_t n = boxes.shape(0);
    if (scores.shape(0) != n || (class_ids && class_ids->shape(0) != n))
        throw std::invalid_argument("boxes, scores and class_ids must have the same length");
    if (method < 0 || method > 2) throw std::invalid_argument("invalid method code");
    if (semantics < 0 || semantics > 1) throw std::invalid_argument("invalid semantics code");
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    if (pair_search < 0 || pair_search > 2) throw std::invalid_argument("invalid pair_search code");

    MergeOptions opt;
    opt.method = static_cast<Method>(method);
    opt.semantics = static_cast<Semantics>(semantics);
    opt.metric = metric == 0 ? Metric::IoU : Metric::IoS;
    opt.threshold = threshold;
    opt.class_agnostic = class_agnostic;
    opt.pair_search = static_cast<PairSearch>(pair_search);

    const T* b = boxes.data();
    const T* s = scores.data();
    const std::int64_t* c = class_ids ? class_ids->data() : nullptr;
    MergeResult<T> r;
    {
        nb::gil_scoped_release release;
        r = merge<ObbGeometry<T>, T>(b, s, c, n, opt);
    }
    const std::size_t k = r.keep.size();
    const std::size_t m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.boxes), {k, 4, 2}), wrap(std::move(r.scores), {k}),
                          wrap(std::move(r.class_ids), {k}), wrap(std::move(r.keep), {k}),
                          wrap(std::move(r.indptr), {k + 1}), wrap(std::move(r.indices), {m}),
                          wrap(std::move(r.merged), {m}));
}

// ---- pairwise overlap (v0.12) ----

template <typename T>
using Mat2 = nb::ndarray<T, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

Metric metric_from_code(int metric) {
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    return metric == 0 ? Metric::IoU : Metric::IoS;
}

// Full (N, M) supervision `box_iou_batch` matrix of HBB boxes, float32, into `out`.
template <typename T>
void box_iou_py(Mat<T> a, Mat<T> b, int metric, Mat2<float> out) {
    const std::size_t n = a.shape(0), m = b.shape(0);
    if (out.shape(0) != n || out.shape(1) != m)
        throw std::invalid_argument("out must have shape (N, M)");
    const Metric mt = metric_from_code(metric);
    nb::gil_scoped_release release;
    box_iou_matrix<T>(a.data(), n, b.data(), m, mt, out.data());
}

// Full (N, M) supervision `oriented_box_iou_batch` matrix, float64, into `out`. `same` is the case
// `boxes_true is boxes_detection`: the upper triangle is computed (subject i, clip j >= i) and
// mirrored; otherwise every pair has a[i] as the subject and b[j] as the clip.
template <typename T>
void obb_iou_py(ObbMat<T> a, ObbMat<T> b, int metric, bool same, Mat2<double> out) {
    const std::size_t n = a.shape(0), m = b.shape(0);
    if (out.shape(0) != n || out.shape(1) != m)
        throw std::invalid_argument("out must have shape (N, M)");
    if (same && n != m) throw std::invalid_argument("same needs equal sets");
    const Metric mt = metric_from_code(metric);
    nb::gil_scoped_release release;
    double* o = out.data();
    if (same) {
        const ObbGeometry<T> g(a.data(), n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = i; j < n; ++j) o[i * n + j] = o[j * n + i] = g.metric_sv(i, j, mt);
        return;
    }
    std::vector<T> all(8 * (n + m));
    std::copy(a.data(), a.data() + 8 * n, all.begin());
    std::copy(b.data(), b.data() + 8 * m, all.begin() + 8 * n);
    const ObbGeometry<T> g(all.data(), n + m);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < m; ++j) o[i * m + j] = g.metric_sv(i, n + j, mt);
}

// Test-only: overlap of P pairs of oriented boxes, `subject[p]` against `clip[p]`.
template <typename T>
nb::ndarray<nb::numpy, double> obb_metric_py(ObbMat<T> subject, ObbMat<T> clip, int metric) {
    const std::size_t p = subject.shape(0);
    if (clip.shape(0) != p)
        throw std::invalid_argument("subject and clip must have the same length");
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    const Metric m = metric == 0 ? Metric::IoU : Metric::IoS;
    std::vector<double> out(p);
    {
        nb::gil_scoped_release release;
        // One geometry over subject rows followed by clip rows.
        std::vector<T> all(16 * p);
        std::copy(subject.data(), subject.data() + 8 * p, all.begin());
        std::copy(clip.data(), clip.data() + 8 * p, all.begin() + 8 * p);
        ObbGeometry<T> g(all.data(), 2 * p);
        for (std::size_t k = 0; k < p; ++k) out[k] = g.metric_sv(k, p + k, m);
    }
    return wrap(std::move(out), {p});
}

// Test-only: the ensemble-boxes polygon IoU of two (4, 2) float64 corner arrays. kind 0: rotated
// (areas wa * ha, wb * hb), kind 1: quadrangle (corners already ordered, areas from the corners).
// `a` is the subject.
double eb_iou_py(int kind,
                 nb::ndarray<const double, nb::shape<4, 2>, nb::c_contig, nb::device::cpu> a,
                 nb::ndarray<const double, nb::shape<4, 2>, nb::c_contig, nb::device::cpu> b,
                 double wa, double ha, double wb, double hb) {
    if (kind < 0 || kind > 1) throw std::invalid_argument("invalid kind code");
    const auto* pa = reinterpret_cast<const eb::Pt*>(a.data());
    const auto* pb = reinterpret_cast<const eb::Pt*>(b.data());
    std::vector<eb::Pt> out, scratch;
    if (kind == 0) return eb::rotated_iou(pa, wa, ha, pb, wb, hb, out, scratch);
    return eb::quad_iou(pa, eb::polygon_area(pa, 4), pb, eb::polygon_area(pb, 4), out, scratch);
}

// ---- soft-NMS (v0.4) ----

template <typename Unused>
using IndexVec = nb::ndarray<const std::int64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>;

PairSearch pair_search_from(int code) {
    if (code < 0 || code > 2) throw std::invalid_argument("invalid pair_search code");
    return static_cast<PairSearch>(code);
}

template <typename W>
nb::tuple pairs_to_py(PairList<W>&& p) {
    const std::size_t k = p.i.size();
    return nb::make_tuple(wrap(std::move(p.i), {k}), wrap(std::move(p.j), {k}),
                          wrap(std::move(p.value), {k}));
}

template <typename T>
nb::tuple sv_pairs_py(Mat<T> boxes, std::optional<ClassVec> class_ids, int metric,
                      int pair_search) {
    const std::size_t n = boxes.shape(0);
    if (class_ids && class_ids->shape(0) != n)
        throw std::invalid_argument("boxes and class_ids must have the same length");
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    const PairSearch ps = pair_search_from(pair_search);
    PairList<float> p;
    {
        nb::gil_scoped_release release;
        p = sv_overlap_pairs<T>(boxes.data(), class_ids ? class_ids->data() : nullptr, n,
                                metric == 0 ? Metric::IoU : Metric::IoS, ps);
    }
    return pairs_to_py(std::move(p));
}

template <typename T>
nb::tuple eb_pairs_py(Mat<T> boxes, std::optional<ClassVec> class_ids, int pair_search) {
    const std::size_t n = boxes.shape(0);
    if (class_ids && class_ids->shape(0) != n)
        throw std::invalid_argument("boxes and class_ids must have the same length");
    const PairSearch ps = pair_search_from(pair_search);
    PairList<double> p;
    {
        nb::gil_scoped_release release;
        p = eb_overlap_pairs<T>(boxes.data(), class_ids ? class_ids->data() : nullptr, n, ps);
    }
    return pairs_to_py(std::move(p));
}

template <typename T>
nb::tuple sv_obb_pairs_py(ObbMat<T> corners, std::optional<ClassVec> class_ids, int metric,
                          IndexVec<void> rank, int pair_search) {
    const std::size_t n = corners.shape(0);
    if (class_ids && class_ids->shape(0) != n)
        throw std::invalid_argument("corners and class_ids must have the same length");
    if (rank.shape(0) != n) throw std::invalid_argument("rank must have one entry per box");
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    for (std::size_t k = 0; k < n; ++k)
        if (rank.data()[k] < 0 || static_cast<std::size_t>(rank.data()[k]) >= n)
            throw std::invalid_argument("rank must hold positions in [0, n)");
    const PairSearch ps = pair_search_from(pair_search);
    PairList<double> p;
    {
        nb::gil_scoped_release release;
        p = sv_obb_overlap_pairs<T>(corners.data(), class_ids ? class_ids->data() : nullptr, n,
                                    metric == 0 ? Metric::IoU : Metric::IoS, rank.data(), ps);
    }
    return pairs_to_py(std::move(p));
}

template <typename W>
nb::ndarray<nb::numpy, W> sv_decay_sum_py(IndexVec<void> i, IndexVec<void> j, Vec<W> value,
                                          IndexVec<void> rank) {
    const std::size_t n = rank.shape(0);
    const std::size_t e = i.shape(0);
    if (j.shape(0) != e || value.shape(0) != e)
        throw std::invalid_argument("i, j and value must have the same length");
    PairList<W> p;
    p.i.assign(i.data(), i.data() + e);
    p.j.assign(j.data(), j.data() + e);
    p.value.assign(value.data(), value.data() + e);
    for (std::size_t k = 0; k < e; ++k)
        if (p.i[k] < 0 || p.j[k] < 0 || static_cast<std::size_t>(p.i[k]) >= n ||
            static_cast<std::size_t>(p.j[k]) >= n)
            throw std::invalid_argument("pair index out of range");
    for (std::size_t k = 0; k < n; ++k)
        if (rank.data()[k] < 0 || static_cast<std::size_t>(rank.data()[k]) >= n)
            throw std::invalid_argument("rank must hold positions in [0, n)");
    std::vector<W> s;
    {
        nb::gil_scoped_release release;
        s = sv_decay_sum<W>(p, rank.data(), n);
    }
    return wrap(std::move(s), {n});
}

template <typename S>
nb::ndarray<nb::numpy, S> sv_reselect_py(Vec<S> scores, IndexVec<void> rank, IndexVec<void> i,
                                         IndexVec<void> j, Vec<double> factor) {
    const std::size_t n = scores.shape(0);
    const std::size_t e = i.shape(0);
    if (rank.shape(0) != n || j.shape(0) != e || factor.shape(0) != e)
        throw std::invalid_argument("inconsistent lengths");
    for (std::size_t k = 0; k < n; ++k)
        if (!std::isfinite(scores.data()[k])) throw std::invalid_argument("scores must be finite");
    for (std::size_t k = 0; k < e; ++k)
        if (i.data()[k] == j.data()[k])
            throw std::invalid_argument("a pair joins a box with itself");
    std::vector<S> r;
    {
        nb::gil_scoped_release release;
        r = sv_reselect<S>(scores.data(), rank.data(), n, i.data(), j.data(), factor.data(), e);
    }
    return wrap(std::move(r), {n});
}

template <typename S>
nb::tuple soft_select_py(Vec<S> scores, std::optional<ClassVec> class_ids, IndexVec<void> i,
                         IndexVec<void> j, Vec<double> weights, int mode) {
    const std::size_t n = scores.shape(0);
    const std::size_t e = i.shape(0);
    if ((class_ids && class_ids->shape(0) != n) || j.shape(0) != e || weights.shape(0) != e)
        throw std::invalid_argument("inconsistent lengths");
    if (mode < 0 || mode > 2) throw std::invalid_argument("invalid select mode");
    PairList<double> p;
    p.i.assign(i.data(), i.data() + e);
    p.j.assign(j.data(), j.data() + e);
    p.value.assign(e, 0.0);
    for (std::size_t k = 0; k < e; ++k)
        if (p.i[k] < 0 || p.j[k] < 0 || static_cast<std::size_t>(p.i[k]) >= n ||
            static_cast<std::size_t>(p.j[k]) >= n || p.i[k] == p.j[k])
            throw std::invalid_argument("invalid pair index");
    SelectResult<S> r;
    {
        nb::gil_scoped_release release;
        r = soft_select<S>(scores.data(), class_ids ? class_ids->data() : nullptr, n, p,
                           weights.data(), static_cast<SelectMode>(mode));
    }
    return nb::make_tuple(wrap(std::move(r.scores), {n}), wrap(std::move(r.layout), {n}));
}

bool all_finite_py(nb::ndarray<const float, nb::c_contig, nb::device::cpu> values) {
    bool ok;
    {
        nb::gil_scoped_release release;
        ok = all_finite(values.data(), values.size());
    }
    return ok;
}

nb::tuple scan_channel_major_py(
    nb::ndarray<const float, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> pred,
    float threshold, std::int64_t num_classes, bool multi_label) {
    const auto channels = static_cast<std::int64_t>(pred.shape(0));
    const auto anchors = static_cast<std::int64_t>(pred.shape(1));
    if (num_classes < 1 || 4 + num_classes > channels)
        throw std::invalid_argument("num_classes must be in [1, channels - 4]");
    Candidates c;
    {
        nb::gil_scoped_release release;
        c = scan_channel_major(pred.data() + 4 * pred.shape(1), num_classes, anchors, threshold,
                               multi_label);
    }
    const std::size_t k = c.anchor.size();
    return nb::make_tuple(wrap(std::move(c.anchor), {k}), wrap(std::move(c.cls), {k}),
                          wrap(std::move(c.score), {k}));
}

nb::tuple scan_topk_py(
    nb::ndarray<const float, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> logits,
    std::optional<Vec<float>> aux, int activation, std::optional<float> threshold, std::int64_t k) {
    if (activation < 0 || activation > 2) throw std::invalid_argument("invalid activation code");
    const auto act = static_cast<Activation>(activation);
    if (act == Activation::SqrtSigmoidProduct && (!aux || aux->shape(0) != logits.shape(0)))
        throw std::invalid_argument("aux must have one value per row for this activation");
    TopK t;
    {
        nb::gil_scoped_release release;
        t = scan_topk(logits.data(), aux ? aux->data() : nullptr,
                      static_cast<std::int64_t>(logits.shape(0)),
                      static_cast<std::int64_t>(logits.shape(1)), act, threshold.has_value(),
                      threshold.value_or(0.0f), k);
    }
    const std::size_t n = t.flat.size();
    return nb::make_tuple(wrap(std::move(t.flat), {n}), wrap(std::move(t.score), {n}));
}

// scan_topk (identity) on every row alone: the hits of row 0, then row 1, ... and the number of
// each row.
nb::tuple scan_topk_rows_py(
    nb::ndarray<const float, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> values,
    float threshold, std::int64_t k) {
    const std::size_t rows = values.shape(0), cols = values.shape(1);
    std::vector<std::int64_t> column, count(rows);
    std::vector<float> score;
    {
        nb::gil_scoped_release release;
        for (std::size_t r = 0; r < rows; ++r) {
            const TopK t =
                scan_topk(values.data() + r * cols, nullptr, 1, static_cast<std::int64_t>(cols),
                          Activation::Identity, true, threshold, k);
            column.insert(column.end(), t.flat.begin(), t.flat.end());
            score.insert(score.end(), t.score.begin(), t.score.end());
            count[r] = static_cast<std::int64_t>(t.flat.size());
        }
    }
    const std::size_t n = column.size();
    return nb::make_tuple(wrap(std::move(column), {n}), wrap(std::move(score), {n}),
                          wrap(std::move(count), {rows}));
}

template <typename T>
nb::tuple tv_nms_py(Mat<T> boxes, Vec<T> scores, double threshold,
                    std::optional<ClassVec> class_ids) {
    const std::size_t n = boxes.shape(0);
    if (scores.shape(0) != n || (class_ids && class_ids->shape(0) != n))
        throw std::invalid_argument("boxes, scores and class_ids must have the same length");
    const std::int64_t* classes = class_ids ? class_ids->data() : nullptr;
    std::vector<std::int64_t> keep, by;
    {
        nb::gil_scoped_release release;
        keep = tv_nms_by_class<T>(boxes.data(), scores.data(), classes, n, threshold, &by);
    }
    const std::size_t k = keep.size();
    return nb::make_tuple(wrap(std::move(keep), {k}), wrap(std::move(by), {n}));
}

// tv_nms on the images of a batch (v0.21): lists of (n_b, 4) boxes and (n_b,) scores; returns the
// kept indices of each image.
template <typename T>
std::vector<nb::ndarray<nb::numpy, std::int64_t>> tv_nms_many_py(std::vector<Mat<T>> boxes,
                                                                 std::vector<Vec<T>> scores,
                                                                 double threshold) {
    const std::size_t count = boxes.size();
    if (scores.size() != count)
        throw std::invalid_argument("boxes and scores must have the same number of images");
    std::vector<const T*> bp(count), sp(count);
    std::vector<std::size_t> n(count);
    for (std::size_t b = 0; b < count; ++b) {
        n[b] = boxes[b].shape(0);
        if (scores[b].shape(0) != n[b])
            throw std::invalid_argument("boxes and scores must have the same length");
        bp[b] = boxes[b].data();
        sp[b] = scores[b].data();
    }
    std::vector<std::vector<std::int64_t>> keep;
    {
        nb::gil_scoped_release release;
        keep = tv_nms_many<T>(bp.data(), sp.data(), n.data(), count, threshold);
    }
    std::vector<nb::ndarray<nb::numpy, std::int64_t>> out;
    out.reserve(count);
    for (auto& k : keep) {
        const std::size_t len = k.size();
        out.push_back(wrap(std::move(k), {len}));
    }
    return out;
}

// A NumPy bool array that owns a byte vector holding 0 or 1.
nb::ndarray<nb::numpy, bool> wrap_bool(std::vector<std::uint8_t>&& bytes) {
    const std::size_t n = bytes.size();
    if (bytes.empty()) bytes.reserve(1);
    auto* owned = new std::vector<std::uint8_t>(std::move(bytes));
    nb::capsule owner(owned,
                      [](void* p) noexcept { delete static_cast<std::vector<std::uint8_t>*>(p); });
    const std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, bool>(reinterpret_cast<bool*>(owned->data()), 1, shape, owner);
}

// (i, j), or None when there are more than max_pairs pairs.
std::optional<nb::tuple> near_pairs_py(Vec<double> x, Vec<double> y, Vec<double> size,
                                       std::int64_t first, std::int64_t last, double reach,
                                       std::int64_t max_pairs) {
    const auto n = static_cast<std::int64_t>(x.shape(0));
    if (y.shape(0) != x.shape(0) || size.shape(0) != x.shape(0))
        throw std::invalid_argument("x, y and size must have the same length");
    if (first < 0 || first > last || last > n || max_pairs < 0)
        throw std::invalid_argument("first and last must be in order and within the points");
    NearPairs p;
    {
        nb::gil_scoped_release release;
        p = near_pairs(x.data(), y.data(), size.data(), static_cast<std::size_t>(first),
                       static_cast<std::size_t>(last), reach, static_cast<std::size_t>(max_pairs));
    }
    if (!p.complete) return std::nullopt;
    const std::size_t count = p.i.size();
    return nb::make_tuple(wrap(std::move(p.i), {count}), wrap(std::move(p.j), {count}));
}

nb::ndarray<nb::numpy, bool> tile_fragments_py(Mat<float> extents, Vec<std::int64_t> window_of_row,
                                               Mat<float> windows, double width, double height) {
    const std::size_t n = extents.shape(0), t = windows.shape(0);
    if (window_of_row.shape(0) != n)
        throw std::invalid_argument("window_of_row must have one entry per row");
    std::vector<std::uint8_t> out(n);
    {
        nb::gil_scoped_release release;
        tile_fragments(extents.data(), window_of_row.data(), n, windows.data(), t,
                       static_cast<float>(width), static_cast<float>(height), out.data());
    }
    return wrap_bool(std::move(out));
}

nb::ndarray<nb::numpy, bool> lone_fragments_py(Mat<float> extents, Vec<float> offsets,
                                               Vec<std::int64_t> lone, Vec<std::int64_t> kept) {
    const std::size_t n = extents.shape(0), f = lone.shape(0);
    if (offsets.shape(0) != n) throw std::invalid_argument("offsets must have one entry per row");
    std::vector<std::uint8_t> out(f);
    {
        nb::gil_scoped_release release;
        lone_fragments(extents.data(), offsets.data(), n, lone.data(), f, kept.data(),
                       kept.shape(0), out.data());
    }
    return wrap_bool(std::move(out));
}

using AnyMap = nb::ndarray<nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Windows = nb::ndarray<const std::int64_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;

// The data pointers of the maps, one per window. Every map must have the size of its window, all
// windows one size inside the (H, W) output, and every array the dtype of `out`.
template <typename Out>
std::vector<const void*> map_pointers(const std::vector<AnyMap>& maps, const Windows& windows,
                                      const Out& out) {
    const std::size_t t = maps.size();
    if (t == 0 || windows.shape(0) != t)
        throw std::invalid_argument("tile maps: needs one window per map, at least one");
    const std::int64_t* q = windows.data();
    const std::int64_t w = q[2] - q[0], h = q[3] - q[1];
    std::vector<const void*> data;
    for (std::size_t i = 0; i < t; ++i, q += 4) {
        if (q[0] < 0 || q[1] < 0 || q[2] > static_cast<std::int64_t>(out.shape(1)) ||
            q[3] > static_cast<std::int64_t>(out.shape(0)) || q[2] - q[0] != w ||
            q[3] - q[1] != h || w < 1 || h < 1)
            throw std::invalid_argument("tile maps: windows must be equal and inside the output");
        if (static_cast<std::int64_t>(maps[i].shape(0)) != h ||
            static_cast<std::int64_t>(maps[i].shape(1)) != w || maps[i].dtype() != out.dtype())
            throw std::invalid_argument("tile maps: a map has the wrong size or dtype");
        data.push_back(maps[i].data());
    }
    return data;
}

// Writes the covered pixels of `out` (the caller passes zeros).
void tile_maps_center_py(const std::vector<AnyMap>& maps, Windows windows,
                         nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> out) {
    const std::vector<const void*> data = map_pointers(maps, windows, out);
    const std::size_t item = out.itemsize();
    if (item != 1 && item != 2 && item != 4 && item != 8)
        throw std::invalid_argument("tile maps: unsupported dtype");
    nb::gil_scoped_release release;
    tile_maps_center(data.data(), item, windows.data(), data.size(),
                     static_cast<std::int64_t>(out.shape(0)),
                     static_cast<std::int64_t>(out.shape(1)), out.data());
}

template <typename T>
void tile_maps_blend_py(const std::vector<AnyMap>& maps, Windows windows,
                        nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu> out) {
    std::vector<const T*> data;
    for (const void* p : map_pointers(maps, windows, out)) data.push_back(static_cast<const T*>(p));
    nb::gil_scoped_release release;
    tile_maps_blend<T>(data.data(), windows.data(), data.size(),
                       static_cast<std::int64_t>(out.shape(0)),
                       static_cast<std::int64_t>(out.shape(1)), out.data());
}

template <typename T>
using Kpts = nb::ndarray<const T, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;

// Shared checks of the OKS kernels: shapes, a permutation `order`, positive finite `vars`.
template <typename T>
OksParams oks_params(const Kpts<T>& kpts, const Vec<std::int64_t>& order, const Vec<double>& areas,
                     const Vec<double>& vars, std::optional<double> visibility_threshold,
                     bool area_f32) {
    const std::size_t n = kpts.shape(0), k = kpts.shape(1), d = kpts.shape(2);
    if (k == 0 || (d != 2 && d != 3))
        throw std::invalid_argument("keypoints must have K >= 1 and D of 2 or 3");
    if (order.shape(0) != n || areas.shape(0) != n)
        throw std::invalid_argument("order and areas must have one entry per instance");
    if (vars.shape(0) != k) throw std::invalid_argument("vars must have one entry per keypoint");
    if (visibility_threshold && d != 3)
        throw std::invalid_argument("visibility_threshold needs keypoints with D = 3");
    std::vector<std::uint8_t> seen(n, 0);
    for (std::size_t q = 0; q < n; ++q) {
        const std::int64_t v = order.data()[q];
        if (v < 0 || static_cast<std::size_t>(v) >= n || seen[static_cast<std::size_t>(v)])
            throw std::invalid_argument("order must be a permutation of the instance indices");
        seen[static_cast<std::size_t>(v)] = 1;
    }
    for (std::size_t j = 0; j < k; ++j)
        if (!(vars.data()[j] > 0.0) || !std::isfinite(vars.data()[j]))
            throw std::invalid_argument("vars must be positive and finite");
    return OksParams{
        vars.data(), k, d, visibility_threshold.has_value(), visibility_threshold.value_or(0.0),
        area_f32};
}

template <typename T>
nb::tuple oks_nms_py(Kpts<T> kpts, Vec<std::int64_t> order, Vec<double> areas, Vec<double> vars,
                     double threshold, std::optional<double> visibility_threshold, bool area_f32) {
    const std::size_t n = kpts.shape(0);
    const OksParams p = oks_params<T>(kpts, order, areas, vars, visibility_threshold, area_f32);
    std::vector<std::int64_t> keep, by;
    {
        nb::gil_scoped_release release;
        keep = oks_nms<T>(kpts.data(), order.data(), areas.data(), n, threshold, p, &by);
    }
    const std::size_t m = keep.size();
    return nb::make_tuple(wrap(std::move(keep), {m}), wrap(std::move(by), {n}));
}

template <typename T>
nb::tuple soft_oks_nms_py(Kpts<T> kpts, Vec<std::int64_t> order, Vec<double> scores, bool score_f32,
                          Vec<double> areas, Vec<double> vars, double sigma, std::int64_t max_det,
                          std::optional<double> visibility_threshold, bool area_f32) {
    const std::size_t n = kpts.shape(0);
    if (scores.shape(0) != n)
        throw std::invalid_argument("scores must have one entry per instance");
    const OksParams p = oks_params<T>(kpts, order, areas, vars, visibility_threshold, area_f32);
    std::vector<std::int64_t> keep, rest;
    std::vector<double> kept_scores, rest_scores;
    {
        nb::gil_scoped_release release;
        keep = soft_oks_nms<T>(kpts.data(), order.data(), scores.data(), score_f32, areas.data(), n,
                               sigma, max_det, p, &kept_scores, &rest, &rest_scores);
    }
    const std::size_t m = keep.size(), r = rest.size();
    return nb::make_tuple(wrap(std::move(keep), {m}), wrap(std::move(kept_scores), {m}),
                          wrap(std::move(rest), {r}), wrap(std::move(rest_scores), {r}));
}

// Fused bicubic upsampling and argmax of one ROI's heatmaps `(nk, h, w)` to `out_h x out_w`.
nb::tuple heatmap_argmax_py(
    nb::ndarray<const float, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> maps,
    std::int64_t out_h, std::int64_t out_w) {
    constexpr std::int64_t kMaxCells = std::int64_t{1} << 26;  // far above any real ROI (600 x 600)
    const std::size_t nk = maps.shape(0), h = maps.shape(1), w = maps.shape(2);
    if (h == 0 || w == 0)
        throw std::invalid_argument("heatmaps must have at least one row and column");
    // the width-pass intermediate holds `h * out_w` floats, the upsampled map `out_h * out_w` cells
    if (out_h < 1 || out_w < 1 || out_h > kMaxCells || out_w > kMaxCells ||
        out_h * out_w > kMaxCells || static_cast<std::int64_t>(h) * out_w > kMaxCells)
        throw std::invalid_argument(
            "the upsampled ROI must have 1 to 2**26 cells (and at most 2**26 in the width pass), "
            "got " +
            std::to_string(out_h) + " x " + std::to_string(out_w));
    std::vector<std::int64_t> pos(nk);
    std::vector<float> value(nk);
    {
        nb::gil_scoped_release release;
        heatmap_argmax(maps.data(), static_cast<std::int64_t>(nk), static_cast<std::int64_t>(h),
                       static_cast<std::int64_t>(w), out_h, out_w, pos.data(), value.data());
    }
    return nb::make_tuple(wrap(std::move(pos), {nk}), wrap(std::move(value), {nk}));
}

// rtmlib's NMS (one pixel more per extent) over `boxes` in the given processing order.
template <typename T>
nb::ndarray<nb::numpy, std::int64_t> rtmlib_nms_py(Mat<T> boxes, Vec<std::int64_t> order,
                                                   double threshold) {
    const std::size_t n = boxes.shape(0);
    if (order.shape(0) != n) throw std::invalid_argument("order must have one entry per box");
    for (std::size_t i = 0; i < n; ++i)
        if (order.data()[i] < 0 || static_cast<std::size_t>(order.data()[i]) >= n)
            throw std::invalid_argument("order must hold indices of boxes");
    std::vector<std::int64_t> keep;
    {
        nb::gil_scoped_release release;
        keep = rtmlib_nms<T>(boxes.data(), order.data(), n, static_cast<T>(threshold));
    }
    const std::size_t m = keep.size();
    return wrap(std::move(keep), {m});
}

// First maximum of each row of a (rows, cols) matrix.
template <typename T>
nb::tuple row_argmax_py(nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> a) {
    const std::size_t rows = a.shape(0), cols = a.shape(1);
    if (cols == 0) throw std::invalid_argument("row_argmax needs at least one column");
    std::vector<std::int64_t> index(rows);
    std::vector<T> value(rows);
    {
        nb::gil_scoped_release release;
        row_argmax(a.data(), rows, cols, index.data(), value.data());
    }
    return nb::make_tuple(wrap(std::move(index), {rows}), wrap(std::move(value), {rows}));
}

// First maximum of each row and the NaN / inf check in one pass; `name` names the input in the
// ValueError (v0.20).
template <typename T>
nb::tuple row_argmax_finite_py(nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> a,
                               const std::string& name) {
    const std::size_t rows = a.shape(0), cols = a.shape(1);
    if (cols == 0) throw std::invalid_argument("row_argmax needs at least one column");
    std::vector<std::int64_t> index(rows);
    std::vector<T> value(rows);
    bool ok;
    {
        nb::gil_scoped_release release;
        ok = row_argmax_finite(a.data(), rows, cols, index.data(), value.data());
    }
    if (!ok) throw std::invalid_argument(name + " contains NaN or inf");
    return nb::make_tuple(wrap(std::move(index), {rows}), wrap(std::move(value), {rows}));
}

// scipy's gaussian_filter(reflect) of (maps, h, w) float32 maps; weights[j] is the weight at
// distance j.
nb::ndarray<nb::numpy, float> gaussian_reflect_py(
    nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> maps,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> weights) {
    const std::size_t m = maps.shape(0), h = maps.shape(1), w = maps.shape(2);
    if (weights.shape(0) == 0) throw std::invalid_argument("weights must have radius + 1 entries");
    const std::size_t radius = weights.shape(0) - 1;
    std::vector<float> out(m * h * w);
    if (m * h * w > 0) {
        nb::gil_scoped_release release;
        gaussian_reflect(maps.data(), out.data(), m, h, w, weights.data(), radius);
    }
    return wrap(std::move(out), {m, h, w});
}

// Pixels (map, row, column) of the same blur.
nb::ndarray<nb::numpy, float> gaussian_reflect_at_py(
    nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> maps, Vec<double> weights,
    nb::ndarray<const std::int64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> at) {
    if (weights.shape(0) == 0) throw std::invalid_argument("weights must have radius + 1 entries");
    const std::size_t count = at.shape(0);
    for (std::size_t q = 0; q < 3 * count; ++q)
        if (at.data()[q] < 0 || static_cast<std::size_t>(at.data()[q]) >= maps.shape(q % 3))
            throw std::invalid_argument("at has a pixel outside the maps");
    std::vector<float> out(count);
    {
        nb::gil_scoped_release release;
        gaussian_reflect_at(maps.data(), maps.shape(1), maps.shape(2), weights.data(),
                            weights.shape(0) - 1, at.data(), count, out.data());
    }
    return wrap(std::move(out), {count});
}

template <typename T>
nb::ndarray<nb::numpy, std::int64_t> eb_nms_py(Mat<T> boxes, Vec<double> scores,
                                               std::optional<ClassVec> class_ids, double iou_thr,
                                               int pair_search, std::optional<ClassVec> order) {
    const std::size_t n = boxes.shape(0);
    if (scores.shape(0) != n || (class_ids && class_ids->shape(0) != n))
        throw std::invalid_argument("boxes, scores and class_ids must have the same length");
    if (order) {
        // a permutation of the input indices whose class ids never decrease (buckets in ascending
        // class id)
        if (order->shape(0) != n) throw std::invalid_argument("order must have one entry per box");
        std::vector<std::uint8_t> seen(n, 0);
        for (std::size_t k = 0; k < n; ++k) {
            const std::int64_t v = order->data()[k];
            if (v < 0 || static_cast<std::size_t>(v) >= n || seen[static_cast<std::size_t>(v)])
                throw std::invalid_argument("order must be a permutation of the box indices");
            seen[static_cast<std::size_t>(v)] = 1;
            if (class_ids && k > 0 &&
                class_ids->data()[v] < class_ids->data()[order->data()[k - 1]])
                throw std::invalid_argument("order must list the classes in ascending order");
        }
    }
    const PairSearch ps = pair_search_from(pair_search);
    std::vector<std::int64_t> keep;
    {
        nb::gil_scoped_release release;
        keep = eb_nms<T>(boxes.data(), scores.data(), class_ids ? class_ids->data() : nullptr, n,
                         iou_thr, ps, order ? order->data() : nullptr);
    }
    const std::size_t k = keep.size();
    return wrap(std::move(keep), {k});
}

// ---- weighted box fusion (v0.4) ----

using BoolVec = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The arrays behind SvFusionOptions, checked against the number of rows.
SvFusionOptions sv_options(std::size_t n, const Vec<double>& scores,
                           const std::optional<ClassVec>& class_ids, int metric, double thr,
                           const std::optional<ClassVec>& sources,
                           const std::optional<Vec<double>>& factors,
                           const std::optional<BoolVec>& can_seed, bool uniform, int pair_search) {
    if (scores.shape(0) != n || (class_ids && class_ids->shape(0) != n) ||
        (sources && sources->shape(0) != n) || (factors && factors->shape(0) != n) ||
        (can_seed && can_seed->shape(0) != n))
        throw std::invalid_argument("boxes, scores and class_ids must have the same length");
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    SvFusionOptions o;
    o.metric = metric == 0 ? Metric::IoU : Metric::IoS;
    o.thr = thr;
    o.sources = sources ? sources->data() : nullptr;
    o.factors = factors ? factors->data() : nullptr;
    o.can_seed = can_seed ? reinterpret_cast<const std::uint8_t*>(can_seed->data()) : nullptr;
    o.uniform = uniform;
    o.search = pair_search_from(pair_search);
    return o;
}

nb::tuple sv_fusion_tuple(SvFusion&& r, std::size_t width) {
    const std::size_t k = r.sizes.size();
    const std::size_t m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.boxes), {k, width}), wrap(std::move(r.weight_sums), {k}),
                          wrap(std::move(r.sizes), {k}), wrap(std::move(r.exponents), {k}),
                          wrap(std::move(r.class_ids), {k}), wrap(std::move(r.indptr), {k + 1}),
                          wrap(std::move(r.indices), {m}));
}

nb::tuple sv_wbf_py(Mat<double> boxes, Vec<double> scores, std::optional<ClassVec> class_ids,
                    int metric, double thr, int pair_search, std::optional<ClassVec> sources,
                    std::optional<Vec<double>> factors, std::optional<BoolVec> can_seed,
                    bool uniform) {
    const std::size_t n = boxes.shape(0);
    const SvFusionOptions o = sv_options(n, scores, class_ids, metric, thr, sources, factors,
                                         can_seed, uniform, pair_search);
    SvFusion r;
    {
        nb::gil_scoped_release release;
        r = sv_wbf(boxes.data(), scores.data(), class_ids ? class_ids->data() : nullptr, n, o);
    }
    return sv_fusion_tuple(std::move(r), 4);
}

using CornerMat = nb::ndarray<const double, nb::shape<-1, 8>, nb::c_contig, nb::device::cpu>;
using PairMat = nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;

nb::tuple sv_wbf_oriented_py(CornerMat corners, PairMat frames, bool fma, Vec<double> scores,
                             std::optional<ClassVec> class_ids, int metric, double thr,
                             int pair_search, std::optional<ClassVec> sources,
                             std::optional<Vec<double>> factors, std::optional<BoolVec> can_seed,
                             bool uniform) {
    const std::size_t n = corners.shape(0);
    if (frames.shape(0) != n) throw std::invalid_argument("frames must have one row per box");
    const SvFusionOptions o = sv_options(n, scores, class_ids, metric, thr, sources, factors,
                                         can_seed, uniform, pair_search);
    SvFusion r;
    {
        nb::gil_scoped_release release;
        r = sv_wbf_oriented(corners.data(), frames.data(), fma, scores.data(),
                            class_ids ? class_ids->data() : nullptr, n, o);
    }
    return sv_fusion_tuple(std::move(r), 8);
}

nb::object sv_frame_product_py(PairMat xy, Vec<double> matrix, bool fma) {
    if (matrix.shape(0) != 4) throw std::invalid_argument("matrix must have 4 values");
    const std::size_t n = xy.shape(0);
    std::vector<double> out(2 * n);
    for (std::size_t i = 0; i < n; ++i)
        sv_frame_product(xy.data() + 2 * i, matrix.data(), fma, &out[2 * i]);
    return nb::cast(wrap(std::move(out), {n, 2}));
}

nb::tuple eb_fuse_py(Mat<double> boxes, Vec<double> scores, Vec<double> weights, ClassVec class_ids,
                     IndexVec<void> order, double thr, int mode, bool conf_max, bool f32_division,
                     int pair_search, bool float32_labels) {
    const std::size_t n = boxes.shape(0);
    if (scores.shape(0) != n || weights.shape(0) != n || class_ids.shape(0) != n ||
        order.shape(0) != n)
        throw std::invalid_argument(
            "boxes, scores, weights, class_ids and order must have the same length");
    if (mode < 0 || mode > 1) throw std::invalid_argument("invalid mode code");
    std::vector<std::uint8_t> seen(n, 0);
    for (std::size_t k = 0; k < n; ++k) {
        const std::int64_t o = order.data()[k];
        if (o < 0 || static_cast<std::size_t>(o) >= n || seen[static_cast<std::size_t>(o)])
            throw std::invalid_argument("order must be a permutation of range(n)");
        seen[static_cast<std::size_t>(o)] = 1;
    }
    const PairSearch ps = pair_search_from(pair_search);
    EbFusion r;
    {
        nb::gil_scoped_release release;
        r = eb_fuse(boxes.data(), scores.data(), weights.data(), class_ids.data(), order.data(), n,
                    thr, static_cast<EbMode>(mode), conf_max, f32_division, ps, float32_labels);
    }
    const std::size_t k = r.scores.size();
    const std::size_t m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.boxes), {k, 4}), wrap(std::move(r.scores), {k}),
                          wrap(std::move(r.weights), {k}), wrap(std::move(r.class_ids), {k}),
                          wrap(std::move(r.indptr), {k + 1}), wrap(std::move(r.indices), {m}));
}

using DMat2 = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

// 1D and 3D weighted box fusion of ensemble-boxes (v0.6). `boxes` has 2 * dim columns.
nb::tuple eb_fuse_nd_py(int dim, DMat2 boxes, Vec<double> scores, Vec<double> weights,
                        ClassVec class_ids, IndexVec<void> order, double thr, bool conf_max,
                        bool f32_division, int pair_search, bool float32_labels) {
    if (dim != 1 && dim != 3) throw std::invalid_argument("dim must be 1 or 3");
    const std::size_t n = boxes.shape(0);
    if (boxes.shape(1) != 2 * static_cast<std::size_t>(dim))
        throw std::invalid_argument("boxes must have 2 * dim columns");
    if (scores.shape(0) != n || weights.shape(0) != n || class_ids.shape(0) != n ||
        order.shape(0) != n)
        throw std::invalid_argument(
            "boxes, scores, weights, class_ids and order must have the same length");
    std::vector<std::uint8_t> seen(n, 0);
    for (std::size_t k = 0; k < n; ++k) {
        const std::int64_t o = order.data()[k];
        if (o < 0 || static_cast<std::size_t>(o) >= n || seen[static_cast<std::size_t>(o)])
            throw std::invalid_argument("order must be a permutation of range(n)");
        seen[static_cast<std::size_t>(o)] = 1;
    }
    const PairSearch ps = pair_search_from(pair_search);
    EbFusionNd r;
    {
        nb::gil_scoped_release release;
        r = dim == 1 ? eb_fuse_1d(boxes.data(), scores.data(), weights.data(), class_ids.data(),
                                  order.data(), n, thr, conf_max, f32_division, ps, float32_labels)
                     : eb_fuse_3d(boxes.data(), scores.data(), class_ids.data(), order.data(), n,
                                  thr, conf_max, f32_division, ps, float32_labels);
    }
    const std::size_t k = r.scores.size();
    const std::size_t m = r.indices.size();
    const std::size_t j = r.replay_cluster.size();
    const std::size_t width = 2 * static_cast<std::size_t>(dim);
    return nb::make_tuple(wrap(std::move(r.boxes), {k, width}), wrap(std::move(r.scores), {k}),
                          wrap(std::move(r.weights), {k}), wrap(std::move(r.joined), {k}),
                          wrap(std::move(r.replay_size), {j}),
                          wrap(std::move(r.replay_cluster), {j}), wrap(std::move(r.class_ids), {k}),
                          wrap(std::move(r.indptr), {k + 1}), wrap(std::move(r.indices), {m}));
}

nb::tuple seed_neighbors_py(Mat<double> boxes, std::optional<ClassVec> class_ids, double thr,
                            int pair_search) {
    const std::size_t n = boxes.shape(0);
    if (class_ids && class_ids->shape(0) != n)
        throw std::invalid_argument("boxes and class_ids must have the same length");
    const PairSearch ps = pair_search_from(pair_search);
    Csr r;
    {
        nb::gil_scoped_release release;
        r = seed_neighbors(boxes.data(), class_ids ? class_ids->data() : nullptr, n, thr, ps);
    }
    const std::size_t m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.indptr), {n + 1}), wrap(std::move(r.indices), {m}));
}

using DMat = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

template <typename T>
using Maps4 = nb::ndarray<const T, nb::shape<-1, -1, -1, -1>, nb::c_contig, nb::device::cpu>;

template <typename T>
bool flip_average_py(Maps4<T> maps, Maps4<T> flipped, Vec<std::int64_t> partner, bool mirror,
                     bool shift,
                     nb::ndarray<T, nb::shape<-1, -1, -1, -1>, nb::c_contig, nb::device::cpu> out) {
    for (std::size_t d = 0; d < 4; ++d)
        if (maps.shape(d) != flipped.shape(d) || maps.shape(d) != out.shape(d))
            throw std::invalid_argument("maps, flipped and out must have the same shape");
    const FlipShape s{maps.shape(0), maps.shape(1), maps.shape(2), maps.shape(3)};
    if (partner.shape(0) != s.joints)
        throw std::invalid_argument("partner must have one index per joint");
    for (std::size_t k = 0; k < s.joints; ++k)
        if (partner.data()[k] < 0 || static_cast<std::size_t>(partner.data()[k]) >= s.joints)
            throw std::invalid_argument("partner must hold joint indices");
    if (s.cols == 0) return true;
    nb::gil_scoped_release release;
    return flip_average(maps.data(), flipped.data(), s, partner.data(), mirror, shift, out.data());
}

bool rows_in_unit_range_py(DMat boxes, Vec<double> scores) {
    if (boxes.shape(1) % 2 != 0 || boxes.shape(0) != scores.shape(0))
        throw std::invalid_argument("boxes must have 2 columns per axis and one row per score");
    return rows_in_unit_range(boxes.data(), scores.data(), boxes.shape(0), boxes.shape(1) / 2);
}

nb::tuple first_seen_codes_py(Vec<std::int64_t> class_ids) {
    ClassCodes r = first_seen_codes(class_ids.data(), class_ids.shape(0));
    const std::size_t n = r.codes.size(), k = r.classes.size();
    return nb::make_tuple(wrap(std::move(r.codes), {n}), wrap(std::move(r.classes), {k}));
}

nb::ndarray<nb::numpy, std::int64_t> largest_first_py(Vec<float> scores, std::int64_t k) {
    if (k < 0) throw std::invalid_argument("k must not be negative");
    std::vector<std::int64_t> rows;
    {
        nb::gil_scoped_release release;
        rows = largest_first(scores.data(), scores.shape(0), static_cast<std::size_t>(k));
    }
    const std::size_t n = rows.size();
    return wrap(std::move(rows), {n});
}

nb::tuple take_groups_py(Vec<std::int64_t> indptr, Vec<std::int64_t> indices,
                         Vec<std::int64_t> order) {
    if (indptr.shape(0) < 1) throw std::invalid_argument("indptr must not be empty");
    RowGroups r = take_groups(indptr.data(), indptr.shape(0) - 1, indices.data(), indices.shape(0),
                              order.data(), order.shape(0));
    const std::size_t k = r.indptr.size(), m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.indptr), {k}), wrap(std::move(r.indices), {m}));
}

// The (clusters, 8) float32 table of seed_fuse, or None when NumPy would warn.
std::optional<nb::ndarray<nb::numpy, float>> seed_fuse_py(
    nb::ndarray<const double, nb::shape<-1, 8>, nb::c_contig, nb::device::cpu> rows,
    Vec<std::int64_t> indptr, Vec<std::int64_t> indices, bool conf_max, bool f32_division) {
    if (indptr.shape(0) < 1 || indptr.data()[0] != 0 ||
        indptr.data()[indptr.shape(0) - 1] != static_cast<std::int64_t>(indices.shape(0)))
        throw std::invalid_argument("indptr must start at 0 and end at the number of indices");
    const std::size_t clusters = indptr.shape(0) - 1;
    for (std::size_t c = 0; c < clusters; ++c)
        if (indptr.data()[c + 1] < indptr.data()[c])
            throw std::invalid_argument("indptr must not decrease");
    std::vector<float> out(8 * clusters);
    bool ordinary = false;
    {
        nb::gil_scoped_release release;
        ordinary = seed_fuse(rows.data(), rows.shape(0), indptr.data(), indices.data(), clusters,
                             conf_max, f32_division, out.data());
    }
    if (!ordinary) return std::nullopt;
    return wrap(std::move(out), {clusters, 8});
}

// ---- oriented fusion (v0.5): the stepwise state of weighted_boxes_fusion_rotated / _quadrangle
// ----

using DCorners = nb::ndarray<const double, nb::shape<-1, 4, 2>, nb::c_contig, nb::device::cpu>;
using DQuad = nb::ndarray<const double, nb::shape<4, 2>, nb::c_contig, nb::device::cpu>;

void make_oriented(EbOrientedFusion* self, int shape, DMat rows, DCorners corners,
                   std::optional<Vec<double>> radius, bool conf_max, bool f32_division,
                   int pair_search) {
    if (shape < 0 || shape > 1) throw std::invalid_argument("invalid shape code");
    const std::size_t width = shape == 0 ? 9 : 12;
    const std::size_t n = rows.shape(0);
    if (rows.shape(1) != width)
        throw std::invalid_argument("rows must have 9 (rotated) or 12 (quadrangle) columns");
    if (corners.shape(0) != n)
        throw std::invalid_argument("rows and corners must have the same length");
    if (shape == 0 && (!radius || radius->shape(0) != n))
        throw std::invalid_argument("rotated fusion needs one radius per row");
    new (self) EbOrientedFusion(static_cast<EbShape>(shape), rows.data(), n, corners.data(),
                                radius ? radius->data() : nullptr, conf_max, f32_division,
                                pair_search_from(pair_search));
}

nb::ndarray<nb::numpy, double> join_rotated_py(EbOrientedFusion& self, std::size_t k, std::size_t j,
                                               double bw, double bh, double bangle) {
    std::vector<double> out(9);
    self.join_rotated(k, j, bw, bh, bangle, out.data());
    return wrap(std::move(out), {9});
}

nb::ndarray<nb::numpy, double> join_quad_py(EbOrientedFusion& self, std::size_t k, std::size_t j) {
    std::vector<double> out(12);
    self.join_quad(k, j, out.data());
    return wrap(std::move(out), {12});
}

nb::tuple oriented_result_py(const EbOrientedFusion& self, std::int64_t width) {
    if (width != static_cast<std::int64_t>(self.width()))
        throw std::invalid_argument("width must be " + std::to_string(self.width()) +
                                    " for this fusion");
    EbOrientedResult r = self.result();
    const std::size_t k = self.clusters();
    const std::size_t m = r.indices.size();
    return nb::make_tuple(wrap(std::move(r.rows), {k, self.width()}),
                          wrap(std::move(r.indptr), {k + 1}), wrap(std::move(r.indices), {m}));
}

// ---- preprocessing: fused pack kernel ------------------------------------------------------

template <typename Out>
Out pack_pad_value(double v) {
    if constexpr (std::is_same_v<Out, float>)
        return static_cast<float>(v);
    else if constexpr (std::is_same_v<Out, std::uint16_t>)
        return preprocess::float_to_half(static_cast<float>(v));
    else
        return static_cast<Out>(v);
}

// dst is float16 bits when Out is uint16_t.
template <typename In, typename Out>
void pack_py(nb::ndarray<const In, nb::ndim<3>, nb::device::cpu> src,
             nb::ndarray<Out, nb::ndim<3>, nb::c_contig, nb::device::cpu> dst, long off_y,
             long off_x, std::vector<int> src_channel, std::vector<double> divisor,
             std::vector<double> mean, std::vector<double> stdv, std::vector<double> pad,
             bool quantize, double q_scale, int q_zero_point, bool nchw, bool f64_arith) {
    if (f64_arith && !std::is_same_v<In, std::uint8_t>)
        throw std::invalid_argument("float64 arithmetic needs uint8 input");
    if (f64_arith && !std::is_same_v<Out, float>)
        throw std::invalid_argument("float64 arithmetic needs float32 output");
    const std::size_t C = src_channel.size();
    if (C < 1 || C > 4) throw std::invalid_argument("src_channel must have 1 to 4 entries");
    if (divisor.size() != C || mean.size() != C || stdv.size() != C || pad.size() != C)
        throw std::invalid_argument(
            "divisor, mean, std and pad must have one value per output channel");
    const long src_c = static_cast<long>(src.shape(2));
    for (int ch : src_channel)
        if (ch < 0 || ch >= src_c) throw std::invalid_argument("src_channel index out of range");
    const long h = static_cast<long>(src.shape(0)), w = static_cast<long>(src.shape(1));
    const long dc = nchw ? static_cast<long>(dst.shape(0)) : static_cast<long>(dst.shape(2));
    const long dh = nchw ? static_cast<long>(dst.shape(1)) : static_cast<long>(dst.shape(0));
    const long dw = nchw ? static_cast<long>(dst.shape(2)) : static_cast<long>(dst.shape(1));
    if (dc != static_cast<long>(C))
        throw std::invalid_argument("destination channel count does not match src_channel");
    if (off_y < 0 || off_x < 0 || off_y + h > dh || off_x + w > dw)
        throw std::invalid_argument("image does not fit in the destination at the given offset");

    preprocess::PackParams p;
    p.out_channels = static_cast<int>(C);  // C <= 4, validated above
    p.quantize = quantize;
    p.q_scale = static_cast<float>(q_scale);
    p.q_zero_point = q_zero_point;
    p.nchw = nchw;
    p.f64_arith = f64_arith;
    Out padv[4];
    for (std::size_t k = 0; k < C; ++k) {
        p.src_channel[k] = src_channel[k];
        p.divisor[k] = static_cast<float>(divisor[k]);
        p.mean[k] = static_cast<float>(mean[k]);
        p.stdv[k] = static_cast<float>(stdv[k]);
        p.divisor64[k] = divisor[k];
        p.mean64[k] = mean[k];
        p.stdv64[k] = stdv[k];
        padv[k] = pack_pad_value<Out>(pad[k]);
    }
    const int ih = checked_i32(static_cast<std::int64_t>(h), "image height");
    const int iw = checked_i32(static_cast<std::int64_t>(w), "image width");
    const int idh = checked_i32(dh, "destination height");
    const int idw = checked_i32(dw, "destination width");
    const int ioy = checked_i32(off_y, "off_y");
    const int iox = checked_i32(off_x, "off_x");
    const In* sp = src.data();
    const std::ptrdiff_t s0 = src.stride(0), s1 = src.stride(1), s2 = src.stride(2);
    Out* dp = dst.data();
    {
        nb::gil_scoped_release release;
        preprocess::pack<In, Out>(sp, s0, s1, s2, ih, iw, dp, idh, idw, ioy, iox, padv, p);
    }
}

template <typename In, typename Out>
void def_pack(nb::module_& m, const char* name) {
    m.def(name, &pack_py<In, Out>, nb::arg("src"), nb::arg("dst"), nb::arg("off_y"),
          nb::arg("off_x"), nb::arg("src_channel"), nb::arg("divisor"), nb::arg("mean"),
          nb::arg("std"), nb::arg("pad"), nb::arg("quantize"), nb::arg("q_scale"),
          nb::arg("q_zero_point"), nb::arg("nchw"), nb::arg("f64_arith") = false);
}

using BoolCube = nb::ndarray<const bool, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;

// Moves `oc` into (data u8, indptr i64, offsets i32 (N, 2), shapes i32 (N, 2)).
nb::tuple crops_tuple(masks::OwnedCrops&& oc) {
    const std::size_t nd = oc.data.size(), n = oc.indptr.size() - 1;
    return nb::make_tuple(wrap(std::move(oc.data), {nd}), wrap(std::move(oc.indptr), {n + 1}),
                          wrap(std::move(oc.offsets), {n, 2}), wrap(std::move(oc.shapes), {n, 2}));
}

// Dense (N, H, W) bool masks -> (data u8, indptr i64, offsets i32 (N, 2), shapes i32 (N, 2)).
nb::tuple dense_to_crops_py(BoolCube dense) {
    const std::size_t n = dense.shape(0), h = dense.shape(1), w = dense.shape(2);
    const auto* p = reinterpret_cast<const std::uint8_t*>(dense.data());
    const std::int32_t ih = checked_i32(static_cast<std::int64_t>(h), "mask height");
    const std::int32_t iw = checked_i32(static_cast<std::int64_t>(w), "mask width");
    masks::OwnedCrops oc;
    {
        nb::gil_scoped_release release;
        oc = masks::dense_to_crops(p, n, ih, iw);
    }
    return crops_tuple(std::move(oc));
}

using I32Pairs = nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;

// Validates the CSR arrays of a CropMasks (the Python class already did; this guards the raw call).
masks::CropSet crop_set_from(const Vec<std::uint8_t>& data, const Vec<std::int64_t>& indptr,
                             const I32Pairs& offsets, const I32Pairs& shapes, std::int64_t h,
                             std::int64_t w) {
    const std::size_t n = offsets.shape(0);
    if (shapes.shape(0) != n || indptr.shape(0) != n + 1 || h < 0 || w < 0)
        throw std::invalid_argument("inconsistent crop arrays");
    const std::int64_t* ip = indptr.data();
    if (ip[0] != 0 || ip[n] != static_cast<std::int64_t>(data.shape(0)))
        throw std::invalid_argument("inconsistent crop arrays");
    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t ch = shapes.data()[2 * i], cw = shapes.data()[2 * i + 1];
        const std::int64_t x = offsets.data()[2 * i], y = offsets.data()[2 * i + 1];
        if (ch < 0 || cw < 0 || x < 0 || y < 0 || x + cw > w || y + ch > h ||
            ip[i + 1] - ip[i] != ch * cw)
            throw std::invalid_argument("invalid crop");
    }
    return masks::CropSet{data.data(),
                          ip,
                          offsets.data(),
                          shapes.data(),
                          n,
                          checked_i32(h, "image height"),
                          checked_i32(w, "image width")};
}

// Returns (N, H, W) uint8 (0 or 1); Python views it as bool.
nb::ndarray<nb::numpy, std::uint8_t> crops_to_dense_py(
    Vec<std::uint8_t> data, Vec<std::int64_t> indptr,
    nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> offsets,
    nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> shapes,
    std::int64_t h, std::int64_t w, std::optional<Vec<std::int64_t>> rows) {
    const masks::CropSet c = crop_set_from(data, indptr, offsets, shapes, h, w);
    const std::size_t n = rows ? rows->shape(0) : c.n;
    const std::int64_t* chosen = rows ? rows->data() : nullptr;
    for (std::size_t k = 0; chosen && k < n; ++k)
        if (chosen[k] < 0 || static_cast<std::size_t>(chosen[k]) >= c.n)
            throw nb::index_error("crops_to_dense: a row is out of range");
    const ZeroedMasks out(n, static_cast<std::size_t>(h), static_cast<std::size_t>(w));
    {
        nb::gil_scoped_release release;
        if (h > 0 && w > 0) masks::crops_to_dense(c, out.data, /*out_is_zero=*/true, chosen, n);
    }
    return out.array();
}

nb::ndarray<nb::numpy, float> bilinear_f32_py(
    nb::ndarray<const float, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> src,
    std::int64_t out_h, std::int64_t out_w) {
    if (out_h < 1 || out_w < 1 || src.shape(1) < 1 || src.shape(2) < 1)
        throw std::invalid_argument("bilinear: sizes must be positive");
    const std::size_t n = src.shape(0), h = src.shape(1), w = src.shape(2);
    const std::int32_t ih = checked_i32(static_cast<std::int64_t>(h), "source height");
    const std::int32_t iw = checked_i32(static_cast<std::int64_t>(w), "source width");
    const std::int32_t ioh = checked_i32(out_h, "out_h"), iow = checked_i32(out_w, "out_w");
    const std::size_t oh = static_cast<std::size_t>(out_h), ow = static_cast<std::size_t>(out_w);
    std::vector<float> out(n * oh * ow);
    {
        nb::gil_scoped_release release;
        const auto y = masks::bilinear_axis(ih, ioh);
        const auto x = masks::bilinear_axis(iw, iow);
        for (std::size_t i = 0; i < n; ++i)
            masks::bilinear(src.data() + i * h * w, ih, iw, static_cast<std::ptrdiff_t>(w), y, x, 0,
                            ioh, 0, iow, out.data() + i * oh * ow, static_cast<std::ptrdiff_t>(ow));
    }
    return wrap(std::move(out), {n, oh, ow});
}

using FloatCube = nb::ndarray<const float, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;

masks::DecodeGeometry make_geometry(const FloatCube& maps, std::int64_t mid_h, std::int64_t mid_w,
                                    std::int64_t top, std::int64_t left, std::int64_t win_h,
                                    std::int64_t win_w, std::int64_t out_h, std::int64_t out_w,
                                    std::int64_t mode, std::int64_t place_top,
                                    std::int64_t place_left, std::int64_t canvas_h,
                                    std::int64_t canvas_w) {
    if (mode < 0 || mode > 2) throw std::invalid_argument("decode: unknown resize mode");
    const bool canvas = canvas_h != -1 || canvas_w != -1;
    // Without a canvas the result is the output; with one, the placed (out_h, out_w) rectangle may
    // be empty and must lie inside it.
    if (canvas ? (canvas_h < 1 || canvas_w < 1 || out_h < 0 || out_w < 0 || place_top < 0 ||
                  place_left < 0 || place_top + out_h > canvas_h || place_left + out_w > canvas_w)
               : (out_h < 1 || out_w < 1 || place_top != 0 || place_left != 0))
        throw std::invalid_argument("decode: invalid output placement");
    if (maps.shape(1) < 1 || maps.shape(2) < 1 || mid_h < 1 || mid_w < 1 || win_h < 1 ||
        win_w < 1 || top < 0 || left < 0 || top + win_h > mid_h || left + win_w > mid_w)
        throw std::invalid_argument("decode: invalid geometry");
    return masks::DecodeGeometry{
        checked_i32(static_cast<std::int64_t>(maps.shape(1)), "map height"),
        checked_i32(static_cast<std::int64_t>(maps.shape(2)), "map width"),
        checked_i32(mid_h, "mid_h"),
        checked_i32(mid_w, "mid_w"),
        checked_i32(top, "top"),
        checked_i32(left, "left"),
        checked_i32(win_h, "win_h"),
        checked_i32(win_w, "win_w"),
        checked_i32(out_h, "out_h"),
        checked_i32(out_w, "out_w"),
        static_cast<masks::Interp>(mode),
        checked_i32(place_top, "place_top"),
        checked_i32(place_left, "place_left"),
        canvas ? checked_i32(canvas_h, "canvas_h") : -1,
        canvas ? checked_i32(canvas_w, "canvas_w") : -1};
}

nb::ndarray<nb::numpy, std::int32_t> decode_argmax_py(
    FloatCube maps, std::int64_t mid_h, std::int64_t mid_w, std::int64_t top, std::int64_t left,
    std::int64_t win_h, std::int64_t win_w, std::int64_t out_h, std::int64_t out_w,
    std::int64_t mode, std::int64_t place_top, std::int64_t place_left, std::int64_t canvas_h,
    std::int64_t canvas_w, std::int64_t fill) {
    if (maps.shape(0) < 1) throw std::invalid_argument("decode: needs at least one map");
    const auto g = make_geometry(maps, mid_h, mid_w, top, left, win_h, win_w, out_h, out_w, mode,
                                 place_top, place_left, canvas_h, canvas_w);
    const std::int32_t nmaps = checked_i32(static_cast<std::int64_t>(maps.shape(0)), "map count");
    const std::int32_t cfill = checked_i32(fill, "fill");
    const std::size_t ch = static_cast<std::size_t>(g.cvs_h()),
                      cw = static_cast<std::size_t>(g.cvs_w());
    std::vector<std::int32_t> out(ch * cw);
    {
        nb::gil_scoped_release release;
        masks::decode_argmax(maps.data(), nmaps, g, out.data(), cfill);
    }
    return wrap(std::move(out), {ch, cw});
}

using Bounds = nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;

// Every row [i0, i1) must lie inside the output; start > end is an empty mask and stays legal.
void check_bounds(const std::int32_t* b, std::int64_t i0, std::int64_t i1,
                  const masks::DecodeGeometry& g) {
    for (std::int64_t i = i0; i < i1; ++i) {
        const std::int32_t* r = b + 4 * i;
        if (r[0] < 0 || r[1] < 0 || r[2] > g.cvs_w() || r[3] > g.cvs_h() || r[2] < 0 || r[3] < 0 ||
            r[0] > g.cvs_w() || r[1] > g.cvs_h())
            throw std::invalid_argument("decode: bounds outside the output image");
    }
}

// Returns (i1 - i0, out_h, out_w) uint8 (0 or 1); Python views it as bool.
nb::ndarray<nb::numpy, std::uint8_t> decode_threshold_py(
    FloatCube maps, std::int64_t mid_h, std::int64_t mid_w, std::int64_t top, std::int64_t left,
    std::int64_t win_h, std::int64_t win_w, std::int64_t out_h, std::int64_t out_w,
    double threshold, std::int64_t i0, std::int64_t i1, std::optional<Bounds> bounds,
    std::int64_t mode, std::int64_t place_top, std::int64_t place_left, std::int64_t canvas_h,
    std::int64_t canvas_w, bool fill) {
    if (bounds &&
        static_cast<std::int64_t>(bounds->shape(0)) != static_cast<std::int64_t>(maps.shape(0)))
        throw std::invalid_argument("decode: bounds needs one row per map");
    if (i0 < 0 || i1 < i0 || i1 > static_cast<std::int64_t>(maps.shape(0)))
        throw std::invalid_argument("decode: invalid map range");
    const auto g = make_geometry(maps, mid_h, mid_w, top, left, win_h, win_w, out_h, out_w, mode,
                                 place_top, place_left, canvas_h, canvas_w);
    const std::int32_t ci0 = checked_i32(i0, "i0"), ci1 = checked_i32(i1, "i1");
    if (bounds) check_bounds(bounds->data(), i0, i1, g);
    const ZeroedMasks out(static_cast<std::size_t>(i1 - i0), static_cast<std::size_t>(g.cvs_h()),
                          static_cast<std::size_t>(g.cvs_w()));
    {
        nb::gil_scoped_release release;
        masks::decode_threshold(maps.data(), ci0, ci1, g, masks::float_threshold(threshold),
                                out.data, bounds ? bounds->data() : nullptr, fill ? 1 : 0,
                                /*out_is_zero=*/true);
    }
    return out.array();
}

// Tight crops of every map's `value > threshold` mask -> (data u8, indptr i64, offsets i32 (N, 2),
// shapes i32 (N, 2)), as `dense_to_crops` of the dense result (the canvas is the image).
nb::tuple decode_threshold_crops_py(FloatCube maps, std::int64_t mid_h, std::int64_t mid_w,
                                    std::int64_t top, std::int64_t left, std::int64_t win_h,
                                    std::int64_t win_w, std::int64_t out_h, std::int64_t out_w,
                                    double threshold, std::int64_t mode, std::int64_t place_top,
                                    std::int64_t place_left, std::int64_t canvas_h,
                                    std::int64_t canvas_w, bool fill,
                                    std::optional<Bounds> bounds) {
    const auto g = make_geometry(maps, mid_h, mid_w, top, left, win_h, win_w, out_h, out_w, mode,
                                 place_top, place_left, canvas_h, canvas_w);
    const std::size_t n = maps.shape(0);
    if (bounds) {
        if (bounds->shape(0) != n)
            throw std::invalid_argument("decode: bounds needs one row per map");
        check_bounds(bounds->data(), 0, static_cast<std::int64_t>(n), g);
    }
    const std::int32_t cn = checked_i32(static_cast<std::int64_t>(n), "map count");
    masks::OwnedCrops oc;
    {
        nb::gil_scoped_release release;
        oc = masks::decode_threshold_crops(maps.data(), cn, g, masks::float_threshold(threshold),
                                           fill ? 1 : 0, bounds ? bounds->data() : nullptr);
    }
    return crops_tuple(std::move(oc));
}

using PasteBoxes = nb::ndarray<const std::int64_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;

void check_paste(const FloatCube& padded, const PasteBoxes& boxes, std::int64_t H, std::int64_t W,
                 std::int64_t i0, std::int64_t i1) {
    const std::int64_t n = static_cast<std::int64_t>(padded.shape(0));
    if (padded.shape(1) != padded.shape(2) || padded.shape(1) < 1)
        throw std::invalid_argument("paste: maps must be square");
    if (static_cast<std::int64_t>(boxes.shape(0)) != n || i0 < 0 || i1 < i0 || i1 > n || H < 1 ||
        W < 1)
        throw std::invalid_argument("paste: inconsistent arguments");
    const std::int64_t lim = std::int64_t(1) << 29;
    for (std::int64_t k = 0; k < 4 * n; ++k)
        if (boxes.data()[k] > lim || boxes.data()[k] < -lim)
            throw std::invalid_argument("paste: box too large");
}

nb::ndarray<nb::numpy, std::uint8_t> paste_threshold_py(FloatCube padded, PasteBoxes boxes,
                                                        std::int64_t H, std::int64_t W,
                                                        double threshold, std::int64_t i0,
                                                        std::int64_t i1) {
    check_paste(padded, boxes, H, W, i0, i1);
    const std::int32_t psize = checked_i32(static_cast<std::int64_t>(padded.shape(1)), "map size");
    const std::int32_t ci0 = checked_i32(i0, "i0"), ci1 = checked_i32(i1, "i1");
    const std::int32_t cH = checked_i32(H, "H"), cW = checked_i32(W, "W");
    const ZeroedMasks out(static_cast<std::size_t>(i1 - i0), static_cast<std::size_t>(H),
                          static_cast<std::size_t>(W));
    {
        nb::gil_scoped_release release;
        masks::paste_threshold(padded.data(), psize, boxes.data(), ci0, ci1, cH, cW,
                               masks::float_threshold(threshold), out.data, /*out_is_zero=*/true);
    }
    return out.array();
}

// The crops of all the pasted masks, as `dense_to_crops` of the dense result.
nb::tuple paste_threshold_crops_py(FloatCube padded, PasteBoxes boxes, std::int64_t H,
                                   std::int64_t W, double threshold) {
    const std::int64_t n = static_cast<std::int64_t>(padded.shape(0));
    check_paste(padded, boxes, H, W, 0, n);
    const std::int32_t psize = checked_i32(static_cast<std::int64_t>(padded.shape(1)), "map size");
    const std::int32_t cn = checked_i32(n, "map count");
    const std::int32_t cH = checked_i32(H, "H"), cW = checked_i32(W, "W");
    masks::OwnedCrops oc;
    {
        nb::gil_scoped_release release;
        oc = masks::paste_threshold_crops(padded.data(), psize, boxes.data(), cn, cH, cW,
                                          masks::float_threshold(threshold));
    }
    return crops_tuple(std::move(oc));
}

nb::ndarray<nb::numpy, double> mask_pair_overlaps_py(Vec<std::uint8_t> data,
                                                     Vec<std::int64_t> indptr, I32Pairs offsets,
                                                     I32Pairs shapes, std::int64_t h,
                                                     std::int64_t w, Vec<std::int64_t> i,
                                                     Vec<std::int64_t> j, int metric) {
    const auto c = crop_set_from(data, indptr, offsets, shapes, h, w);
    const std::size_t e = i.shape(0);
    if (j.shape(0) != e || metric < 0 || metric > 1)
        throw std::invalid_argument("invalid pair arguments");
    for (std::size_t k = 0; k < e; ++k)
        if (i.data()[k] < 0 || j.data()[k] < 0 || static_cast<std::size_t>(i.data()[k]) >= c.n ||
            static_cast<std::size_t>(j.data()[k]) >= c.n)
            throw std::invalid_argument("pair index out of range");
    std::vector<double> out;
    {
        nb::gil_scoped_release release;
        out =
            masks::pair_overlaps(c, i.data(), j.data(), e, metric == 0 ? Metric::IoU : Metric::IoS);
    }
    return wrap(std::move(out), {e});
}

// Full (N, M) matrix of the pixel overlap of two sets of crops of one image, float64, into `out`.
void mask_iou_py(Vec<std::uint8_t> data_a, Vec<std::int64_t> indptr_a, I32Pairs offsets_a,
                 I32Pairs shapes_a, Vec<std::uint8_t> data_b, Vec<std::int64_t> indptr_b,
                 I32Pairs offsets_b, I32Pairs shapes_b, std::int64_t h, std::int64_t w, int metric,
                 Mat2<double> out) {
    const auto a = crop_set_from(data_a, indptr_a, offsets_a, shapes_a, h, w);
    const auto b = crop_set_from(data_b, indptr_b, offsets_b, shapes_b, h, w);
    if (metric < 0 || metric > 1) throw std::invalid_argument("invalid metric code");
    if (out.shape(0) != a.n || out.shape(1) != b.n)
        throw std::invalid_argument("out must have shape (N, M)");
    nb::gil_scoped_release release;
    masks::cross_overlaps(a, b, metric == 0 ? Metric::IoU : Metric::IoS, masks::count_type(h, w),
                          out.data());
}

nb::tuple mask_nms_select_py(Vec<std::uint8_t> data, Vec<std::int64_t> indptr, I32Pairs offsets,
                             I32Pairs shapes, std::int64_t h, std::int64_t w,
                             Vec<std::int64_t> rank, Vec<std::int64_t> i, Vec<std::int64_t> j,
                             int metric, double threshold) {
    const auto c = crop_set_from(data, indptr, offsets, shapes, h, w);
    const std::size_t e = i.shape(0);
    if (rank.shape(0) != c.n || j.shape(0) != e || metric < 0 || metric > 1)
        throw std::invalid_argument("invalid mask_nms_select arguments");
    for (std::size_t k = 0; k < c.n; ++k)
        if (rank.data()[k] < 0 || static_cast<std::size_t>(rank.data()[k]) >= c.n)
            throw std::invalid_argument("rank must hold positions in [0, n)");
    for (std::size_t k = 0; k < e; ++k)
        if (i.data()[k] < 0 || j.data()[k] < 0 || static_cast<std::size_t>(i.data()[k]) >= c.n ||
            static_cast<std::size_t>(j.data()[k]) >= c.n)
            throw std::invalid_argument("pair index out of range");
    masks::NmsClaims out;
    {
        nb::gil_scoped_release release;
        out = masks::mask_nms_select(c, rank.data(), i.data(), j.data(), e,
                                     metric == 0 ? Metric::IoU : Metric::IoS, threshold);
    }
    const std::size_t m = out.keeper.size();
    return nb::make_tuple(wrap(std::move(out.keeper), {m}), wrap(std::move(out.member), {m}));
}

nb::tuple mask_nmm_py(Vec<std::uint8_t> data, Vec<std::int64_t> indptr, I32Pairs offsets,
                      I32Pairs shapes, std::int64_t h, std::int64_t w, Vec<std::int64_t> rank,
                      std::optional<ClassVec> class_ids, int metric, double threshold,
                      bool copy_singletons) {
    const auto c = crop_set_from(data, indptr, offsets, shapes, h, w);
    if (rank.shape(0) != c.n || (class_ids && class_ids->shape(0) != c.n) || metric < 0 ||
        metric > 1)
        throw std::invalid_argument("invalid mask_nmm arguments");
    masks::MaskGroups g;
    {
        nb::gil_scoped_release release;
        g = masks::mask_nmm(c, rank.data(), class_ids ? class_ids->data() : nullptr,
                            metric == 0 ? Metric::IoU : Metric::IoS, threshold, copy_singletons);
    }
    const std::size_t k = g.indptr.size() - 1, m = g.indices.size(), nd = g.unions.data.size();
    return nb::make_tuple(
        wrap(std::move(g.indptr), {k + 1}), wrap(std::move(g.indices), {m}),
        wrap(std::move(g.unions.data), {nd}), wrap(std::move(g.unions.indptr), {k + 1}),
        wrap(std::move(g.unions.offsets), {k, 2}), wrap(std::move(g.unions.shapes), {k, 2}));
}

// (rows..., fused crops...) of sv_wbf_masks, or None when the votes do not fit.
nb::object sv_wbf_masks_py(Vec<std::uint8_t> data, Vec<std::int64_t> indptr, I32Pairs offsets,
                           I32Pairs shapes, std::int64_t h, std::int64_t w, Mat<double> boxes,
                           Vec<double> scores, std::optional<ClassVec> class_ids, int metric,
                           double thr, int pair_search, std::optional<ClassVec> sources,
                           std::optional<Vec<double>> factors,
                           std::optional<Vec<double>> source_weights,
                           std::optional<BoolVec> can_seed, bool uniform) {
    const auto c = crop_set_from(data, indptr, offsets, shapes, h, w);
    if (boxes.shape(0) != c.n || (source_weights && source_weights->shape(0) != c.n))
        throw std::invalid_argument("boxes and source_weights must have one row per mask");
    const SvFusionOptions o = sv_options(c.n, scores, class_ids, metric, thr, sources, factors,
                                         can_seed, uniform, pair_search);
    SvMaskFusion r;
    {
        nb::gil_scoped_release release;
        r = sv_wbf_masks(c, boxes.data(), scores.data(), class_ids ? class_ids->data() : nullptr,
                         source_weights ? source_weights->data() : nullptr, o);
    }
    if (!r.complete) return nb::none();
    return nb::make_tuple(sv_fusion_tuple(std::move(r.rows), 4), crops_tuple(std::move(r.fused)));
}

nb::tuple shift_crops_py(Vec<std::uint8_t> data, Vec<std::int64_t> indptr, I32Pairs offsets,
                         I32Pairs shapes, std::int64_t src_h, std::int64_t src_w,
                         Vec<std::int32_t> dx, Vec<std::int32_t> dy, std::int64_t out_h,
                         std::int64_t out_w) {
    // The source image size only bounds the crops of the input; tiles of different sizes are
    // passed with the largest one.
    const auto c = crop_set_from(data, indptr, offsets, shapes, src_h, src_w);
    if (dx.shape(0) != c.n || dy.shape(0) != c.n || out_h < 1 || out_w < 1)
        throw std::invalid_argument("invalid shift arguments");
    const std::int32_t coh = checked_i32(out_h, "out_h"), cow = checked_i32(out_w, "out_w");
    masks::OwnedCrops oc;
    {
        nb::gil_scoped_release release;
        oc = masks::shift_clip(c, dx.data(), dy.data(), coh, cow);
    }
    const std::size_t n = c.n, nd = oc.data.size();
    return nb::make_tuple(wrap(std::move(oc.data), {nd}), wrap(std::move(oc.indptr), {n + 1}),
                          wrap(std::move(oc.offsets), {n, 2}), wrap(std::move(oc.shapes), {n, 2}));
}

}  // namespace

NB_MODULE(_core, m) {
    nb::class_<EbOrientedFusion>(m, "EbOrientedFusion")
        .def("__init__", &make_oriented, nb::arg("shape"), nb::arg("rows"), nb::arg("corners"),
             nb::arg("radius").none(), nb::arg("conf_max"), nb::arg("f32_division"),
             nb::arg("pair_search") = 0)
        .def("step", &EbOrientedFusion::step, nb::arg("j"), nb::arg("thr"))
        .def("join_rotated", &join_rotated_py, nb::arg("k"), nb::arg("j"), nb::arg("bw"),
             nb::arg("bh"), nb::arg("bangle"))
        .def("join_quad", &join_quad_py, nb::arg("k"), nb::arg("j"))
        .def(
            "terms",
            [](const EbOrientedFusion& self, std::size_t k) {
                std::vector<double> t = self.terms(k);
                const std::size_t n = t.size();
                return wrap(std::move(t), {n});
            },
            nb::arg("k"))
        .def(
            "set_geometry",
            [](EbOrientedFusion& self, std::size_t k, DQuad corners, double radius) {
                self.set_geometry(k, corners.data(), radius);
            },
            nb::arg("k"), nb::arg("corners"), nb::arg("radius"))
        .def(
            "result",
            [](const EbOrientedFusion& self, int width) { return oriented_result_py(self, width); },
            nb::arg("width"))
        .def_ro_static("FLUSH", &EbOrientedFusion::kFlush)
        .def("step_deferred", &EbOrientedFusion::step_deferred, nb::arg("j"), nb::arg("thr"))
        .def_ro_static("ALIGN", &EbOrientedFusion::kAlign)
        .def("first", &EbOrientedFusion::first, nb::arg("k"))
        .def("pending",
             [](const EbOrientedFusion& self) {
                 std::vector<std::int64_t> p = self.pending();
                 const std::size_t b = p.size();
                 return wrap(std::move(p), {b});
             })
        .def("pending_rows",
             [](const EbOrientedFusion& self) {
                 const std::size_t b = self.pending_count();
                 std::vector<double> out(self.width() * b);
                 self.pending_rows(out.data());
                 return wrap(std::move(out), {b, self.width()});
             })
        .def(
            "finish_geometry",
            [](EbOrientedFusion& self, DCorners corners, std::optional<Vec<double>> radius) {
                const std::size_t b = self.pending_count();
                if (corners.shape(0) != b || (radius && radius->shape(0) != b))
                    throw std::invalid_argument("one geometry per pending join");
                self.finish_geometry(corners.data(), radius ? radius->data() : nullptr);
            },
            nb::arg("corners"), nb::arg("radius").none())
        .def_prop_ro("index_active", &EbOrientedFusion::index_active);

    m.def("version", [] { return "0.25.0"; });
    // v0.21 thread pool settings (python/fastpipo/_threads.py). The provider is captureless: it
    // holds no Python object, so nothing is released after the interpreter has finalized.
    m.def("available_physical_cores", [] { return fastpipo::detail::available_physical_cores(); });
    m.def(
        "set_num_threads", [](std::size_t n) { fastpipo::detail::set_num_threads(n); },
        nb::arg("n"));
    m.def("reset_num_threads", [] { fastpipo::detail::reset_num_threads(); });
    m.def("get_num_threads", [] { return fastpipo::detail::get_num_threads(); });
    m.def("set_default_provider", [] {
        fastpipo::detail::set_default_provider([]() -> std::size_t {
            const nb::gil_scoped_acquire gil;
            const nb::object resolve = nb::module_::import_("fastpipo._threads").attr("_default");
            return nb::cast<std::size_t>(resolve());
        });
    });
    m.def("sv_pairs_f32", &sv_pairs_py<float>, nb::arg("boxes"), nb::arg("class_ids").none(),
          nb::arg("metric"), nb::arg("pair_search") = 0);
    m.def("sv_pairs_f64", &sv_pairs_py<double>, nb::arg("boxes"), nb::arg("class_ids").none(),
          nb::arg("metric"), nb::arg("pair_search") = 0);
    m.def("eb_pairs_f32", &eb_pairs_py<float>, nb::arg("boxes"), nb::arg("class_ids").none(),
          nb::arg("pair_search") = 0);
    m.def("eb_pairs_f64", &eb_pairs_py<double>, nb::arg("boxes"), nb::arg("class_ids").none(),
          nb::arg("pair_search") = 0);
    m.def("eb_fuse", &eb_fuse_py, nb::arg("boxes"), nb::arg("scores"), nb::arg("weights"),
          nb::arg("class_ids"), nb::arg("order"), nb::arg("thr"), nb::arg("mode"),
          nb::arg("conf_max"), nb::arg("f32_division"), nb::arg("pair_search") = 0,
          nb::arg("float32_labels") = false);
    m.def("eb_fuse_nd", &eb_fuse_nd_py, nb::arg("dim"), nb::arg("boxes"), nb::arg("scores"),
          nb::arg("weights"), nb::arg("class_ids"), nb::arg("order"), nb::arg("thr"),
          nb::arg("conf_max"), nb::arg("f32_division"), nb::arg("pair_search") = 0,
          nb::arg("float32_labels") = true);
    m.def("seed_neighbors", &seed_neighbors_py, nb::arg("boxes"), nb::arg("class_ids").none(),
          nb::arg("thr"), nb::arg("pair_search") = 0);
    m.def("flip_average_f32", &flip_average_py<float>, nb::arg("maps"), nb::arg("flipped"),
          nb::arg("partner"), nb::arg("mirror"), nb::arg("shift"), nb::arg("out"));
    m.def("flip_average_f64", &flip_average_py<double>, nb::arg("maps"), nb::arg("flipped"),
          nb::arg("partner"), nb::arg("mirror"), nb::arg("shift"), nb::arg("out"));
    m.def("rows_in_unit_range", &rows_in_unit_range_py, nb::arg("boxes"), nb::arg("scores"));
    m.def("first_seen_codes", &first_seen_codes_py, nb::arg("class_ids"));
    m.def("largest_first", &largest_first_py, nb::arg("scores"), nb::arg("k"));
    m.def("take_groups", &take_groups_py, nb::arg("indptr"), nb::arg("indices"), nb::arg("order"));
    m.def("seed_fuse", &seed_fuse_py, nb::arg("rows"), nb::arg("indptr"), nb::arg("indices"),
          nb::arg("conf_max"), nb::arg("f32_division"));
    m.def("sv_wbf", &sv_wbf_py, nb::arg("boxes"), nb::arg("scores"), nb::arg("class_ids").none(),
          nb::arg("metric"), nb::arg("thr"), nb::arg("pair_search") = 0,
          nb::arg("sources").none() = nb::none(), nb::arg("factors").none() = nb::none(),
          nb::arg("can_seed").none() = nb::none(), nb::arg("uniform") = false);
    m.def("sv_wbf_oriented", &sv_wbf_oriented_py, nb::arg("corners"), nb::arg("frames"),
          nb::arg("fma"), nb::arg("scores"), nb::arg("class_ids").none(), nb::arg("metric"),
          nb::arg("thr"), nb::arg("pair_search") = 0, nb::arg("sources").none() = nb::none(),
          nb::arg("factors").none() = nb::none(), nb::arg("can_seed").none() = nb::none(),
          nb::arg("uniform") = false);
    m.def("sv_wbf_masks", &sv_wbf_masks_py, nb::arg("data"), nb::arg("indptr"), nb::arg("offsets"),
          nb::arg("shapes"), nb::arg("h"), nb::arg("w"), nb::arg("boxes"), nb::arg("scores"),
          nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("thr"),
          nb::arg("pair_search") = 0, nb::arg("sources").none() = nb::none(),
          nb::arg("factors").none() = nb::none(), nb::arg("source_weights").none() = nb::none(),
          nb::arg("can_seed").none() = nb::none(), nb::arg("uniform") = false);
    m.def("sv_frame_product", &sv_frame_product_py, nb::arg("xy"), nb::arg("matrix"),
          nb::arg("fma"));
    m.def("sv_decay_sum", &sv_decay_sum_py<float>, nb::arg("i"), nb::arg("j"), nb::arg("value"),
          nb::arg("rank"));
    m.def("sv_decay_sum_f64", &sv_decay_sum_py<double>, nb::arg("i"), nb::arg("j"),
          nb::arg("value"), nb::arg("rank"));
    m.def("sv_obb_pairs_f32", &sv_obb_pairs_py<float>, nb::arg("corners"),
          nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("rank"),
          nb::arg("pair_search") = 0);
    m.def("sv_obb_pairs_f64", &sv_obb_pairs_py<double>, nb::arg("corners"),
          nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("rank"),
          nb::arg("pair_search") = 0);
    m.def("sv_reselect_f32", &sv_reselect_py<float>, nb::arg("scores"), nb::arg("rank"),
          nb::arg("i"), nb::arg("j"), nb::arg("factor"));
    m.def("sv_reselect_f64", &sv_reselect_py<double>, nb::arg("scores"), nb::arg("rank"),
          nb::arg("i"), nb::arg("j"), nb::arg("factor"));
    m.def("soft_select_f32", &soft_select_py<float>, nb::arg("scores"), nb::arg("class_ids").none(),
          nb::arg("i"), nb::arg("j"), nb::arg("weights"), nb::arg("mode") = 0);
    m.def("soft_select_f64", &soft_select_py<double>, nb::arg("scores"),
          nb::arg("class_ids").none(), nb::arg("i"), nb::arg("j"), nb::arg("weights"),
          nb::arg("mode") = 0);
    m.def("all_finite", &all_finite_py, nb::arg("values"));
    m.def("scan_channel_major", &scan_channel_major_py, nb::arg("pred"), nb::arg("threshold"),
          nb::arg("num_classes"), nb::arg("multi_label"));
    m.def("scan_topk", &scan_topk_py, nb::arg("logits"), nb::arg("aux").none(),
          nb::arg("activation"), nb::arg("threshold").none(), nb::arg("k"));
    m.def("scan_topk_rows", &scan_topk_rows_py, nb::arg("values"), nb::arg("threshold"),
          nb::arg("k"));
    m.def("tv_nms_f32", &tv_nms_py<float>, nb::arg("boxes"), nb::arg("scores"),
          nb::arg("threshold"), nb::arg("class_ids") = nb::none());
    m.def("tv_nms_f64", &tv_nms_py<double>, nb::arg("boxes"), nb::arg("scores"),
          nb::arg("threshold"), nb::arg("class_ids") = nb::none());
    m.def("tv_nms_many_f32", &tv_nms_many_py<float>, nb::arg("boxes"), nb::arg("scores"),
          nb::arg("threshold"));
    m.def("near_pairs", &near_pairs_py, nb::arg("x"), nb::arg("y"), nb::arg("size"),
          nb::arg("first"), nb::arg("last"), nb::arg("reach"), nb::arg("max_pairs"));
    m.def("tile_fragments", &tile_fragments_py, nb::arg("extents"), nb::arg("window_of_row"),
          nb::arg("windows"), nb::arg("width"), nb::arg("height"));
    m.def("lone_fragments", &lone_fragments_py, nb::arg("extents"), nb::arg("offsets"),
          nb::arg("lone"), nb::arg("kept"));
    m.def("tile_maps_center", &tile_maps_center_py, nb::arg("maps"), nb::arg("windows"),
          nb::arg("out"));
    m.def("tile_maps_blend_f32", &tile_maps_blend_py<float>, nb::arg("maps"), nb::arg("windows"),
          nb::arg("out"));
    m.def("tile_maps_blend_f64", &tile_maps_blend_py<double>, nb::arg("maps"), nb::arg("windows"),
          nb::arg("out"));
    m.def("oks_nms_f32", &oks_nms_py<float>, nb::arg("kpts"), nb::arg("order"), nb::arg("areas"),
          nb::arg("vars"), nb::arg("threshold"), nb::arg("visibility_threshold").none(),
          nb::arg("area_f32"));
    m.def("oks_nms_f64", &oks_nms_py<double>, nb::arg("kpts"), nb::arg("order"), nb::arg("areas"),
          nb::arg("vars"), nb::arg("threshold"), nb::arg("visibility_threshold").none(),
          nb::arg("area_f32"));
    m.def("soft_oks_nms_f32", &soft_oks_nms_py<float>, nb::arg("kpts"), nb::arg("order"),
          nb::arg("scores"), nb::arg("score_f32"), nb::arg("areas"), nb::arg("vars"),
          nb::arg("sigma"), nb::arg("max_det"), nb::arg("visibility_threshold").none(),
          nb::arg("area_f32"));
    m.def("soft_oks_nms_f64", &soft_oks_nms_py<double>, nb::arg("kpts"), nb::arg("order"),
          nb::arg("scores"), nb::arg("score_f32"), nb::arg("areas"), nb::arg("vars"),
          nb::arg("sigma"), nb::arg("max_det"), nb::arg("visibility_threshold").none(),
          nb::arg("area_f32"));
    m.def("rtmlib_nms_f32", &rtmlib_nms_py<float>, nb::arg("boxes"), nb::arg("order"),
          nb::arg("threshold"));
    m.def("row_argmax_finite_f32", &row_argmax_finite_py<float>, nb::arg("a"), nb::arg("name"));
    m.def("row_argmax_finite_f64", &row_argmax_finite_py<double>, nb::arg("a"), nb::arg("name"));
    m.def("row_argmax_f32", &row_argmax_py<float>, nb::arg("a"));
    m.def("row_argmax_f64", &row_argmax_py<double>, nb::arg("a"));
    m.def("gaussian_reflect_f32", &gaussian_reflect_py, nb::arg("maps"), nb::arg("weights"));
    m.def("gaussian_reflect_at_f32", &gaussian_reflect_at_py, nb::arg("maps"), nb::arg("weights"),
          nb::arg("at"));
    m.def("heatmap_argmax", &heatmap_argmax_py, nb::arg("maps"), nb::arg("out_h"),
          nb::arg("out_w"));
    m.def("eb_nms_f32", &eb_nms_py<float>, nb::arg("boxes"), nb::arg("scores"),
          nb::arg("class_ids").none(), nb::arg("iou_thr"), nb::arg("pair_search") = 0,
          nb::arg("order").none() = nb::none());
    m.def("eb_nms_f64", &eb_nms_py<double>, nb::arg("boxes"), nb::arg("scores"),
          nb::arg("class_ids").none(), nb::arg("iou_thr"), nb::arg("pair_search") = 0,
          nb::arg("order").none() = nb::none());
    m.def("_eb_iou", &eb_iou_py, nb::arg("kind"), nb::arg("a"), nb::arg("b"), nb::arg("wa"),
          nb::arg("ha"), nb::arg("wb"), nb::arg("hb"));
    m.def("box_iou_f32", &box_iou_py<float>, nb::arg("a"), nb::arg("b"), nb::arg("metric"),
          nb::arg("out"));
    m.def("box_iou_f64", &box_iou_py<double>, nb::arg("a"), nb::arg("b"), nb::arg("metric"),
          nb::arg("out"));
    m.def("obb_iou_f32", &obb_iou_py<float>, nb::arg("a"), nb::arg("b"), nb::arg("metric"),
          nb::arg("same"), nb::arg("out"));
    m.def("obb_iou_f64", &obb_iou_py<double>, nb::arg("a"), nb::arg("b"), nb::arg("metric"),
          nb::arg("same"), nb::arg("out"));
    m.def("_obb_metric_f32", &obb_metric_py<float>, nb::arg("subject"), nb::arg("clip"),
          nb::arg("metric"));
    m.def("_obb_metric_f64", &obb_metric_py<double>, nb::arg("subject"), nb::arg("clip"),
          nb::arg("metric"));
    m.def("run_obb_f32", &run_obb_py<float>, nb::arg("method"), nb::arg("semantics"),
          nb::arg("boxes"), nb::arg("scores"), nb::arg("class_ids").none(), nb::arg("metric"),
          nb::arg("threshold"), nb::arg("class_agnostic"), nb::arg("pair_search"));
    m.def("run_sahi_f32", &run_sahi_py<float>, nb::arg("method"), nb::arg("semantics"),
          nb::arg("predictions"), nb::arg("metric"), nb::arg("threshold"),
          nb::arg("class_agnostic"));
    m.def("run_sahi_f64", &run_sahi_py<double>, nb::arg("method"), nb::arg("semantics"),
          nb::arg("predictions"), nb::arg("metric"), nb::arg("threshold"),
          nb::arg("class_agnostic"));
    m.def("run_f32", &run_py<float>, nb::arg("method"), nb::arg("semantics"), nb::arg("boxes"),
          nb::arg("scores"), nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("threshold"),
          nb::arg("class_agnostic"), nb::arg("pair_search"),
          nb::arg("phase2_boxes").none() = nb::none(), nb::arg("phase2_scores").none() = nb::none(),
          nb::arg("public_groups") = false, nb::arg("check_finite") = false);
    m.def("run_obb_f64", &run_obb_py<double>, nb::arg("method"), nb::arg("semantics"),
          nb::arg("boxes"), nb::arg("scores"), nb::arg("class_ids").none(), nb::arg("metric"),
          nb::arg("threshold"), nb::arg("class_agnostic"), nb::arg("pair_search"));
    m.def("run_f64", &run_py<double>, nb::arg("method"), nb::arg("semantics"), nb::arg("boxes"),
          nb::arg("scores"), nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("threshold"),
          nb::arg("class_agnostic"), nb::arg("pair_search"),
          nb::arg("phase2_boxes").none() = nb::none(), nb::arg("phase2_scores").none() = nb::none(),
          nb::arg("public_groups") = false, nb::arg("check_finite") = false);

    m.def("bilinear_f32", &bilinear_f32_py, nb::arg("src"), nb::arg("out_h"), nb::arg("out_w"));
    m.def("decode_argmax", &decode_argmax_py, nb::arg("maps"), nb::arg("mid_h"), nb::arg("mid_w"),
          nb::arg("top"), nb::arg("left"), nb::arg("win_h"), nb::arg("win_w"), nb::arg("out_h"),
          nb::arg("out_w"), nb::arg("mode") = 0, nb::arg("place_top") = 0,
          nb::arg("place_left") = 0, nb::arg("canvas_h") = -1, nb::arg("canvas_w") = -1,
          nb::arg("fill") = 0);
    m.def("decode_threshold", &decode_threshold_py, nb::arg("maps"), nb::arg("mid_h"),
          nb::arg("mid_w"), nb::arg("top"), nb::arg("left"), nb::arg("win_h"), nb::arg("win_w"),
          nb::arg("out_h"), nb::arg("out_w"), nb::arg("threshold"), nb::arg("i0"), nb::arg("i1"),
          nb::arg("bounds").none() = nb::none(), nb::arg("mode") = 0, nb::arg("place_top") = 0,
          nb::arg("place_left") = 0, nb::arg("canvas_h") = -1, nb::arg("canvas_w") = -1,
          nb::arg("fill") = false);
    m.def("decode_threshold_crops", &decode_threshold_crops_py, nb::arg("maps"), nb::arg("mid_h"),
          nb::arg("mid_w"), nb::arg("top"), nb::arg("left"), nb::arg("win_h"), nb::arg("win_w"),
          nb::arg("out_h"), nb::arg("out_w"), nb::arg("threshold"), nb::arg("mode") = 0,
          nb::arg("place_top") = 0, nb::arg("place_left") = 0, nb::arg("canvas_h") = -1,
          nb::arg("canvas_w") = -1, nb::arg("fill") = false, nb::arg("bounds").none() = nb::none());
    m.def("paste_threshold_crops", &paste_threshold_crops_py, nb::arg("padded"), nb::arg("boxes"),
          nb::arg("h"), nb::arg("w"), nb::arg("threshold"));
    m.def("paste_threshold", &paste_threshold_py, nb::arg("padded"), nb::arg("boxes"), nb::arg("h"),
          nb::arg("w"), nb::arg("threshold"), nb::arg("i0"), nb::arg("i1"));
    m.def("mask_pair_overlaps", &mask_pair_overlaps_py, nb::arg("data"), nb::arg("indptr"),
          nb::arg("offsets"), nb::arg("shapes"), nb::arg("h"), nb::arg("w"), nb::arg("i"),
          nb::arg("j"), nb::arg("metric"));
    m.def("mask_iou", &mask_iou_py, nb::arg("data_a"), nb::arg("indptr_a"), nb::arg("offsets_a"),
          nb::arg("shapes_a"), nb::arg("data_b"), nb::arg("indptr_b"), nb::arg("offsets_b"),
          nb::arg("shapes_b"), nb::arg("h"), nb::arg("w"), nb::arg("metric"), nb::arg("out"));
    m.def("mask_nms_select", &mask_nms_select_py, nb::arg("data"), nb::arg("indptr"),
          nb::arg("offsets"), nb::arg("shapes"), nb::arg("h"), nb::arg("w"), nb::arg("rank"),
          nb::arg("i"), nb::arg("j"), nb::arg("metric"), nb::arg("threshold"));
    m.def("mask_nmm", &mask_nmm_py, nb::arg("data"), nb::arg("indptr"), nb::arg("offsets"),
          nb::arg("shapes"), nb::arg("h"), nb::arg("w"), nb::arg("rank"),
          nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("threshold"),
          nb::arg("copy_singletons") = true);
    m.def("shift_crops", &shift_crops_py, nb::arg("data"), nb::arg("indptr"), nb::arg("offsets"),
          nb::arg("shapes"), nb::arg("src_h"), nb::arg("src_w"), nb::arg("dx"), nb::arg("dy"),
          nb::arg("out_h"), nb::arg("out_w"));
    m.def("_masks_set_simd", [](bool on) {
        const bool prev = masks::masks_simd_enabled();
        masks::masks_simd_enabled() = on;
        return prev;
    });
    m.def("dense_to_crops", &dense_to_crops_py, nb::arg("dense"));
    m.def("crops_to_dense", &crops_to_dense_py, nb::arg("data"), nb::arg("indptr"),
          nb::arg("offsets"), nb::arg("shapes"), nb::arg("h"), nb::arg("w"),
          nb::arg("rows") = nb::none());

    // Diagnostic: force the baseline (non-AVX2) pack loops; returns the previous setting.
    m.def("_simd_info", [] {
        nb::dict d;
        d["pack_avx2"] = preprocess::detail::pack_avx2_active();
        d["masks_avx2"] = masks::masks_avx2_active();
        return d;
    });
    m.def("_pack_set_simd", [](bool on) {
        const bool prev = preprocess::detail::simd_enabled();
        preprocess::detail::simd_enabled() = on;
        return prev;
    });
    def_pack<std::uint8_t, float>(m, "pack_u8_f32");
    def_pack<std::uint8_t, std::uint16_t>(m, "pack_u8_f16");
    def_pack<std::uint8_t, std::uint8_t>(m, "pack_u8_u8");
    def_pack<std::uint8_t, std::int8_t>(m, "pack_u8_i8");
    def_pack<std::uint16_t, float>(m, "pack_u16_f32");
    def_pack<std::uint16_t, std::uint16_t>(m, "pack_u16_f16");
    def_pack<std::uint16_t, std::uint8_t>(m, "pack_u16_u8");
    def_pack<std::uint16_t, std::int8_t>(m, "pack_u16_i8");
    def_pack<float, float>(m, "pack_f32_f32");
    def_pack<float, std::uint16_t>(m, "pack_f32_f16");
    def_pack<float, std::uint8_t>(m, "pack_f32_u8");
    def_pack<float, std::int8_t>(m, "pack_f32_i8");
}
