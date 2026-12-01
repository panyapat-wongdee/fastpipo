#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fastpipo/merge.hpp"

namespace nb = nanobind;
using namespace fastpipo;

namespace {

// Moves a vector to the heap and returns a NumPy array that owns it (no copy).
template <typename V>
nb::ndarray<nb::numpy, typename V::value_type> wrap(V&& vec,
                                                    std::initializer_list<std::size_t> shape) {
    using T = typename V::value_type;
    if (vec.empty()) vec.reserve(1);  // keep data() non-null for empty results
    auto* owned = new V(std::move(vec));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<V*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape.size(), shape.begin(), owner);
}

template <typename T>
using Mat = nb::ndarray<const T, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Vec = nb::ndarray<const T, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using ClassVec = Vec<std::int64_t>;

template <typename T>
nb::tuple run_py(int method, int semantics, Mat<T> boxes, Vec<T> scores,
                 std::optional<ClassVec> class_ids, int metric, double threshold,
                 bool class_agnostic, int pair_search, bool recheck_members,
                 std::optional<Mat<double>> phase2_boxes,
                 std::optional<Vec<double>> phase2_scores) {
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
    opt.recheck_members = recheck_members;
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
        r = merge<HbbGeometry<T>, T>(b, s, c, n, opt, p2);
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

}  // namespace

NB_MODULE(_core, m) {
    m.def("version", [] { return "0.2.0"; });
    m.def("run_f32", &run_py<float>, nb::arg("method"), nb::arg("semantics"), nb::arg("boxes"),
          nb::arg("scores"), nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("threshold"),
          nb::arg("class_agnostic"), nb::arg("pair_search"), nb::arg("recheck_members") = true,
          nb::arg("phase2_boxes").none() = nb::none(),
          nb::arg("phase2_scores").none() = nb::none());
    m.def("run_f64", &run_py<double>, nb::arg("method"), nb::arg("semantics"), nb::arg("boxes"),
          nb::arg("scores"), nb::arg("class_ids").none(), nb::arg("metric"), nb::arg("threshold"),
          nb::arg("class_agnostic"), nb::arg("pair_search"), nb::arg("recheck_members") = true,
          nb::arg("phase2_boxes").none() = nb::none(),
          nb::arg("phase2_scores").none() = nb::none());
}
