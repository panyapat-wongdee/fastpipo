#include "fastpipo/algorithms/tv_nms.hpp"

#include "parallel_buckets.hpp"

namespace fastpipo {

template std::vector<std::int64_t> tv_nms<float>(const float*, const float*, std::size_t, double,
                                                 std::vector<std::int64_t>*);
template std::vector<std::int64_t> tv_nms<double>(const double*, const double*, std::size_t, double,
                                                  std::vector<std::int64_t>*);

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
