#include "fastpipo/algorithms/rtmlib_nms.hpp"

namespace fastpipo {

template std::vector<std::int64_t> rtmlib_nms<float>(const float*, const std::int64_t*, std::size_t,
                                                     float);
template std::vector<std::int64_t> rtmlib_nms<double>(const double*, const std::int64_t*,
                                                      std::size_t, double);

}  // namespace fastpipo
