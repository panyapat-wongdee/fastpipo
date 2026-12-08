#include "fastpipo/algorithms/tv_nms.hpp"

namespace fastpipo {

template std::vector<std::int64_t> tv_nms<float>(const float*, const float*, std::size_t, double,
                                                 std::vector<std::int64_t>*);
template std::vector<std::int64_t> tv_nms<double>(const double*, const double*, std::size_t, double,
                                                  std::vector<std::int64_t>*);

}  // namespace fastpipo
