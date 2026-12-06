#include "fastpipo/preprocess/pack.hpp"

namespace fastpipo::preprocess {

#define FASTPIPO_PACK_INSTANTIATE(IN, OUT)                                                       \
    template void pack<IN, OUT>(const IN*, std::ptrdiff_t, std::ptrdiff_t, std::ptrdiff_t, int, \
                                int, OUT*, int, int, int, int, const OUT*, const PackParams&)
#define FASTPIPO_PACK_INSTANTIATE_ALL(IN)          \
    FASTPIPO_PACK_INSTANTIATE(IN, float);          \
    FASTPIPO_PACK_INSTANTIATE(IN, std::uint16_t);  \
    FASTPIPO_PACK_INSTANTIATE(IN, std::uint8_t);   \
    FASTPIPO_PACK_INSTANTIATE(IN, std::int8_t)

FASTPIPO_PACK_INSTANTIATE_ALL(std::uint8_t);
FASTPIPO_PACK_INSTANTIATE_ALL(std::uint16_t);
FASTPIPO_PACK_INSTANTIATE_ALL(float);

}  // namespace fastpipo::preprocess
