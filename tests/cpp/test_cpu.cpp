#include <catch2/catch_test_macros.hpp>

#include "fastpipo/detail/cpu.hpp"

using fastpipo::detail::CpuFeatures;
using fastpipo::detail::decode_cpuid;

namespace {
constexpr unsigned kOsxsave = 1u << 27, kAvx = 1u << 28, kFma = 1u << 12, kF16c = 1u << 29;
constexpr unsigned kAvx2 = 1u << 5;
constexpr unsigned long long kYmm = 0x6;  // XCR0: SSE and AVX state saved by the OS
constexpr unsigned kAllEcx = kOsxsave | kAvx | kFma | kF16c;
}  // namespace

TEST_CASE("decode_cpuid reports every feature when the CPU and the OS support them") {
    const CpuFeatures f = decode_cpuid(kAllEcx, kAvx2, kYmm | 1);
    CHECK(f.avx2);
    CHECK(f.fma);
    CHECK(f.f16c);
}

TEST_CASE("decode_cpuid reports nothing without OSXSAVE, AVX or the YMM state bits") {
    for (const CpuFeatures f : {decode_cpuid(kAllEcx & ~kOsxsave, kAvx2, kYmm),
                                decode_cpuid(kAllEcx & ~kAvx, kAvx2, kYmm),
                                decode_cpuid(kAllEcx, kAvx2, 0x2),  // XMM only
                                decode_cpuid(kAllEcx, kAvx2, 0x4),  // YMM without XMM
                                decode_cpuid(kAllEcx, kAvx2, 0)}) {
        CHECK_FALSE(f.avx2);
        CHECK_FALSE(f.fma);
        CHECK_FALSE(f.f16c);
    }
}

TEST_CASE("decode_cpuid reads the feature bits independently") {
    CpuFeatures f = decode_cpuid(kAllEcx, 0, kYmm);
    CHECK_FALSE(f.avx2);
    CHECK(f.fma);
    CHECK(f.f16c);
    f = decode_cpuid(kAllEcx & ~kFma, kAvx2, kYmm);
    CHECK(f.avx2);
    CHECK_FALSE(f.fma);
    CHECK(f.f16c);
    f = decode_cpuid(kAllEcx & ~kF16c, kAvx2, kYmm);
    CHECK(f.avx2);
    CHECK(f.fma);
    CHECK_FALSE(f.f16c);
}

TEST_CASE("cpu_features is stable across calls") {
    const CpuFeatures& a = fastpipo::detail::cpu_features();
    const CpuFeatures& b = fastpipo::detail::cpu_features();
    CHECK(&a == &b);
}
