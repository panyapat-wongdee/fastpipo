#pragma once

// CPU feature detection for the runtime-dispatched AVX2 loops (pack and the mask resize).
//
// FASTPIPO_X86_DISPATCH is defined when the AVX2 loops are compiled in: x86-64 with GCC or clang,
// or x64 MSVC. Without /arch:AVX2 MSVC still accepts every AVX2 intrinsic, so the vector code lives
// in functions that are only called after cpu_features() says the CPU and the OS support them.
// FASTPIPO_NO_DISPATCH turns the dispatch off.
#if !defined(FASTPIPO_NO_DISPATCH) &&                                      \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || \
     (defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC) && !defined(__clang__)))
#define FASTPIPO_X86_DISPATCH 1
#endif

#ifdef FASTPIPO_X86_DISPATCH
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
// MSVC has no per-function target attribute; its intrinsics need no compiler flag.
#define FASTPIPO_TARGET(isa)
// Without a target attribute the compiler could inline an AVX2 function into its caller and emit
// AVX instructions before the CPU check; GCC and clang cannot (the target differs), MSVC needs
// this.
#define FASTPIPO_NOINLINE __declspec(noinline)
#else
#include <cpuid.h>
#define FASTPIPO_TARGET(isa) __attribute__((target(isa)))
#define FASTPIPO_NOINLINE
#endif
#include <immintrin.h>
#endif

namespace fastpipo::detail {

struct CpuFeatures {
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
};

// Pure decoding of CPUID leaf 1 ECX, CPUID leaf 7 EBX and XCR0. A feature counts only when the OS
// saves the YMM registers (OSXSAVE and AVX set, XCR0 bits 1 and 2 set); otherwise all are false.
inline CpuFeatures decode_cpuid(unsigned leaf1_ecx, unsigned leaf7_ebx,
                                unsigned long long xcr0) noexcept {
    constexpr unsigned kFma = 1u << 12, kOsxsave = 1u << 27, kAvx = 1u << 28, kF16c = 1u << 29;
    constexpr unsigned kAvx2 = 1u << 5;
    CpuFeatures f;
    if ((leaf1_ecx & kOsxsave) == 0 || (leaf1_ecx & kAvx) == 0 || (xcr0 & 0x6ULL) != 0x6ULL)
        return f;
    f.avx2 = (leaf7_ebx & kAvx2) != 0;
    f.fma = (leaf1_ecx & kFma) != 0;
    f.f16c = (leaf1_ecx & kF16c) != 0;
    return f;
}

#ifdef FASTPIPO_X86_DISPATCH
namespace cpu_detail {

#if defined(_MSC_VER) && !defined(__clang__)
inline unsigned long long read_xcr0() noexcept {
    return _xgetbv(0);
}
#else
// Called only after CPUID reported OSXSAVE, so XGETBV is available. The attribute makes the
// intrinsic legal without compiling the whole file for XSAVE.
FASTPIPO_TARGET("xsave")
inline unsigned long long read_xcr0() noexcept {
    return _xgetbv(0);
}
#endif

inline CpuFeatures query() noexcept {
    unsigned ecx = 0, leaf7_ebx = 0;
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4] = {0, 0, 0, 0};
    __cpuid(r, 0);
    const unsigned max_leaf = static_cast<unsigned>(r[0]);
    if (max_leaf < 1) return {};
    __cpuid(r, 1);
    ecx = static_cast<unsigned>(r[2]);
    if (max_leaf >= 7) {
        __cpuidex(r, 7, 0);
        leaf7_ebx = static_cast<unsigned>(r[1]);
    }
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(0, &a, &b, &c, &d) || a < 1) return {};
    const unsigned max_leaf = a;
    __get_cpuid(1, &a, &b, &c, &d);
    ecx = c;
    if (max_leaf >= 7) {
        __get_cpuid_count(7, 0, &a, &b, &c, &d);
        leaf7_ebx = b;
    }
#endif
    const bool osxsave = (ecx & (1u << 27)) != 0;
    return decode_cpuid(ecx, leaf7_ebx, osxsave ? read_xcr0() : 0);
}

}  // namespace cpu_detail
#endif

// Detected once. All false when the dispatch is compiled out.
inline const CpuFeatures& cpu_features() noexcept {
#ifdef FASTPIPO_X86_DISPATCH
    static const CpuFeatures f = cpu_detail::query();
#else
    static const CpuFeatures f{};
#endif
    return f;
}

}  // namespace fastpipo::detail
