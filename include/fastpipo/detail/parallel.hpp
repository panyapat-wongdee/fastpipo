#pragma once

// FastPiPo's thread pool (v0.21).
//
// One process-wide pool of std::thread workers, created on the first section that needs more than
// one thread and kept for the life of the process (it is never joined from a static destructor:
// joining under the Windows loader lock deadlocks). Every parallel section goes through
// parallel_for, which
//   - runs body(0, n) on the calling thread when n < 2 * min_items, when the thread count is 1,
//   when
//     the caller is already inside a section (nesting), or when another call is using the pool
//     (the busy-pool rule: a call never waits for another one and the threads never multiply);
//   - otherwise splits [0, n) into contiguous chunks fixed by (n, min_items, thread count) only;
//   - waits for every chunk, then rethrows the exception of the lowest-index failing chunk.
// Kernels write only to disjoint, pre-sized outputs inside a section, so results never depend on
// the thread count or on which thread ran which chunk.
//
// After fork() the child builds a new pool on its first section (the parent's workers do not exist
// there) and resolves the default thread count again.

#include <cstddef>
#include <functional>
#include <utility>

namespace fastpipo::detail {

// Physical cores this process may use: the CPU affinity mask and the cgroup CPU quota on Linux,
// hw.physicalcpu on macOS, the processor-core relation on Windows. Falls back to half the logical
// count, at least 1.
std::size_t available_physical_cores() noexcept;

// The largest thread count FastPiPo accepts (workers are never released, so a typo such as 100000
// must not start that many threads).
constexpr std::size_t kMaxThreads = 1024;

// An explicit process-wide thread count, 1 to kMaxThreads (outside throws std::invalid_argument).
void set_num_threads(std::size_t n);
// Back to the default.
void reset_num_threads();
// The explicit count, or the default: the provider's value when one is installed, otherwise 1
// (v0.21: threads are opt-in). The default is resolved once per process (again after fork);
// an exception from the provider propagates and nothing is cached.
std::size_t get_num_threads();
// Installed by the Python bindings (FASTPIPO_NUM_THREADS); nullptr removes it. Resets the cached
// default. A plain function pointer in an atomic, so a fork() while another thread installs one
// leaves the child a valid value (no lock, no allocation).
using DefaultProvider = std::size_t (*)();
void set_default_provider(DefaultProvider provider) noexcept;

// True on a pool worker and on a caller while it runs its own chunks.
bool in_parallel_section() noexcept;

namespace parallel_detail {

constexpr std::size_t kChunksPerThread = 4;

// Runs fn(ctx, c) for every chunk c in [0, chunks) on up to `threads` threads (the caller is one of
// them). Returns false, having run nothing, when the pool is busy.
bool run_chunks(std::size_t chunks, std::size_t threads, void (*fn)(void*, std::size_t), void* ctx);

// The chunk count of a section: a pure function of its arguments.
inline std::size_t chunk_count(std::size_t n, std::size_t min_items, std::size_t threads) noexcept {
    const std::size_t by_size = n / min_items;
    const std::size_t by_threads = threads * kChunksPerThread;
    return by_size < by_threads ? by_size : by_threads;
}

inline std::size_t chunk_begin(std::size_t n, std::size_t chunks, std::size_t c) noexcept {
    const std::size_t base = n / chunks, extra = n % chunks;
    return base * c + (c < extra ? c : extra);
}

}  // namespace parallel_detail

// The thread count a section over n items with this min_items would ask for: 1 when it would run
// inline (small, nested, or one thread), else get_num_threads(). A busy pool can still make it run
// inline; callers use this only to pick between equivalent code paths.
inline std::size_t planned_threads(std::size_t n, std::size_t min_items) {
    if (min_items == 0) min_items = 1;
    if (n / 2 < min_items || in_parallel_section()) return 1;
    return get_num_threads();
}

// Like parallel_for, but the caller learns the chunk count first and each chunk its index:
// prepare(chunks) runs on the calling thread before any chunk, then body(c, begin, end) runs once
// for every chunk c in [0, chunks). An inline run is one chunk. When the pool turns out busy, the
// chunks run one after another on the calling thread, so per-chunk storage is always filled the
// same way.
template <class Prepare, class F>
void parallel_chunks(std::size_t n, std::size_t min_items, Prepare&& prepare, F&& body) {
    if (n == 0) {
        prepare(std::size_t{0});
        return;
    }
    if (min_items == 0) min_items = 1;
    const std::size_t threads = planned_threads(n, min_items);
    if (threads <= 1) {
        prepare(std::size_t{1});
        body(std::size_t{0}, std::size_t{0}, n);
        return;
    }
    const std::size_t chunks = parallel_detail::chunk_count(n, min_items, threads);
    prepare(chunks);
    auto run = [&](std::size_t c) {
        body(c, parallel_detail::chunk_begin(n, chunks, c),
             parallel_detail::chunk_begin(n, chunks, c + 1));
    };
    using Run = decltype(run);
    const auto trampoline = [](void* ctx, std::size_t c) { (*static_cast<Run*>(ctx))(c); };
    if (!parallel_detail::run_chunks(chunks, threads, trampoline, &run))
        for (std::size_t c = 0; c < chunks; ++c) run(c);
}

template <class F>
void parallel_for(std::size_t n, std::size_t min_items, F&& body) {
    if (n == 0) return;
    if (min_items == 0) min_items = 1;
    if (n / 2 < min_items || in_parallel_section()) {
        body(std::size_t{0}, n);
        return;
    }
    const std::size_t threads = get_num_threads();
    if (threads <= 1) {
        body(std::size_t{0}, n);
        return;
    }
    const std::size_t chunks = parallel_detail::chunk_count(n, min_items, threads);
    auto run = [&](std::size_t c) {
        body(parallel_detail::chunk_begin(n, chunks, c),
             parallel_detail::chunk_begin(n, chunks, c + 1));
    };
    using Run = decltype(run);
    const auto trampoline = [](void* ctx, std::size_t c) { (*static_cast<Run*>(ctx))(c); };
    if (!parallel_detail::run_chunks(chunks, threads, trampoline, &run)) body(std::size_t{0}, n);
}

}  // namespace fastpipo::detail
