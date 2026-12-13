// FastPiPo's thread pool (see include/fastpipo/detail/parallel.hpp).

#include "fastpipo/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>

#include <fstream>
#include <set>
#include <string>
#include <tuple>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define FASTPIPO_HAS_MXCSR 1
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

namespace fastpipo::detail {

namespace {

std::size_t half_logical() noexcept {
    return std::max<std::size_t>(1, std::thread::hardware_concurrency() / 2);
}

unsigned long current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(getpid());
#endif
}

#if defined(__linux__)
// Physical cores among the CPUs of the affinity mask: distinct (package, core) pairs in sysfs.
// 0 when the topology cannot be read.
std::size_t linux_affinity_cores(std::size_t& logical) {
    cpu_set_t set;
    CPU_ZERO(&set);
    logical = 0;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    // (package, die, core): core_id repeats across the dies of one package on some CPUs; die_id
    // exists from Linux 5.4 (0 when absent).
    std::set<std::tuple<long, long, long>> cores;
    bool readable = true;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        ++logical;
        if (!readable) continue;
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        long package = -1;
        long core = -1;
        long die = 0;
        std::ifstream p(dir + "physical_package_id");
        std::ifstream c(dir + "core_id");
        if (!(p >> package) || !(c >> core)) {
            readable = false;
            continue;
        }
        std::ifstream d(dir + "die_id");
        if (!(d >> die)) die = 0;
        cores.emplace(package, die, core);
    }
    return readable ? cores.size() : 0;
}

// The CPU quota of the process's cgroup, rounded up to whole CPUs; 0 when there is none.
std::size_t linux_cgroup_cpus() {
    const auto ceil_div = [](long long quota, long long period) -> std::size_t {
        if (quota <= 0 || period <= 0) return 0;
        return static_cast<std::size_t>((quota + period - 1) / period);
    };
    // cgroup v2: "<quota> <period>" or "max <period>" in cpu.max of the process's own cgroup (the
    // root of the namespace inside a container).
    std::string path;
    {
        std::ifstream self("/proc/self/cgroup");
        std::string line;
        while (std::getline(self, line))
            if (line.rfind("0::", 0) == 0) path = line.substr(3);
    }
    // The smallest quota on the way from the process's cgroup up to the root: a parent's limit
    // binds its children too.
    std::size_t best = 0;
    bool found_v2 = false;
    for (std::string dir = path;;) {
        std::ifstream f("/sys/fs/cgroup" + dir + "/cpu.max");
        std::string quota;
        long long period = 0;
        if (f >> quota >> period) {
            found_v2 = true;
            if (quota != "max") {
                std::size_t cpus = 0;
                try {
                    cpus = ceil_div(std::stoll(quota), period);
                } catch (const std::exception&) {
                    cpus = 0;
                }
                if (cpus > 0 && (best == 0 || cpus < best)) best = cpus;
            }
        }
        if (dir.empty() || dir == "/") break;
        const std::size_t slash = dir.find_last_of('/');
        dir = slash == std::string::npos || slash == 0 ? std::string() : dir.substr(0, slash);
    }
    if (found_v2) return best;
    // cgroup v1.
    std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
    std::ifstream p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
    long long quota = 0;
    long long period = 0;
    if (q >> quota && p >> period) return ceil_div(quota, period);
    return 0;
}
#endif

std::size_t detect_physical_cores() noexcept {
    try {
#if defined(__linux__)
        std::size_t logical = 0;
        std::size_t cores = linux_affinity_cores(logical);
        if (cores == 0)
            cores = logical > 0 ? std::max<std::size_t>(1, logical / 2) : half_logical();
        const std::size_t quota = linux_cgroup_cpus();
        if (quota > 0) cores = std::min(cores, quota);
        return std::max<std::size_t>(1, cores);
#elif defined(__APPLE__)
        int value = 0;
        std::size_t size = sizeof(value);
        if (sysctlbyname("hw.physicalcpu", &value, &size, nullptr, 0) == 0 && value > 0)
            return static_cast<std::size_t>(value);
        return half_logical();
#elif defined(_WIN32)
        DWORD length = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || length == 0) return half_logical();
        std::vector<unsigned char> buffer(length);
        auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
        if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length))
            return half_logical();
        std::size_t cores = 0;
        for (DWORD offset = 0; offset < length;) {
            const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                buffer.data() + offset);
            if (entry->Relationship == RelationProcessorCore) ++cores;
            if (entry->Size == 0) break;
            offset += entry->Size;
        }
        return cores > 0 ? cores : half_logical();
#else
        return half_logical();
#endif
    } catch (...) {
        return half_logical();
    }
}

// ---- settings: atomics only, so a fork while another thread changes them cannot deadlock ----

// A spin lock the fork handler can release: a std::mutex held by a thread of the parent at fork()
// would stay locked in the child forever.
class SpinLock {
public:
    constexpr SpinLock() noexcept = default;
    void lock() noexcept {
        while (flag_.exchange(true, std::memory_order_acquire)) std::this_thread::yield();
    }
    void unlock() noexcept { flag_.store(false, std::memory_order_release); }
    // In a forked child: true when a thread of the parent held the lock at fork(); then releases
    // it.
    bool reset_after_fork() noexcept { return flag_.exchange(false, std::memory_order_relaxed); }

private:
    std::atomic<bool> flag_{false};
};

struct Settings {
    std::atomic<std::size_t> explicit_threads{0};
    std::atomic<std::size_t> default_threads{0};  // 0: not resolved
    std::atomic<unsigned long> default_pid{0};
    SpinLock provider_lock;  // held only while copying the pointer, never while calling it
    std::shared_ptr<const std::function<std::size_t()>> provider;
};

void register_fork_handler() noexcept;

// Constant-initialized when the library is loaded (no function-local static: a fork() during its
// first initialization on another thread would leave the child waiting on the guard forever), and
// never destroyed (a late call at exit may still read it).
union SettingsStorage {
    Settings value;
    constexpr SettingsStorage() noexcept : value() {}
    ~SettingsStorage() {}
};
SettingsStorage g_settings;

Settings& settings() noexcept {
    register_fork_handler();
    return g_settings.value;
}

thread_local bool t_in_section = false;

struct SectionFlag {
    SectionFlag() noexcept { t_in_section = true; }
    SectionFlag(const SectionFlag&) = delete;
    SectionFlag& operator=(const SectionFlag&) = delete;
    ~SectionFlag() { t_in_section = false; }
};

using ChunkFn = void (*)(void*, std::size_t);

// The caller's floating-point environment (rounding mode, and on x86 the whole MXCSR, so
// flush-to-zero and denormals-are-zero too): workers run every chunk in it, because a thread keeps
// the environment it was created with and results must not depend on which thread ran a chunk.
struct FpEnv {
    std::fenv_t env{};
#ifdef FASTPIPO_HAS_MXCSR
    unsigned int csr = 0;
#endif
    static FpEnv current() noexcept {
        FpEnv e;
        std::fegetenv(&e.env);
#ifdef FASTPIPO_HAS_MXCSR
        e.csr = _mm_getcsr();
#endif
        return e;
    }
    void apply() const noexcept {
        std::fesetenv(&env);
#ifdef FASTPIPO_HAS_MXCSR
        _mm_setcsr(csr);
#endif
    }
};

void drain(std::atomic<std::size_t>& next, ChunkFn fn, void* ctx, std::size_t chunks,
           std::exception_ptr* errors) noexcept {
    for (std::size_t c = next.fetch_add(1, std::memory_order_relaxed); c < chunks;
         c = next.fetch_add(1, std::memory_order_relaxed)) {
        try {
            fn(ctx, c);
        } catch (...) {
            errors[c] = std::current_exception();
        }
    }
}

// ---- the pool ----

// How an idle worker waits for the next section (v0.21). On machines whose idle cores clock down
// within milliseconds (the measuring machine's `powersave` governor), a worker woken from a sleep
// ran the next call's chunks on a slow core: greedy NMM on 20,000 boxes was 0.86x to 0.92x at 8
// threads when the caller ran other code for 5 to 30 ms between calls, 1.74x to 1.99x when the
// workers kept polling. So a worker first spins kSpin (pause instructions), then yields its core
// to any other runnable thread until kPoll has passed since its last section, and only then blocks
// on the condition variable. Yielding keeps the core awake without taking it from other work.
// FASTPIPO_POOL_POLL_US=0 at build time restores plain blocking.
#ifndef FASTPIPO_POOL_POLL_US
#define FASTPIPO_POOL_POLL_US 200000
#endif
constexpr std::chrono::microseconds kSpin{50};
constexpr std::chrono::microseconds kPoll{FASTPIPO_POOL_POLL_US};

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("yield");
#else
    std::this_thread::yield();
#endif
}

// Polls `ready`: pause instructions for `spin`, then std::this_thread::yield() until `poll` has
// passed. True when it turned true.
template <class Ready>
bool spin_until(Ready&& ready, std::chrono::microseconds spin,
                std::chrono::microseconds poll) noexcept {
    const auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0;; ++i) {
        if (ready()) return true;
        if ((i & 63) != 63) {
            cpu_relax();
            continue;
        }
        const auto waited = std::chrono::steady_clock::now() - start;
        if (waited >= poll) return ready();
        if (waited >= spin) std::this_thread::yield();
    }
}

class Pool {
public:
    explicit Pool(unsigned long owner) : owner_(owner) {}
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    // Never destroyed (see settings()); the workers block on wake_ for the life of the process.
    ~Pool() = default;

    unsigned long owner() const noexcept { return owner_; }

    bool run(std::size_t chunks, std::size_t threads, ChunkFn fn, void* ctx) {
        const std::unique_lock<std::mutex> busy(busy_, std::try_to_lock);
        if (!busy.owns_lock()) return false;
        const std::size_t workers = grow(std::min(threads, chunks) - 1);
        std::vector<std::exception_ptr> errors(chunks);
        // The section's fields are written while no worker reads them: the previous section's
        // participants all finished (finished_ reached needed_), and the others only read needed_.
        fn_ = fn;
        ctx_ = ctx;
        chunks_ = chunks;
        env_ = FpEnv::current();
        errors_ = errors.data();
        finished_.store(0, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);
        needed_.store(workers, std::memory_order_relaxed);
        {
            const std::lock_guard<std::mutex> lock(m_);
            generation_.fetch_add(1, std::memory_order_release);
        }
        if (workers > 0) wake_.notify_all();
        {
            const SectionFlag flag;
            drain(next_, fn, ctx, chunks, errors.data());
        }
        const auto all_done = [&] { return finished_.load(std::memory_order_acquire) == workers; };
        if (!spin_until(all_done, kSpin, kSpin)) {
            std::unique_lock<std::mutex> lock(m_);
            done_.wait(lock, all_done);
        }
        for (const std::exception_ptr& e : errors)
            if (e) std::rethrow_exception(e);
        return true;
    }

private:
    // Starts workers until there are `wanted` (called with busy_ held, so no section is running).
    // Returns how many exist; a thread that cannot be started leaves the pool smaller.
    std::size_t grow(std::size_t wanted) {
        while (workers_.size() < wanted) {
            const std::uint64_t seen = generation_.load(std::memory_order_acquire);
            try {
                const std::size_t index = workers_.size();
                workers_.emplace_back([this, index, seen] { work(index, seen); });
            } catch (const std::system_error&) {
                break;
            }
        }
        return std::min(wanted, workers_.size());
    }

    void work(std::size_t index, std::uint64_t seen) {
        t_in_section = true;
        for (;;) {
            const auto changed = [&] {
                return generation_.load(std::memory_order_acquire) != seen;
            };
            if (!spin_until(changed, kSpin, kPoll)) {
                std::unique_lock<std::mutex> lock(m_);
                wake_.wait(lock, changed);
            }
            seen = generation_.load(std::memory_order_acquire);
            // Read once: after this worker's increment the caller may already start the next
            // section and change needed_.
            const std::size_t needed = needed_.load(std::memory_order_relaxed);
            if (index >= needed) continue;
            const FpEnv own = FpEnv::current();
            env_.apply();
            drain(next_, fn_, ctx_, chunks_, errors_);
            own.apply();
            if (finished_.fetch_add(1, std::memory_order_acq_rel) + 1 == needed) {
                const std::lock_guard<std::mutex> lock(m_);
                done_.notify_one();
            }
        }
    }

    const unsigned long owner_;
    std::mutex busy_;
    std::mutex m_;
    std::condition_variable wake_;
    std::condition_variable done_;
    std::vector<std::thread> workers_;
    // The current section: written by the caller before generation_ is raised (release), read by
    // the participating workers after they see it (acquire).
    std::atomic<std::uint64_t> generation_{0};
    ChunkFn fn_ = nullptr;
    void* ctx_ = nullptr;
    std::size_t chunks_ = 0;
    std::exception_ptr* errors_ = nullptr;
    FpEnv env_;
    std::atomic<std::size_t> needed_{0};
    std::atomic<std::size_t> finished_{0};
    std::atomic<std::size_t> next_{0};
};

std::atomic<Pool*> g_pool{nullptr};

// The pool of this process. After fork() the parent's pool (whose workers do not exist in the
// child) is dropped without being touched and a new one is made.
Pool& current_pool() {
    const unsigned long pid = current_pid();
    Pool* p = g_pool.load(std::memory_order_acquire);
    while (p == nullptr || p->owner() != pid) {
        auto fresh = std::make_unique<Pool>(pid);
        if (g_pool.compare_exchange_weak(p, fresh.get(), std::memory_order_acq_rel)) {
            p = fresh.release();  // leaked on purpose, as is the parent's
            break;
        }
    }
    return *p;
}

// In a forked child (POSIX): release the provider lock a thread of the parent may have held, drop
// the parent's pool (its workers do not exist here; the object is leaked, never touched) and forget
// the resolved default. The pid checks do the same lazily; this also covers a reused pid.
void on_fork_child() noexcept {
    Settings& s = settings();
    // A parent thread that held the lock may have been in the middle of replacing the provider (a
    // shared_ptr is two words), so the child abandons it: a fresh empty pointer is built over it
    // and the old one is never read or destroyed (leaked, like the parent's pool). The child then
    // uses the default of 1 until a provider is installed again. Atomics only: no allocation in the
    // child.
    if (s.provider_lock.reset_after_fork())
        new (&s.provider) std::shared_ptr<const std::function<std::size_t()>>();
    s.default_threads.store(0, std::memory_order_relaxed);
    g_pool.store(nullptr, std::memory_order_relaxed);
}

std::atomic<bool> g_fork_handler{false};

void register_fork_handler() noexcept {
#if !defined(_WIN32)
    if (!g_fork_handler.load(std::memory_order_acquire) &&
        !g_fork_handler.exchange(true, std::memory_order_acq_rel))
        pthread_atfork(nullptr, nullptr, &on_fork_child);
#endif
}

}  // namespace

std::size_t available_physical_cores() noexcept {
    // An atomic cache, not a function-local static: see SettingsStorage. Two threads may both
    // detect; they get the same value.
    static std::atomic<std::size_t> cores{0};
    std::size_t c = cores.load(std::memory_order_acquire);
    if (c == 0) {
        c = detect_physical_cores();
        cores.store(c, std::memory_order_release);
    }
    return c;
}

void set_num_threads(std::size_t n) {
    if (n == 0) throw std::invalid_argument("the thread count must be at least 1");
    if (n > kMaxThreads) throw std::invalid_argument("the thread count must be at most 1024");
    settings().explicit_threads.store(n, std::memory_order_release);
}

void reset_num_threads() {
    Settings& s = settings();
    s.explicit_threads.store(0, std::memory_order_release);
    s.default_threads.store(0, std::memory_order_release);
}

std::size_t get_num_threads() {
    Settings& s = settings();
    if (const std::size_t n = s.explicit_threads.load(std::memory_order_acquire); n != 0) return n;
    const unsigned long pid = current_pid();
    if (const std::size_t d = s.default_threads.load(std::memory_order_acquire);
        d != 0 && s.default_pid.load(std::memory_order_acquire) == pid)
        return d;
    std::shared_ptr<const std::function<std::size_t()>> provider;
    {
        const std::lock_guard<SpinLock> lock(s.provider_lock);
        provider = s.provider;
    }
    std::size_t value = provider ? (*provider)() : 1;
    value = std::min(std::max<std::size_t>(1, value), kMaxThreads);
    s.default_pid.store(pid, std::memory_order_release);
    s.default_threads.store(value, std::memory_order_release);
    return value;
}

void set_default_provider(std::function<std::size_t()> provider) {
    Settings& s = settings();
    {
        const std::lock_guard<SpinLock> lock(s.provider_lock);
        if (provider)
            s.provider = std::make_shared<const std::function<std::size_t()>>(std::move(provider));
        else
            s.provider.reset();
    }
    s.default_threads.store(0, std::memory_order_release);
}

bool in_parallel_section() noexcept {
    return t_in_section;
}

namespace parallel_detail {

bool run_chunks(std::size_t chunks, std::size_t threads, void (*fn)(void*, std::size_t),
                void* ctx) {
    return current_pool().run(chunks, threads, fn, ctx);
}

}  // namespace parallel_detail

}  // namespace fastpipo::detail
