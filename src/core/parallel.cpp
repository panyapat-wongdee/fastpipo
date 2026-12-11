// FastPiPo's thread pool (see include/fastpipo/detail/parallel.hpp).

#include "fastpipo/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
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
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>

#include <fstream>
#include <set>
#include <string>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

namespace fastpipo::detail {

namespace {

constexpr std::size_t kDefaultCap = 8;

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
    std::set<std::pair<long, long>> cores;
    bool readable = true;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        ++logical;
        if (!readable) continue;
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        long package = -1;
        long core = -1;
        std::ifstream p(dir + "physical_package_id");
        std::ifstream c(dir + "core_id");
        if (!(p >> package) || !(c >> core)) {
            readable = false;
            continue;
        }
        cores.emplace(package, core);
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
    for (const std::string& dir : {"/sys/fs/cgroup" + path, std::string("/sys/fs/cgroup")}) {
        std::ifstream f(dir + "/cpu.max");
        std::string quota;
        long long period = 0;
        if (f >> quota >> period) {
            if (quota == "max") return 0;
            try {
                return ceil_div(std::stoll(quota), period);
            } catch (const std::exception&) {
                return 0;
            }
        }
    }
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

struct Settings {
    std::atomic<std::size_t> explicit_threads{0};
    std::atomic<std::size_t> default_threads{0};  // 0: not resolved
    std::atomic<unsigned long> default_pid{0};
    std::mutex provider_mutex;  // held only while copying the pointer, never while calling it
    std::shared_ptr<const std::function<std::size_t()>> provider;
};

// Leaked on purpose: nothing is destroyed at exit while a worker or a late call might use it.
Settings& settings() {
    static Settings* s = new Settings();
    return *s;
}

thread_local bool t_in_section = false;

struct SectionFlag {
    SectionFlag() noexcept { t_in_section = true; }
    SectionFlag(const SectionFlag&) = delete;
    SectionFlag& operator=(const SectionFlag&) = delete;
    ~SectionFlag() { t_in_section = false; }
};

using ChunkFn = void (*)(void*, std::size_t);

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
        {
            const std::lock_guard<std::mutex> lock(m_);
            fn_ = fn;
            ctx_ = ctx;
            chunks_ = chunks;
            errors_ = errors.data();
            needed_ = workers;
            finished_ = 0;
            next_.store(0, std::memory_order_relaxed);
            ++generation_;
        }
        if (workers > 0) wake_.notify_all();
        {
            const SectionFlag flag;
            drain(next_, fn, ctx, chunks, errors.data());
        }
        {
            std::unique_lock<std::mutex> lock(m_);
            done_.wait(lock, [&] { return finished_ == needed_; });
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
            unsigned long seen = 0;
            {
                const std::lock_guard<std::mutex> lock(m_);
                seen = generation_;
            }
            try {
                const std::size_t index = workers_.size();
                workers_.emplace_back([this, index, seen] { work(index, seen); });
            } catch (const std::system_error&) {
                break;
            }
        }
        return std::min(wanted, workers_.size());
    }

    void work(std::size_t index, unsigned long seen) {
        t_in_section = true;
        for (;;) {
            ChunkFn fn = nullptr;
            void* ctx = nullptr;
            std::size_t chunks = 0;
            std::exception_ptr* errors = nullptr;
            {
                std::unique_lock<std::mutex> lock(m_);
                wake_.wait(lock, [&] { return generation_ != seen; });
                seen = generation_;
                if (index >= needed_) continue;
                fn = fn_;
                ctx = ctx_;
                chunks = chunks_;
                errors = errors_;
            }
            drain(next_, fn, ctx, chunks, errors);
            {
                const std::lock_guard<std::mutex> lock(m_);
                if (++finished_ == needed_) done_.notify_one();
            }
        }
    }

    const unsigned long owner_;
    std::mutex busy_;
    std::mutex m_;
    std::condition_variable wake_;
    std::condition_variable done_;
    std::vector<std::thread> workers_;
    // The current section, guarded by m_ (next_ is the shared chunk counter).
    unsigned long generation_ = 0;
    ChunkFn fn_ = nullptr;
    void* ctx_ = nullptr;
    std::size_t chunks_ = 0;
    std::exception_ptr* errors_ = nullptr;
    std::size_t needed_ = 0;
    std::size_t finished_ = 0;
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

}  // namespace

std::size_t available_physical_cores() noexcept {
    static const std::size_t cores = detect_physical_cores();
    return cores;
}

void set_num_threads(std::size_t n) {
    if (n == 0) throw std::invalid_argument("the thread count must be at least 1");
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
        const std::lock_guard<std::mutex> lock(s.provider_mutex);
        provider = s.provider;
    }
    std::size_t value =
        provider ? (*provider)() : std::min(available_physical_cores(), kDefaultCap);
    value = std::max<std::size_t>(1, value);
    s.default_pid.store(pid, std::memory_order_release);
    s.default_threads.store(value, std::memory_order_release);
    return value;
}

void set_default_provider(std::function<std::size_t()> provider) {
    Settings& s = settings();
    {
        const std::lock_guard<std::mutex> lock(s.provider_mutex);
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
