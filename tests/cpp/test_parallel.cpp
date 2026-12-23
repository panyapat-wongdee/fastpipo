#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cfenv>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "fastpipo/detail/parallel.hpp"

#if !defined(_WIN32)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#endif

#if defined(__SANITIZE_THREAD__)
#define FASTPIPO_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define FASTPIPO_TEST_TSAN 1
#endif
#endif

namespace fd = fastpipo::detail;

namespace {

// Restores the default thread count when a test ends, whatever it set.
struct ThreadsGuard {
    explicit ThreadsGuard(std::size_t n) { fd::set_num_threads(n); }
    ThreadsGuard(const ThreadsGuard&) = delete;
    ThreadsGuard& operator=(const ThreadsGuard&) = delete;
    ~ThreadsGuard() { fd::reset_num_threads(); }
};

std::vector<std::pair<std::size_t, std::size_t>> chunks_of(std::size_t n, std::size_t min_items) {
    std::mutex m;
    std::vector<std::pair<std::size_t, std::size_t>> out;
    fd::parallel_for(n, min_items, [&](std::size_t b, std::size_t e) {
        const std::lock_guard<std::mutex> lock(m);
        out.emplace_back(b, e);
    });
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

TEST_CASE("parallel_for covers the range exactly once at every thread count") {
    for (const std::size_t threads : {1, 2, 7, 64}) {
        const ThreadsGuard guard(threads);
        for (const std::size_t n : {0, 1, 7, 1000, 1000003}) {
            std::vector<std::atomic<int>> hits(n);
            fd::parallel_for(n, 1, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) hits[i].fetch_add(1, std::memory_order_relaxed);
            });
            std::size_t wrong = 0;
            for (const auto& h : hits) wrong += h.load() != 1 ? 1 : 0;
            INFO("threads " << threads << ", n " << n);
            CHECK(wrong == 0);
        }
    }
}

TEST_CASE("parallel_for splits a range into the same contiguous chunks every time") {
    const ThreadsGuard guard(7);
    const auto first = chunks_of(100000, 10);
    const auto second = chunks_of(100000, 10);
    CHECK(first == second);
    REQUIRE(first.size() > 1);
    CHECK(first.front().first == 0);
    CHECK(first.back().second == 100000);
    for (std::size_t i = 1; i < first.size(); ++i) CHECK(first[i].first == first[i - 1].second);
}

TEST_CASE("parallel_for runs small ranges on the calling thread") {
    const ThreadsGuard guard(8);
    const auto me = std::this_thread::get_id();
    std::vector<std::thread::id> seen;
    fd::parallel_for(99, 50, [&](std::size_t b, std::size_t e) {
        CHECK(b == 0);
        CHECK(e == 99);
        seen.push_back(std::this_thread::get_id());
    });
    REQUIRE(seen.size() == 1);
    CHECK(seen[0] == me);
}

TEST_CASE("a nested parallel_for runs inline on the thread of its chunk") {
    const ThreadsGuard guard(4);
    std::atomic<int> outside_chunk{0};
    std::atomic<int> inner_calls{0};
    std::atomic<int> not_in_section{0};
    fd::parallel_for(64, 1, [&](std::size_t, std::size_t) {
        if (!fd::in_parallel_section()) not_in_section.fetch_add(1);
        const auto mine = std::this_thread::get_id();
        fd::parallel_for(1000, 1, [&](std::size_t b, std::size_t e) {
            inner_calls.fetch_add(1);
            if (std::this_thread::get_id() != mine || b != 0 || e != 1000)
                outside_chunk.fetch_add(1);
        });
    });
    CHECK_FALSE(fd::in_parallel_section());
    CHECK(not_in_section.load() == 0);
    CHECK(outside_chunk.load() == 0);
    CHECK(inner_calls.load() > 1);
}

TEST_CASE("a call that finds the pool busy runs inline and both calls finish") {
    const ThreadsGuard guard(4);
    std::atomic<int> second_ran{0};
    std::atomic<int> second_inline{0};
    std::atomic<std::size_t> outer_items{0};
    fd::parallel_for(64, 1, [&](std::size_t b, std::size_t e) {
        outer_items.fetch_add(e - b);
        if (b != 0) return;
        std::thread other([&] {
            const auto mine = std::this_thread::get_id();
            fd::parallel_for(1000, 1, [&](std::size_t ib, std::size_t ie) {
                second_ran.fetch_add(1);
                if (std::this_thread::get_id() == mine && ib == 0 && ie == 1000)
                    second_inline.fetch_add(1);
            });
        });
        other.join();
    });
    CHECK(outer_items.load() == 64);
    CHECK(second_ran.load() == 1);
    CHECK(second_inline.load() == 1);
}

TEST_CASE("the exception of the lowest failing chunk reaches the caller") {
    const ThreadsGuard guard(7);
    const auto chunks = chunks_of(1000, 1);
    REQUIRE(chunks.size() > 5);
    const std::size_t third = chunks[3].first;
    const std::size_t fifth = chunks[5].first;
    std::atomic<std::size_t> finished{0};
    try {
        fd::parallel_for(1000, 1, [&](std::size_t b, std::size_t e) {
            if (b == fifth) throw std::invalid_argument("chunk " + std::to_string(b));
            if (b == third) throw std::runtime_error("chunk " + std::to_string(b));
            finished.fetch_add(e - b);
        });
        FAIL("no exception");
    } catch (const std::runtime_error& err) {
        CHECK(std::string(err.what()) == "chunk " + std::to_string(third));
    }
    // Every other chunk still ran before the exception was rethrown.
    CHECK(finished.load() ==
          1000 - (chunks[3].second - chunks[3].first) - (chunks[5].second - chunks[5].first));
    // The pool is usable afterwards.
    CHECK(chunks_of(1000, 1) == chunks);
}

TEST_CASE("set_num_threads validates and get_num_threads reports the setting") {
    CHECK_THROWS_AS(fd::set_num_threads(0), std::invalid_argument);
    {
        const ThreadsGuard guard(3);
        CHECK(fd::get_num_threads() == 3);
        fd::set_num_threads(100);
        CHECK(fd::get_num_threads() == 100);
    }
    CHECK(fd::get_num_threads() == 1);  // the default without a provider (v0.21: one thread)
}

TEST_CASE("the default comes from the provider when one is installed") {
    fd::set_default_provider([] { return std::size_t{5}; });
    fd::reset_num_threads();
    CHECK(fd::get_num_threads() == 5);
    fd::set_num_threads(2);
    CHECK(fd::get_num_threads() == 2);
    fd::set_default_provider(nullptr);
    fd::reset_num_threads();
    CHECK(fd::get_num_threads() == 1);
}

TEST_CASE("a provider that throws makes get_num_threads throw, every time") {
    fd::set_default_provider([]() -> std::size_t { throw std::invalid_argument("bad variable"); });
    fd::reset_num_threads();
    CHECK_THROWS_AS(fd::get_num_threads(), std::invalid_argument);
    CHECK_THROWS_AS(fd::get_num_threads(), std::invalid_argument);
    fd::set_default_provider(nullptr);
    fd::reset_num_threads();
    CHECK(fd::get_num_threads() >= 1);
}

TEST_CASE("set_num_threads during a running section leaves that section unchanged") {
    const ThreadsGuard guard(7);
    const auto expected = chunks_of(5000, 1);
    std::mutex m;
    std::vector<std::pair<std::size_t, std::size_t>> got;
    fd::parallel_for(5000, 1, [&](std::size_t b, std::size_t e) {
        if (b == 0) {
            std::thread other([] { fd::set_num_threads(2); });
            other.join();
        }
        const std::lock_guard<std::mutex> lock(m);
        got.emplace_back(b, e);
    });
    std::sort(got.begin(), got.end());
    CHECK(got == expected);
    CHECK(fd::get_num_threads() == 2);
    CHECK(chunks_of(5000, 1).size() < expected.size());
}

TEST_CASE("available_physical_cores reports at least one core") {
    CHECK(fd::available_physical_cores() >= 1);
}

#if !defined(_WIN32) && !defined(FASTPIPO_TEST_TSAN)
TEST_CASE("a forked child can use the pool the parent started") {
    const ThreadsGuard guard(4);
    REQUIRE(chunks_of(1000, 1).size() > 1);  // the parent's workers exist now
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        std::vector<std::atomic<int>> hits(100000);
        fd::parallel_for(hits.size(), 1, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) hits[i].fetch_add(1);
        });
        bool ok = true;
        for (const auto& h : hits) ok = ok && h.load() == 1;
        _exit(ok ? 0 : 1);
    }
    int status = -1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    pid_t done = 0;
    while ((done = waitpid(pid, &status, WNOHANG)) == 0 &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (done == 0) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        FAIL("the child hung");
    }
    REQUIRE(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
}
#endif

TEST_CASE("parallel_chunks announces the chunk count and passes each chunk its index") {
    for (const std::size_t threads : {1, 7}) {
        const ThreadsGuard guard(threads);
        std::size_t announced = 0;
        std::vector<std::pair<std::size_t, std::size_t>> seen;
        std::vector<std::size_t> index_of_begin;
        fd::parallel_chunks(
            10000, 10,
            [&](std::size_t chunks) {
                announced = chunks;
                seen.assign(chunks, {0, 0});
            },
            [&](std::size_t c, std::size_t b, std::size_t e) { seen[c] = {b, e}; });
        INFO("threads " << threads);
        REQUIRE(announced ==
                (threads == 1 ? 1 : fd::parallel_detail::chunk_count(10000, 10, threads)));
        CHECK(seen.front().first == 0);
        CHECK(seen.back().second == 10000);
        for (std::size_t c = 1; c < seen.size(); ++c) CHECK(seen[c].first == seen[c - 1].second);
    }
}

TEST_CASE("planned_threads reports what a section of that size would use") {
    const ThreadsGuard guard(6);
    CHECK(fd::planned_threads(10, 100) == 1);
    CHECK(fd::planned_threads(1000, 100) == 6);
    std::atomic<std::size_t> nested{0};
    fd::parallel_for(64, 1,
                     [&](std::size_t, std::size_t) { nested.store(fd::planned_threads(1000, 1)); });
    CHECK(nested.load() == 1);
}

TEST_CASE("chunks run in the floating-point environment of the caller", "[threads]") {
    const ThreadsGuard guard(4);
    std::vector<float> warm(10000);
    fd::parallel_for(warm.size(), 1, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) warm[i] = static_cast<float>(i);
    });  // the workers exist now, created in round-to-nearest
    const int saved = std::fegetround();
    REQUIRE(std::fesetround(FE_UPWARD) == 0);
    std::vector<float> got(10000), want(10000);
    volatile float three = 3.0f;
    fd::parallel_for(got.size(), 1, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) got[i] = static_cast<float>(i + 1) / three;
    });
    for (std::size_t i = 0; i < want.size(); ++i) want[i] = static_cast<float>(i + 1) / three;
    std::fesetround(saved);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i) differ += got[i] != want[i] ? 1 : 0;
    CHECK(differ == 0);
}

TEST_CASE("set_num_threads rejects counts above the hard limit", "[threads]") {
    CHECK_THROWS_AS(fd::set_num_threads(fd::kMaxThreads + 1), std::invalid_argument);
    const ThreadsGuard guard(fd::kMaxThreads);
    CHECK(fd::get_num_threads() == fd::kMaxThreads);
}

#if !defined(_WIN32) && !defined(FASTPIPO_TEST_TSAN)
TEST_CASE("fork while another thread resolves the default does not hang the child", "[threads]") {
    // The busy thread switches between two providers; the child, which only uses atomics (no
    // allocation after fork() in a multithreaded process), sees one of them. A provider in a
    // shared_ptr behind a lock crashed children on the macOS CI runner (13 Dec 2026).
    fd::set_default_provider([] { return std::size_t{3}; });
    std::atomic<bool> stop{false};
    std::thread busy([&] {
        while (!stop.load()) {
            fd::set_default_provider([] { return std::size_t{3}; });
            (void)fd::get_num_threads();
            fd::set_default_provider([] { return std::size_t{1}; });
            (void)fd::get_num_threads();
        }
    });
    int hung = 0;
    for (int round = 0; round < 200 && hung == 0; ++round) {
        const pid_t pid = fork();
        if (pid == 0) {
            fd::reset_num_threads();
            const std::size_t n = fd::get_num_threads();
            _exit(n == 3 || n == 1 ? 0 : 1);
        }
        int status = -1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        pid_t done = 0;
        while ((done = waitpid(pid, &status, WNOHANG)) == 0 &&
               std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (done == 0) {
            const std::string cmd =
                "gdb -p " + std::to_string(pid) +
                " -batch -ex 'thread apply all bt' 2>&1 | grep -E '^#' | head -30";
            if (std::system(cmd.c_str()) != 0) std::printf("gdb failed\n");
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            ++hung;
        } else {
            CHECK(WIFEXITED(status));
            CHECK(WEXITSTATUS(status) == 0);
        }
    }
    stop.store(true);
    busy.join();
    fd::set_default_provider(nullptr);
    fd::reset_num_threads();
    CHECK(hung == 0);
}
#endif

TEST_CASE("sections of changing width run every item exactly once and return", "[threads]") {
    // A narrow section leaves some workers out. One that was slow to notice it must not take part
    // twice in the next, wider section: the caller then returned too early or never (v0.21 to
    // v0.23).
    const ThreadsGuard guard(8);
    std::atomic<bool> stop{false};
    std::atomic<long> sections{0};
    std::thread watchdog([&] {  // a hang cannot be reported by the thread that hangs
        long last = -1;
        for (int idle = 0; !stop.load();) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const long now = sections.load();
            idle = now == last ? idle + 1 : 0;
            last = now;
            if (idle < 200) continue;
            std::fprintf(stderr, "parallel_for did not return after %ld sections\n", now);
            std::abort();
        }
    });
    long wrong = 0;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (long i = 0; std::chrono::steady_clock::now() < end; ++i) {
        std::vector<std::atomic<int>> hits(i % 2 == 0 ? 32 : 2);
        fd::parallel_for(hits.size(), 1, [&](std::size_t b, std::size_t e) {
            for (; b < e; ++b) hits[b].fetch_add(1, std::memory_order_relaxed);
        });
        for (const auto& h : hits) wrong += h.load(std::memory_order_relaxed) != 1 ? 1 : 0;
        sections.fetch_add(1);
    }
    stop.store(true);
    watchdog.join();
    CHECK(wrong == 0);
}
