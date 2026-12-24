#pragma once

// Internal: rows ordered by one floating-point value (v0.24).
//
// Every merge starts by sorting its boxes by score. A comparison sort reads the scores through the
// row ids and mispredicts most of its branches; here the value becomes an unsigned key that is
// sorted next to its position with a byte-wise radix sort, and the tie rule of the caller is only
// asked about rows with the same value. The result is the one of a comparison sort.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace fastpipo::detail {

template <typename T>
using SortKey = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

// Unsigned keys in the order of the values, both zeros equal. `v` must not be NaN.
template <typename T>
SortKey<T> ascending_key(T v) {
    using K = SortKey<T>;
    constexpr K kSign = K{1} << (8 * sizeof(K) - 1);
    if (v == T(0)) v = T(0);
    K bits;
    std::memcpy(&bits, &v, sizeof bits);
    return (bits & kSign) ? static_cast<K>(~bits) : static_cast<K>(bits | kSign);
}

template <typename K>
struct KeyedRow {
    K key;
    std::uint32_t at;
};

// Sorts by key, equal keys by `at`, which must ascend in the input.
template <typename K>
void sort_keyed(std::vector<KeyedRow<K>>& rows) {
    const std::size_t n = rows.size();
    // below, the counters cost more than the comparisons
    constexpr std::size_t kRadixMin = sizeof(K) == 4 ? 32 : 64;
    if (n < kRadixMin) {
        std::sort(rows.begin(), rows.end(), [](const KeyedRow<K>& a, const KeyedRow<K>& b) {
            return a.key != b.key ? a.key < b.key : a.at < b.at;
        });
        return;
    }
    std::array<std::array<std::uint32_t, 256>, sizeof(K)> counts{};
    for (const KeyedRow<K>& r : rows)
        for (std::size_t d = 0; d < sizeof(K); ++d) ++counts[d][(r.key >> (8 * d)) & 255];
    std::vector<KeyedRow<K>> buffer(n);
    for (std::size_t d = 0; d < sizeof(K); ++d) {
        auto& next = counts[d];
        if (next[(rows[0].key >> (8 * d)) & 255] == n) continue;  // one value of this byte
        std::uint32_t sum = 0;
        for (std::uint32_t& c : next) {
            const std::uint32_t count = c;
            c = sum;
            sum += count;
        }
        for (const KeyedRow<K>& r : rows) buffer[next[(r.key >> (8 * d)) & 255]++] = r;
        rows.swap(buffer);
    }
}

// The keyed rows 0..n-1 of value(i), descending unless `ascending`, equal values in input order.
template <typename T, typename Value>
std::vector<KeyedRow<SortKey<T>>> keyed_rows(std::size_t n, Value&& value, bool ascending) {
    using K = SortKey<T>;
    std::vector<KeyedRow<K>> rows(n);
    for (std::size_t i = 0; i < n; ++i) {
        const K key = ascending_key<T>(value(i));
        rows[i] = {ascending ? key : static_cast<K>(~key), static_cast<std::uint32_t>(i)};
    }
    sort_keyed(rows);
    return rows;
}

// Positions 0..n-1 by descending (or ascending) value(i), equal values in input order: the result
// of a stable sort. No value may be NaN; n is below 2^32.
template <typename T, typename Value>
std::vector<std::uint32_t> stable_score_order(std::size_t n, Value&& value,
                                              bool ascending = false) {
    const auto rows = keyed_rows<T>(n, value, ascending);
    std::vector<std::uint32_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = rows[i].at;
    return order;
}

// Sorts the row ids in `ids` by `rank`, a strict total order that puts the higher scores[id] first
// and may look at anything else for equal scores. Returns false, with `ids` unchanged, when more
// than `max_tied` rows share their score with another one. No score may be NaN.
template <typename T, typename Rank>
bool order_by_score(std::vector<std::int64_t>& ids, const T* scores, Rank&& rank,
                    std::size_t max_tied) {
    const std::size_t n = ids.size();
    constexpr std::size_t kKeyedMin = 24;
    if (n < kKeyedMin || n > std::numeric_limits<std::uint32_t>::max()) {
        std::sort(ids.begin(), ids.end(), rank);
        return true;
    }
    const auto rows = keyed_rows<T>(
        n, [&](std::size_t i) { return scores[static_cast<std::size_t>(ids[i])]; }, false);
    const auto run_end = [&](std::size_t i) {
        std::size_t j = i + 1;
        while (j < n && rows[j].key == rows[i].key) ++j;
        return j;
    };
    if (max_tied < n) {
        std::size_t tied = 0;
        for (std::size_t i = 0, j; i < n; i = j) {
            j = run_end(i);
            if (j - i > 1) tied += j - i;
        }
        if (tied > max_tied) return false;
    }
    std::vector<std::int64_t> sorted(n);
    for (std::size_t i = 0; i < n; ++i) sorted[i] = ids[rows[i].at];
    for (std::size_t i = 0, j; i < n; i = j) {
        j = run_end(i);
        if (j - i > 1)
            std::sort(sorted.begin() + static_cast<std::ptrdiff_t>(i),
                      sorted.begin() + static_cast<std::ptrdiff_t>(j), rank);
    }
    ids.swap(sorted);
    return true;
}

}  // namespace fastpipo::detail
