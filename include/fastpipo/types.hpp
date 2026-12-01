#pragma once

#include <cstdint>
#include <vector>

namespace fastpipo {

enum class Metric { IoU, IoS };

// Which merging algorithm runs (phase 1 candidate selection).
enum class Method { Nms, GreedyNmm, Nmm };

// Which reference library's behavior is reproduced. See
// docs/semantics.md.
enum class Semantics { Sahi, Supervision };

// Auto uses the grid when threshold > 0 and the bucket has at least 64 boxes, and brute force
// otherwise. Grid forces the grid.
// Grid with threshold <= 0 falls back to brute force, because every pair matches.
enum class PairSearch { Auto, Grid, BruteForce };

struct MergeOptions {
    Method method = Method::GreedyNmm;
    Semantics semantics = Semantics::Sahi;
    Metric metric = Metric::IoS;
    double threshold = 0.5;
    bool class_agnostic = false;
    PairSearch pair_search = PairSearch::Auto;
    // Transitive NMM (sahi) only. true: SAHI 0.14.1, phase 2 re-checks each member against the
    // grown keeper box and drops it on no match. false: SAHI PR #1524, every member merges.
    bool recheck_members = true;
};

template <typename T>
struct MergeResult {
    std::vector<T> boxes;                 // K * 4, merged boxes in output order
    std::vector<T> scores;                // K
    std::vector<std::int64_t> class_ids;  // K
    std::vector<std::int64_t> keep;       // K, input index of each keeper
    std::vector<std::int64_t> indptr;     // K + 1
    std::vector<std::int64_t> indices;    // phase 1 members (input indices): rank order for NMS
                                          // and greedy NMM, claim order for NMM
    std::vector<std::uint8_t> merged;     // same length as indices
    // Filled only when merge() gets phase 2 inputs (Phase2Input): output boxes and scores computed
    // from those float64 values, as SAHI computes them from ObjectPrediction coordinates.
    std::vector<double> boxes64;   // K * 4
    std::vector<double> scores64;  // K
};

// Optional float64 values for sahi phase 2 and the output, in input order (n * 4 and n). SAHI
// decides matches in phase 1 on float32 copies of ObjectPrediction coordinates, then grows boxes,
// re-checks members and picks scores and classes from the float64 coordinates and scores. Passing
// those values here (with float32-rounded `boxes`/`scores` for phase 1) reproduces SAHI bit for
// bit.
struct Phase2Input {
    const double* boxes = nullptr;
    const double* scores = nullptr;
};

// Source-compatible name from the spike.
template <typename T>
using GreedyNmmResult = MergeResult<T>;

}  // namespace fastpipo
