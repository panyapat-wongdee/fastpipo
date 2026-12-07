// Builds against an installed FastPiPo core and runs one greedy NMM (sahi semantics, IoS 0.5).
#include <cstdio>
#include <vector>

#include "fastpipo/merge.hpp"

int main() {
    // A and B overlap (IoS 0.81), C is far away.
    const std::vector<float> boxes = {0, 0, 10, 10, 1, 1, 11, 11, 50, 50, 60, 60};
    const std::vector<float> scores = {0.9f, 0.8f, 0.7f};
    fastpipo::MergeOptions options;
    options.method = fastpipo::Method::GreedyNmm;
    options.semantics = fastpipo::Semantics::Sahi;
    options.metric = fastpipo::Metric::IoS;
    options.threshold = 0.5;
    options.class_agnostic = true;
    const auto r = fastpipo::merge<fastpipo::HbbGeometry<float>, float>(boxes.data(), scores.data(),
                                                                         nullptr, scores.size(),
                                                                         options);
    const bool ok = r.keep.size() == 2 && r.keep[0] == 0 && r.keep[1] == 2 && r.boxes[0] == 0.0f &&
                    r.boxes[1] == 0.0f && r.boxes[2] == 11.0f && r.boxes[3] == 11.0f &&
                    r.scores[0] == 0.9f;
    std::printf("%s\n", ok ? "consumer ok" : "consumer FAILED");
    return ok ? 0 : 1;
}
