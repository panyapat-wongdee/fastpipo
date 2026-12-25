# Using the C++ library

The core has no Python dependency. Install it with CMake and link the exported target:

```bash
cmake -S . -B build -DFASTPIPO_BUILD_PYTHON=OFF
cmake --build build
cmake --install build --prefix /path/to/prefix
```

```cmake
find_package(fastpipo 0.25 CONFIG REQUIRED)   # 0.x: a request for 0.25 accepts 0.25.x only
target_link_libraries(app PRIVATE fastpipo::fastpipo)
```

```cpp
#include <vector>

#include "fastpipo/merge.hpp"

// Greedy NMM with SAHI's rule (IoS 0.5) on three float boxes, xyxy, one class.
const std::vector<float> boxes = {0, 0, 10, 10, 1, 1, 11, 11, 50, 50, 60, 60};
const std::vector<float> scores = {0.9f, 0.8f, 0.7f};
fastpipo::MergeOptions options;
options.method = fastpipo::Method::GreedyNmm;
options.semantics = fastpipo::Semantics::Sahi;
options.metric = fastpipo::Metric::IoS;
options.threshold = 0.5;
options.class_agnostic = true;
const auto r = fastpipo::merge<fastpipo::HbbGeometry<float>, float>(boxes.data(), scores.data(), nullptr,
                                                                     scores.size(), options);
// r.keep == {0, 2}; r.boxes holds the merged boxes, r.scores their scores
```

`merge` is instantiated for `HbbGeometry` and `ObbGeometry` with `float` and `double`
([`include/fastpipo/merge.hpp`](../../include/fastpipo/merge.hpp) lists what each supports). The
[API stability policy](../../CONTRIBUTING.md#api-stability) covers the Python package; for the C++ target,
`find_package` accepts only the same 0.Y release.

The target carries `-ffp-contract=off` (`/fp:precise` on MSVC) as a public compile option. Keep it: the geometry
classes are header templates, and a fused multiply-add in your own instantiation would change the bits that the golden
tests pin. [`tests/cmake/consumer/`](../../tests/cmake/consumer/) is a complete example and runs in CI.
