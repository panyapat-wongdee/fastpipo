# Using the C++ library

The core has no Python dependency. Install it with CMake and link the exported target:

```bash
cmake -S . -B build -DFASTPIPO_BUILD_PYTHON=OFF
cmake --build build
cmake --install build --prefix /path/to/prefix
```

```cmake
find_package(fastpipo 0.13 CONFIG REQUIRED)   # 0.x: a request for 0.13 accepts 0.13.x only
target_link_libraries(app PRIVATE fastpipo::fastpipo)
```

```cpp
#include "fastpipo/merge.hpp"
// fastpipo::merge<fastpipo::HbbGeometry<float>, float>(boxes, scores, class_ids, n, options);
```

The target carries `-ffp-contract=off` (`/fp:precise` on MSVC) as a public compile option. Keep it: the geometry
classes are header templates, and a fused multiply-add in your own instantiation would change the bits that the golden
tests pin. `tests/cmake/consumer/` is a complete example and runs in CI.
