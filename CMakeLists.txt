cmake_minimum_required(VERSION 3.20)
project(fastpipo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- core library (no Python dependencies) ----
add_library(fastpipo STATIC
  src/core/merge.cpp
  src/core/soft_nms.cpp
  src/core/fusion.cpp
  src/core/fusion_nd.cpp
  src/core/oriented_fusion.cpp
  src/core/pack.cpp
  src/core/masks.cpp
)
add_library(fastpipo::fastpipo ALIAS fastpipo)
target_include_directories(fastpipo PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(fastpipo PUBLIC cxx_std_17)
set_target_properties(fastpipo PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Results must not depend on FMA availability: no contraction, no fast-math. The flag is PUBLIC
# because the geometry classes are header templates: the Python module and the tests instantiate
# them too, and a fused multiply-add there would change the bits of the supervision-exact OBB
# overlap (the linker keeps one of several identical inline copies).
if(MSVC)
  target_compile_options(fastpipo PUBLIC /fp:precise)
else()
  target_compile_options(fastpipo PUBLIC -ffp-contract=off)
  target_compile_options(fastpipo PRIVATE -Wall -Wextra)
endif()

option(FASTPIPO_BUILD_TESTS "Build the C++ unit tests (fetches Catch2)" OFF)
option(FASTPIPO_BUILD_PYTHON "Build the Python extension" ON)

if(FASTPIPO_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()

if(NOT FASTPIPO_BUILD_PYTHON)
  return()
endif()

# ---- Python extension ----
set(_fpp_py_components Interpreter Development.Module)
if(NOT CMAKE_VERSION VERSION_LESS 3.26)
  list(APPEND _fpp_py_components Development.SABIModule)
endif()
find_package(Python 3.10 COMPONENTS ${_fpp_py_components} REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT
  RESULT_VARIABLE _nb_result)
if(NOT _nb_result EQUAL 0)
  message(FATAL_ERROR "nanobind not found for ${Python_EXECUTABLE}")
endif()
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core STABLE_ABI NB_STATIC src/bindings/module.cpp)
target_link_libraries(_core PRIVATE fastpipo::fastpipo)
install(TARGETS _core LIBRARY DESTINATION fastpipo)
