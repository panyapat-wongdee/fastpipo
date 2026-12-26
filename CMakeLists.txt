cmake_minimum_required(VERSION 3.26)
project(fastpipo VERSION 0.25.0 LANGUAGES CXX)

include(GNUInstallDirs)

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
  src/core/sv_fusion.cpp
  src/core/fusion_nd.cpp
  src/core/oriented_fusion.cpp
  src/core/pack.cpp
  src/core/masks.cpp
  src/core/scores.cpp
  src/core/tv_nms.cpp
  src/core/oks_nms.cpp
  src/core/heatmaps.cpp
  src/core/pose.cpp
  src/core/rtmlib_nms.cpp
  src/core/tile_fragments.cpp
  src/core/tile_maps.cpp
  src/core/near_pairs.cpp
  src/core/row_tools.cpp
  src/core/parallel.cpp
  src/core/pairwise.cpp
)
add_library(fastpipo::fastpipo ALIAS fastpipo)
target_include_directories(fastpipo PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(fastpipo PUBLIC cxx_std_17)
# v0.21: the thread pool (include/fastpipo/detail/parallel.hpp) needs the platform's thread library.
find_package(Threads REQUIRED)
target_link_libraries(fastpipo PUBLIC Threads::Threads)
# The Debug library gets a "d" postfix: on multi-config generators (MSVC) Release and Debug are installed into one
# prefix and must not overwrite each other (the runtime libraries differ, so mixing them fails to link).
set_target_properties(fastpipo PROPERTIES POSITION_INDEPENDENT_CODE ON DEBUG_POSTFIX d)

# Results must not depend on FMA availability: no contraction, no fast-math. The flag is PUBLIC
# because the geometry classes are header templates: the Python module and the tests instantiate
# them too, and a fused multiply-add there would change the bits of the supervision-exact OBB
# overlap (the linker keeps one of several identical inline copies).
if(MSVC)
  target_compile_options(fastpipo PUBLIC /fp:precise)
  target_compile_options(fastpipo PRIVATE /W4)
  # v0.21: the pool's std::mutex objects. VS 2022 17.10 made the mutex constructor constexpr, and
  # such a mutex crashes in lock() when an older msvcp140.dll is already loaded in the process (a
  # common case in Python, where another package may load it first). The macro keeps the old
  # constructor.
  target_compile_definitions(fastpipo PRIVATE _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
else()
  target_compile_options(fastpipo PUBLIC -ffp-contract=off)
  target_compile_options(fastpipo PRIVATE -Wall -Wextra)
endif()

# CI turns warnings into errors on the core library only (never on the tests or the extension).
option(FASTPIPO_WARNINGS_AS_ERRORS "Treat warnings in the core library as errors" OFF)
if(FASTPIPO_WARNINGS_AS_ERRORS)
  target_compile_options(fastpipo PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/WX,-Werror>)
endif()

option(FASTPIPO_BUILD_TESTS "Build the C++ unit tests (fetches Catch2)" OFF)
option(FASTPIPO_BUILD_PYTHON "Build the Python extension" ON)

if(FASTPIPO_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()

# ---- install rules for C++ users (find_package(fastpipo)); the Python build never enables them ----
if(PROJECT_IS_TOP_LEVEL AND NOT FASTPIPO_BUILD_PYTHON)
  set(_fastpipo_install_default ON)
else()
  set(_fastpipo_install_default OFF)
endif()
option(FASTPIPO_INSTALL "Install the C++ library, headers and CMake package" ${_fastpipo_install_default})

if(FASTPIPO_INSTALL)
  include(CMakePackageConfigHelpers)
  set(FASTPIPO_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/fastpipo")

  install(TARGETS fastpipo EXPORT fastpipoTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY include/fastpipo DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT fastpipoTargets
    NAMESPACE fastpipo::
    DESTINATION ${FASTPIPO_INSTALL_CMAKEDIR})

  configure_package_config_file(
    cmake/fastpipoConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/fastpipoConfig.cmake"
    INSTALL_DESTINATION ${FASTPIPO_INSTALL_CMAKEDIR})
  # 0.x: the API may change between minor versions, so a request for 0.13 accepts 0.13.x only.
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/fastpipoConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/fastpipoConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/fastpipoConfigVersion.cmake"
    DESTINATION ${FASTPIPO_INSTALL_CMAKEDIR})
endif()

if(NOT FASTPIPO_BUILD_PYTHON)
  return()
endif()

# ---- Python extension ----
find_package(Python 3.11 COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)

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

# Type stub of the extension, shipped next to it (`py.typed` marks the package as typed). The stub is
# generated by importing the freshly built module on its own, so the build needs no NumPy.
nanobind_add_stub(
  _core_stub
  MODULE _core
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/_core.pyi"
  PYTHON_PATH "$<TARGET_FILE_DIR:_core>"
  DEPENDS _core)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_core.pyi" DESTINATION fastpipo)
