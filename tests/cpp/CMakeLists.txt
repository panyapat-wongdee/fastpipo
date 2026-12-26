include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.16.1)
FetchContent_MakeAvailable(Catch2)

add_executable(fastpipo_tests test_hbb.cpp test_grid.cpp test_merge.cpp test_obb.cpp test_soft_nms.cpp test_fusion.cpp test_eb_polygon.cpp test_oriented_fusion.cpp test_fusion_nd.cpp test_pack.cpp test_masks.cpp test_checks.cpp test_cpu.cpp test_tv_nms.cpp test_scores.cpp test_oks_nms.cpp test_heatmaps.cpp test_pose.cpp test_rtmlib_nms.cpp test_tile_fragments.cpp test_parallel.cpp test_near_pairs.cpp test_pairwise.cpp test_tile_maps.cpp test_threads_fusion.cpp test_threads_masks.cpp test_threads_decode.cpp test_score_order.cpp test_row_tools.cpp)
target_link_libraries(fastpipo_tests PRIVATE fastpipo::fastpipo Catch2::Catch2WithMain)
target_include_directories(fastpipo_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_compile_options(fastpipo_tests PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>)

list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch)
catch_discover_tests(fastpipo_tests)
