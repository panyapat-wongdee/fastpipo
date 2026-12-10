cmake_minimum_required(VERSION 3.26)
project(fastpipo_consumer LANGUAGES CXX)

find_package(fastpipo 0.19 CONFIG REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE fastpipo::fastpipo)

# The floating-point flag travels with the target: a consumer that instantiates the header templates
# must not contract to FMA either.
get_target_property(_opts fastpipo::fastpipo INTERFACE_COMPILE_OPTIONS)
if(MSVC)
  set(_flag "/fp:precise")
else()
  set(_flag "-ffp-contract=off")
endif()
if(NOT _opts OR NOT "${_opts}" MATCHES "${_flag}")
  message(FATAL_ERROR "fastpipo::fastpipo does not export ${_flag} (INTERFACE_COMPILE_OPTIONS: '${_opts}')")
endif()

enable_testing()
add_test(NAME consumer COMMAND consumer)
