cmake_minimum_required(VERSION 3.16)
project(ocs_neural_kv_continuity VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(ocs_kv_continuity STATIC
    src/02_portable_kv_continuity_ops.cpp
)
target_include_directories(ocs_kv_continuity PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(ocs_kv_continuity PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)
