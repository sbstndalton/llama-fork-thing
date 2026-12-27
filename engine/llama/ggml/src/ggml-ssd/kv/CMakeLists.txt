# SPDX-License-Identifier: MIT
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(ggml_ssd_kv LANGUAGES CXX)
endif()

find_package(Threads REQUIRED)

add_library(ggml-ssd-kv STATIC
    mflashkv_slab.cpp
    kv_prefix_index.cpp
    kv_checkpoint_bridge.cpp
    seq_cache_adapter.cpp
)
set_target_properties(ggml-ssd-kv PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(ggml-ssd-kv PUBLIC cxx_std_17)
target_include_directories(ggml-ssd-kv PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ggml-ssd-kv PUBLIC Threads::Threads)
if (NOT MSVC)
    target_compile_options(ggml-ssd-kv PRIVATE -Wall -Wextra)
endif()

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR LLAMA_BUILD_TESTS)
    add_executable(test-mflashkv-cold-spill test_mflashkv_cold_spill.cpp)
    target_compile_features(test-mflashkv-cold-spill PRIVATE cxx_std_17)
    target_link_libraries(test-mflashkv-cold-spill PRIVATE ggml-ssd-kv)
    if (NOT MSVC)
        target_compile_options(test-mflashkv-cold-spill PRIVATE -Wall -Wextra)
    endif()
endif()
