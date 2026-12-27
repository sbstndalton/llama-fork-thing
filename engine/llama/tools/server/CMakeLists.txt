include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-storage.cpp
    server-storage.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Haiku")
    target_link_libraries(${TARGET} PUBLIC network)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)
if (UNIX AND TARGET ggml-ssd-kv)
    target_link_libraries(${TARGET} PUBLIC ggml-ssd-kv)
    target_compile_definitions(${TARGET} PUBLIC LLAMA_SERVER_HAS_SSD_KV=1)
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (LLAMA_BUILD_TESTS)
    add_executable(test-up2-unsloth-pins ../../tests/test-up2-unsloth-pins.cpp)
    target_compile_features(test-up2-unsloth-pins PRIVATE cxx_std_17)
    target_include_directories(test-up2-unsloth-pins PRIVATE ../../src ../../src/models ../../common .)
    target_link_libraries(test-up2-unsloth-pins PRIVATE server-context llama-common llama ggml)
    add_test(NAME test-up2-unsloth-pins COMMAND test-up2-unsloth-pins)
    set_property(TEST test-up2-unsloth-pins PROPERTY LABELS "main")

    add_executable(test-live-metrics ../../tests/test-live-metrics.cpp)
    target_compile_features(test-live-metrics PRIVATE cxx_std_17)
    target_include_directories(test-live-metrics PRIVATE ../../src ../../src/models ../../common .)
    target_link_libraries(test-live-metrics PRIVATE server-context llama-common llama ggml)
    add_test(NAME test-live-metrics COMMAND test-live-metrics)
    set_property(TEST test-live-metrics PROPERTY LABELS "main")
endif()

if (LLAMA_BUILD_TESTS AND UNIX AND TARGET ggml-ssd-kv)
    add_executable(test-ssd-kv-cold-spill test-ssd-kv-cold-spill.cpp)
    target_link_libraries(test-ssd-kv-cold-spill PRIVATE server-context ggml-ssd-kv)
    target_compile_features(test-ssd-kv-cold-spill PRIVATE cxx_std_17)
    add_test(NAME test-mflashkv-cold-spill COMMAND test-mflashkv-cold-spill)
    set_tests_properties(test-mflashkv-cold-spill PROPERTIES LABELS "main")
    add_test(NAME test-ssd-kv-cold-spill COMMAND test-ssd-kv-cold-spill)
    set_tests_properties(test-ssd-kv-cold-spill PROPERTIES LABELS "main")
    if (NOT GGML_SYCL)
        add_test(NAME test-ssd-kv-cold-spill-model
            COMMAND test-ssd-kv-cold-spill --model "${CMAKE_BINARY_DIR}/tests/test-speculative-models/target/llama-dense.gguf")
        set_tests_properties(test-ssd-kv-cold-spill-model PROPERTIES
            LABELS "main"
            FIXTURES_REQUIRED speculative-model)
    endif()
endif()
