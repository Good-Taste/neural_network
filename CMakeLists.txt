cmake_minimum_required(VERSION 3.10)
project(deep_learning)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

add_executable(test
    src/main.c
    src/matrix.c
    src/netTool.c
    src/ioTool.c
)

target_include_directories(test PRIVATE include)