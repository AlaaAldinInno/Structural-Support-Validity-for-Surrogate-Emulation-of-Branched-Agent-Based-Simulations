cmake_minimum_required(VERSION 3.16)

project(sgnn_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(sgnn_runner
    cpp/sgnn_runner.cpp
)

if(MSVC)
    target_compile_options(sgnn_runner PRIVATE /W4)
else()
    target_compile_options(sgnn_runner PRIVATE -Wall -Wextra -Wpedantic)
endif()
