cmake_minimum_required(VERSION 3.16)
project(arbitrage_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# pip install pybind11, then:
#   cmake -S cpp -B cpp/build -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
#   cmake --build cpp/build --config Release
find_package(pybind11 REQUIRED)

pybind11_add_module(arbitrage_cpp binding.cpp spread.cpp)
