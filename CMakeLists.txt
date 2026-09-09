cmake_minimum_required(VERSION 4.2)

project(Amoeba LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)

set(CMAKE_CUDA_ARCHITECTURES native)
set(CUDAToolkit_ROOT /opt/cuda)

find_package(CUDAToolkit REQUIRED)

add_executable(Amoeba
        main.cpp
        core/init.h
        core/init.cu
        core/core.h
        core/cuda/matul.cu
        core/cuda/shared.cuh
        core/cuda/multiply.cu
        core/cuda/relu.cu
        core/cuda/addition.cu
        env/env.cpp
        env/env.h
        core/cpp/utils.cpp
        core/tensor.cpp
        core/cuda/inplace.cu
        core/cuda/subtraction.cu
        core/cpp/io.cpp
        core/graph/graph.cpp
        core/cuda/exponents.cu
        core/cuda/numerical.cu
        core/cuda/probability.cu
        core/cuda/division.cu
        core/graph/optim.cpp
)

target_link_libraries(Amoeba PRIVATE CUDA::cudart)
