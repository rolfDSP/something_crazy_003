cmake_minimum_required(VERSION 3.24)
project(nn_cuda_classifier LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(nn_classifier src/main.cu)
target_link_libraries(nn_classifier PRIVATE CUDA::cublas)
