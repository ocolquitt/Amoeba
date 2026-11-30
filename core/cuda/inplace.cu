#include <cuda_runtime.h>
#include <numeric>
#include <stdexcept>
#include "../core.h"

#include "shared.cuh"

template<typename T>
__global__ void inplace_scalar_multiply_gpu(T* A, T scalar, size_t n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        A[tid] *= scalar;
    }
}
__host__ void scalar_multiply_(Tensor& A, float scalar) {
    check_device(A);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    inplace_scalar_multiply_gpu<float><<<blocks, threads>>>(
        A.data(),
        scalar,
        A.numel
    );

    check_cuda_errors();
}


template<typename T>
__global__ void inplace_scalar_add_gpu(T* A, T scalar, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n){
        A[idx] += scalar;
    }
}
__host__ void scalar_add_(Tensor& A, float scalar) {
    check_device(A);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    inplace_scalar_add_gpu<float><<<blocks, threads>>>(
        A.data(),
        scalar,
        A.numel
    );
    check_cuda_errors();
}

template<typename T>
__global__ void inplace_scalar_subtract_gpu(T* A, T scalar, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n){
        A[idx] -= scalar;
    }
}
__host__ void scalar_subtract_(Tensor& A, float scalar) {
    check_device(A);
    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    inplace_scalar_subtract_gpu<float><<<blocks, threads>>>(
        A.data(),
        scalar,
        A.numel
    );

    check_cuda_errors();
}


template<typename T>
__global__ void inplace_elementwise_tensor_subtract_gpu(T* A, T* B,  size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n){
        A[idx] -= B[idx];
    }
}
// temporary for testing SGD
__host__ void tensor_subtract_(Tensor& A, Tensor& B) {
    check_device(A); check_device(B);


    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    inplace_elementwise_tensor_subtract_gpu<float><<<blocks, threads>>>(
        A.data(),
        B.data(),
        A.numel
    );
    check_cuda_errors();
}