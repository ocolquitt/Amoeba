#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <stdexcept>
#include "../core.h"

#include "shared.cuh"


template<typename T>
__global__ void elementwise_exponential_gpu(T* A, T* C, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        C[idx] = exp(A[idx]);
    }
}
// elementwise e^x
__host__ Tensor exp(Tensor& A) {
    check_device(A);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    Tensor C = Tensor(A.shape, GPU, A.req_grad);

    elementwise_exponential_gpu<float><<<blocks, threads>>>(
        A.data(),
        C.data(),
        C.numel
    );

    check_cuda_errors();

    return C;
}


template<typename T>
__global__ void elementwise_power_gpu(T* A, T scalar_exp, T* C, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        C[idx] = pow(A[idx], scalar_exp);
    }
}
// elementwise x^a
__host__ Tensor pow(Tensor& A, float scalar_exp) {
    check_device(A);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    Tensor C = Tensor(A.shape, GPU, A.req_grad);

    elementwise_power_gpu<float><<<blocks, threads>>>(
        A.data(),
        scalar_exp,
        C.data(),
        C.numel
    );

    check_cuda_errors();

    return C;
}

template<typename T>
__global__ void elementwise_power_backward_gpu(T* Out, T scalar_exp, T* dA, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        dA[idx] = scalar_exp * powf(Out[idx], scalar_exp-1);
    }
}
__host__ Tensor pow_backward(Tensor& Out, float scalar_exp) {
    check_device(Out);

    const int threads = 256;
    const int blocks = (Out.numel + threads - 1) / threads;

    Tensor dA = Tensor(Out.shape, GPU, false);

    elementwise_power_backward_gpu<float><<<blocks, threads>>>(
        Out.data(),
        scalar_exp,
        dA.data(),
        Out.numel
    );
    check_cuda_errors();

    return dA;
}


template<typename T>
__global__ void elementwise_sqrt_gpu(T* A, T* C, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        C[idx] = sqrt(A[idx]);
    }
}
// elementwise √x
__host__ Tensor sqrt(Tensor& A) {
    check_device(A);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    Tensor C = Tensor(A.shape, GPU, A.req_grad);

    elementwise_sqrt_gpu<float><<<blocks, threads>>>(
        A.data(),
        C.data(),
        C.numel
    );

    check_cuda_errors();

    return C;
}