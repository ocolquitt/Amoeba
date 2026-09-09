#include <cuda_runtime.h>
#include <numeric>
#include "../core.h"
#include "shared.cuh"

template<typename T>
__global__ void ReLU_gpu(T* A, T* Out, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        Out[idx] = A[idx] > 0 ? A[idx] : 0;
    }
}
__host__ Tensor ReLU(Tensor& A) {
    check_device(A);

    Tensor Out = Tensor(A.shape, GPU, A.req_grad);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;


    ReLU_gpu<float><<<blocks, threads>>>(
        A.data(),
        Out.data(),
        A.numel
    );
    check_cuda_errors();

    return Out;
}


template<typename T>
__global__ void ReLU_backward_gpu(T* Out, T* dA, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        dA[idx] = Out[idx] > 0 ? 1 : 0;
    }
}
__host__ Tensor ReLU_backward(Tensor& Out) {
    check_device(Out);
    Tensor dA = Tensor(Out.shape, GPU, false);

    const int threads = 256;
    const int blocks = (Out.numel + threads - 1) / threads;

    ReLU_backward_gpu<float><<<blocks, threads>>>(
        Out.data(),
        dA.data(),
        Out.numel
    );
    check_cuda_errors();

    return dA;
}
