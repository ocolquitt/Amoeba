#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <stdexcept>
#include "../core.h"

#include "shared.cuh"


template<typename T>
__global__ void elementwise_natural_logarithm_gpu(T* A, T* C, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        C[idx] = logf(A[idx]);
    }
}
// elementwise ln(x)
__host__ Tensor log(Tensor& A) {
    check_device(A);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    Tensor C = Tensor(A.shape, GPU, A.req_grad);

    elementwise_natural_logarithm_gpu<float><<<blocks, threads>>>(
        A.data(),
        C.data(),
        C.numel
    );

    check_cuda_errors();

    return C;
}


template<typename T>
__global__ void log_backward_gpu(T* Out, T* dA, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        dA[idx] = 1 / Out[idx] ;
    }
}
__host__ Tensor log_backward(Tensor& Out) {
    check_device(Out);

    const int threads = 256;
    const int blocks = (Out.numel + threads - 1) / threads;

    Tensor dA = Tensor(Out.shape, GPU, false);

    log_backward_gpu<float><<<blocks, threads>>>(
        Out.data(),
        dA.data(),
        Out.numel
    );
    check_cuda_errors();

    return dA;
}