#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <stdexcept>
#include "../core.h"

#include "shared.cuh"


template<typename T>
__global__ void elementwise_clamp_gpu(T* A, T min, T max, T* C, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        C[idx] = fminf(fmaxf(A[idx], min), max); // take max of A[idx] and min, and min of that output and max
    }
}
// elementwise e^x
__host__ Tensor clamp(Tensor& A, float min, float max) {
    check_device(A);

    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    Tensor C = Tensor(A.shape, GPU, A.req_grad);

    elementwise_clamp_gpu<float><<<blocks, threads>>>(
        A.data(),
        min, max,
        C.data(),
        C.numel
    );

    check_cuda_errors();

    return C;
}