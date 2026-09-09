#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <random>
#include <iostream>
#include "init.h"

#include "core.h"
#include "cuda/shared.cuh"


__global__ void randint_gpu(float* data, int lower, int upper, size_t n, unsigned long seed) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
                curandState state;
                curand_init(seed, idx, 0, &state);
                unsigned int r = curand(&state);
                float num = lower + (r % (upper - lower + 1));
                data[idx] = num;
        }
}
__host__ void randint_host(float* data, int lower, int upper, size_t numel) {
        const int threads = 256;
        const int blocks = (numel + threads - 1) / threads;

        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10k(1,10000); // distribution in range [1, 10000]

        auto seed = dist10k(rng);

        randint_gpu<<<blocks, threads>>>(data, lower, upper, numel, seed);
        check_cuda_errors();
}


__global__ void randn_gpu(float* data, size_t n, unsigned long seed) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
                curandState state;
                curand_init(seed, idx, 0, &state);
                data[idx] = curand_normal(&state);
        }
}

__host__ void randn_host(float* data, size_t numel) {
        const int threads = 256;
        const int blocks = (numel + threads - 1) / threads;

        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10k(1,10000); // distribution in range [1, 10000]

        auto seed = dist10k(rng);

        randn_gpu<<<blocks, threads>>>(data, numel, seed);
        check_cuda_errors();
}


__global__ void ones_gpu(float* data, size_t n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
                data[idx] = 1;
        }
}

__host__ void ones_host(float* data, size_t numel) {
        const int threads = 256;
        const int blocks = (numel + threads - 1) / threads;

        ones_gpu<<<blocks, threads>>>(data, numel);

        check_cuda_errors();
}

__global__ void zeros_gpu(float* data, size_t n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
                data[idx] = 0;
        }
}

__host__ void zeros_host(float* data, size_t numel) {
        const int threads = 256;
        const int blocks = (numel + threads - 1) / threads;

        zeros_gpu<<<blocks, threads>>>(data, numel);

        check_cuda_errors();
}


__global__ void index_gpu(const float* parent_data, float* child_data, size_t n, int offset) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
                child_data[idx] = parent_data[offset + idx];
        }
}

__host__ void index_host(float* parent_data, float* child_data, size_t numel, int offset) {
        const int threads = 256;
        const int blocks = (numel + threads - 1) / threads;

        index_gpu<<<blocks, threads>>>(parent_data, child_data, numel, offset);

        check_cuda_errors();
}


__global__ void noncontiguous_index_gpu(const int* shape, const int* strides, int ndim, const float* parent_data, float* child_data, size_t n, int offset) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;

        for (int elem = tid; elem < n; elem += blockDim.x * gridDim.x) {
                int idx = calculate_offset(elem, ndim, shape, strides);
                child_data[elem] = parent_data[offset + idx];
        }
}

__host__ void noncontiguous_index_host(const int* shape, const int* strides, int ndim, float* parent_data, float* child_data, size_t numel, int offset) {
        const int threads = 256;
        const int blocks = (numel + threads - 1) / threads;

        noncontiguous_index_gpu<<<blocks, threads>>>(shape, strides, ndim, parent_data, child_data, numel, offset);

        check_cuda_errors();
}