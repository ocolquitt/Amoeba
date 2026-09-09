#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <stdexcept>
#include "../core.h"
#include "shared.cuh"

template<typename T>
__global__ void elementwise_tensor_add_gpu(T* A, T* B, T* C, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n){
        C[idx] = A[idx] + B[idx];
    }
}
template<typename T>
__global__ void noncontiguous_elementwise_tensor_add_gpu(T* A, T* B, T* C, size_t c_numel, KernelView a_view, KernelView b_view) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    for (int elem = tid; elem < c_numel; elem += blockDim.x * gridDim.x) {
        int a_idx = calculate_offset(elem, a_view.ndim, a_view.shape, a_view.strides);
        int b_idx = calculate_offset(elem, b_view.ndim, b_view.shape, b_view.strides);
        C[elem] = A[a_idx] + B[b_idx];

    }
}
__host__ Tensor tensor_add(Tensor& A, Tensor& B) {
    check_device(A); check_device(B);

    BroadcastSet views = broadcast(A,B);
    std::vector<size_t> c_shape = views.a.shape;
    bool req_grad = false;
    if (A.req_grad || B.req_grad) {
        req_grad = true;
    }
    Tensor C = Tensor(c_shape, GPU, req_grad);


    const int threads = 256;
    const int blocks = (C.numel + threads - 1) / threads;

    if (!views.a.is_contiguous() || !views.b.is_contiguous()) {
        KernelView a_view(views.a);
        KernelView b_view(views.b);

        noncontiguous_elementwise_tensor_add_gpu<float><<<blocks, threads>>>(
            views.a.data(),
            views.b.data(),
            C.data(),
            C.numel,
            a_view,
            b_view

        );
        cudaDeviceSynchronize();
        auto nerr = cudaGetLastError();
        if (nerr != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(nerr));
        }
        check_cuda_errors();
        return C;
    }

    elementwise_tensor_add_gpu<float><<<blocks, threads>>>(
        A.data(),
        B.data(),
        C.data(),
        C.numel
    );
    check_cuda_errors();

    return C;
}


template<typename T>
__global__ void scalar_add_gpu(T* A, T scalar, T* C, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n){
        C[idx] = A[idx] + scalar;
    }
}
template<typename T>
__global__ void noncontiguous_scalar_add_gpu(T* A, T scalar, T* C, size_t c_numel, KernelView a_view) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    for (int elem = tid; elem < c_numel; elem += blockDim.x * gridDim.x) {
        int idx = calculate_offset(elem, a_view.ndim, a_view.shape, a_view.strides);
        C[elem] = A[idx] + scalar;
    }
}
__host__ Tensor scalar_add(Tensor& A, float scalar) {
    check_device(A);
    const int threads = 256;
    const int blocks = (A.numel + threads - 1) / threads;

    Tensor C = Tensor(A.shape, GPU, A.req_grad);

    if (!A.is_contiguous()) {
        KernelView a_view(A);

        noncontiguous_scalar_add_gpu<float><<<blocks, threads>>>(
            A.data(),
            scalar,
            C.data(),
            C.numel,
            a_view
        );

        check_cuda_errors();
        return C;
    }

    scalar_add_gpu<float><<<blocks, threads>>>(
        A.data(),
        scalar,
        C.data(),
        A.numel
    );

    check_cuda_errors();
    return C;
}


