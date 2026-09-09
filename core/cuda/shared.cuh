//
// Created by sc on 3/16/26.
//

#ifndef AMOEBA_MACROS_H
#define AMOEBA_MACROS_H

#define check_device(A)                                                             \
do {                                                                                \
    if (A.device() != GPU) {                                                        \
        throw std::runtime_error("Tensor must exist on GPU to perform tensor ops!");\
    }                                                                               \
} while (0)






__device__ inline int calculate_offset(int tid, int ndim, const int* shape, const int* strides) {
    int idx = 0;
    int temp = tid;
    for (int dim = ndim-1; dim >=0; dim-- ) {
        int i = temp % shape[dim];
        temp /= shape[dim];
        idx += i * strides[dim];
    }

    return idx;
}

__device__ inline void update_offset(int& idx, int* idx_coords, int ndim, const int* shape, const int* strides) {
#pragma unroll
    for (int dim = ndim-1; dim >=0; dim-- ) {
        idx_coords[dim]++;
        idx += strides[dim];

        if (idx_coords[dim] < shape[dim]) {
            break;
        }

        idx_coords[dim] = 0;
        idx -= shape[dim] * strides[dim];
    }
}

inline void check_cuda_errors() {
    cudaDeviceSynchronize();
    auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
    }
}




//  -  =  ==  ===  <=>  ===  ==  =  -  >  ->  ->>  >>  >>>  <<<  <<  <<-  <-  <  -  =  ==  ===  <=>  ===  ==  =  -
//  Current kernels recalculate offset for every element. The functions below demonstrate an incremental offset which may or may not be faster for large tensors
//  -  =  ==  ===  <=>  ===  ==  =  -  >  ->  ->>  >>  >>>  <<<  <<  <<-  <-  <  -  =  ==  ===  <=>  ===  ==  =  -

// __device__ inline int calculate_initial_offset(int tid, int* coords, int ndim, const int* shape, const int* strides) {
//     int idx = 0;
//     int temp = tid;
//     for (int dim = ndim-1; dim >=0; dim-- ) {
//         coords[dim] = temp % shape[dim];
//         temp /= shape[dim];
//         idx += coords[dim] * strides[dim];
//     }
//
//     return idx;
// }

// template<typename T>
// __global__ void noncontiguous_elementwise_tensor_multiply_gpu(T* A, T* B, T* C, size_t c_numel, KernelView a_view, KernelView b_view) {
//     int tid = blockIdx.x * blockDim.x + threadIdx.x;
//
//     int a_idx_coords[MAX_DIMS];
//     int a_idx = calculate_initial_offset(tid, a_idx_coords, a_view.ndim, a_view.shape, a_view.strides);
//
//     int b_idx_coords[MAX_DIMS];
//     int b_idx = calculate_initial_offset(tid, b_idx_coords, b_view.ndim, b_view.shape, b_view.strides);
//
//     for (int elem = tid; elem < c_numel; elem += blockDim.x * gridDim.x) {
//         C[elem] = A[a_idx] * B[b_idx];
//
//         update_offset(a_idx, a_idx_coords, a_view.ndim, a_view.shape, a_view.strides);
//         update_offset(b_idx, b_idx_coords, b_view.ndim, b_view.shape, b_view.strides);
//     }
// }

// template<typename T>
// __global__ void noncontiguous_scalar_multiply_gpu(T* A, T scalar, T* C, size_t c_numel, KernelView a_view) {
//     int tid = blockIdx.x * blockDim.x + threadIdx.x;
//     int idx_coords[MAX_DIMS];
//     int idx = calculate_initial_offset(tid, idx_coords, a_view.ndim, a_view.shape, a_view.strides);
//
//     for (int elem = tid; elem < c_numel; elem += blockDim.x * gridDim.x) {
//         C[elem] = A[idx] * scalar;
//
//         update_offset(idx, idx_coords, a_view.ndim, a_view.shape, a_view.strides);
//     }
// }
#endif //AMOEBA_MACROS_H