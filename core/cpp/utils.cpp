//
// Created by sc on 4/3/26.
//

#include <vector>
#include "../core.h"


inline void pad_ones(int ndim, int current_dim,
                     std::vector<size_t>& shape,
                     std::vector<size_t>& strides)
{
    int to_pad = ndim - current_dim;

    for (int i = 0; i < to_pad; ++i) {
        shape.insert(shape.begin(), 1);
        strides.insert(strides.begin(), strides.empty() ? 1 : strides[0]);
    }
}

//  -  =  ==  ===  <=>  ===  ==  =  -  >  ->  ->>  >>  >>>  <<<  <<  <<-  <-  <  -  =  ==  ===  <=>  ===  ==  =  -
//      the BroadcastSet struct has to be in core.h so that its fields are available to kernels (i.e, cuda/*)
//  -  =  ==  ===  <=>  ===  ==  =  -  >  ->  ->>  >>  >>>  <<<  <<  <<-  <-  <  -  =  ==  ===  <=>  ===  ==  =  -

BroadcastSet broadcast(Tensor& A, Tensor& B, int skip_for_matmul) {
    int ndim = std::max(A.ndim, B.ndim);
    std::vector<size_t> a_shapeview = A.shape;
    std::vector<size_t> a_stridesview = A.strides;
    std::vector<size_t> b_shapeview = B.shape;
    std::vector<size_t> b_stridesview = B.strides;

    pad_ones(ndim, A.ndim, a_shapeview, a_stridesview);
    pad_ones(ndim, B.ndim, b_shapeview, b_stridesview);



    // check from right to left (skips first two for matmul)
    for (int i = (ndim-1)-(2*skip_for_matmul); i >= 0; i--) {
        if (a_shapeview[i] == b_shapeview[i]) {
        } else if (a_shapeview[i] == 1) {
            a_shapeview[i] = b_shapeview[i];
            a_stridesview[i] = 0;
        } else if (b_shapeview[i] == 1) {
            b_shapeview[i] = a_shapeview[i];
            b_stridesview[i] = 0;
        } else if (a_shapeview[i] != b_shapeview[i]) {
            throw std::runtime_error("broadcast(): Shapes are not compatible for broadcasting!");
        }
    }
    Tensor a_view = A.view(a_shapeview, a_stridesview);
    Tensor b_view = B.view(b_shapeview, b_stridesview);
    BroadcastSet output = BroadcastSet(std::move(a_view), std::move(b_view));
    return output;
}



template<typename T>
void copy_to_device(T* device_pointer, const T* host_data, int size) {
    cudaError malloc_err = cudaMalloc((void**)&device_pointer, size * sizeof(T));
    if (malloc_err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(malloc_err));
    }
    cudaError_t copy_err = cudaMemcpy(device_pointer, host_data, size * sizeof(T), cudaMemcpyHostToDevice);
    if (copy_err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(copy_err));
    }
}

template<typename T>
void copy_to_host(T* host_pointer, const T* device_data, int size) {
    host_pointer = static_cast<T*>(malloc(size * sizeof(T)));

    cudaError_t copy_err = cudaMemcpy(host_pointer, device_data, size * sizeof(T), cudaMemcpyDeviceToHost);
    if (copy_err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(copy_err));
    }
}

template void copy_to_device<int>(int* device_pointer, const int* host_data, int size);
template void copy_to_device<float>(float* device_pointer, const float* host_data, int size);

template void copy_to_host<int>(int* host_pointer, const int* device_data, int size);
template void copy_to_host<float>(float* host_pointer, const float* device_data, int size);

