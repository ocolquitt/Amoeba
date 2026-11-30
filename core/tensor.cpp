//
// Created by sc on 4/3/26.
//
#include <cstring>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <iomanip>
#include <random>
#include "init.h"
#include "core.h"



Tensor::Tensor(const std::vector<size_t>& shape, Device device = CPU, bool req_grad = true)
: shape(shape),
ndim(shape.size()),
req_grad(req_grad),
numel(std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>())),
data_(device, numel)
{
    if (device != CPU && device != GPU) {
        throw std::runtime_error("Tensor(): Invalid device passed to constructor!");
    }
    strides.resize(ndim);

    int stride = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= shape[i];
    }
}

Tensor::Tensor(
    Data& data_, const std::vector<size_t>& shape, const std::vector<size_t>& strides,
    int ndim, bool req_grad, size_t numel
    ) : data_(data_), shape(shape), strides(strides), ndim(ndim), req_grad(req_grad), numel(numel) {}


bool Tensor::is_contiguous() {
    int expected_stride = 1;
    for (int dim = ndim-1; dim >= 0; dim--) {
        if (strides[dim] != expected_stride) {
            return false;
        }
        if (dim != 0) expected_stride *= shape[dim];
    }
    return true;
}


Tensor Tensor::tensor(const std::vector<float>& raw, const std::vector<size_t>& shape, Device device, bool req_grad) {
    auto raw_len = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
    if (raw.size() != raw_len) {
        throw std::runtime_error("tensor(): Provided data is not coherent with provided shape (custom tensor init)!");
    }

    Tensor x(shape, device, req_grad);
    if (device == CPU) {
        for (int i = 0; i < raw_len; i++) {
            x.data()[i] = raw[i];
        }
    } else {
        cudaError_t err = cudaMemcpy(x.data(), raw.data(), x.bytes(), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }
    }
    return x;
}


Tensor Tensor::randint(int lower, int upper, const std::vector<size_t>& shape, Device device, bool req_grad) {
    Tensor x(shape, device, req_grad);

    if (device == CPU) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dis(lower, upper);
        for (int i = 0; i < x.numel; i++) {
            x.data()[i] = dis(gen);
        }
    } else {
        randint_host(x.data(), lower, upper, x.numel);
    }

    return x;
}

Tensor Tensor::randn(const std::vector<size_t>& shape, float mean, float stddev, Device device, bool req_grad) {
    Tensor x(shape, device, req_grad);

    if (device == CPU) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<> dis(mean, stddev);
        for (int i = 0; i < x.numel; i++) {
            x.data()[i] = dis(gen);
        }
    } else {
        randn_host(x.data(), x.numel);
    }

    return x;
}

Tensor Tensor::ones(const std::vector<size_t>& shape, Device device, bool req_grad) {
    Tensor x(shape, device, req_grad);

    if (device == CPU) {
        for (int i = 0; i < x.numel; i++) {
            x.data()[i] = 1;
        }
    } else {
        ones_host(x.data(), x.numel);
    }

    return x;
}

Tensor Tensor::zeros(const std::vector<size_t>& shape, Device device, bool req_grad) {
    Tensor x(shape, device, req_grad);

    if (device == CPU) {
        for (int i = 0; i < x.numel; i++) {
            x.data()[i] = 0;
        }
    } else {
        zeros_host(x.data(), x.numel);
    }

    return x;
}

// DO NOT USE THIS FUNCTION!!!!
// null_tensor() initializes a tensor meant only to be used within the computation graph to represent a placeholder for the grad field before it can be assigned a value.
Tensor Tensor::null_tensor() {
    Data data = Data(NUL, 0);
    Tensor null(data, {0}, {0}, 0, false, 0);
    return null;
}

// returns a new tensor that points to the same memory as original (no data is copied).
Tensor Tensor::view(const std::vector<size_t>& new_shape, const std::vector<size_t>& new_strides) {
    if (new_shape.size() != new_strides.size()) {
        throw std::runtime_error("view(): Shape/stride size mismatch");
    }

    size_t max_offset = 0;
    for (int i = 0; i < new_shape.size(); i++) {
        if (new_shape[i] > 0) {
            max_offset += (new_shape[i] - 1) * new_strides[i];
        }
    }
    if (max_offset >= numel) {
        throw std::runtime_error("view(): View exceeds storage bounds");
    }

    int new_ndim = new_shape.size();
    size_t new_numel = std::accumulate(new_shape.begin(), new_shape.end(), size_t{1}, std::multiplies<>());
    Tensor view{data_, new_shape, new_strides, new_ndim, req_grad, new_numel};

    return view;
}

Tensor Tensor::to(Device to) const {
    if (to == device()) return this->copy();

    if (to == CPU && device() == GPU) {
        Tensor x(shape, CPU, req_grad);
        x.strides = strides; // constructor recalculates strides so they must be reset to the strides of the original incase it's non contiguous

        cudaError_t err = cudaMemcpy(x.data(), this->data(), bytes(), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }

        return x;
    } else if (to == GPU && device() == CPU) {
        Tensor x(shape, GPU, req_grad);
        x.strides = strides; // explained above

        cudaError_t copy_err = cudaMemcpy(x.data(), this->data(), bytes(), cudaMemcpyHostToDevice);
        if (copy_err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(copy_err));
        }

        return x;
    }
    return this->copy();
}

// copy() copies the memory of the tensor as well. view() is recommended instead of copy() for most uses
Tensor Tensor::copy() const {
    Tensor x(shape, device(), req_grad);
    x.strides = strides; // constructor recalculates strides so they must be reset to the strides of the original incase it's non contiguous

    if (device() == CPU) {
        std::memcpy(x.data(), data(), bytes());
    }

    if (device() == GPU) {
        cudaError_t err = cudaMemcpy(x.data(), data(), bytes(), cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }
    }

    return x;
}

// returns non contiguous view of tensor with permutations of dims.
// the dims parameter should contain the indices of dimensions of the permuted tensor as they align with the original (e.g. permute({1,0}) would transpose a matrix)
Tensor Tensor::permute(const std::vector<size_t>& dims) {
    if (dims.size() != ndim) {
        throw std::invalid_argument("permute(): Permutation dims not match ndim!");
    }
    std::vector<bool> seen(ndim, false);
    for (int dim : dims) {
        if (dim < 0 || dim >= ndim || seen[dim]) {
            throw std::invalid_argument("permute(): Invalid permutation!");
        }
        seen[dim] = true;
    }

    std::vector<size_t> new_shape(dims.size());
    std::vector<size_t> new_strides(dims.size());
    for (int i = 0; i < dims.size(); i++) {
        new_shape[i] = shape[dims[i]];
        new_strides[i] = strides[dims[i]];
    }

    Tensor new_tensor = this->view(new_shape, new_strides);

    return new_tensor;
}

Tensor Tensor::transpose() {
    int size = this->ndim;
    std::vector<size_t> dims(size);
    std::iota(dims.begin(), dims.end(), 0);
    dims[size-2] = size-1;
    dims[size-1] = size-2;
    Tensor C = this->permute(dims);
    return C;
}

float Tensor::item() const {
    if (numel == 1) {
        if (device() == GPU) {
            Tensor x = this->to(CPU);
            return x.data()[0];
        }
        return data()[0];
    }
    throw std::runtime_error("item(): Cannot use item() on tensor with numel > 1!");
}


Tensor Tensor::operator[](int idx) {
    if (idx >= shape[0] || idx < 0) {
        throw std::runtime_error("::operator[]: Cannot index out of bounds or negative!");
    }

    int offset = idx * strides[0];
    std::vector<size_t> xshape = shape;
    xshape.erase(xshape.begin()); // xshape and xstrides lack [0] from parent, xnumel = numel/shape[0]
    Tensor x(xshape, device(), req_grad);

    // GPU indexing
    if (device() == GPU && !this->is_contiguous()) {
        auto pv = KernelView(*this);
        noncontiguous_index_host(pv.shape, pv.strides, pv.ndim, data(), x.data(), x.numel, offset);
        return x;
    } else if (device() == GPU) {
        index_host(data(), x.data(), x.numel, offset);
        return x;
    }

    // CPU indexing
    if (!this->is_contiguous()) { // algorithm is also in shared.cuh for reference
        for (int i = 0; i < x.numel; i++) { // first a loop is needed for every element in x

            std::vector coords(ndim, 0); // initializing coords. used to keep track of the indices on each dim
            x.data()[i] = data()[offset]; // reuses offset variable to index the original tensor for simplicity

            for (int dim = ndim-1; dim >=1; dim--) { // update offset after each element. dims end at 1 because the outermost (dim 0) is not included in x
                coords[dim]++;
                offset += strides[dim]; // coord and offset update

                if (coords[dim] < shape[dim]) { // check for sanity of coords
                    break;
                }

                coords[dim] = 0; // sanity check failed, reset current coords to 0 and subtract the number of elements in this dim from the offset. move to next dim
                offset -= shape[dim] * strides[dim];
            }
        }
        return x;
    }
    // contiguous version
    for (int i = 0; i < x.numel; i++) {
        x.data()[i] = data()[offset + i];
    }

    return x;
}

std::ostream& operator<<(std::ostream& os, const Tensor& x) {
    if (x.device() == GPU) {
        Tensor cpu_x = x.to(CPU);

        std::vector<size_t> coords(cpu_x.shape.size(), 0);
        os << tensor2str(coords, 0, 0, cpu_x);
    } else {
        std::vector<size_t> coords(x.shape.size(), 0);
        os << tensor2str(coords, 0, 0, x);
    }

    return os;
}

Tensor Tensor::operator*(Tensor& other) {
    return elementwise_multiply(*this, other);
}
Tensor Tensor::operator*(float scalar) {
    return scalar_multiply(*this, scalar);
}
Tensor Tensor::operator+(Tensor& other){
    return tensor_add(*this, other);
}
Tensor Tensor::operator+(float scalar) {
    return scalar_add(*this, scalar);
}
Tensor Tensor::operator-(Tensor& other) {
    return tensor_subtract(*this, other);
}
Tensor Tensor::operator-(float scalar) {
    return scalar_subtract(*this, scalar);
}
Tensor Tensor::operator/(Tensor& other) {
    return tensor_divide(*this, other);
}
Tensor Tensor::operator/(float scalar) {
    return scalar_subtract(*this, scalar);
}
void Tensor::operator*=(float scalar) {
    scalar_multiply_(*this, scalar);
}
void Tensor::operator+=(float scalar) {
    scalar_add_(*this, scalar);
}
void Tensor::operator-=(float scalar) {
    scalar_subtract_(*this, scalar);
}
void Tensor::operator-=(Tensor& other) {
    tensor_subtract_(*this, other);
}
