//
// Created by sc on 3/4/26.
//

#ifndef AMOEBA_CORE_H
#define AMOEBA_CORE_H
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <iomanip>
#include <memory>
#include <random>

struct Tensor;
template<typename T>
void copy_to_host(T* host_pointer, const T* device_data, int size);
template<typename T>
void copy_to_device(T* device_pointer, const T* host_data, int size);



Tensor matmul(Tensor& A, Tensor& B, Tensor& C, float alpha, float beta);
Tensor matmul_without_c(Tensor& A, Tensor& B, float alpha);

Tensor elementwise_multiply(Tensor& A, Tensor& B);
Tensor scalar_multiply(Tensor& A, float scalar);

Tensor tensor_add(Tensor& A, Tensor& B);
Tensor scalar_add(Tensor& A, float scalar);

Tensor tensor_subtract(Tensor& A, Tensor& B);
Tensor scalar_subtract(Tensor& A, float scalar);

Tensor tensor_divide(Tensor& A, Tensor& B);
Tensor scalar_divide(Tensor& A, float scalar);

Tensor pow(Tensor& A, float scalar);
Tensor sqrt(Tensor& A);

void scalar_multiply_(Tensor& A, float scalar);
void scalar_add_(Tensor& A, float scalar);
void scalar_subtract_(Tensor& A, float scalar);
void tensor_subtract_(Tensor& A, Tensor& B);

Tensor ReLU(Tensor& A);
Tensor ReLU_backward(Tensor& Out);



std::string tensor2str(std::vector<size_t>& coords, int dim, int indent, const Tensor& self);
void print(Tensor& x);

struct BroadcastSet;

BroadcastSet broadcast(Tensor& A, Tensor& B, bool skip_for_matmul = false);


template<size_t cur_dim, typename T>
void infer_shape_cpu(size_t& global_dim, std::vector<int>& shape, const T& self) {
    // final dim with floats
}
template<size_t cur_dim, typename T>
void infer_shape_cpu(size_t& global_dim, std::vector<int>& shape, std::vector<T>& self) {
    size_t dim = global_dim - cur_dim;

    // if this dim already has a shape associated with it and the shapes don't match, throw error
    // if this dim hasn't been checked before, add the shape for this self
    if (shape.size() == dim+1) {
        if (self.size() != shape[dim]) {
            throw std::runtime_error("infer_shape_cpu(): Non rectangular tensor!");
        }
    } else if (shape.size() < dim+1) {
        shape.push_back(self.size());
    }
    // next layer
    for (auto& elem : self) {
        infer_shape_cpu<cur_dim-1>(global_dim, shape, elem);
    }
}
// takes ndim vector, recursively calculates shape, and confirms rectangularity (will throw error if not)
template<typename T>
std::vector<int> infer_shape(T& self) {
    std::vector<int> shape = {};
    size_t global_dim = 2;
    infer_shape_cpu<2>(global_dim,shape, self);
    return shape;
}


inline void flatten_cpu(float& self, std::vector<float>& x) {
    x.push_back(self);
}
template<typename T>
void flatten_cpu(std::vector<T>& self, std::vector<float>& x) {
    for (auto& elem : self) {
        flatten_cpu(elem, x);
    }
}
// takes ndim vector and flattens it into a single vector
template<typename T>
std::vector<float> flatten(std::vector<T>& x) {
    std::vector<float> out = {};
    flatten_cpu(x, out);
    return out;
}




enum Device {
    CPU,
    GPU,
    NUL // NUL is only for the null_tensor. NUL should never be used elsewhere
};
struct Data {

    std::shared_ptr<float> memory;
    size_t bytes;
    Device device;

    Data(Device device, size_t numel) : device(device) {
        bytes = numel * sizeof(float);
        if (device == CPU || device == NUL) { // NUL is only for the null_tensor. NUL should never be used elsewhere
            auto* ptr = static_cast<float*>(malloc(bytes)); //NOLINT
            if (!ptr) throw std::bad_alloc();

            memory = std::shared_ptr<float>(ptr, [](float* p){ free(p); });
        } else {
            float* ptr = nullptr;
            auto err = cudaMalloc(&ptr, bytes);
            if (err != cudaSuccess) {
                throw std::runtime_error("Data: cudaMalloc failed in Data constructor!");
            }

            memory = std::shared_ptr<float>(ptr, [](float* p){ cudaFree(p); });
        }
    }
};
struct Node;
struct Tensor {
    std::vector<size_t> shape;
    std::vector<size_t> strides;
    int ndim{};
    size_t numel = 0;
    bool req_grad{};
    std::shared_ptr<Node> creation_node = nullptr;

    Data data_;

    Tensor(const std::vector<size_t>& shape, Device device, bool req_grad);

    Tensor(
        Data& memory, const std::vector<size_t>& shape, const std::vector<size_t>& strides,
        int ndim, bool req_grad, size_t numel
    );


    [[nodiscard]] float* data() { return data_.memory.get(); } // NOLINT
    [[nodiscard]] const float* data() const { return data_.memory.get(); }
    [[nodiscard]] Device device() const { return data_.device; }
    [[nodiscard]] size_t bytes() const { return data_.bytes; }

    bool is_contiguous();

    ~Tensor() = default;


    static Tensor tensor(const std::vector<float>& raw, const std::vector<size_t>& shape, Device device = CPU, bool req_grad = true);

    static Tensor randint(int lower, int upper, const std::vector<size_t>& shape, Device device = GPU, bool req_grad = true);

    static Tensor randn(const std::vector<size_t>& shape, float mean = 0.0f, float stddev = 1.0f, Device device = GPU, bool req_grad = true);

    static Tensor ones(const std::vector<size_t>& shape, Device device = GPU, bool req_grad = true);

    static Tensor zeros(const std::vector<size_t>& shape, Device device = GPU, bool req_grad = true);

    static Tensor null_tensor();

    [[nodiscard]] Tensor view(const std::vector<size_t>& shape, const std::vector<size_t>& strides);

    [[nodiscard]] Tensor to(Device to) const;
    [[nodiscard]] Tensor copy() const;
    Tensor permute(const std::vector<size_t>& dims);
    Tensor transpose();
    [[nodiscard]] float item() const;


    Tensor operator[](int idx);
    friend std::ostream& operator<<(std::ostream& os, const Tensor& x);

    Tensor operator*(Tensor& other);
    Tensor operator*(float scalar);
    Tensor operator+(Tensor& other);
    Tensor operator+(float scalar);
    Tensor operator-(Tensor& other);
    Tensor operator-(float scalar);
    Tensor operator/(Tensor& other);
    Tensor operator/(float scalar);

    void operator*=(float scalar);
    void operator+=(float scalar);
    void operator-=(float scalar);
    void operator-=(Tensor& other);


    Tensor(const Tensor&) = default;
    Tensor& operator=(const Tensor&) = default;

    Tensor(Tensor&& other) noexcept = default;
    Tensor& operator=(Tensor&& other) noexcept = default;
};


enum Op {
    CREATE,
    MATMUL
};

struct Node {
    Op operation;
    Tensor value;
    Tensor grad;
    int grad_fn;
    std::vector<std::shared_ptr<Node>> parents;

    Node(Op operation_, Tensor& value_, int grad_fn_, std::vector<std::shared_ptr<Node>> parents_);

    void backward();
};

struct BroadcastSet {
    Tensor a;
    Tensor b;


    BroadcastSet(Tensor a, Tensor b)
        : a(std::move(a)), b(std::move(b)) {}
};

constexpr int MAX_DIMS = 8;
struct KernelView {
    int shape[MAX_DIMS]{};
    int strides[MAX_DIMS]{};
    int ndim;
    int numel;

    KernelView(Tensor& A) {
        numel = A.numel;
        ndim = A.ndim;

        for (int i = 0; i < ndim; i++) {
            shape[i] = A.shape[i];
            strides[i] = A.strides[i];
        }
    }
};


#endif //AMOEBA_CORE_H