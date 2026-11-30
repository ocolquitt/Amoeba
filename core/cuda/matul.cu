#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <stdexcept>

#include "../core.h"
#include "shared.cuh"

inline uint CEIL_DIV(uint x, uint y) {
    return (x + y - 1) / y;
}

constexpr int MAX_BATCH_DIMS = 4;
constexpr int TILE = 32;

struct params {
    // A:(..., M, K)  B:(..., K, N)  C:(..., M, N)  Out:(..., M, N)
    const float* A;
    const float* B;
    const float* C;
    float* Out;

    // strides
    int64_t a_rowstride, a_colstride;
    int64_t b_rowstride, b_colstride;
    int64_t c_rowstride, c_colstride;
    int64_t out_rowstride, out_colstride;

    // strides along batch dimensions
    int64_t a_batchstride[MAX_BATCH_DIMS];
    int64_t b_batchstride[MAX_BATCH_DIMS];
    int64_t c_batchstride[MAX_BATCH_DIMS];
    int64_t out_batchstride[MAX_BATCH_DIMS];

    int64_t out_batchshape[MAX_BATCH_DIMS];
    int batch_ndim;

    int64_t M, N, K;

    // GEMM scalars
    float alpha;
    float beta;
    bool use_C;
};


__global__ void ndim_varshape_varstrides_general_matmul_gpu(params p) {
    // determines which batch slice thread will op on.
    // only blockIdx.z varies across batches so compute batch offsets once per block and store in SMEM
    __shared__ int64_t sA_batch_offset;
    __shared__ int64_t sB_batch_offset;
    __shared__ int64_t sC_batch_offset;
    __shared__ int64_t sOut_batch_offset;
    // first thread computes offsets
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int64_t batch = blockIdx.z;
        int64_t a_off = 0, b_off = 0, c_off = 0, out_off = 0;

        for (int d = p.batch_ndim - 1; d>=0; d--) {
            int64_t dim_size = p.out_batchshape[d];
            int64_t idx = batch % dim_size;
            batch /= dim_size;

            a_off += idx * p.a_batchstride[d];
            b_off += idx * p.b_batchstride[d];
            c_off += idx * p.c_batchstride[d];
            out_off += idx * p.out_batchstride[d];
        }

        sA_batch_offset = a_off;
        sB_batch_offset = b_off;
        sC_batch_offset = c_off;
        sOut_batch_offset = out_off;
    }

    __syncthreads(); // block can only proceed after batch offsets calculated

    // calculate pointers to current region
    const float* A_batch = p.A + sA_batch_offset;
    const float* B_batch = p.B + sB_batch_offset;
    const float* C_batch = p.C + sC_batch_offset;
    float* Out_batch = p.Out + sOut_batch_offset;

    // normal SMEM tiled GEMM:
    __shared__ float At[TILE][TILE];
    __shared__ float Bt[TILE][TILE];

    const int64_t row = static_cast<int64_t>(blockIdx.y) * TILE + threadIdx.y; // M idx
    const int64_t col = static_cast<int64_t>(blockIdx.x) * TILE + threadIdx.x; // N idx

    float acc = 0.0f;

    const int64_t num_tiles = (p.K + TILE - 1) / TILE;

    for (int64_t t = 0; t < num_tiles; t++) {
        const int64_t a_col = t * TILE + threadIdx.x;
        if (row < p.M && a_col < p.K) {
            At[threadIdx.y][threadIdx.x] = A_batch[row * p.a_rowstride + a_col * p.a_colstride];
        } else {
            // out of bounds. Happens on last tile
            At[threadIdx.y][threadIdx.x] = 0;
        }

        const int64_t b_row = t * TILE + threadIdx.y;
        if (b_row < p.K && col < p.N) {
            Bt[threadIdx.y][threadIdx.x] = B_batch[b_row * p.b_rowstride + col * p.b_colstride];
        } else {
            // out of bounds. Happens on last tile
            Bt[threadIdx.y][threadIdx.x] = 0;
        }

        __syncthreads();


#pragma unroll
        for (int k = 0; k < TILE; k++) {
            acc += At[threadIdx.y][k] * Bt[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < p.M && col < p.N) {
        float c_value = 0;
        if (p.use_C) {
            c_value = C_batch[row * p.c_rowstride + col * p.c_colstride];
        }
        Out_batch[row * p.out_rowstride + col * p.out_colstride] = p.alpha * acc + p.beta * c_value;
    }

}


static std::vector<size_t> broadcast_strides(const Tensor& C, const std::vector<size_t>& out_shape) {
    const size_t ndim = out_shape.size();
    if (C.shape.size() > ndim)
        throw std::runtime_error("broadcast_strides(): C has more dims than Out!");

    std::vector<size_t> strides(ndim, 0);
    const size_t offset = ndim - C.shape.size(); // leading dims that C doesnt have

    for (size_t i = offset; i < ndim; i++) {
        const size_t c_dim = C.shape[i - offset];

        if (c_dim == out_shape[i]) { strides[i] = static_cast<size_t>(C.strides[i - offset]); }

        else if (c_dim == 1) { strides[i] = 0; }

        else throw std::runtime_error("broadcast_strides(): C is not broadcastable to Out.shape!");
    }
    return strides;
}

__host__ Tensor matmul(Tensor& A, Tensor& B, Tensor& C, float alpha, float beta) {
    check_device(A); check_device(B);

    const bool use_c = (beta != 0);
    if (A.shape[A.ndim-1] != B.shape[B.ndim-2]) throw std::runtime_error("matmul(): K dim must match between tensors!");


    BroadcastSet views = broadcast(A,B, true);
    const size_t ndim = views.a.ndim;
    const size_t batch_ndim = ndim-2;

    const size_t M = views.a.shape[ndim-2];
    const size_t N = views.b.shape[ndim-1];
    const size_t K = views.a.shape[ndim-1];

    bool req_grad = false;
    if (A.req_grad || B.req_grad) {
        req_grad = true;
    }

    std::vector<size_t> out_shape = views.a.shape;
    out_shape[ndim-1] = N;
    Tensor Out = Tensor(out_shape, GPU, req_grad);

    const float* c_ptr = nullptr;
    std::vector<size_t> c_strides(ndim, 0);
    if (use_c) {
        c_ptr = C.data();
        c_strides = broadcast_strides(C, out_shape);
    }

    int batch_count = 1;
    if (batch_ndim > MAX_BATCH_DIMS)
        throw std::runtime_error("matmul_base(): Too many batch dimensions! Change MAX_BATCH_DIMS in matmul.cu");

    params p{};
    p.batch_ndim = static_cast<int>(batch_ndim);
    for (size_t i = 0; i < batch_ndim; i++) {
        p.out_batchshape[i] = static_cast<int64_t>(out_shape[i]);
        p.a_batchstride[i] = static_cast<int64_t>(views.a.strides[i]);
        p.b_batchstride[i] = static_cast<int64_t>(views.b.strides[i]);
        p.c_batchstride[i] = c_strides[i];
        p.out_batchstride[i] = static_cast<int64_t>(Out.strides[i]);
        batch_count *= p.out_batchshape[i];
    }
    if (batch_count > 65535)
        throw std::runtime_error("matmul_base(): Number of batches exceeds 65535 (gridDim.z limit)!");

    p.A = A.data(); p.B = B.data();
    p.C = c_ptr; p.Out = Out.data();
    p.M = M; p.N = N; p.K = K;
    p.alpha = alpha; p.beta = beta; p.use_C = use_c;

    p.a_rowstride = views.a.strides[ndim - 2]; p.a_colstride = views.a.strides[ndim - 1];
    p.b_rowstride = views.b.strides[ndim - 2]; p.b_colstride = views.b.strides[ndim - 1];
    p.c_rowstride = c_strides[ndim - 2]; p.c_colstride = c_strides[ndim - 1];
    p.out_rowstride = Out.strides[ndim - 2]; p.out_colstride = Out.strides[ndim - 1];


    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE, batch_count);

    ndim_varshape_varstrides_general_matmul_gpu<<<grid, block>>>(p);

    check_cuda_errors();
    return Out;
}

__host__ Tensor matmul_without_c(Tensor& A, Tensor& B, float alpha) {
    Tensor C = Tensor::null_tensor(); // TODO: dont do this
    Tensor Out = matmul(A, B, C, alpha, 0);
    return Out;
}
