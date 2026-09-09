#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <stdexcept>
#include <c++/16/cassert>

#include "../core.h"
#include "shared.cuh"

inline uint CEIL_DIV(uint x, uint y) {
    return (x + y - 1) / y;
}

template<typename T>
__global__ void matmul_lmao_gpu(T* A, T* B, T* C, int M, int K, int N, int A0_stride,int B0_stride) {
    // A:(M,K)   B:(K,N)   Out:(M,N)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        // compute dot product of one row of A times one column of B. each thread will compute one element of C.
        T sum = 0;
        for (int i = 0; i < K; i++) { // for each elem in K, (column number for A, row number for B)
            sum += A[row * A0_stride + i] * B[i * B0_stride + col]; // K and N are equal to respective strides
        }
        C[row * N + col] = sum;
    }
}
template<typename T>
__global__ void gemm_gpu(float alpha, T* A, T* B, float beta, T* C, int M, int N, int K) {
    // A:(M,K)   B:(K,N)   Out:(M,N)
    const int x = blockIdx.x * 1024 + (threadIdx.x / 1024);
    const int y = blockIdx.y * 1024 + (threadIdx.x % 1024);

    if (x < M && y < N) {
        float tmp = 0.0;
        for (int i = 0; i < K; ++i) {
            tmp += A[x * K + i] * B[i * N + y];
        }
        C[x * N + y] = alpha * tmp + beta * C[x * N + y];
    }
}

// https://siboehm.com/articles/22/CUDA-MMM
template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN), 1)
    sgemm2DBlocktiling(int M, int N, int K, float alpha, const float *A,
                       const float *B, float beta, float *C) {
        const uint cRow = blockIdx.y;
        const uint cCol = blockIdx.x;

        const uint totalResultsBlocktile = BM * BN;
        // A thread is responsible for calculating TM*TN elements in the blocktile
        const uint numThreadsBlocktile = totalResultsBlocktile / (TM * TN);

        // ResultsPerBlock / ResultsPerThread == ThreadsPerBlock
        assert(numThreadsBlocktile == blockDim.x);

        // BN/TN are the number of threads to span a column
        const int threadCol = threadIdx.x % (BN / TN);
        const int threadRow = threadIdx.x / (BN / TN);

        // allocate space for the current blocktile in smem
        __shared__ float As[BM * BK];
        __shared__ float Bs[BK * BN];

        // Move blocktile to beginning of A's row and B's column
        A += cRow * BM * K;
        B += cCol * BN;
        C += cRow * BM * N + cCol * BN;

        // calculating the indices that this thread will load into SMEM
        const uint innerRowA = threadIdx.x / BK;
        const uint innerColA = threadIdx.x % BK;
        // calculates the number of rows of As that are being loaded in a single step
        // by a single block
        const uint strideA = numThreadsBlocktile / BK;
        const uint innerRowB = threadIdx.x / BN;
        const uint innerColB = threadIdx.x % BN;
        // for both As and Bs we want each load to span the full column-width, for
        // better GMEM coalescing (as opposed to spanning full row-width and iterating
        // across columns)
        const uint strideB = numThreadsBlocktile / BN;

        // allocate thread-local cache for results in registerfile
        float threadResults[TM * TN] = {0.0};
        // register caches for As and Bs
        float regM[TM] = {0.0};
        float regN[TN] = {0.0};

        // outer-most loop over block tiles
        for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
        // populate the SMEM caches
        for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
            As[(innerRowA + loadOffset) * BK + innerColA] =
                A[(innerRowA + loadOffset) * K + innerColA];
        }
        for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
            Bs[(innerRowB + loadOffset) * BN + innerColB] =
                B[(innerRowB + loadOffset) * N + innerColB];
        }
        __syncthreads();

        // advance blocktile
        A += BK;     // move BK columns to right
        B += BK * N; // move BK rows down

        // calculate per-thread results
        for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
            // block into registers
            for (uint i = 0; i < TM; ++i) {
                regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
            }
            for (uint i = 0; i < TN; ++i) {
                regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
            }
            for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
                for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
                    threadResults[resIdxM * TN + resIdxN] +=
                        regM[resIdxM] * regN[resIdxN];
                }
            }
        }
        __syncthreads();
        }

        // write out the results
        for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
            for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
                C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN] =
                    alpha * threadResults[resIdxM * TN + resIdxN] +
                    beta * C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN];
            }
        }
}
__host__ Tensor matmul(Tensor& A, Tensor& B) {
    check_device(A); check_device(B);
    
    BroadcastSet views = broadcast(A,B, 1);

    bool req_grad = false;
    if (A.req_grad || B.req_grad) {
        req_grad = true;
    }

    int M = A.shape[0];
    int N =B.shape[0];
    int K = A.shape[1];

    std::vector<size_t> shape = views.a.shape;
    shape[views.a.ndim-1] = N;

    Tensor C = Tensor(shape, GPU, req_grad);

    const uint BK = 8;
    const uint TM = 8;
    const uint TN = 8;

    const uint BM = 32;
    const uint BN = 32;
    dim3 threads(32, 32);
    dim3 blocks((N + threads.x - 1) / threads.x,(M + threads.y - 1) / threads.y);
    //
    // sgemm2DBlocktiling<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(
    //     A.shape[0], B.shape[1], B.shape[0],
    //     1, A.data(), B.data(), 0, C.data()
    // );

    int A0_stride = A.strides[0];
    int B0_stride = B.strides[0];
    matmul_lmao_gpu<float><<<blocks, threads>>>(A.data(), B.data(), C.data(), M, K, N, A0_stride, B0_stride);
    check_cuda_errors();

    return C;
}

void runSgemm2DBlocktiling(int M, int N, int K, float alpha, float *A, float *B,
                           float beta, float *C) {
    const uint BK = 8;
    const uint TM = 8;
    const uint TN = 8;
    if (M >= 128 and N >= 128) {
        const uint BM = 128;
        const uint BN = 128;
        dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
        dim3 blockDim((BM * BN) / (TM * TN));
        sgemm2DBlocktiling<BM, BN, BK, TM, TN>
            <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
    } else {
        // this is a hacky solution to the underlying problem
        // of not having proper bounds checking in the kernel
        const uint BM = 32;
        const uint BN = 32;
        dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
        dim3 blockDim((BM * BN) / (TM * TN));
        sgemm2DBlocktiling<BM, BN, BK, TM, TN>
            <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
    }
}