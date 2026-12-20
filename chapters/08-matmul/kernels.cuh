#pragma once
#include <vector>
#include "check.h"

// [snippet:naive]
// One thread computes one C[row][col]: dot product of a row of A and a column of B.
__global__ void matmulNaive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0;
        for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}
// [/snippet]

// [snippet:tiled]
#define TILE 16
// Same result, but the block first copies a TILE x TILE piece of A and of B
// into shared memory, and every thread reuses it TILE times.
__global__ void matmulTiled(const float* A, const float* B, float* C, int N) {
    __shared__ float tA[TILE][TILE];
    __shared__ float tB[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0;

    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {     // walk the tiles along k
        int aCol = t * TILE + tx, bRow = t * TILE + ty;
        tA[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0;   // load 1 value of A
        tB[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0;   // load 1 value of B
        __syncthreads();                                   // tile fully loaded
        for (int k = 0; k < TILE; k++) sum += tA[ty][k] * tB[k][tx];
        __syncthreads();                                   // done before overwriting
    }
    if (row < N && col < N) C[row * N + col] = sum;
}
// [/snippet]

enum class Kind { Naive, Tiled };

std::vector<float> matmulOnGpu(const std::vector<float>& A, const std::vector<float>& B,
                               int N, Kind kind, float* ms = nullptr) {
    size_t bytes = (size_t)N * N * sizeof(float);
    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc(&d_A, bytes)); CHECK(cudaMalloc(&d_B, bytes)); CHECK(cudaMalloc(&d_C, bytes));
    CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 threads(TILE, TILE), blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a));
    if (kind == Kind::Naive) matmulNaive<<<blocks, threads>>>(d_A, d_B, d_C, N);
    else                     matmulTiled<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    if (ms) CHECK(cudaEventElapsedTime(ms, a, b));

    std::vector<float> C((size_t)N * N);
    CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return C;
}

// Plain CPU version, the "obviously correct" reference for tests.
std::vector<float> matmulCpu(const std::vector<float>& A, const std::vector<float>& B, int N) {
    std::vector<float> C((size_t)N * N, 0);
    for (int r = 0; r < N; r++)
        for (int k = 0; k < N; k++)
            for (int c = 0; c < N; c++) C[r * N + c] += A[r * N + k] * B[k * N + c];
    return C;
}
