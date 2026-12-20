#pragma once
#include <vector>
#include "check.h"

// [snippet:atomic]
// v1: every thread adds its number straight into ONE global total.
__global__ void sumAtomic(const int* in, unsigned long long* total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(total, (unsigned long long)in[i]);
}
// [/snippet]

// [snippet:shared]
#define BLOCK 256
// v2: each block sums its 256 numbers in fast shared memory (a tree),
//     then only thread 0 of the block does ONE atomicAdd.
__global__ void sumShared(const int* in, unsigned long long* total, int n) {
    __shared__ unsigned long long s[BLOCK];   // one scratchpad per block
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    s[tid] = (i < n) ? in[i] : 0;             // each thread loads one value
    __syncthreads();                          // wait: whole block has loaded

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();                      // wait before the next round
    }
    if (tid == 0) atomicAdd(total, s[0]);
}
// [/snippet]

enum class Method { Atomic, Shared };

// Returns the sum; writes the kernel time (ms) to *ms if given.
unsigned long long sumOnGpu(const std::vector<int>& v, Method m, float* ms = nullptr) {
    int n = (int)v.size();
    int* d_in; unsigned long long* d_total;
    CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CHECK(cudaMalloc(&d_total, sizeof(unsigned long long)));
    CHECK(cudaMemcpy(d_in, v.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_total, 0, sizeof(unsigned long long)));

    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    int blocks = (n + BLOCK - 1) / BLOCK;
    CHECK(cudaEventRecord(a));
    if (m == Method::Atomic) sumAtomic<<<blocks, BLOCK>>>(d_in, d_total, n);
    else                     sumShared<<<blocks, BLOCK>>>(d_in, d_total, n);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    if (ms) CHECK(cudaEventElapsedTime(ms, a, b));

    unsigned long long total;
    CHECK(cudaMemcpy(&total, d_total, sizeof(total), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_total));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return total;
}
