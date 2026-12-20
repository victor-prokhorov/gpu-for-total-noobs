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
// v2: each block sums its own chunk in fast shared memory (a tree),
//     then only thread 0 of the block does ONE atomicAdd.
//
// `extern __shared__` = the size is given at launch time, as the third
// <<<>>> argument, so this kernel works with any power-of-two block size,
// not just the 256 it was written for.
__global__ void sumShared(const int* in, unsigned long long* total, int n) {
    extern __shared__ unsigned long long s[];   // one scratchpad per block
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    s[tid] = (i < n) ? in[i] : 0;             // each thread loads one value
    __syncthreads();                          // wait: whole block has loaded

    // Halving tree. blockDim.x must be a power of two, or an odd half gets
    // dropped: with 100 threads the strides go 50, 25, 12, ... and the stride-12
    // round only adds s[12..23] into s[0..11], so s[24] is never counted.
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();                      // wait before the next round
    }
    if (tid == 0) atomicAdd(total, s[0]);
}
// [/snippet]

enum class Method { Atomic, Shared };

// Returns the sum; writes the kernel time (ms) to *ms if given.
// [snippet:host]
// `threads` must be a power of two (the tree halves the stride each round).
unsigned long long sumOnGpu(const std::vector<int>& v, Method m, float* ms = nullptr,
                            int threads = BLOCK) {
    int n = (int)v.size();
    int* d_in; unsigned long long* d_total;
    CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CHECK(cudaMalloc(&d_total, sizeof(unsigned long long)));
    CHECK(cudaMemcpy(d_in, v.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_total, 0, sizeof(unsigned long long)));

    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    int blocks = (n + threads - 1) / threads;
    CHECK(cudaEventRecord(a));
    if (m == Method::Atomic) {
        sumAtomic<<<blocks, threads>>>(d_in, d_total, n);
    } else {
        // third <<<>>> argument = bytes of dynamic shared memory per block
        sumShared<<<blocks, threads, threads * sizeof(unsigned long long)>>>(d_in, d_total, n);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    if (ms) CHECK(cudaEventElapsedTime(ms, a, b));
    // ... then copy the total back, free everything, return it (see kernels.cuh)
    // [/snippet]

    unsigned long long total;
    CHECK(cudaMemcpy(&total, d_total, sizeof(total), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_total));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return total;
}
