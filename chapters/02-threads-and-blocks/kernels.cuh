#pragma once
#include <cstdio>
#include <vector>
#include "check.h"

// [snippet:who_am_i]
__global__ void whoAmI() {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // THE line of GPU programming
    printf("block %d, thread %d  ->  global index %2d\n", blockIdx.x, threadIdx.x, i);
}
// [/snippet]

// [snippet:record]
// Every thread writes down who it is, at its own global index.
__global__ void recordIds(int* globalIdx, int* blockIds, int* threadIds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    globalIdx[i] = i;
    blockIds[i]  = blockIdx.x;
    threadIds[i] = threadIdx.x;
}
// [/snippet]

struct Ids { std::vector<int> global, block, thread; };

// Launch <<<blocks, threads>>> and copy back what every thread recorded.
Ids launchAndRecord(int blocks, int threads) {
    int n = blocks * threads;
    size_t bytes = n * sizeof(int);
    int *d_g, *d_b, *d_t;
    CHECK(cudaMalloc(&d_g, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_t, bytes));
    recordIds<<<blocks, threads>>>(d_g, d_b, d_t);
    CHECK(cudaGetLastError());
    Ids ids{std::vector<int>(n), std::vector<int>(n), std::vector<int>(n)};
    CHECK(cudaMemcpy(ids.global.data(), d_g, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(ids.block.data(),  d_b, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(ids.thread.data(), d_t, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_g)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_t));
    return ids;
}
