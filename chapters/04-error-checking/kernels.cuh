#pragma once
#include "check.h"

__global__ void fill(int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}

// [snippet:launch]
// Launch fill<<<blocks, threads>>> and REPORT what happened instead of crashing.
cudaError_t tryFill(int* d_out, int n, int blocks, int threads) {
    fill<<<blocks, threads>>>(d_out, n);
    cudaError_t err = cudaGetLastError();      // was the launch itself OK?
    if (err != cudaSuccess) return err;
    return cudaDeviceSynchronize();            // did the kernel run OK?
}
// [/snippet]
