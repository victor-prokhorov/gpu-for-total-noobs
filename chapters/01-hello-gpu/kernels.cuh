#pragma once
#include <cstdio>
#include "check.h"

// [snippet:hello]
// __global__ = "runs on the GPU, launched from the CPU". This is a kernel.
__global__ void hello() {
    printf("Hello from the GPU!\n");
}
// [/snippet]

// [snippet:write_answer]
// Kernels can't return a value. They write results into GPU memory instead.
__global__ void writeAnswer(int* out) {
    *out = 42;
}

// Host (CPU) helper: run the kernel and bring the answer back.
int answerFromGpu() {
    int* d_out;                                    // d_ = lives on the device (GPU)
    CHECK(cudaMalloc(&d_out, sizeof(int)));        // allocate 4 bytes on the GPU
    writeAnswer<<<1, 1>>>(d_out);                  // 1 block of 1 thread
    CHECK(cudaGetLastError());
    int h_out = 0;                                 // h_ = lives on the host (CPU)
    CHECK(cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_out));
    return h_out;
}
// [/snippet]
