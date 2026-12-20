#pragma once
#include "check.h"

__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

struct Timings { float copyIn, kernel, copyOut; };

// [snippet:timed]
// Same 5 steps as chapter 03, with a GPU stopwatch (cudaEvent) between them.
Timings addTimed(const float* h_a, const float* h_b, float* h_c, int n) {
    size_t bytes = n * sizeof(float);
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t t0, t1, t2, t3;
    CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    CHECK(cudaEventCreate(&t2)); CHECK(cudaEventCreate(&t3));

    CHECK(cudaEventRecord(t0));
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(t1));
    add<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(t2));
    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(t3));
    CHECK(cudaEventSynchronize(t3));          // wait until the last event happened

    Timings t;
    CHECK(cudaEventElapsedTime(&t.copyIn, t0, t1));
    CHECK(cudaEventElapsedTime(&t.kernel, t1, t2));
    CHECK(cudaEventElapsedTime(&t.copyOut, t2, t3));
    // [/snippet]

    cudaEventDestroy(t0); cudaEventDestroy(t1); cudaEventDestroy(t2); cudaEventDestroy(t3);
    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return t;
}
