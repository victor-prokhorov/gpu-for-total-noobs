#pragma once
#include <vector>
#include "check.h"

// [snippet:kernel]
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {             // the last block may have spare threads: guard!
        c[i] = a[i] + b[i];
    }
}
// [/snippet]

// [snippet:host]
std::vector<float> addOnGpu(const std::vector<float>& a, const std::vector<float>& b) {
    int n = (int)a.size();
    size_t bytes = n * sizeof(float);

    // 1. allocate on the GPU
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));

    // 2. copy inputs CPU -> GPU
    CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    // 3. launch enough blocks of 256 threads to cover n ("divide, round up")
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CHECK(cudaGetLastError());

    // 4. copy result GPU -> CPU (this also waits for the kernel)
    std::vector<float> c(n);
    CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // 5. free GPU memory
    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return c;
}
// [/snippet]
