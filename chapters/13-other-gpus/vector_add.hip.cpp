// The chapter-03 kernel, ported to AMD HIP.
// Compile on a ROCm machine:  hipcc vector_add.hip.cpp -o vector_add && ./vector_add
//
// Compare it to chapters/03-vector-add/kernels.cuh: it is the same program with
// "cuda" replaced by "hip". That is the whole point of HIP. AMD ships a tool,
// `hipify-perl` / `hipify-clang`, that does this rename for you.
//
// HIP also compiles for NVIDIA GPUs (hipcc then calls nvcc under the hood),
// so this one file runs on both vendors.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(call)                                                       \
    do {                                                                  \
        hipError_t err = (call);                                          \
        if (err != hipSuccess) {                                          \
            fprintf(stderr, "HIP error %s at %s:%d\n",                    \
                    hipGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // identical to CUDA
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 20;
    const size_t bytes = n * sizeof(float);
    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; i++) { h_a[i] = (float)i; h_b[i] = 2.0f * i; }

    float *d_a, *d_b, *d_c;
    CHECK(hipMalloc(&d_a, bytes));                   // cudaMalloc
    CHECK(hipMalloc(&d_b, bytes));
    CHECK(hipMalloc(&d_c, bytes));
    CHECK(hipMemcpy(d_a, h_a.data(), bytes, hipMemcpyHostToDevice));   // cudaMemcpy
    CHECK(hipMemcpy(d_b, h_b.data(), bytes, hipMemcpyHostToDevice));

    add<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);  // same launch syntax
    CHECK(hipGetLastError());

    CHECK(hipMemcpy(h_c.data(), d_c, bytes, hipMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < n; i++) if (h_c[i] != h_a[i] + h_b[i]) errors++;
    printf("c[12345] = %.0f\n", h_c[12345]);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");

    CHECK(hipFree(d_a)); CHECK(hipFree(d_b)); CHECK(hipFree(d_c));
    return 0;
}
