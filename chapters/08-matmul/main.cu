#include <cmath>
#include <cstdio>
#include <cublas_v2.h>   // cuBLAS: NVIDIA's linear-algebra library, ships with the toolkit
#include "kernels.cuh"

#define CUBLAS_CHECK(call)                                                \
    do {                                                                  \
        cublasStatus_t st = (call);                                       \
        if (st != CUBLAS_STATUS_SUCCESS) {                                \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__); \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

// C = A x B with cuBLAS, for comparison. Returns C; writes the time to *ms.
std::vector<float> matmulCublas(const std::vector<float>& A, const std::vector<float>& B,
                                int N, float* ms) {
    size_t bytes = (size_t)N * N * sizeof(float);
    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc(&d_A, bytes)); CHECK(cudaMalloc(&d_B, bytes)); CHECK(cudaMalloc(&d_C, bytes));
    CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));

    for (int run = 0; run < 2; run++) {          // run 0 is a warm-up, run 1 is timed
        CHECK(cudaEventRecord(a));
        // [snippet:cublas]
        // cuBLAS is column-major; our matrices are row-major. Swapping A and B
        // makes cuBLAS compute C^T = B^T x A^T in its order = C = A x B in ours.
        const float alpha = 1.0f, beta = 0.0f;   // C = alpha * (A x B) + beta * C
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 N, N, N,         // the sizes: m, n, k
                                 &alpha,
                                 d_B, N,          // B first...
                                 d_A, N,          // ...then A
                                 &beta,
                                 d_C, N));
        // [/snippet]
        CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    }
    CHECK(cudaEventElapsedTime(ms, a, b));

    std::vector<float> C((size_t)N * N);
    CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
    CUBLAS_CHECK(cublasDestroy(handle));
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return C;
}

int main() {
    const int N = 1024;
    std::vector<float> A(N * N), B(N * N);
    for (int i = 0; i < N * N; i++) { A[i] = (i % 7) * 0.1f; B[i] = (i % 5) * 0.2f; }

    matmulOnGpu(A, B, N, Kind::Naive);   // warm-up
    float msNaive, msTiled, msCublas;
    auto C1 = matmulOnGpu(A, B, N, Kind::Naive, &msNaive);
    auto C2 = matmulOnGpu(A, B, N, Kind::Tiled, &msTiled);
    auto C3 = matmulCublas(A, B, N, &msCublas);

    // spot-check 50 entries against a double-precision CPU dot product
    int errors = 0;
    for (int s = 0; s < 50; s++) {
        int r = (s * 97) % N, c = (s * 389) % N;
        double ref = 0;
        for (int k = 0; k < N; k++) ref += (double)A[r * N + k] * B[k * N + c];
        double tol = 1e-3 * std::fabs(ref) + 1e-3;
        for (auto* C : {&C1, &C2, &C3})
            if (std::fabs(ref - (*C)[r * N + c]) > tol) errors++;
    }
    double flops = 2.0 * N * N * N;
    printf("%dx%d matrices, %.1f GFLOP of work\n", N, N, flops / 1e9);
    printf("naive  : %7.3f ms  %8.1f GFLOP/s\n", msNaive, flops / (msNaive / 1e3) / 1e9);
    printf("tiled  : %7.3f ms  %8.1f GFLOP/s\n", msTiled, flops / (msTiled / 1e3) / 1e9);
    printf("cuBLAS : %7.3f ms  %8.1f GFLOP/s\n", msCublas, flops / (msCublas / 1e3) / 1e9);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");
    return 0;
}
