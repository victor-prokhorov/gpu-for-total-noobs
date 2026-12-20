#include <cmath>
#include <cstdio>
#include "kernels.cuh"

int main() {
    const int N = 1024;
    std::vector<float> A(N * N), B(N * N);
    for (int i = 0; i < N * N; i++) { A[i] = (i % 7) * 0.1f; B[i] = (i % 5) * 0.2f; }

    matmulOnGpu(A, B, N, Kind::Naive);   // warm-up
    float msNaive, msTiled;
    auto C1 = matmulOnGpu(A, B, N, Kind::Naive, &msNaive);
    auto C2 = matmulOnGpu(A, B, N, Kind::Tiled, &msTiled);

    // spot-check 50 entries against a double-precision CPU dot product
    int errors = 0;
    for (int s = 0; s < 50; s++) {
        int r = (s * 97) % N, c = (s * 389) % N;
        double ref = 0;
        for (int k = 0; k < N; k++) ref += (double)A[r * N + k] * B[k * N + c];
        double tol = 1e-3 * std::fabs(ref) + 1e-3;
        if (std::fabs(ref - C1[r * N + c]) > tol || std::fabs(ref - C2[r * N + c]) > tol) errors++;
    }
    double flops = 2.0 * N * N * N;
    printf("%dx%d matrices, %.1f GFLOP of work\n", N, N, flops / 1e9);
    printf("naive : %7.3f ms  %8.1f GFLOP/s\n", msNaive, flops / (msNaive / 1e3) / 1e9);
    printf("tiled : %7.3f ms  %8.1f GFLOP/s\n", msTiled, flops / (msTiled / 1e3) / 1e9);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");
    return 0;
}
