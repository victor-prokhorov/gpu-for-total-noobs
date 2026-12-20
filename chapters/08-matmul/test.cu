#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(two_by_two_by_hand) {
    // [1 2] x [5 6] = [1*5+2*7  1*6+2*8] = [19 22]
    // [3 4]   [7 8]   [3*5+4*7  3*6+4*8]   [43 50]
    std::vector<float> A = {1, 2, 3, 4}, B = {5, 6, 7, 8}, want = {19, 22, 43, 50};
    EXPECT_TRUE(matmulOnGpu(A, B, 2, Kind::Naive) == want);
    EXPECT_TRUE(matmulOnGpu(A, B, 2, Kind::Tiled) == want);
}

TEST(identity_changes_nothing) {
    int N = 33;   // not a multiple of TILE on purpose
    std::vector<float> A(N * N), I(N * N, 0);
    for (int i = 0; i < N * N; i++) A[i] = (float)(i % 13);
    for (int i = 0; i < N; i++) I[i * N + i] = 1;
    EXPECT_TRUE(matmulOnGpu(A, I, N, Kind::Tiled) == A);
}

TEST(gpu_matches_cpu_on_random_100x100) {
    int N = 100;
    std::vector<float> A(N * N), B(N * N);
    for (int i = 0; i < N * N; i++) { A[i] = (i * 37 % 11) * 0.1f; B[i] = (i * 53 % 7) * 0.2f; }
    auto want = matmulCpu(A, B, N);
    auto naive = matmulOnGpu(A, B, N, Kind::Naive);
    auto tiled = matmulOnGpu(A, B, N, Kind::Tiled);
    for (int i = 0; i < N * N; i++) {
        EXPECT_NEAR(naive[i], want[i], 1e-3);
        EXPECT_NEAR(tiled[i], want[i], 1e-3);
    }
}
// [/snippet]

MINITEST_MAIN
