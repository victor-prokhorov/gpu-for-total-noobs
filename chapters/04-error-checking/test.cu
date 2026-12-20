#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(valid_launch_succeeds) {
    int* d; CHECK(cudaMalloc(&d, 1000 * sizeof(int)));
    EXPECT_EQ(tryFill(d, 1000, 4, 256), cudaSuccess);
    CHECK(cudaFree(d));
}

TEST(too_many_threads_per_block_is_reported) {
    int* d; CHECK(cudaMalloc(&d, 2048 * sizeof(int)));
    // The hardware limit is 1024 threads per block.
    EXPECT_EQ(tryFill(d, 2048, 1, 2048), cudaErrorInvalidConfiguration);
    CHECK(cudaFree(d));
}

TEST(zero_blocks_is_reported) {
    int* d; CHECK(cudaMalloc(&d, sizeof(int)));
    EXPECT_EQ(tryFill(d, 1, 0, 256), cudaErrorInvalidConfiguration);
    CHECK(cudaFree(d));
}
// [/snippet]

MINITEST_MAIN
